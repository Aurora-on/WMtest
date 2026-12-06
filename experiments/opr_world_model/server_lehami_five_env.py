"""Server Benchmark on Official 64x64 Five-Environment Upstream LeHami Suite (S-C1).

Part 1 (--part ckpts):
  Evaluates across ALL 9 official 100-epoch 64x64 server checkpoints:
    - mass_spring: a0k_s0 (T1), a0k_s1 (C2), a0k_s2 (C2)  [3 seeds]
    - pendulum_multi_v2: a0m_s0 (T1), a0m_s1 (C2), a0m_s2 (C2) [3 seeds, with episode dt scaling]
    - cart_pole: a0r_s0 (T1) [configuration-dependent physical mass M(x, theta)]
    - pendulum_swingup: a0q_s0 (T1) [actuated]
    - two_body_dm_dt02: a0v_s0 (T1) [4D multi-body]
  Compares:
    1. Official_LeHami (untouched 100-epoch predictor)
    2. PlugPlay_NoDeadzone (zero predictor retraining, DAE without deadzone)
    3. PlugPlay_Deadzone (zero predictor retraining, DAE WITH calibrated tubular deadzone!)
    4. OPR_NoDeadzone (Riemannian + Transverse without deadzone)
    5. OPR_Deadzone (Full OPR-WM: Riemannian + Deadzone Transverse + dt scaling!)

Part 2 (--part e2e64):
  Full 64x64 end-to-end pixel JEPA training on mass_spring.h5 and cart_pole.h5,
  evaluated on official Test-K and X1-4K (270 steps), directly verifying that the
  Tubular Deadzone Gate eliminates 270-step residual amplitude attenuation!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time

import h5py
import hdf5plugin  # noqa: F401  (needed for Zstd-compressed upstream LeHami HDF5s)
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from opr_models import DenoisingManifoldProjector, OPRPredictor

SSD = Path("/home/weizhixin/ssd")
FIVE_ROOT = SSD / "lehami_v2_five_env_20261126"
CT_ROOT = SSD / "lehami_curvature_term_20261127"
LEHAMI_SRC = CT_ROOT / "source"
sys.path.insert(0, str(LEHAMI_SRC / "lehami/experiments/src"))

import eval_pendulum as pend  # noqa: E402
import eval_mass_spring as ms  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FastKNNProbe:
    """Distance-weighted 25-NN physical probe fitted strictly on split=0 training encodings."""

    def __init__(self, X_tr: np.ndarray, Y_tr: np.ndarray, is_angle_col: list[int] | None = None, k: int = 25):
        self.mean = X_tr.mean(0)
        self.std = np.maximum(X_tr.std(0), 1e-6)
        self.tree = cKDTree((X_tr - self.mean) / self.std)
        self.k = min(k, len(X_tr))
        self.is_angle_col = is_angle_col or []
        self.Y_tr = Y_tr.astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        flat = X.reshape(-1, X.shape[-1])
        dist, idx = self.tree.query((flat - self.mean) / self.std, k=self.k, workers=4)
        w = 1.0 / (dist + 1e-6)
        w = w / w.sum(1, keepdims=True)
        vals = self.Y_tr[idx]  # (M, k, D_out)
        out = np.empty((len(flat), self.Y_tr.shape[-1]), dtype=np.float64)
        for j in range(self.Y_tr.shape[-1]):
            if j in self.is_angle_col:
                s = (np.sin(vals[:, :, j]) * w).sum(1)
                c = (np.cos(vals[:, :, j]) * w).sum(1)
                out[:, j] = np.arctan2(s, c)
            else:
                out[:, j] = (vals[:, :, j] * w).sum(1)
        return out.reshape(*X.shape[:-1], self.Y_tr.shape[-1])


def pos_error(pred: np.ndarray, truth: np.ndarray, angle_cols: list[int]) -> np.ndarray:
    diff = np.abs(pred - truth)
    for c in angle_cols:
        d = pred[..., c] - truth[..., c]
        diff[..., c] = np.abs(np.arctan2(np.sin(d), np.cos(d)))
    return diff.mean(-1)


def load_dt_ratios(env_name: str) -> dict[tuple[int, int], float]:
    """Return {(source, episode): dt_ep / median_train_dt} for multi-rate datasets like pendulum_multi_v2."""
    ratios = {}
    train_dts = []
    for source, sub in enumerate(["P0", "X1"]):
        p = FIVE_ROOT / sub / f"{env_name}.h5"
        if not p.exists():
            continue
        with h5py.File(p, "r") as f:
            if "dt" in f:
                dts = f["dt"][:].astype(np.float64)
            else:
                dts = np.ones(len(f["ep_len"]), dtype=np.float64)
        if source == 0:
            train_dts = dts
        ref = float(np.median(train_dts)) if len(train_dts) else 1.0
        for e, val in enumerate(dts):
            ratios[(source, int(e))] = float(val / ref)
    return ratios


def group_episodes_from_npz(npz_path: Path, dt_ratios: dict[tuple[int, int], float]) -> dict[int, list[dict]]:
    d = np.load(npz_path)
    src = d["source"]
    ep = d["episode"]
    fr = d["frame"]
    sp = d["split"]
    z = d["z"].astype(np.float32)
    u = d["u"].astype(np.float32)
    x = d["x"].astype(np.float32)
    causal_err = d["causal_err"].astype(np.float32)  # cc - z[t+1]

    buckets = defaultdict(list)
    for i in range(len(fr)):
        buckets[(int(sp[i]), int(src[i]), int(ep[i]))].append(i)

    by_split = {0: [], 1: [], 2: [], 3: []}
    for (s_id, src_id, e_id), idxs in sorted(buckets.items()):
        idxs_sorted = sorted(idxs, key=lambda k: int(fr[k]))
        frames = fr[idxs_sorted]
        if not np.all(np.diff(frames) == 1):
            continue
        by_split[s_id].append({
            "source": src_id,
            "episode": e_id,
            "z": z[idxs_sorted],          # (L, 64) [q, p_SG]
            "u": u[idxs_sorted],          # (L, act_dim)
            "x": x[idxs_sorted],          # (L, x_dim)
            "dt_ratio": dt_ratios.get((src_id, e_id), 1.0),
        })
    return by_split


def causal_start_from_q(q_ep: np.ndarray, fd_dt: float) -> np.ndarray:
    """Compute causal SG velocity at index 0 of interior sequence (frame 3 of raw episode)."""
    # Note: z[0] in samples.npz is already frame 3; use 4-point trailing quadratic velocity on q[0..3] backward/forward?
    # Wait: to strictly avoid any future frame > anchor, start rollout at interior index a=3 (raw frame 6)
    # using ONLY interior frames 0..3 (raw frames 3,4,5,6)!
    # Fit quadratic on tau = [-3, -2, -1, 0] * fd_dt:
    q4 = q_ep[:4]  # (4, 32)
    tau = np.array([-3.0, -2.0, -1.0, 0.0], dtype=np.float64) * fd_dt
    A = np.stack([np.ones_like(tau), tau, tau ** 2], axis=-1)
    coeffs, _, _, _ = np.linalg.lstsq(A, q4 - q4[-1:], rcond=None)
    p_causal = coeffs[1].astype(np.float32)
    return np.concatenate([q_ep[3], p_causal], axis=-1)


def fit_dae_on_split0(q_tr: torch.Tensor, v_tr: torch.Tensor, device: torch.device, seed: int = 0) -> DenoisingManifoldProjector:
    seed_everything(seed + 900)
    proj = DenoisingManifoldProjector(latent_dim=32, hidden_dim=192, bottleneck_dim=16).to(device)
    q_dev = q_tr.to(device)
    v_dev = v_tr.to(device)
    q_std = q_dev.std(0, keepdim=True).clamp_min(1e-4)
    opt = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000, eta_min=1e-4)
    rng = np.random.default_rng(seed + 901)
    N = len(q_dev)
    for _ in range(3000):
        idx = rng.integers(0, N, size=256)
        qb, vb = q_dev[idx], v_dev[idx]
        sig = torch.empty((256, 1), device=device).uniform_(0.02, 0.25) * q_std
        _, vp, _ = proj.jr_jvp_and_vjp(qb, vb)
        loss = (
            (proj(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
            + 0.5 * (proj(qb) - qb).pow(2).mean()
            + 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
        )
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    proj.eval()
    sub = rng.choice(N, size=min(12000, N), replace=False)
    proj.calibrate_deadzone(q_dev[sub], v_dev[sub], r_quantile=0.985, v_quantile=0.985, safety_mult=1.30)
    return proj


@torch.no_grad()
def eval_rollout_splits(
    step_fn,
    splits: dict[int, list[dict]],
    probe: FastKNNProbe,
    q_train_tree: cKDTree,
    train_nn_floor: float,
    fd_dt: float,
    angle_cols: list[int],
    horizon_test: int,
    horizon_x1: int,
    device: torch.device,
) -> dict:
    res = {}
    for sp_id, sp_name, H in [(2, "test_K", horizon_test), (3, "x1_4K", horizon_x1)]:
        eps = [e for e in splits[sp_id] if len(e["z"]) >= 4 + H + 1]
        if not eps:
            continue
        z0 = np.stack([causal_start_from_q(e["z"][:, :32], fd_dt) for e in eps], 0)
        u_seq = np.stack([e["u"][3 : 3 + H] for e in eps], 0)
        x_true = np.stack([e["x"][3 : 3 + H + 1] for e in eps], 0)
        dt_r = torch.tensor([e["dt_ratio"] for e in eps], dtype=torch.float32, device=device).unsqueeze(-1)

        zc = torch.from_numpy(z0).to(device)
        ut = torch.from_numpy(u_seq).to(device)
        zs = [zc.cpu().numpy()]
        for k in range(H):
            zc = step_fn(zc, ut[:, k], dt_r)
            zs.append(zc.cpu().numpy())
        z_traj = np.stack(zs, 1)  # (N_ep, H+1, 64)
        q_traj = z_traj[:, :, :32]
        x_pred = probe.predict(q_traj)
        err = pos_error(x_pred[:, 1:], x_true[:, 1:], angle_cols)  # (N_ep, H)

        # Off-manifold drift ratio at step H vs train floor
        d_end, _ = q_train_tree.query(q_traj[:, -1], k=1, workers=4)
        drift_x = float(np.mean(d_end) / max(train_nn_floor, 1e-6))

        # Late-window amplitude retention ratio (last 20% steps)
        tail = max(8, H // 5)
        amp_pred = float(np.std(q_traj[:, -tail:]))
        q_gt_tail = np.stack([e["z"][3 + H + 1 - tail : 3 + H + 1, :32] for e in eps], 0)
        amp_true = float(np.std(q_gt_tail))
        res[sp_name] = {
            "horizon": H,
            "n_episodes": len(eps),
            "mean_mae": float(err.mean()),
            "end_mae": float(err[:, -1].mean()),
            "off_manifold_x": drift_x,
            "late_amp_ratio": amp_pred / max(amp_true, 1e-6),
        }
    return res


def run_ckpt_benchmark(device: torch.device) -> dict:
    t1_summ = json.loads((FIVE_ROOT / "T1/summary.json").read_text())
    specs = [
        # (key, env_name, ckpt_path, samples_npz, angle_cols, H_test, H_x1, seed)
        ("a0k_s0", "mass_spring", Path(t1_summ["a0k"]["checkpoint"]), CT_ROOT / "C1/a0k/samples.npz", [], 66, 266, 0),
        ("a0k_s1", "mass_spring", CT_ROOT / "C2/a0k_s1/best.ckpt", CT_ROOT / "C2/a0k_s1/samples.npz", [], 66, 266, 1),
        ("a0k_s2", "mass_spring", CT_ROOT / "C2/a0k_s2/best.ckpt", CT_ROOT / "C2/a0k_s2/samples.npz", [], 66, 266, 2),
        ("a0m_s0", "pendulum_multi_v2", Path(t1_summ["a0m"]["checkpoint"]), CT_ROOT / "C1/a0m/samples.npz", [0], 30, 120, 0),
        ("a0m_s1", "pendulum_multi_v2", CT_ROOT / "C2/a0m_s1/best.ckpt", CT_ROOT / "C2/a0m_s1/samples.npz", [0], 30, 120, 1),
        ("a0m_s2", "pendulum_multi_v2", CT_ROOT / "C2/a0m_s2/best.ckpt", CT_ROOT / "C2/a0m_s2/samples.npz", [0], 30, 120, 2),
        ("a0r_s0", "cart_pole", Path(t1_summ["a0r"]["checkpoint"]), CT_ROOT / "C1/a0r/samples.npz", [1], 66, 266, 0),
        ("a0q_s0", "pendulum_swingup", Path(t1_summ["a0q"]["checkpoint"]), CT_ROOT / "C1/a0q/samples.npz", [0], 30, 120, 0),
        ("a0v_s0", "two_body_dm_dt02", Path(t1_summ["a0v"]["checkpoint"]), CT_ROOT / "C1/a0v/samples.npz", [], 66, 266, 0),
    ]

    all_out = {}
    for key, env_name, ckpt_path, npz_path, angle_cols, H_te, H_x1, seed in specs:
        t0 = time.time()
        model_off, cfg_off = pend.load_model(ckpt_path.resolve(), str(device))
        model_off.eval()
        fd_dt = float(cfg_off.model.fd_dt)
        off_h = float(model_off.predictor.flow.dt)
        dt_ratios = load_dt_ratios(env_name)
        splits = group_episodes_from_npz(npz_path, dt_ratios)

        # Build probe & train NN manifold floor strictly on split=0
        q_tr_np = np.concatenate([e["z"][:, :32] for e in splits[0]], 0)
        p_tr_np = np.concatenate([e["z"][:, 32:] for e in splits[0]], 0)
        x_tr_np = np.concatenate([e["x"] for e in splits[0]], 0)
        probe = FastKNNProbe(q_tr_np, x_tr_np, is_angle_col=angle_cols, k=25)
        q_tree = cKDTree(q_tr_np)
        d2, _ = q_tree.query(q_tr_np[:4000], k=2, workers=4)
        nn_floor = float(np.median(d2[:, 1]))

        # Fit self-supervised DAE + calibrate deadzone on split=0
        proj = fit_dae_on_split0(torch.from_numpy(q_tr_np), torch.from_numpy(p_tr_np), device=device, seed=seed)
        tau_r_cal = float(proj.tau_r.item())
        tau_v_cal = float(proj.tau_v.item())

        # Official step helper (respecting episode dt_ratio when applicable)
        def make_official_step(use_plugplay: bool, use_deadzone: bool):
            def _step(z_in: torch.Tensor, u_in: torch.Tensor, dt_r: torch.Tensor) -> torch.Tensor:
                q0, p0 = z_in[:, :32], z_in[:, 32:]
                if use_plugplay:
                    r_norm, vp, gv = proj.jr_jvp_and_vjp(q0, p0)
                    if use_deadzone:
                        ex_r = F.relu(r_norm - tau_r_cal)
                        gr = ex_r.pow(2) / (ex_r.pow(2) + (tau_r_cal + 1e-12) ** 2)
                        eta = vp.norm(dim=-1, keepdim=True) / (p0.norm(dim=-1, keepdim=True) + 1e-8)
                        ex_v = F.relu(eta - tau_v_cal)
                        gv_gate = ex_v.pow(2) / (ex_v.pow(2) + (tau_v_cal + 1e-12) ** 2)
                        gate = torch.maximum(gr, gv_gate)
                    else:
                        gate = torch.ones_like(r_norm)
                    sc = torch.clamp(vp.pow(2).sum(-1, keepdim=True) / (gv.pow(2).sum(-1, keepdim=True) + 1e-12), max=1.0)
                    p0 = p0 - (0.18 * gate * sc) * gv
                    if use_deadzone:
                        _, grad_perp = proj.deadzone_potential_and_grad(q0, kappa=0.18)
                    else:
                        _, jr_r = proj.residual_and_jr_t_r(q0)
                        grad_perp = 0.18 * jr_r
                    p0 = p0 - 0.5 * off_h * dt_r * grad_perp
                z_mid = torch.cat([q0, p0], -1)
                u_emb = model_off.action_encoder(u_in[:, None])
                z_out = model_off.predictor(z_mid[:, None], u_emb, dt=off_h * dt_r.squeeze(-1))[:, 0]
                if use_plugplay:
                    q1, p1 = z_out[:, :32], z_out[:, 32:]
                    if use_deadzone:
                        _, grad_perp1 = proj.deadzone_potential_and_grad(q1, kappa=0.18)
                    else:
                        _, jr_r1 = proj.residual_and_jr_t_r(q1)
                        grad_perp1 = 0.18 * jr_r1
                    p1 = p1 - 0.5 * off_h * dt_r * grad_perp1
                    r_norm1, vp1, gv1 = proj.jr_jvp_and_vjp(q1, p1)
                    if use_deadzone:
                        ex_r1 = F.relu(r_norm1 - tau_r_cal)
                        gr1 = ex_r1.pow(2) / (ex_r1.pow(2) + (tau_r_cal + 1e-12) ** 2)
                        eta1 = vp1.norm(dim=-1, keepdim=True) / (p1.norm(dim=-1, keepdim=True) + 1e-8)
                        ex_v1 = F.relu(eta1 - tau_v_cal)
                        gv_gate1 = ex_v1.pow(2) / (ex_v1.pow(2) + (tau_v_cal + 1e-12) ** 2)
                        gate1 = torch.maximum(gr1, gv_gate1)
                    else:
                        gate1 = torch.ones_like(r_norm1)
                    sc1 = torch.clamp(vp1.pow(2).sum(-1, keepdim=True) / (gv1.pow(2).sum(-1, keepdim=True) + 1e-12), max=1.0)
                    p1 = p1 - (0.18 * gate1 * sc1) * gv1
                    z_out = torch.cat([q1, p1], -1)
                return z_out
            return _step

        # Train OPRPredictor (Riemannian + Deadzone Transverse) on split=0 (threads=2 for small 32D MLPs!)
        if device.type == "cpu":
            torch.set_num_threads(2)
        act_dim = splits[0][0]["u"].shape[-1]
        opr = OPRPredictor(
            latent_dim=32, action_dim=act_dim, v_hidden=208, m_hidden=144, rank=6,
            dt=off_h, p_scale=1.0, n_fp_iters=2, metric_enabled=True, transverse_enabled=True,
            kappa=0.20, beta_perp=0.22, bottleneck_dim=16, damping_mode="none",
        ).to(device)
        opr.projector.load_state_dict(proj.state_dict())
        for p in opr.projector.parameters():
            p.requires_grad_(False)

        opt_opr = torch.optim.AdamW([p for p in opr.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
        sched_opr = torch.optim.lr_scheduler.CosineAnnealingLR(opt_opr, T_max=2000, eta_min=5e-5)
        rng = np.random.default_rng(seed + 42)
        tr_eps = [e for e in splits[0] if len(e["z"]) >= 20]
        for step_i in range(1, 2001):
            H_tr = 8 if step_i <= 700 else 12
            ep_idx = rng.integers(0, len(tr_eps), size=64)
            z_win, u_win, dt_w = [], [], []
            for ei in ep_idx:
                e = tr_eps[ei]
                s = rng.integers(0, len(e["z"]) - H_tr)
                z_win.append(e["z"][s : s + H_tr + 1])
                u_win.append(e["u"][s : s + H_tr])
                dt_w.append(e["dt_ratio"])
            zw = torch.from_numpy(np.stack(z_win, 0)).to(device)
            uw = torch.from_numpy(np.stack(u_win, 0)).to(device)
            dtw = torch.tensor(dt_w, dtype=torch.float32, device=device).unsqueeze(-1) * off_h
            qc, vc = zw[:, 0, :32], zw[:, 0, 32:]
            qs, vs = [], []
            for k in range(H_tr):
                qc, vc, _ = opr.step_qv(qc, vc, u=uw[:, k], dt=dtw)
                qs.append(qc); vs.append(vc)
            loss_o = (torch.stack(qs, 1) - zw[:, 1:, :32]).pow(2).mean() + 0.25 * (torch.stack(vs, 1) - zw[:, 1:, 32:]).pow(2).mean()
            opt_opr.zero_grad(); loss_o.backward()
            torch.nn.utils.clip_grad_norm_([p for p in opr.parameters() if p.requires_grad], 1.0)
            opt_opr.step(); sched_opr.step()

        opr.eval()

        def make_opr_step(use_deadzone: bool):
            def _step(z_in: torch.Tensor, u_in: torch.Tensor, dt_r: torch.Tensor) -> torch.Tensor:
                if not use_deadzone:
                    opr.projector.tau_r.fill_(0.0)
                    opr.projector.tau_v.fill_(0.0)
                q1, v1, _ = opr.step_qv(z_in[:, :32], z_in[:, 32:], u=u_in, dt=off_h * dt_r)
                opr.projector.tau_r.fill_(tau_r_cal)
                opr.projector.tau_v.fill_(tau_v_cal)
                return torch.cat([q1, v1], -1)
            return _step

        arms_eval = {
            "Official_LeHami": eval_rollout_splits(make_official_step(False, False), splits, probe, q_tree, nn_floor, fd_dt, angle_cols, H_te, H_x1, device),
            "PlugPlay_NoDeadzone": eval_rollout_splits(make_official_step(True, False), splits, probe, q_tree, nn_floor, fd_dt, angle_cols, H_te, H_x1, device),
            "PlugPlay_Deadzone": eval_rollout_splits(make_official_step(True, True), splits, probe, q_tree, nn_floor, fd_dt, angle_cols, H_te, H_x1, device),
            "OPR_NoDeadzone": eval_rollout_splits(make_opr_step(False), splits, probe, q_tree, nn_floor, fd_dt, angle_cols, H_te, H_x1, device),
            "OPR_Deadzone": eval_rollout_splits(make_opr_step(True), splits, probe, q_tree, nn_floor, fd_dt, angle_cols, H_te, H_x1, device),
        }
        all_out[key] = {
            "env": env_name,
            "seed": seed,
            "tau_r": tau_r_cal,
            "tau_v": tau_v_cal,
            "wall_sec": round(time.time() - t0, 2),
            "arms": arms_eval,
        }
        print(f"[ckpts] finished {key} in {all_out[key]['wall_sec']}s", flush=True)

    return all_out


# ── Part 2: Full 64x64 End-to-End Pixel Training Verification ────────────────

class ConvEncoder64LeHami(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1), nn.GroupNorm(8, 192), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(192, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 2.0 - 1.0)


def sg7_vel(q_seq: torch.Tensor, fd_dt: float) -> torch.Tensor:
    # Exact 7-point quadratic SG derivative [-3, -2, -1, 0, 1, 2, 3] / (28 * fd_dt)
    w = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], device=q_seq.device, dtype=q_seq.dtype) / (28.0 * fd_dt)
    # q_seq: (B, T, d) -> valid interior (B, T-6, d)
    wins = q_seq.unfold(1, 7, 1)  # (B, T-6, d, 7)
    return (wins * w).sum(-1)


def run_e2e64_env(env_name: str, angle_cols: list[int], pos_slice: slice, seed: int, device: torch.device) -> dict:
    seed_everything(seed)
    p0_h5 = FIVE_ROOT / "P0" / f"{env_name}.h5"
    x1_h5 = FIVE_ROOT / "X1" / f"{env_name}.h5"
    manifest_p = next((LEHAMI_SRC / "lehami/data").glob(f"split_{env_name}_episode_srnn_K80_val.15*seed42.json"))
    manifest = json.loads(manifest_p.read_text())

    with h5py.File(p0_h5, "r") as f:
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        px_all = f["pixels"][:]
        st_all = f["state"][:]

    tr_ids = manifest["train_episode_indices"]
    te_ids = manifest["test_episode_indices"]
    L_p0 = min(80, int(ep_len.min()))
    tr_px = np.stack([px_all[ep_off[e] : ep_off[e] + L_p0] for e in tr_ids], 0)
    tr_pos = np.stack([st_all[ep_off[e] : ep_off[e] + L_p0, pos_slice] for e in tr_ids], 0)
    te_px = np.stack([px_all[ep_off[e] : ep_off[e] + L_p0] for e in te_ids], 0)
    te_pos = np.stack([st_all[ep_off[e] : ep_off[e] + L_p0, pos_slice] for e in te_ids], 0)

    if x1_h5.exists():
        with h5py.File(x1_h5, "r") as fx:
            x1_len = fx["ep_len"][:]
            x1_off = fx["ep_offset"][:]
            x1_px = fx["pixels"][:]
            x1_st = fx["state"][:]
        L_x1 = int(x1_len.min())
        x1_px_arr = np.stack([x1_px[x1_off[e] : x1_off[e] + L_x1] for e in range(len(x1_len))], 0)
        x1_pos_arr = np.stack([x1_st[x1_off[e] : x1_off[e] + L_x1, pos_slice] for e in range(len(x1_len))], 0)
    else:
        # cart_pole P0 already stores 160-frame episodes (80 train window + 154 extended test rollout!)
        L_x1 = int(ep_len.min())
        x1_px_arr = np.stack([px_all[ep_off[e] : ep_off[e] + L_x1] for e in te_ids], 0)
        x1_pos_arr = np.stack([st_all[ep_off[e] : ep_off[e] + L_x1, pos_slice] for e in te_ids], 0)

    H_te_eval = min(70, L_p0 - 5)
    H_x1_eval = min(270, L_x1 - 5)

    # SIGReg inline
    import importlib.util
    spec = importlib.util.spec_from_file_location("_sr_e2e", SSD / "normal_dof_20261119T065908Z/v2/third_party/le-wm/module.py")
    sr_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr_mod)
    sigreg = sr_mod.SIGReg(knots=17, num_proj=256).to(device)

    fd_dt = 0.25
    h_step = 0.25
    results = {}

    pix_threads = torch.get_num_threads()
    for kind in ("E2E64_LeHami", "E2E64_OPR"):
        if device.type == "cpu":
            torch.set_num_threads(pix_threads)
        seed_everything(seed)
        enc = ConvEncoder64LeHami(32).to(device)
        is_opr = kind == "E2E64_OPR"
        pred = OPRPredictor(
            latent_dim=32, action_dim=1, v_hidden=208, m_hidden=144, rank=6,
            dt=h_step, p_scale=1.0, n_fp_iters=2,
            metric_enabled=is_opr, transverse_enabled=is_opr,
            kappa=0.0, beta_perp=0.0, bottleneck_dim=16, damping_mode="none",
        ).to(device)

        opt = torch.optim.AdamW(
            [{"params": enc.parameters(), "lr": 3e-4}, {"params": pred.parameters(), "lr": 1e-3}],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1300, eta_min=5e-5)
        rng = np.random.default_rng(seed + 55)

        for step_i in range(1, 1301):
            H = 6 if step_i <= 450 else 10
            win = H + 7  # 3 frames each side for 7-pt SG
            e_i = rng.integers(0, len(tr_px), size=32)
            s_i = rng.integers(0, L_p0 - win + 1, size=32)
            b_px = np.stack([tr_px[i, s : s + win] for i, s in zip(e_i, s_i)], 0)
            px_t = torch.from_numpy(b_px).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
            q_seq = enc(px_t.reshape(32 * win, 3, 64, 64)).reshape(32, win, 32)
            v_int = sg7_vel(q_seq, fd_dt)    # (32, H+1, 32)
            q_int = q_seq[:, 3:-3]           # (32, H+1, 32)

            qc, vc = q_int[:, 0], v_int[:, 0]
            qs, vs = [], []
            for _ in range(H):
                qc, vc, _ = pred.step_qv(qc, vc, dt=h_step)
                qs.append(qc); vs.append(vc)
            loss = (
                (torch.stack(qs, 1) - q_int[:, 1:]).pow(2).mean()
                + 0.25 * (torch.stack(vs, 1) - v_int[:, 1:]).pow(2).mean()
                + 0.25 * sigreg(torch.cat([q_int, 0.25 * v_int], -1).transpose(0, 1))
            )
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(pred.parameters()), 1.0)
            opt.step(); sched.step()

        # Encode full splits with frozen encoder
        enc.eval()
        def enc_arr(arr_px):
            N, T = arr_px.shape[:2]
            flat = arr_px.reshape(N * T, 64, 64, 3)
            out = []
            with torch.no_grad():
                for s in range(0, len(flat), 512):
                    b = torch.from_numpy(flat[s : s + 512]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
                    out.append(enc(b).cpu())
            return torch.cat(out, 0).reshape(N, T, 32)

        q_tr = enc_arr(tr_px).to(device)
        if device.type == "cpu":
            torch.set_num_threads(2)
        v_tr = sg7_vel(q_tr, fd_dt)
        q_tr_i = q_tr[:, 3:-3]

        # Stage 2 latent refinement (2200 steps, H=14) + DAE/deadzone if OPR
        if is_opr:
            proj = fit_dae_on_split0(q_tr_i.reshape(-1, 32).cpu(), v_tr.reshape(-1, 32).cpu(), device=device, seed=seed)
            pred.projector.load_state_dict(proj.state_dict())
            for p in pred.projector.parameters():
                p.requires_grad_(False)
            pred.kappa = 0.20
            pred.beta_perp = 0.22

        opt2 = torch.optim.AdamW([p for p in pred.parameters() if p.requires_grad], lr=6e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=2200, eta_min=5e-5)
        for _ in range(2200):
            H = 14
            e_i = rng.integers(0, len(q_tr_i), size=64)
            s_i = rng.integers(0, q_tr_i.shape[1] - H, size=64)
            qw = torch.stack([q_tr_i[i, s : s + H + 1] for i, s in zip(e_i, s_i)], 0)
            vw = torch.stack([v_tr[i, s : s + H + 1] for i, s in zip(e_i, s_i)], 0)
            qc, vc = qw[:, 0], vw[:, 0]
            qs, vs = [], []
            for _ in range(H):
                qc, vc, _ = pred.step_qv(qc, vc, dt=h_step)
                qs.append(qc); vs.append(vc)
            l2 = (torch.stack(qs, 1) - qw[:, 1:]).pow(2).mean() + 0.25 * (torch.stack(vs, 1) - vw[:, 1:]).pow(2).mean()
            opt2.zero_grad(); l2.backward(); opt2.step(); sch2.step()

        # Fit probe & evaluate Test-66 and X1-266!
        q_tr_np = q_tr_i.reshape(-1, 32).cpu().numpy()
        probe = FastKNNProbe(q_tr_np, tr_pos[:, 3:-3].reshape(-1, tr_pos.shape[-1]), is_angle_col=angle_cols, k=25)
        q_tree = cKDTree(q_tr_np)
        d2, _ = q_tree.query(q_tr_np[:4000], k=2, workers=4)
        nn_floor = float(np.median(d2[:, 1]))

        q_te = enc_arr(te_px).numpy()
        q_x1 = enc_arr(x1_px_arr).numpy()

        def eval_e2e_arm(use_deadzone: bool) -> dict:
            tau_r_saved = float(pred.projector.tau_r.item()) if pred.projector is not None else 0.0
            tau_v_saved = float(pred.projector.tau_v.item()) if pred.projector is not None else 0.0
            if not use_deadzone and pred.projector is not None:
                pred.projector.tau_r.fill_(0.0)
                pred.projector.tau_v.fill_(0.0)
            out_m = {}
            for name_sp, q_sp, pos_sp, H in [("test_K", q_te, te_pos, H_te_eval), ("x1_4K", q_x1, x1_pos_arr, H_x1_eval)]:
                z0 = np.stack([causal_start_from_q(q_sp[i], fd_dt) for i in range(len(q_sp))], 0)
                zc = torch.from_numpy(z0).to(device)
                qc, vc = zc[:, :32], zc[:, 32:]
                qs = [qc.cpu().numpy()]
                with torch.no_grad():
                    for _ in range(H):
                        qc, vc, _ = pred.step_qv(qc, vc, dt=h_step)
                        qs.append(qc.cpu().numpy())
                q_roll = np.stack(qs, 1)  # (N, H+1, 32) anchored at raw frame 3!
                x_pr = probe.predict(q_roll)
                err = pos_error(x_pr[:, 1:], pos_sp[:, 4 : 4 + H], angle_cols)
                d_end, _ = q_tree.query(q_roll[:, -1], k=1, workers=4)
                tail = 40 if H > 100 else 15
                amp_ratio = float(np.std(q_roll[:, -tail:]) / max(np.std(q_sp[:, 3 + H + 1 - tail : 3 + H + 1]), 1e-6))
                out_m[name_sp] = {
                    "mean_mae": float(err.mean()),
                    "end_mae": float(err[:, -1].mean()),
                    "off_manifold_x": float(np.mean(d_end) / max(nn_floor, 1e-6)),
                    "late_amp_ratio": amp_ratio,
                }
            if pred.projector is not None:
                pred.projector.tau_r.fill_(tau_r_saved)
                pred.projector.tau_v.fill_(tau_v_saved)
            return out_m

        if not is_opr:
            results["E2E64_LeHami"] = eval_e2e_arm(False)
        else:
            results["E2E64_OPR_NoDeadzone"] = eval_e2e_arm(False)
            results["E2E64_OPR_Deadzone"] = eval_e2e_arm(True)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["ckpts", "e2e64"], required=True)
    parser.add_argument("--e2e-env", choices=["all", "mass_spring", "cart_pole"], default="all")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.part == "ckpts":
        res = run_ckpt_benchmark(device)
        out_file = args.out / "summary_ckpts.json"
    else:
        res = {}
        if args.e2e_env in ("all", "mass_spring"):
            res["mass_spring"] = run_e2e64_env("mass_spring", [], slice(0, 1), seed=0, device=device)
        if args.e2e_env in ("all", "cart_pole"):
            res["cart_pole"] = run_e2e64_env("cart_pole", [1], slice(0, 2), seed=0, device=device)
        suffix = "" if args.e2e_env == "all" else f"_{args.e2e_env}"
        out_file = args.out / f"summary_e2e64{suffix}.json"

    out_file.write_text(json.dumps({"wall_sec": round(time.time() - t0, 2), "results": res}, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()

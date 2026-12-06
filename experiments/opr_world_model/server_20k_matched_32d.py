"""Matched 20,000-Step 32D Cross-Model Benchmark on Official dpbench Test Cohorts.

Loads the exact 20,000-step L40-trained 32D LeHami checkpoint
  /home/weizhixin/ssd/official_comparison_launch_20261108T092500Z/runs/lehami/lehami_seed0/a/segments/0001/last.pt
and its frozen K0 kNN readout artifact, then compares under 100% IDENTICAL 32D visual
representation, IDENTICAL causal 21-frame initializer, and IDENTICAL frozen readout on:
  - Test-A (128 undamped 32s trajectories)
  - Test-Single (128 b=0.2 32s trajectories)
  - Test-Multi (768 6-regime 32s trajectories: b in {0, 0.05, 0.1, 0.2, 0.5, 1.0})
  - Val-Long (384 6-regime 32s validation trajectories)

Arms:
  1. LeHami_20k_Original: untouched 20k checkpoint (reproduces 0.304 rad / 2 stops on Test-A)
  2. LeHami_20k_PlugPlay_OPR: ZERO predictor retraining! Attaches self-supervised Deadzone
     DenoisingManifoldProjector + label-free 4th-order History Energy-Balance Port directly
     to LeHami's own learned H = K(p/s) + V(q, u)!
  3. OPR_32D_ZeroShot: Full 32D OPR-WM (Riemannian metric + Deadzone Transverse + zero-shot
     4th-order Riemannian History Port, a=1, c0=0) trained on undamped.h5 encodings.
  4. OPR_32D_Calibrated: Same + 2-scalar affine port calibration on seen.h5 train windows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
sys.path.insert(0, str(COMP_CODE))

from dpbench.comparison_models import build_comparison_model  # noqa: E402
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)
from server_dpbench_suite import (  # noqa: E402
    EXPECTED_HASHES,
    SEEN_H5,
    UNDAMPED_H5,
    VAL_LONG_H5,
    load_episode_table,
    physical_and_motion_metrics,
    sha256_file,
    targets_to_physics,
)

SINGLE_H5 = SSD / "staged_damping_d2_launch_20261106T064931Z/run/data_single/damping.h5"
LEHAMI_A_CKPT = SSD / "official_comparison_launch_20261108T092500Z/runs/lehami/lehami_seed0/a/segments/0001/last.pt"
LEHAMI_A_READOUT = SSD / "official_comparison_launch_20261108T092500Z/runs/lehami/lehami_seed0/a/evaluation/readout.npz"
HISTORY = 21
DT_SEC = 0.1
HORIZONS = (32, 80, 160, 320)


class FrozenNPZReadout:
    """Loads the exact pinned readout.npz from official_comparison_launch_20261108T092500Z."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as z:
            self.x = z["fit_features"].astype(np.float64)
            self.y = z["fit_targets"].astype(np.float64)
            self.x_mean = z["x_mean"].astype(np.float64)
            self.x_scale = z["x_scale"].astype(np.float64)
            self.k = int(z["selected_k"])
        self.tree = cKDTree((self.x - self.x_mean) / self.x_scale)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = features.reshape(-1, features.shape[-1])
        finite = np.isfinite(flat).all(1)
        out_y = np.full((len(flat), 3), np.nan)
        nearest = np.full(len(flat), np.nan)
        if finite.any():
            dist, ids = self.tree.query((flat[finite] - self.x_mean) / self.x_scale, k=self.k, workers=4)
            if self.k == 1:
                dist, ids = dist[:, None], ids[:, None]
            out_y[finite] = self.y[ids].mean(1)
            nearest[finite] = dist[:, 0]
        return targets_to_physics(out_y).reshape(*features.shape[:-1], 2), nearest.reshape(features.shape[:-1])


@torch.no_grad()
def encode_h5_episodes(lehami_mod, h5_path: Path, rows: list[dict], max_frames: int) -> tuple[torch.Tensor, np.ndarray]:
    N = len(rows)
    q_out = torch.empty((N, max_frames, 32), dtype=torch.float32)
    states = np.empty((N, max_frames, 2), dtype=np.float64)
    with h5py.File(h5_path, "r") as f:
        px_ds, st_ds = f["pixels"], f["state"]
        for s in range(0, N, 32):
            br = rows[s : s + 32]
            B = len(br)
            px = np.empty((B, max_frames, 64, 64, 3), dtype=np.uint8)
            for i, r in enumerate(br):
                off = r["offset"]
                px[i] = px_ds[off : off + max_frames]
                states[s + i] = st_ds[off : off + max_frames]
            px_t = torch.from_numpy(px).permute(0, 1, 4, 2, 3).float().div_(255.0)
            q_out[s : s + B] = lehami_mod._encode(px_t)
    return q_out, states


@torch.no_grad()
def estimate_lehami_own_history_damping(lehami_mod, q_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-retraining history damping rate (s^-1) & secularity R^2 using LeHami's own H = K(p/s) + V(q, u).

    Uses exact Hamiltonian directional power P_diss(q, p) = <dH/dp, p> so non-quadratic
    learned kinetic MLPs K(p/s) satisfy dH/dt = -gamma * P_diss(q, p) without homogeneous-degree-2 bias.
    """
    B = q_hist.shape[0]
    dt_frame_ones = q_hist.new_ones((B, HISTORY - 1, 1))
    p_frame = centered_velocity_5pt(q_hist, dt_frame_ones, order=4)  # (B, 17, 32) frame units
    q_mid = q_hist[:, 2:-2, :]  # (B, 17, 32)
    M = q_mid.shape[1]
    flow = lehami_mod.model.predictor.flow
    u_zero = lehami_mod.model.action_encoder(q_hist.new_zeros((B * M, 1, 1))).squeeze(1)

    qf = q_mid.reshape(B * M, 32)
    pf = p_frame.reshape(B * M, 32)
    with torch.enable_grad():
        pf_req = pf.detach().requires_grad_(True)
        H_flat = flow.eval_H(qf, pf_req, u_zero)
        grad_p_H = torch.autograd.grad(H_flat.sum(), pf_req)[0]
    H_tot = H_flat.detach().reshape(B, M)
    power = (grad_p_H.detach() * pf).sum(dim=-1).clamp_min(0.0).reshape(B, M)

    inc = 0.5 * (power[:, :-1] + power[:, 1:]) * DT_SEC
    work = torch.cat([inc.new_zeros(B, 1), inc.cumsum(dim=1)], dim=1)
    wc = work - work.mean(1, keepdim=True)
    ec = H_tot - H_tot.mean(1, keepdim=True)
    cov = (wc * ec).sum(1, keepdim=True)
    var_w = wc.pow(2).sum(1, keepdim=True)
    var_e = ec.pow(2).sum(1, keepdim=True)
    tot_w = work[:, -1:]
    active = (tot_w > 1e-6) & (var_w > 1e-12)
    gamma_raw = torch.where(active, (-cov / var_w.clamp_min(1e-30)).clamp_min(0.0), torch.zeros_like(tot_w))
    r2 = torch.where(
        active & (var_e > 1e-12),
        ((-cov).clamp_min(0.0).pow(2) / (var_w * var_e).clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(tot_w),
    )
    return gamma_raw, r2


def main():
    t0 = time.time()
    out_dir = Path("/home/weizhixin/ssd/opr_wm_20261202/results/matched_20k_32d")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(24)
    saved = torch.load(LEHAMI_A_CKPT, map_location="cpu", weights_only=False)
    lehami = build_comparison_model(saved["model_config"], device="cpu")
    lehami.load_state_dict(saved["state_dict"], strict=True)
    lehami.eval()
    readout = FrozenNPZReadout(LEHAMI_A_READOUT)

    # Encode train splits & all evaluation cohorts ONCE with the 20k encoder!
    und_train_rows = load_episode_table(UNDAMPED_H5, "train")
    seen_train_rows = load_episode_table(SEEN_H5, "train")
    test_a_rows = load_episode_table(UNDAMPED_H5, "test")
    test_single_rows = load_episode_table(SINGLE_H5, "test")
    test_multi_rows = load_episode_table(SEEN_H5, "test")
    val_long_rows = load_episode_table(VAL_LONG_H5, "val")

    # Cache encoded datasets outside results/ so rsync only pulls lightweight JSON artifacts
    cache_pt = Path("/home/weizhixin/ssd/opr_wm_20261202/cache/encoded_20k_cache.pt")
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    if cache_pt.exists():
        pack = torch.load(cache_pt, map_location="cpu", weights_only=False)
        q_und_tr, st_und_tr = pack["q_und_tr"], pack["st_und_tr"]
        q_seen_tr = pack["q_seen_tr"]
        cohorts = pack["cohorts"]
        omega_scale = float(np.std(st_und_tr[..., 1]))
        print(f"[20k-32d] loaded cached encodings in {time.time()-t0:.1f}s", flush=True)
    else:
        q_und_tr, st_und_tr = encode_h5_episodes(lehami, UNDAMPED_H5, und_train_rows, 81)
        q_seen_tr, _ = encode_h5_episodes(lehami, SEEN_H5, seen_train_rows, 81)
        omega_scale = float(np.std(st_und_tr[..., 1]))
        cohorts = {
            "test_a_128": (encode_h5_episodes(lehami, UNDAMPED_H5, test_a_rows, 341), test_a_rows),
            "test_single_128": (encode_h5_episodes(lehami, SINGLE_H5, test_single_rows, 341), test_single_rows),
            "test_multi_768": (encode_h5_episodes(lehami, SEEN_H5, test_multi_rows, 341), test_multi_rows),
            "val_long_384": (encode_h5_episodes(lehami, VAL_LONG_H5, val_long_rows, 341), val_long_rows),
        }
        torch.save({"q_und_tr": q_und_tr, "st_und_tr": st_und_tr, "q_seen_tr": q_seen_tr, "cohorts": cohorts}, cache_pt)
        print(f"[20k-32d] encoded & cached all datasets in {time.time()-t0:.1f}s", flush=True)

    # Self-calibrate PlugPlay secularity R^2 deadzone strictly on LeHami's own q_und_tr!
    _, r2_und_tr = estimate_lehami_own_history_damping(lehami, q_und_tr[:, :HISTORY])
    tau_r2_plug = float(torch.quantile(r2_und_tr.squeeze(-1), 0.95).item())
    print(f"[20k-32d] PlugPlay secularity R^2 deadzone tau_r2={tau_r2_plug:.4f}", flush=True)

    # Switch to 2 threads for fast small-batch 32D latent training
    torch.set_num_threads(2)
    rng = np.random.default_rng(2026)

    # Fixed global scalar coordinate normalization s_q = 2 * std(q_und_tr) (~3.65) so Tanh MLPs
    # operate in unsaturated O(0.5) coordinates and Picard contraction rho < 0.08 at dt=1.0!
    s_q = 2.0 * float(q_und_tr.std().item())
    qn_und_tr = q_und_tr / s_q
    qn_seen_tr = q_seen_tr / s_q

    # 1. Fit self-supervised Deadzone DenoisingManifoldProjector on normalized qn_und_tr
    dt_ones_tr = torch.ones((len(qn_und_tr), 80, 1), dtype=torch.float32)
    vn_und_mid = centered_velocity_5pt(qn_und_tr, dt_ones_tr, order=4)  # (384, 77, 32)
    qn_und_mid = qn_und_tr[:, 2:-2, :]

    proj = DenoisingManifoldProjector(latent_dim=32, hidden_dim=192, bottleneck_dim=16)
    qf_tr = qn_und_mid.reshape(-1, 32)
    vf_tr = vn_und_mid.reshape(-1, 32)
    q_std = qf_tr.std(0, keepdim=True).clamp_min(1e-4)
    opt_p = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=2500, eta_min=1e-4)
    for _ in range(2500):
        idx = rng.integers(0, len(qf_tr), size=256)
        qb, vb = qf_tr[idx], vf_tr[idx]
        sig = torch.empty((256, 1)).uniform_(0.02, 0.25) * q_std
        _, vp, _ = proj.jr_jvp_and_vjp(qb, vb)
        loss_p = (
            (proj(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
            + 0.5 * (proj(qb) - qb).pow(2).mean()
            + 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
        )
        opt_p.zero_grad(); loss_p.backward(); opt_p.step(); sch_p.step()
    proj.eval()
    dz_cal = proj.calibrate_deadzone(qf_tr[:12000], vf_tr[:12000], r_quantile=0.99, v_quantile=0.99, safety_mult=1.25)
    tau_r_cal, tau_v_cal = dz_cal["tau_r"], dz_cal["tau_v"]
    print(f"[20k-32d] DAE deadzone calibrated (s_q={s_q:.4f}): {dz_cal}", flush=True)

    # 2. Train 32D OPRPredictor in normalized frame-clock coordinates (dt=1.0, ||w||_rms ~ 1.0)!
    vn_rms_norm = float(vf_tr.norm(dim=-1).mean().item())
    p_scale_init = 1.0 / max(vn_rms_norm, 0.1)
    opr = OPRPredictor(
        latent_dim=32, action_dim=1, v_hidden=256, m_hidden=128, rank=4,
        dt=1.0, p_scale=p_scale_init, n_fp_iters=2,
        metric_enabled=True, transverse_enabled=True,
        kappa=0.05, beta_perp=0.18, bottleneck_dim=16, damping_mode="scalar_exp",
    )
    opr.metric.max_beta = 0.20
    opr.projector.load_state_dict(proj.state_dict())
    for p in opr.projector.parameters():
        p.requires_grad_(False)
    opr.kappa = 0.0
    opr.beta_perp = 0.0

    opt_o = torch.optim.AdamW([p for p in opr.parameters() if p.requires_grad], lr=7e-4, weight_decay=1e-4)
    sch_o = torch.optim.lr_scheduler.CosineAnnealingLR(opt_o, T_max=2800, eta_min=5e-5)
    vn_sg_all = centered_velocity_5pt(qn_und_tr, dt_ones_tr, order=2)  # (384, 77, 32) normalized SG targets

    for step in range(1, 2801):
        H = 8 if step <= 800 else (14 if step <= 1800 else 20)
        tot = HISTORY + H + 2
        ep_i = rng.integers(0, len(q_und_tr), size=64)
        s_i = rng.integers(0, 81 - tot + 1, size=64)
        qw_raw = torch.stack([q_und_tr[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        with torch.no_grad():
            init_qp, _ = lehami._initial(qw_raw[:, :HISTORY], torch.zeros((64, HISTORY - 1, 1)))
            q0 = init_qp[:, :32] / s_q
            v0 = init_qp[:, 32:] / s_q
            v_targ = torch.stack([vn_sg_all[i, s + HISTORY - 2 : s + HISTORY - 2 + H] for i, s in zip(ep_i, s_i)], 0)
            q_targ = qw_raw[:, HISTORY : HISTORY + H] / s_q
        qc, vc = q0, v0
        ctx_z = q0.new_zeros((64, 1))
        qs, vs = [], []
        for _ in range(H):
            qc, vc, _ = opr.step_qv(qc, vc, dt=1.0, context=ctx_z)
            qs.append(qc); vs.append(vc)
        loss = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (torch.stack(vs, 1) - v_targ).pow(2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        opt_o.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in opr.parameters() if p.requires_grad], 0.5)
        opt_o.step(); sch_o.step()
        if step in (800, 1800, 2800):
            print(f"[20k-32d] OPR train step {step}/2800 H={H} loss={loss.item():.6f} t={time.time()-t0:.1f}s", flush=True)

    opr.kappa = 0.05
    opr.beta_perp = 0.18
    opr.n_fp_iters = 4

    # Calibrate 2-scalar affine port on qn_seen_tr (zero damping labels!)
    for p in opr.parameters():
        p.requires_grad_(False)
    opr.gamma_scale.requires_grad_(True)
    opr.gamma_bias.requires_grad_(True)
    opt_cal = torch.optim.Adam([opr.gamma_scale, opr.gamma_bias], lr=5e-3)
    dt_ones_seen = torch.ones((len(qn_seen_tr), 80, 1), dtype=torch.float32)
    vn_seen_all = centered_velocity_5pt(qn_seen_tr, dt_ones_seen, order=2)
    for _ in range(500):
        H = 18
        tot = HISTORY + H + 2
        ep_i = rng.integers(0, len(q_seen_tr), size=64)
        s_i = rng.integers(0, 81 - tot + 1, size=64)
        qw_raw = torch.stack([q_seen_tr[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        qw_n = qw_raw / s_q
        with torch.no_grad():
            init_qp, _ = lehami._initial(qw_raw[:, :HISTORY], torch.zeros((64, HISTORY - 1, 1)))
            q0, v0 = init_qp[:, :32] / s_q, init_qp[:, 32:] / s_q
            gam_frame, _ = estimate_riemannian_history_damping(opr, qw_n[:, :HISTORY], torch.ones((64, HISTORY - 1, 1)), deriv_order=4)
            v_targ = torch.stack([vn_seen_all[i, s + HISTORY - 2 : s + HISTORY - 2 + H] for i, s in zip(ep_i, s_i)], 0)
            q_targ = qw_n[:, HISTORY : HISTORY + H]
        qc, vc = q0, v0
        qs, vs = [], []
        for _ in range(H):
            qc, vc, _ = opr.step_qv(qc, vc, dt=1.0, context=gam_frame, calibrated=True)
            qs.append(qc); vs.append(vc)
        lc = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (torch.stack(vs, 1) - v_targ).pow(2).mean()
        opt_cal.zero_grad(); lc.backward(); opt_cal.step()
    cal_params = {"a": float(opr.gamma_scale.item()), "c0_sec": float(opr.gamma_bias.item() / DT_SEC)}
    print(f"[20k-32d] trained OPR-32D & calibrated {cal_params} in {time.time()-t0:.1f}s", flush=True)

    # 3. Evaluate all 4 arms across Test-A (128), Test-Single (128), Test-Multi (768), Val-Long (384)!
    torch.set_num_threads(8)
    opr.eval()

    @torch.no_grad()
    def eval_arm_on_cohort(arm: str, q_full: torch.Tensor, st_full: np.ndarray, rows: list[dict]) -> dict:
        N = len(rows)
        H_max = 320
        truth = st_full[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
        damping_arr = np.array([r["damping"] for r in rows], dtype=np.float64)
        band_arr = np.array([r["energy_band"] for r in rows], dtype=np.int64)
        q_hist = q_full[:, :HISTORY]
        init_qp, _ = lehami._initial(q_hist, torch.zeros((N, HISTORY - 1, 1)))

        if arm == "LeHami_20k_Original":
            feats_t = lehami._rollout(init_qp, torch.zeros((N, H_max, 1)))  # (N, 321, 64)
            gam_np = np.zeros(N, dtype=np.float64)
        elif arm == "LeHami_20k_PlugPlay_OPR":
            gam_sec_raw, r2_sec = estimate_lehami_own_history_damping(lehami, q_hist)  # (N, 1)
            # C^1 secularity deadzone calibrated on q_und_tr: suppresses oscillatory M=I wobble on b=0!
            ex_r2 = F.relu(r2_sec - tau_r2_plug)
            gate_r2 = ex_r2.pow(2) / (ex_r2.pow(2) + 0.12 ** 2)
            gam_sec = gate_r2 * gam_sec_raw
            gam_np = gam_sec.squeeze(-1).numpy()
            decay = torch.exp(-0.5 * DT_SEC * gam_sec)
            u_emb = lehami.model.action_encoder(torch.zeros((N, 1, 1)))
            tau_r_wide, tau_v_wide = 1.6 * tau_r_cal, 1.6 * tau_v_cal
            qp = init_qp
            outs = [qp]
            for _ in range(H_max):
                q0, p0 = qp[:, :32], qp[:, 32:]
                p0 = decay * p0
                rn, vp_n, gv_n = proj.jr_jvp_and_vjp(q0 / s_q, p0 / s_q)
                ex_r = F.relu(rn - tau_r_wide); gr = ex_r.pow(2) / (ex_r.pow(2) + (tau_r_wide + 1e-12) ** 2)
                eta = vp_n.norm(dim=-1, keepdim=True) / ((p0 / s_q).norm(dim=-1, keepdim=True) + 1e-8)
                ex_v = F.relu(eta - tau_v_wide); gvg = ex_v.pow(2) / (ex_v.pow(2) + (tau_v_wide + 1e-12) ** 2)
                gate = torch.maximum(gr, gvg)
                sc = torch.clamp(vp_n.pow(2).sum(-1, keepdim=True) / (gv_n.pow(2).sum(-1, keepdim=True) + 1e-12), max=1.0)
                p0 = p0 - (0.15 * gate * sc) * (gv_n * s_q)
                qp_next = lehami.model.predictor(torch.cat([q0, p0], -1)[:, None], u_emb)[:, 0]
                q1, p1 = qp_next[:, :32], qp_next[:, 32:]
                rn1, vp1_n, gv1_n = proj.jr_jvp_and_vjp(q1 / s_q, p1 / s_q)
                ex_r1 = F.relu(rn1 - tau_r_wide); gr1 = ex_r1.pow(2) / (ex_r1.pow(2) + (tau_r_wide + 1e-12) ** 2)
                eta1 = vp1_n.norm(dim=-1, keepdim=True) / ((p1 / s_q).norm(dim=-1, keepdim=True) + 1e-8)
                ex_v1 = F.relu(eta1 - tau_v_wide); gvg1 = ex_v1.pow(2) / (ex_v1.pow(2) + (tau_v_wide + 1e-12) ** 2)
                gate1 = torch.maximum(gr1, gvg1)
                sc1 = torch.clamp(vp1_n.pow(2).sum(-1, keepdim=True) / (gv1_n.pow(2).sum(-1, keepdim=True) + 1e-12), max=1.0)
                p1 = p1 - (0.15 * gate1 * sc1) * (gv1_n * s_q)
                p1 = decay * p1
                qp = torch.cat([q1, p1], -1)
                outs.append(qp)
            feats_t = torch.stack(outs, 1)
        else:
            cal_flag = arm == "OPR_32D_Calibrated"
            qn_hist = q_hist / s_q
            gam_frame, _ = estimate_riemannian_history_damping(opr, qn_hist, torch.ones((N, HISTORY - 1, 1)), deriv_order=4)
            gam_frame_eff = F.relu(opr.gamma_scale * gam_frame + opr.gamma_bias) if cal_flag else gam_frame
            gam_np = (gam_frame_eff / DT_SEC).squeeze(-1).numpy()
            qc, vc = init_qp[:, :32] / s_q, init_qp[:, 32:] / s_q
            outs = [torch.cat([qc * s_q, vc * s_q], -1)]
            for _ in range(H_max):
                qc, vc, _ = opr.step_qv(qc, vc, dt=1.0, context=gam_frame, calibrated=cal_flag)
                outs.append(torch.cat([qc * s_q, vc * s_q], -1))
            feats_t = torch.stack(outs, 1)

        pred_phys, nn_dist = readout.predict(feats_t.numpy())
        res = {"horizons": {}}
        for h in HORIZONS:
            all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)
            by_b = {
                f"{bv:g}": physical_and_motion_metrics(pred_phys[damping_arr == bv, 1 : h + 1], truth[damping_arr == bv, 1 : h + 1], omega_scale)
                for bv in sorted(set(damping_arr.tolist()))
            }
            weak_hi = (damping_arr == 0.05) & (band_arr == 3)
            res["horizons"][str(h)] = {
                "all": all_m,
                "by_damping": by_b,
                "b005_energy_band3": physical_and_motion_metrics(pred_phys[weak_hi, 1 : h + 1], truth[weak_hi, 1 : h + 1], omega_scale) if weak_hi.any() else None,
            }
        b0_mask = damping_arr == 0.0
        res["damping_diagnostics"] = {
            "b0_gamma_median": float(np.median(gam_np[b0_mask])) if b0_mask.any() else None,
            "gamma_vs_true_b_rmse": float(np.sqrt(np.mean((gam_np - damping_arr) ** 2))),
            "median_by_true_b": {f"{bv:g}": float(np.median(gam_np[damping_arr == bv])) for bv in sorted(set(damping_arr.tolist()))},
            "knn_nn_dist_320_median": float(np.median(nn_dist[:, -1])),
        }
        return res

    summary = {
        "ckpt_sha256": sha256_file(LEHAMI_A_CKPT),
        "readout_sha256": sha256_file(LEHAMI_A_READOUT),
        "deadzone_calibration": dz_cal,
        "port_2scalar": cal_params,
        "arms": {},
    }
    for arm in ("LeHami_20k_Original", "LeHami_20k_PlugPlay_OPR", "OPR_32D_ZeroShot", "OPR_32D_Calibrated"):
        summary["arms"][arm] = {}
        for cname, ((qf, stf), rws) in cohorts.items():
            summary["arms"][arm][cname] = eval_arm_on_cohort(arm, qf, stf, rws)
        m320 = summary["arms"][arm]["test_multi_768"]["horizons"]["320"]["all"]
        a320 = summary["arms"][arm]["test_a_128"]["horizons"]["320"]["all"]
        s320 = summary["arms"][arm]["test_single_128"]["horizons"]["320"]["all"]
        print(
            f"[20k-32d] {arm:24s} | A={a320['angle_mae_rad']:.4f}({a320['stopped_trajectory_count']}/128) "
            f"| Single={s320['angle_mae_rad']:.4f}({s320['stopped_trajectory_count']}/128) "
            f"| Multi={m320['angle_mae_rad']:.4f}({m320['stopped_trajectory_count']}/768)",
            flush=True,
        )

    summary["wall_sec"] = round(time.time() - t0, 2)
    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()

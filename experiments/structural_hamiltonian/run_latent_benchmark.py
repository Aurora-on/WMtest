"""Controlled Multi-Environment Benchmark on Real Visual Latent Trajectories.

Strictly uses the frozen visual encoder embeddings from `samples.npz` across four
official LeHami v2 environments:
  - a0k: Mass-Spring (1-DoF R^1 manifold, strong extrinsic curvature, K=70, 4K=280)
  - a0m: Multi-Rod Conservative Pendulum (S^1 full-rotation topology, K=30, 4K=120)
  - a0v: Two-Body Orbit (2-DoF planar manifold, K=70, 4K=280)
  - a0q: Actuated Swingup Pendulum (action-conditioned torque u_t, K=30, 4K=120)

Zero-leakage protocol:
  - split == 0 (official train, frame < 80): trains predictors (8-step rollout from
    causal SG anchor), DenoisingManifoldProjector (zero labels!), 25-NN physical
    readout probe, and 16-NN local PCA manifold cloud.
  - split == 1 (official val, frame < 80): selects best epoch checkpoint ONLY.
  - split == 2 (official held-out test): evaluates K-step rollout & 1-step v^2 defect.
  - split == 3 (X1 4x long-horizon extension): evaluates K and 4K rollouts,
    off-manifold drift ratio, physical MAE, and late-horizon amplitude retention.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


class FastKNNProbe:
    """Exact distance-weighted 25-NN regressor via scipy.spatial.cKDTree."""

    def __init__(self, k: int = 25):
        self.k = k
        self.tree: cKDTree | None = None
        self.Y: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.tree = cKDTree(X)
        self.Y = Y.astype(np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists, idx = self.tree.query(X, k=self.k, workers=4)
        w = 1.0 / np.maximum(dists, 1e-12)
        pred = np.sum(w[..., None] * self.Y[idx], axis=1) / np.sum(w, axis=1, keepdims=True)
        return pred.astype(np.float32)

torch.set_num_threads(4)

from models import (
    SeparableHPredictor,
    FreeMLPPredictor,
    RiemannianHPredictor,
    TransverseSepHPredictor,
    RiemTransverseHPredictor,
)

ROOT = Path(__file__).resolve().parents[2]
CURV_DIR = ROOT / "experiments" / "lehami_curvature_term_20261127" / "C1"


def _lsq_deriv_weights(offsets: list[int], order: int = 2) -> np.ndarray:
    x = np.asarray(offsets, dtype=np.float64)
    A = np.stack([x**k for k in range(order + 1)], axis=1)
    return np.linalg.pinv(A)[1]


CENTERED_W = _lsq_deriv_weights([-2, -1, 0, 1, 2])
CAUSAL_W = _lsq_deriv_weights([-3, -2, -1, 0])


ENV_SPECS = {
    "a0k": {"name": "mass_spring", "is_angle": False, "r_dim": 1, "K": 70, "K4": 270, "bottleneck": 8},
    "a0m": {"name": "pendulum_multi", "is_angle": True, "r_dim": 1, "K": 30, "K4": 120, "bottleneck": 12},
    "a0v": {"name": "two_body", "is_angle": False, "r_dim": 2, "K": 70, "K4": 270, "bottleneck": 12},
    "a0q": {"name": "pendulum_swingup", "is_angle": True, "r_dim": 1, "K": 30, "K4": 120, "bottleneck": 12},
}


def load_episodes(arm: str):
    d = np.load(CURV_DIR / arm / "samples.npz")
    source = d["source"]
    episode = d["episode"]
    frame = d["frame"]
    split = d["split"]
    z = d["z"].astype(np.float32)
    u = d["u"].astype(np.float32)
    x = d["x"].astype(np.float32)
    v = d["v"].astype(np.float32)

    # Recover exact fd_dt from centered stencil on first episode
    keys = source * 100000 + episode
    uniq_keys = np.unique(keys)
    fd_ests = []
    for uk in uniq_keys[:10]:
        idx = np.where(keys == uk)[0]
        idx = idx[np.argsort(frame[idx])]
        if len(idx) >= 8:
            q_ep = z[idx, :32].astype(np.float64)
            p_ep = z[idx, 32:].astype(np.float64)
            num = sum(CENTERED_W[m] * q_ep[2 + off] for m, off in enumerate([-2, -1, 0, 1, 2]))
            den = p_ep[2]
            if np.linalg.norm(den) > 1e-5:
                fd_ests.append(np.linalg.norm(num) / np.linalg.norm(den))
    fd_dt = float(np.median(fd_ests))

    episodes = []
    for uk in uniq_keys:
        idx = np.where(keys == uk)[0]
        order = np.argsort(frame[idx])
        idx = idx[order]
        fr = frame[idx]
        # Ensure contiguous frames
        if len(fr) < 12 or not np.all(np.diff(fr) == 1):
            continue
        q_ep = z[idx, :32]
        p_cen = z[idx, 32:]
        # Causal momentum valid from index i >= 3 (needs frames i-3..i)
        T_ep = len(idx)
        p_caus = np.zeros_like(p_cen)
        for m, w in enumerate(CAUSAL_W):
            off = m - 3  # -3, -2, -1, 0
            p_caus[3:] += float(w / fd_dt) * q_ep[3 + off : T_ep + off]
        episodes.append({
            "split": int(split[idx[0]]),
            "frames": fr,
            "q": q_ep,
            "p_cen": p_cen,
            "p_caus": p_caus,
            "u": u[idx],
            "x": x[idx],
            "v": v[idx],
        })
    return episodes, fd_dt


def build_clips(episodes: list[dict], target_split: int, unroll: int = 8, max_frame: int = 80, stride: int = 3):
    """Extract (z0_causal, u_seq, z_target_seq) clips within frame < max_frame."""
    z0_list, u_list, zt_list = [], [], []
    for ep in episodes:
        if ep["split"] != target_split:
            continue
        fr = ep["frames"]
        T_ep = len(fr)
        for i in range(3, T_ep - unroll, stride):
            if fr[i + unroll] >= max_frame:
                break
            z0 = np.concatenate([ep["q"][i], ep["p_caus"][i]], axis=-1)
            u_seq = ep["u"][i : i + unroll]
            zt_seq = np.concatenate([ep["q"][i + 1 : i + 1 + unroll],
                                     ep["p_cen"][i + 1 : i + 1 + unroll]], axis=-1)
            z0_list.append(z0)
            u_list.append(u_seq)
            zt_seq_arr = zt_seq
            zt_list.append(zt_seq_arr)
    return (
        torch.tensor(np.stack(z0_list), dtype=torch.float32),
        torch.tensor(np.stack(u_list), dtype=torch.float32),
        torch.tensor(np.stack(zt_list), dtype=torch.float32),
    )


def fit_physical_probe(episodes: list[dict], is_angle: bool):
    """25-NN distance-weighted probe on split==0 train embeddings (frame < 80).

    For angles, predicts [sin(theta), cos(theta)] so circular wraparound has zero discontinuity!
    """
    Z_tr, Y_tr = [], []
    for ep in episodes:
        if ep["split"] != 0:
            continue
        m = ep["frames"] < 80
        if m.sum() == 0:
            continue
        Z_tr.append(np.concatenate([ep["q"][m], ep["p_cen"][m]], axis=-1))
        if is_angle:
            th = ep["x"][m, 0]
            Y_tr.append(np.stack([np.sin(th), np.cos(th)], axis=-1))
        else:
            Y_tr.append(ep["x"][m])
    Z_all = np.concatenate(Z_tr, axis=0)
    Y_all = np.concatenate(Y_tr, axis=0)
    probe = FastKNNProbe(k=25).fit(Z_all, Y_all)
    return probe, Z_all


def decode_pos(probe: FastKNNProbe, z: np.ndarray, is_angle: bool) -> np.ndarray:
    pred = probe.predict(z)
    if is_angle:
        return np.arctan2(pred[:, 0], pred[:, 1])[:, None]
    return pred


def pos_error(pred_x: np.ndarray, true_x: np.ndarray, is_angle: bool) -> np.ndarray:
    if is_angle:
        diff = (pred_x - true_x + np.pi) % (2 * np.pi) - np.pi
        return np.abs(diff)[:, 0]
    return np.linalg.norm(pred_x - true_x, axis=-1)


def compute_off_manifold_dist(z: np.ndarray, cloud: np.ndarray, tree: cKDTree, tangent_dim: int) -> np.ndarray:
    """Distance from z (N, 64) to 16-NN local PCA tangent_dim plane of train cloud."""
    nn_idx = tree.query(z)[1]
    nn = cloud[nn_idx]
    near_idx = tree.query(nn, k=16)[1]
    near = cloud[near_idx]  # (N, 16, 64)
    centered = near - near.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:, :tangent_dim, :]  # (N, 2r, 64)
    diff = z - nn
    proj_coeff = np.einsum("nd,nkd->nk", diff, basis)
    proj = np.einsum("nk,nkd->nd", proj_coeff, basis)
    return np.linalg.norm(diff - proj, axis=-1)


def compute_v2_one_step_metrics(model: torch.nn.Module, episodes: list[dict], r_dim: int,
                                is_actuated: bool) -> dict:
    """Compute 1-step momentum error RMS and episode-held-out v^2 variance share."""
    xs, vs, us, z_curr, z_next, ep_ids = [], [], [], [], [], []
    for eid, ep in enumerate(episodes):
        if ep["split"] not in (1, 2, 3):
            continue
        T_ep = len(ep["frames"])
        zc = np.concatenate([ep["q"][:-1], ep["p_cen"][:-1]], axis=-1)
        zn = np.concatenate([ep["q"][1:], ep["p_cen"][1:]], axis=-1)
        xs.append(ep["x"][:-1])
        vs.append(ep["v"][:-1])
        us.append(ep["u"][:-1])
        z_curr.append(zc)
        z_next.append(zn)
        ep_ids.append(np.full(T_ep - 1, eid))

    X_pos = np.concatenate(xs, axis=0)
    V_vel = np.concatenate(vs, axis=0)
    U_act = np.concatenate(us, axis=0)
    Zc = np.concatenate(z_curr, axis=0)
    Zn = np.concatenate(z_next, axis=0)
    E_id = np.concatenate(ep_ids, axis=0)

    # Subsample up to 12000 held-out transitions for fast local regression
    rng = np.random.default_rng(0)
    if len(Zc) > 12000:
        sel = np.sort(rng.choice(len(Zc), 12000, replace=False))
        X_pos, V_vel, U_act, Zc, Zn, E_id = X_pos[sel], V_vel[sel], U_act[sel], Zc[sel], Zn[sel], E_id[sel]

    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(Zc), 1024):
            zt = torch.tensor(Zc[s : s + 1024], dtype=torch.float32)
            ut = torch.tensor(U_act[s : s + 1024], dtype=torch.float32)
            preds.append(model(zt, ut).numpy())
    Zp = np.concatenate(preds, axis=0)

    dq_true = Zn[:, :32] - Zc[:, :32]
    dp_true = Zn[:, 32:] - Zc[:, 32:]
    err_q = Zp[:, :32] - Zn[:, :32]
    err_p = Zp[:, 32:] - Zn[:, 32:]

    rms = lambda a: float(np.sqrt(np.mean(np.sum(a * a, axis=-1))))
    q_rel_rms = rms(err_q) / max(rms(dq_true), 1e-12)
    p_rel_rms = rms(err_p) / max(rms(dp_true), 1e-12)

    # Episode-held-out local regression of err_p on x vs (x, v^2) when r_dim == 1
    v2_share = None
    v2_err_rms_rel = None
    if r_dim == 1:
        uniq_e = np.unique(E_id)
        fold = np.isin(E_id, rng.permutation(uniq_e)[::2])
        blocks = np.array_split(np.argsort(X_pos[:, 0]), min(30, max(2, len(X_pos) // 200)))
        ss_pos, ss_quad, eval_idx, v2_comp_sq = 0.0, 0.0, [], 0.0
        for b_ids in blocks:
            xc = X_pos[b_ids, 0].mean()
            for f in (0, 1):
                tr = b_ids[fold[b_ids] != f]
                te = b_ids[fold[b_ids] == f]
                if len(tr) < 12 or len(te) == 0:
                    continue
                dx_tr, dx_te = (X_pos[tr, 0] - xc).astype(np.float64), (X_pos[te, 0] - xc).astype(np.float64)
                v_tr, v_te = V_vel[tr, 0].astype(np.float64), V_vel[te, 0].astype(np.float64)
                ep_tr, ep_te = err_p[tr].astype(np.float64), err_p[te].astype(np.float64)
                X_tr = np.c_[np.ones(len(tr)), dx_tr, dx_tr**2]
                X_te = np.c_[np.ones(len(te)), dx_te, dx_te**2]
                if is_actuated:
                    u_tr64, u_te64 = U_act[tr, 0].astype(np.float64), U_act[te, 0].astype(np.float64)
                    X_tr = np.c_[X_tr, u_tr64, dx_tr * u_tr64]
                    X_te = np.c_[X_te, u_te64, dx_te * u_te64]
                Q_tr = np.c_[v_tr**2, dx_tr * (v_tr**2)]
                Q_te = np.c_[v_te**2, dx_te * (v_te**2)]

                w_pos = np.linalg.lstsq(X_tr, ep_tr, rcond=None)[0]
                ss_pos += float(np.sum((X_te @ w_pos - ep_te) ** 2))

                w_aug = np.linalg.lstsq(np.c_[X_tr, Q_tr], ep_tr, rcond=None)[0]
                ss_quad += float(np.sum((np.c_[X_te, Q_te] @ w_aug - ep_te) ** 2))

                # Quadratic velocity error component itself (centered v^2)
                v2_c = (v_te**2 - np.mean(v_tr**2))[:, None]
                b_v2 = w_aug[X_tr.shape[1] : X_tr.shape[1] + 1]
                v2_comp_sq += float(np.sum((v2_c @ b_v2) ** 2))
                eval_idx.append(te)
        if eval_idx:
            all_te = np.concatenate(eval_idx)
            denom = float(np.sum((err_p[all_te] - err_p[all_te].mean(0)) ** 2))
            v2_share = float((ss_pos - ss_quad) / max(denom, 1e-30))
            v2_err_rms_rel = float(np.sqrt(v2_comp_sq / len(all_te)) / max(rms(dp_true[all_te]), 1e-12))

    return {
        "one_step_q_rel_rms": q_rel_rms,
        "one_step_p_rel_rms": p_rel_rms,
        "v2_p_err_var_share": v2_share,
        "v2_p_err_rel_rms": v2_err_rms_rel,
    }


def evaluate_rollouts(model: torch.nn.Module, episodes: list[dict], target_split: int,
                      horizon: int, probe: FastKNNProbe, cloud: np.ndarray,
                      tree: cKDTree, spec: dict, max_eps: int = 64) -> dict:
    """Evaluate causal-start autonomous rollouts up to `horizon` steps."""
    cand = [ep for ep in episodes if ep["split"] == target_split and len(ep["frames"]) >= 3 + horizon + 1]
    if len(cand) > max_eps:
        idx_sel = np.linspace(0, len(cand) - 1, max_eps).astype(int)
        cand = [cand[i] for i in idx_sel]
    if not cand:
        return {}

    N = len(cand)
    z0 = np.stack([np.concatenate([ep["q"][3], ep["p_caus"][3]]) for ep in cand])
    u_seq = np.stack([ep["u"][3 : 3 + horizon] for ep in cand])
    z_true = np.stack([np.concatenate([ep["q"][3 : 3 + horizon + 1],
                                       ep["p_cen"][3 : 3 + horizon + 1]], axis=-1) for ep in cand])
    x_true = np.stack([ep["x"][3 : 3 + horizon + 1] for ep in cand])

    model.eval()
    traj = [z0]
    zt = torch.tensor(z0, dtype=torch.float32)
    with torch.no_grad():
        for h in range(horizon):
            ut = torch.tensor(u_seq[:, h], dtype=torch.float32)
            zt = model(zt, ut)
            traj.append(zt.numpy())
    traj = np.stack(traj, axis=1)  # (N, H+1, 64)

    # Physical MAE over trajectory and at endpoint H
    is_angle = spec["is_angle"]
    step_maes = []
    pred_x_traj = []
    for h in range(1, horizon + 1):
        px = decode_pos(probe, traj[:, h], is_angle)
        pred_x_traj.append(px)
        step_maes.append(pos_error(px, x_true[:, h], is_angle))
    step_maes = np.stack(step_maes, axis=1)  # (N, H)
    pred_x_traj = np.stack(pred_x_traj, axis=1)  # (N, H, r_dim)

    endpoint_mae = float(np.mean(step_maes[:, -1]))
    mean_mae = float(np.mean(step_maes))

    # Off-manifold drift ratio at endpoint H (exact N1/drift.py protocol)
    tangent_dim = 2 * spec["r_dim"]
    d_pred = compute_off_manifold_dist(traj[:, -1], cloud, tree, tangent_dim)
    d_floor = compute_off_manifold_dist(z_true[:, -1], cloud, tree, tangent_dim)
    drift_ratio_end = float(np.median(d_pred / np.maximum(d_floor, 1e-12)))

    # Late-quarter amplitude retention ratio (checks whether predictor collapses!)
    q_start = max(1, (3 * horizon) // 4)
    if is_angle:
        # Use angular velocity / step-to-step angular motion RMS in late quarter
        dth_pred = (np.diff(pred_x_traj[:, q_start:, 0], axis=1) + np.pi) % (2 * np.pi) - np.pi
        dth_true = (np.diff(x_true[:, q_start + 1 :, 0], axis=1) + np.pi) % (2 * np.pi) - np.pi
        rms_pred = np.sqrt(np.mean(dth_pred**2, axis=1))
        rms_true = np.sqrt(np.mean(dth_true**2, axis=1))
    else:
        rms_pred = np.sqrt(np.mean(np.sum((pred_x_traj[:, q_start:] - pred_x_traj[:, q_start:].mean(1, keepdims=True))**2, axis=-1), axis=1))
        rms_true = np.sqrt(np.mean(np.sum((x_true[:, q_start + 1 :] - x_true[:, q_start + 1 :].mean(1, keepdims=True))**2, axis=-1), axis=1))
    active = rms_true > np.quantile(rms_true, 0.15)
    amp_ratio = float(np.median(rms_pred[active] / np.maximum(rms_true[active], 1e-8)))

    # Perturbation test at 10 steps: normal contraction vs tangent retention
    near_idx = tree.query(z0, k=16)[1]
    near = cloud[near_idx]
    _, _, vt = np.linalg.svd(near - near.mean(1, keepdims=True), full_matrices=False)
    t_basis = vt[:, :tangent_dim, :]  # (N, 2r, 64)
    rng = np.random.default_rng(42)
    raw_n = rng.standard_normal((N, 64)).astype(np.float32)
    raw_n -= np.einsum("nk,nkd->nd", np.einsum("nd,nkd->nk", raw_n, t_basis), t_basis)
    raw_n /= np.linalg.norm(raw_n, axis=-1, keepdims=True) + 1e-12
    raw_t = t_basis[:, 0, :].astype(np.float32)
    raw_t /= np.linalg.norm(raw_t, axis=-1, keepdims=True) + 1e-12

    eps = 0.02 * float(np.std(cloud))
    zn_p = torch.tensor(z0 + eps * raw_n, dtype=torch.float32)
    zt_p = torch.tensor(z0 + eps * raw_t, dtype=torch.float32)
    h10 = min(10, horizon)
    with torch.no_grad():
        for h in range(h10):
            ut = torch.tensor(u_seq[:, h], dtype=torch.float32)
            zn_p = model(zn_p, ut)
            zt_p = model(zt_p, ut)
    zn_diff = zn_p.numpy() - traj[:, h10]
    zt_diff = zt_p.numpy() - traj[:, h10]
    # Project zn_diff onto local normal space at step h10
    nn10 = tree.query(traj[:, h10], k=16)[1]
    _, _, vt10 = np.linalg.svd(cloud[nn10] - cloud[nn10].mean(1, keepdims=True), full_matrices=False)
    tb10 = vt10[:, :tangent_dim, :]
    zn_perp = zn_diff - np.einsum("nk,nkd->nd", np.einsum("nd,nkd->nk", zn_diff, tb10), tb10)
    zt_tang = np.einsum("nk,nkd->nd", np.einsum("nd,nkd->nk", zt_diff, tb10), tb10)
    normal_gain_10 = float(np.median(np.linalg.norm(zn_perp, axis=-1) / eps))
    tangent_gain_10 = float(np.median(np.linalg.norm(zt_tang, axis=-1) / eps))

    return {
        "n_episodes": N,
        "horizon": horizon,
        "pos_mae_mean": mean_mae,
        "pos_mae_end": endpoint_mae,
        "drift_ratio_end": drift_ratio_end,
        "late_amplitude_ratio": amp_ratio,
        "normal_gain_10step": normal_gain_10,
        "tangent_gain_10step": tangent_gain_10,
    }


def train_denoising_projector(projector: torch.nn.Module, q_train: np.ndarray,
                              v_train: np.ndarray, epochs: int = 55):
    q_t = torch.tensor(q_train, dtype=torch.float32)
    v_t = torch.tensor(v_train, dtype=torch.float32)
    q_std = float(q_t.std().item())
    opt = torch.optim.AdamW(projector.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    B = 512
    for _ in range(epochs):
        perm = torch.randperm(len(q_t))
        for s in range(0, len(q_t), B):
            idx = perm[s : s + B]
            qb = q_t[idx]
            vb = v_t[idx]
            sig = q_std * (0.01 + 0.09 * torch.rand(len(qb), 1))
            noisy = qb + sig * torch.randn_like(qb)
            vp_obs, _ = projector.jr_jvp_and_vjp(qb, vb)
            tan_loss = (vp_obs.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
            loss = (
                F.mse_loss(projector(noisy), qb)
                + 4.0 * F.mse_loss(projector(qb), qb)
                + 0.25 * tan_loss
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    for p in projector.parameters():
        p.requires_grad_(False)


def train_predictor(model: torch.nn.Module, tr_clips, val_clips, w_p: float,
                    epochs: int = 36, batch_size: int = 256, lr: float = 2e-3) -> tuple[torch.nn.Module, float, float]:
    z0_tr, u_tr, zt_tr = tr_clips
    z0_va, u_va, zt_va = val_clips
    unroll = u_tr.shape[1]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val = float("inf")
    best_sd = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(z0_tr))
        for s in range(0, len(z0_tr), batch_size):
            idx = perm[s : s + batch_size]
            zp = z0_tr[idx]
            ub = u_tr[idx]
            zt = zt_tr[idx]
            pos_l, mom_l = 0.0, 0.0
            for k in range(unroll):
                zp = model(zp, ub[:, k])
                pos_l = pos_l + F.mse_loss(zp[:, :32], zt[:, k, :32])
                mom_l = mom_l + F.mse_loss(zp[:, 32:], zt[:, k, 32:])
            loss = (pos_l + w_p * mom_l) / unroll
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        model.eval()
        val_loss = 0.0
        n_va = 0
        with torch.no_grad():
            for s in range(0, len(z0_va), 512):
                zp = z0_va[s : s + 512]
                ub = u_va[s : s + 512]
                zt = zt_va[s : s + 512]
                pl, ml = 0.0, 0.0
                for k in range(unroll):
                    zp = model(zp, ub[:, k])
                    pl = pl + F.mse_loss(zp[:, :32], zt[:, k, :32])
                    ml = ml + F.mse_loss(zp[:, 32:], zt[:, k, 32:])
                val_loss += float(((pl + w_p * ml) / unroll).item()) * len(zp)
                n_va += len(zp)
        val_loss /= max(n_va, 1)
        if val_loss < best_val:
            best_val = val_loss
            best_sd = copy.deepcopy(model.state_dict())

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_sd)
    return model, best_val, elapsed


def run_environment(arm: str, epochs: int = 36, seed: int = 42) -> dict:
    spec = ENV_SPECS[arm]
    print(f"\n=== Environment {arm} ({spec['name']}) ===", flush=True)
    episodes, fd_dt = load_episodes(arm)
    tr_clips = build_clips(episodes, 0, unroll=8, max_frame=80)
    val_clips = build_clips(episodes, 1, unroll=8, max_frame=80)

    # Balanced q/p MSE weight from train set variance (matching builders.py within-scale)
    q_var = float(tr_clips[2][:, :, :32].var().item())
    p_var = float(tr_clips[2][:, :, 32:].var().item())
    p_std = float(tr_clips[2][:, :, 32:].std().item())
    w_p = q_var / max(p_var, 1e-8)

    probe, cloud = fit_physical_probe(episodes, spec["is_angle"])
    tree = cKDTree(cloud)
    q_train = cloud[:, :32]
    v_train = cloud[:, 32:]

    # Train one shared self-supervised DenoisingManifoldProjector on split==0 (q_train, v_train)
    torch.manual_seed(seed)
    shared_proj = RiemTransverseHPredictor(32, 1, bottleneck_dim=spec["bottleneck"]).projector
    train_denoising_projector(shared_proj, q_train, v_train, epochs=55)

    # Instantiate all 5 parameter-matched predictors
    torch.manual_seed(seed)
    b0 = SeparableHPredictor(32, 1, hidden_dim=256, dt=fd_dt, p_scale=p_std)
    torch.manual_seed(seed)
    b1 = FreeMLPPredictor(32, 1, hidden_dim=320)
    torch.manual_seed(seed)
    s1 = RiemannianHPredictor(32, 1, v_hidden=216, m_hidden=152, rank=4,
                              dt=fd_dt, p_scale=1.0, integrator="sym_verlet", n_fp_iters=3)
    torch.manual_seed(seed)
    s2 = TransverseSepHPredictor(32, 1, hidden_dim=232, dt=fd_dt, p_scale=p_std,
                                 kappa=0.25, beta_v=0.22, bottleneck_dim=spec["bottleneck"])
    s2.projector.load_state_dict(copy.deepcopy(shared_proj.state_dict()))
    for p in s2.projector.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    s3 = RiemTransverseHPredictor(32, 1, v_hidden=200, m_hidden=144, rank=4,
                                  dt=fd_dt, p_scale=1.0, n_fp_iters=3,
                                  kappa=0.25, beta_v=0.22, bottleneck_dim=spec["bottleneck"])
    s3.projector.load_state_dict(copy.deepcopy(shared_proj.state_dict()))
    for p in s3.projector.parameters():
        p.requires_grad_(False)

    arms = [
        ("B0_SeparableH", b0),
        ("B1_FreeMLP", b1),
        ("S1_RiemannianH", s1),
        ("S2_TransverseSepH", s2),
        ("S3_RiemTransverseH", s3),
    ]

    env_res = {
        "arm": arm,
        "env_name": spec["name"],
        "fd_dt": fd_dt,
        "n_train_clips": len(tr_clips[0]),
        "n_val_clips": len(val_clips[0]),
        "models": {},
    }

    for mname, mod in arms:
        n_trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in mod.parameters())
        mod, best_val, sec = train_predictor(mod, tr_clips, val_clips, w_p=w_p, epochs=epochs)
        one_step = compute_v2_one_step_metrics(mod, episodes, spec["r_dim"], is_actuated=(arm == "a0q"))
        test_K = evaluate_rollouts(mod, episodes, 2, spec["K"], probe, cloud, tree, spec)
        ext_K = evaluate_rollouts(mod, episodes, 3, spec["K"], probe, cloud, tree, spec)
        ext_4K = evaluate_rollouts(mod, episodes, 3, spec["K4"], probe, cloud, tree, spec)

        env_res["models"][mname] = {
            "trainable_params": n_trainable,
            "total_params": n_total,
            "train_seconds": round(sec, 2),
            "best_val_loss": best_val,
            "one_step": one_step,
            "official_test_K": test_K,
            "extension_K": ext_K,
            "extension_4K": ext_4K,
        }
        print(
            f"  {mname:20s} | p_err={one_step['one_step_p_rel_rms']:.3f} "
            f"v2_rms={str(round(one_step['v2_p_err_rel_rms'],3)) if one_step['v2_p_err_rel_rms'] is not None else 'N/A':>6s} | "
            f"Test-{spec['K']} MAE={test_K['pos_mae_mean']:.4f} Drift={test_K['drift_ratio_end']:.1f}x | "
            f"X1-{spec['K4']} MAE={ext_4K['pos_mae_mean']:.4f} Drift={ext_4K['drift_ratio_end']:.1f}x "
            f"Amp={ext_4K['late_amplitude_ratio']:.2f} ({sec:.1f}s)",
            flush=True,
        )
    return env_res


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["a0k", "a0m", "a0v", "a0q"]
    out_file = Path(__file__).parent / "latent_benchmark_results.json"
    all_res = json.loads(out_file.read_text()) if out_file.exists() else {}
    for arm in targets:
        all_res[arm] = run_environment(arm, epochs=36, seed=42)
        out_file.write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()

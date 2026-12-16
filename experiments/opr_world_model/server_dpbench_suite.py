"""Server benchmark for OPR-WM on official 64x64 dpbench datasets (S-D1 & S-D2).

Modes:
  1. 'staged': Stage 1 end-to-end 64x64 pixel training on undamped.h5 (q_dim=16 or 32)
     comparing SepH (Euclidean M=I) vs OPR-WM (Riemannian G(q)), followed by self-supervised
     deadzone-calibrated DenoisingManifoldProjector and zero-shot / 2-scalar calibrated
     4th-order Riemannian History Port on seen.h5. Evaluated for 320 steps (32s) on BOTH
     val_long.h5 (384 trajectories) AND independent test split of seen.h5 (768 trajectories).
  2. 'parity_puredamped': Tier-2 purely dissipative training from 64x64 pixels EXCLUSIVELY
     on b > 0 episodes of seen.h5 (ZERO b=0 trajectories in training or readout!). Uses
     forward + time-reversed anti-damped parity consistency to disentangle conservative
     (G_phi, V_phi) from trajectory-constant gamma_phys >= 0, and evaluates zero-shot on
     unseen b=0 conservative 320-step rollouts + all 5 damped regimes.
  3. 'unstaged_all6': Single-stage training directly on all 6 regimes of seen.h5 without Stage A.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from opr_models import (
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)

SSD = Path("/home/weizhixin/ssd")
UNDAMPED_H5 = SSD / "undamped_stage_a_launch_20261105T053810Z/data/undamped_v1/undamped.h5"
SEEN_H5 = SSD / "staged_damping_d2_launch_20261106T064931Z/run/data_multi/seen.h5"
VAL_LONG_H5 = SSD / "damping_repair_20261116/assets_v2/val_long.h5"
SIGREG_FILE = SSD / "normal_dof_20261119T065908Z/v2/third_party/le-wm/module.py"

EXPECTED_HASHES = {
    "undamped": "51cebf0876b1291abf1aa0f9ccee52a9dcf1cbed1840b51df173f55e35c0932",  # prefix checked via full below
    "undamped_full": "51cebf0876b1291abf1aa0f9ccee52a9dcf1cbed1840b51df173f55e35969b24",
    "seen_full": "148ce4f17405163aa91adbba9b3f0dfb5e0fa9a46479402fbb382078987b3ae6",
    "val_long_full": "4afc4a53bea0b0709888c4d2a420049a7dbce43243c8be576c3a9f1d4cb990ef",
}

HISTORY = 21
VEL_HISTORY = 5
DT_DEFAULT = 0.1
HORIZONS = (32, 80, 160, 320)
K_VALUES = (1, 5, 25, 50)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sigreg(knots: int = 17, num_proj: int = 256) -> nn.Module:
    spec = importlib.util.spec_from_file_location("_ pinned_sigreg", SIGREG_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SIGReg(knots=knots, num_proj=num_proj)


class FrameEncoder64(nn.Module):
    """Exact GroupNorm single-frame ConvEncoder from dpbench.dissipative_model."""

    def __init__(self, width: int = 32, q_dim: int = 16):
        super().__init__()
        layers = []
        channels = [3, width, 2 * width, 3 * width, 4 * width]
        for inc, outc in zip(channels, channels[1:]):
            layers.extend([
                nn.Conv2d(inc, outc, 3, stride=2, padding=1),
                nn.GroupNorm(8, outc),
                nn.GELU(),
            ])
        self.net = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(4 * width * 4 * 4, 128),
            nn.GELU(),
            nn.Linear(128, q_dim),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: [N, 3, 64, 64] float in [0, 1]
        return self.net(frames * 2.0 - 1.0)


class CausalVelocityInitializer(nn.Module):
    """5-frame trailing quadratic causal fit in seconds + motion-gated residual correction."""

    def __init__(self, q_dim: int, history: int = HISTORY, vel_history: int = VEL_HISTORY):
        super().__init__()
        self.q_dim = q_dim
        self.history = history
        self.vel_history = vel_history
        feat_dim = history * q_dim + 2 * (history - 1)
        self.corr_net = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.Tanh(),
            nn.Linear(64, q_dim),
        )
        nn.init.zeros_(self.corr_net[-1].weight)
        nn.init.zeros_(self.corr_net[-1].bias)

    @staticmethod
    def trailing_quadratic_velocity(local_q: torch.Tensor, local_dt: torch.Tensor) -> torch.Tensor:
        # local_q: (B, 5, d), local_dt: (B, 4, 1)
        times = torch.cat([local_dt.new_zeros(local_dt.shape[0], 1), local_dt[..., 0].cumsum(1)], 1)
        span = times[:, -1:]
        tau = (times - times[:, -1:]) / span
        design = torch.stack([torch.ones_like(tau), tau, tau.square()], -1)
        vals = local_q - local_q[:, -1:, :]
        coeffs = torch.linalg.solve(design.transpose(1, 2) @ design, design.transpose(1, 2) @ vals)
        return coeffs[:, 1, :] / span

    def forward(
        self,
        q_hist: torch.Tensor,
        past_actions: torch.Tensor,
        past_dt: torch.Tensor,
        static_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local_q = q_hist[:, -self.vel_history :]
        local_dt = past_dt[:, -(self.vel_history - 1) :]
        v_fit = self.trailing_quadratic_velocity(local_q, local_dt)
        centered = q_hist - q_hist[:, -1:]
        feats = torch.cat([centered.flatten(1), past_actions.flatten(1), past_dt.flatten(1)], dim=-1)
        loc_v = (local_q[:, 1:] - local_q[:, :-1]) / local_dt
        power = loc_v.pow(2).mean(dim=(1, 2), keepdim=False)[:, None]
        gate = power / (power + 0.01)
        corr = torch.tanh(self.corr_net(feats)) * gate
        if static_mask is not None:
            m = static_mask[:, None]
            corr = torch.where(m, torch.zeros_like(corr), corr)
            v0 = torch.where(m, torch.zeros_like(v_fit), v_fit + corr)
        else:
            v0 = v_fit + corr
        return q_hist[:, -1], v0, corr


class FreeMLPTransition(nn.Module):
    """Unconstrained residual MLP baseline z_{t+1} = z_t + dt * f(z_t, u_t, hist_ctx)."""

    def __init__(self, q_dim: int, ctx_dim: int = 8, hidden: int = 224):
        super().__init__()
        self.q_dim = q_dim
        self.ctx_enc = nn.Sequential(
            nn.Linear(HISTORY * q_dim + 2 * (HISTORY - 1), 96),
            nn.GELU(),
            nn.Linear(96, ctx_dim),
            nn.Tanh(),
        )
        self.net = nn.Sequential(
            nn.Linear(2 * q_dim + 1 + ctx_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * q_dim),
        )

    def infer_ctx(self, q_hist: torch.Tensor, past_actions: torch.Tensor, past_dt: torch.Tensor) -> torch.Tensor:
        centered = q_hist - q_hist[:, -1:]
        return self.ctx_enc(torch.cat([centered.flatten(1), past_actions.flatten(1), past_dt.flatten(1)], dim=-1))

    def step_qv(self, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor, dt: torch.Tensor, ctx: torch.Tensor):
        z = torch.cat([q, v], dim=-1)
        dz = self.net(torch.cat([z, u, ctx], dim=-1))
        h = dt.view(-1, 1)
        z1 = z + h * dz
        return z1[:, : self.q_dim], z1[:, self.q_dim :], {"diss_phys": q.new_zeros(q.shape[0])}


# ── Exact dpbench Readout & Evaluation Metrics ───────────────────────────────

def targets_xyw(state: np.ndarray) -> np.ndarray:
    # state: (..., 2) [theta, omega] -> (..., 3) [sin(theta), cos(theta), omega]
    return np.stack([np.sin(state[..., 0]), np.cos(state[..., 0]), state[..., 1]], axis=-1)


def targets_to_physics(y: np.ndarray) -> np.ndarray:
    return np.stack([np.arctan2(y[..., 0], y[..., 1]), y[..., 2]], axis=-1)


class KNNReadout:
    """Exact uniform kNN readout from scripts/evaluate_staged_damping.py."""

    def __init__(self, x: np.ndarray, y: np.ndarray, sx: np.ndarray, sy: np.ndarray):
        x, y, sx, sy = [np.asarray(a, dtype=np.float64) for a in (x, y, sx, sy)]
        self.x_mean = x.mean(0)
        self.x_scale = np.maximum(x.std(0), 1e-6)
        self.y_scale = np.maximum(y.std(0), 1e-6)
        self.x, self.y = x, y
        self.tree = cKDTree((x - self.x_mean) / self.x_scale)
        _, ids = self.tree.query((sx - self.x_mean) / self.x_scale, k=max(K_VALUES), workers=4)
        self.candidates = [
            dict(k=k, mse=float(np.mean(((y[ids[:, :k]].mean(1) - sy) / self.y_scale) ** 2)))
            for k in K_VALUES
        ]
        self.k = min(self.candidates, key=lambda r: r["mse"])["k"]

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = features.reshape(-1, features.shape[-1])
        finite = np.isfinite(flat).all(1)
        out = np.full((len(flat), 3), np.nan)
        nearest = np.full(len(flat), np.nan)
        if finite.any():
            dist, ids = self.tree.query((flat[finite] - self.x_mean) / self.x_scale, k=self.k, workers=4)
            if self.k == 1:
                dist, ids = dist[:, None], ids[:, None]
            out[finite] = self.y[ids].mean(1)
            nearest[finite] = dist[:, 0]
        return targets_to_physics(out).reshape(*features.shape[:-1], 2), nearest.reshape(features.shape[:-1])


def physical_and_motion_metrics(pred: np.ndarray, truth: np.ndarray, omega_scale: float, dt: float = 0.1) -> dict:
    nonfinite_step_mask = ~np.isfinite(pred).all(axis=-1)
    nonfinite_traj_mask = nonfinite_step_mask.any(axis=1)
    n_nonfinite_traj = int(nonfinite_traj_mask.sum())
    n_nonfinite_steps = int(nonfinite_step_mask.sum())
    if n_nonfinite_traj > 0:
        finite_mask = ~nonfinite_traj_mask
        finite_mae = None
        if finite_mask.any():
            ang_f = np.arctan2(
                np.sin(pred[finite_mask, :, 0] - truth[finite_mask, :, 0]),
                np.cos(pred[finite_mask, :, 0] - truth[finite_mask, :, 0]),
            )
            finite_mae = float(np.mean(np.abs(ang_f)))
        return {
            "angle_mae_rad": None,
            "angle_rmse_rad": None,
            "omega_rmse_rad_s": None,
            "omega_nrmse": None,
            "velocity_rms_ratio": None,
            "stopped_trajectory_count": None,
            "dynamic_trajectory_count": int(len(pred)),
            "nonfinite_trajectory_count": n_nonfinite_traj,
            "nonfinite_step_events": n_nonfinite_steps,
            "finite_subset_angle_mae_rad": finite_mae,
        }

    angle = np.arctan2(np.sin(pred[..., 0] - truth[..., 0]), np.cos(pred[..., 0] - truth[..., 0]))
    omega_rmse = float(np.sqrt(np.mean((pred[..., 1] - truth[..., 1]) ** 2)))
    pw, tw = pred[..., 1], truth[..., 1]
    pt, tt = float(np.mean(pw ** 2)), float(np.mean(tw ** 2))
    width = round(1.0 / dt)
    tp = np.mean(np.lib.stride_tricks.sliding_window_view(tw ** 2, width, axis=1), axis=-1)
    pp = np.mean(np.lib.stride_tricks.sliding_window_view(pw ** 2, width, axis=1), axis=-1)
    dynamic = tp > (0.1 * omega_scale) ** 2
    stopped = dynamic & (pp < 0.01 * tp)
    supported = dynamic.any(1)
    stop_frac = float(stopped.any(1)[supported].mean()) if supported.any() else 0.0
    n_dyn = int(supported.sum())
    return {
        "angle_mae_rad": float(np.mean(np.abs(angle))),
        "angle_rmse_rad": float(np.sqrt(np.mean(angle ** 2))),
        "omega_rmse_rad_s": omega_rmse,
        "omega_nrmse": omega_rmse / max(float(omega_scale), 1e-6),
        "velocity_rms_ratio": float(np.sqrt(pt / tt)) if tt > 0 else 0.0,
        "stopped_trajectory_count": int(round(stop_frac * n_dyn)),
        "dynamic_trajectory_count": n_dyn,
        "nonfinite_trajectory_count": 0,
        "nonfinite_step_events": 0,
    }


# ── Dataset Loading Helpers ──────────────────────────────────────────────────

def load_episode_table(h5_path: Path, split: str, min_b: float = -1.0) -> list[dict]:
    with h5py.File(h5_path, "r") as f:
        eps = f[f"splits/{split}"][:] if f"splits/{split}" in f else np.arange(len(f["ep_len"]))
        rows = []
        for ep in eps:
            ep = int(ep)
            b = float(f["damping"][ep])
            if b <= min_b:
                continue
            rows.append({
                "episode": ep,
                "offset": int(f["ep_offset"][ep]),
                "length": int(f["ep_len"][ep]),
                "damping": b,
                "energy_band": int(f["energy_band"][ep]),
                "group_id": int(f["group_id"][ep]),
            })
    rows.sort(key=lambda r: (r["damping"], r["group_id"]))
    return rows


class InMemoryEpisodePixels:
    """Loads selected episodes' 81-frame training prefixes into contiguous uint8 RAM (~40-250 MB)."""

    def __init__(self, h5_path: Path, rows: list[dict], max_frames: int = 81):
        self.rows = rows
        self.max_frames = max_frames
        N = len(rows)
        self.pixels = np.empty((N, max_frames, 64, 64, 3), dtype=np.uint8)
        self.actions = np.empty((N, max_frames - 1, 1), dtype=np.float32)
        self.dt = np.empty((N, max_frames - 1, 1), dtype=np.float32)
        self.states = np.empty((N, max_frames, 2), dtype=np.float64)
        self.damping = np.array([r["damping"] for r in rows], dtype=np.float64)
        self.group_ids = np.array([r["group_id"] for r in rows], dtype=np.int64)
        self.energy_bands = np.array([r["energy_band"] for r in rows], dtype=np.int64)
        with h5py.File(h5_path, "r") as f:
            px_ds = f["pixels"]
            ac_ds = f["action"]
            dt_ds = f["dt_frame"]
            st_ds = f["state"]
            for i, r in enumerate(rows):
                off = r["offset"]
                L = min(max_frames, r["length"])
                self.pixels[i, :L] = px_ds[off : off + L]
                self.actions[i, : L - 1] = ac_ds[off : off + L - 1]
                self.dt[i, : L - 1] = dt_ds[off : off + L - 1]
                self.states[i, :L] = st_ds[off : off + L]

    def sample_batch(self, batch_size: int, horizon: int, rng: np.random.Generator, device: torch.device):
        total_len = HISTORY + horizon + 2  # +2 tail frames for centered 5-pt target velocity
        max_start = self.max_frames - total_len
        ep_idx = rng.integers(0, len(self.rows), size=batch_size)
        t_start = rng.integers(0, max_start + 1, size=batch_size)
        px = np.empty((batch_size, total_len, 64, 64, 3), dtype=np.uint8)
        ac = np.empty((batch_size, total_len - 1, 1), dtype=np.float32)
        dt = np.empty((batch_size, total_len - 1, 1), dtype=np.float32)
        for b in range(batch_size):
            i, s = ep_idx[b], t_start[b]
            px[b] = self.pixels[i, s : s + total_len]
            ac[b] = self.actions[i, s : s + total_len - 1]
            dt[b] = self.dt[i, s : s + total_len - 1]
        px_t = torch.from_numpy(px).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
        ac_t = torch.from_numpy(ac).to(device)
        dt_t = torch.from_numpy(dt).to(device)
        static = (px_t[:, HISTORY - VEL_HISTORY : HISTORY] == px_t[:, HISTORY - 1 : HISTORY]).flatten(1).all(1)
        return px_t, ac_t, dt_t, static


@torch.no_grad()
def encode_all_episodes(encoder: FrameEncoder64, mem_data: InMemoryEpisodePixels, device: torch.device, chunk: int = 512) -> torch.Tensor:
    encoder.eval()
    N, T = mem_data.pixels.shape[:2]
    flat_px = mem_data.pixels.reshape(N * T, 64, 64, 3)
    outs = []
    for s in range(0, len(flat_px), chunk):
        b_px = torch.from_numpy(flat_px[s : s + chunk]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        outs.append(encoder(b_px).cpu())
    return torch.cat(outs, dim=0).reshape(N, T, -1)


# ── Training Routines ────────────────────────────────────────────────────────

def train_dae_and_deadzone(
    predictor: OPRPredictor,
    q_episodes: torch.Tensor,
    dt_episodes: torch.Tensor,
    device: torch.device,
    steps: int = 2500,
    lr: float = 1.5e-3,
    seed: int = 0,
) -> dict:
    """Self-supervised tangent-consistent DAE training + automatic 98.5% deadzone calibration."""
    assert predictor.projector is not None
    rng = np.random.default_rng(seed + 777)
    q_dev = q_episodes.to(device)
    dt_dev = dt_episodes.to(device)
    v_mid = centered_velocity_5pt(q_dev, dt_dev, order=4)  # (N, T-4, d)
    q_mid = q_dev[:, 2:-2, :].reshape(-1, predictor.latent_dim).detach()
    v_flat = v_mid.reshape(-1, predictor.latent_dim).detach()

    q_std = q_mid.std(dim=0, keepdim=True).clamp_min(1e-4)
    opt = torch.optim.AdamW(predictor.projector.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    M_pts = q_mid.shape[0]
    bs = 256
    predictor.projector.train()
    for _ in range(steps):
        idx = rng.integers(0, M_pts, size=bs)
        qb = q_mid[idx]
        vb = v_flat[idx]
        sigma = torch.empty((bs, 1), device=device).uniform_(0.02, 0.25) * q_std
        q_noisy = qb + sigma * torch.randn_like(qb)
        loss_denoise = (predictor.projector(q_noisy) - qb).pow(2).mean()
        loss_id = (predictor.projector(qb) - qb).pow(2).mean()
        _, v_perp, _ = predictor.projector.jr_jvp_and_vjp(qb, vb)
        loss_tan = (v_perp.pow(2).sum(dim=-1) / (vb.pow(2).sum(dim=-1) + 1e-6)).mean()
        loss = loss_denoise + 0.5 * loss_id + 0.25 * loss_tan
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    predictor.projector.eval()
    sub_idx = rng.choice(M_pts, size=min(12000, M_pts), replace=False)
    cal = predictor.projector.calibrate_deadzone(
        q_mid[sub_idx], v_flat[sub_idx], r_quantile=0.985, v_quantile=0.985, safety_mult=1.30
    )
    cal["final_tan_ratio"] = float(loss_tan.item())
    return cal


def calibrate_2scalar_port(
    predictor: OPRPredictor,
    initializer: CausalVelocityInitializer,
    q_seen: torch.Tensor,
    ac_seen: torch.Tensor,
    dt_seen: torch.Tensor,
    device: torch.device,
    steps: int = 1200,
    horizon: int = 24,
    seed: int = 0,
    deriv_order: int = 4,
) -> dict:
    """Fit ONLY (gamma_scale, gamma_bias) on seen.h5 train windows (exact 2-scalar D2-C2 protocol)."""
    q_dev = q_seen.to(device)
    ac_dev = ac_seen.to(device)
    dt_dev = dt_seen.to(device)
    N, T, _ = q_dev.shape

    # Precompute history damping estimates for all valid windows
    predictor.eval()
    initializer.eval()
    for p in predictor.parameters():
        p.requires_grad_(False)
    predictor.gamma_scale.requires_grad_(True)
    predictor.gamma_bias.requires_grad_(True)
    with torch.no_grad():
        predictor.gamma_scale.fill_(1.0)
        predictor.gamma_bias.fill_(0.0)

    opt = torch.optim.Adam([predictor.gamma_scale, predictor.gamma_bias], lr=5e-3)
    rng = np.random.default_rng(seed + 313)
    total_len = HISTORY + horizon + 2
    max_start = T - total_len
    tau_ref = 0.1

    for _ in range(steps):
        ep_idx = rng.integers(0, N, size=64)
        s_idx = rng.integers(0, max_start + 1, size=64)
        qw = torch.stack([q_dev[i, s : s + total_len] for i, s in zip(ep_idx, s_idx)], dim=0)
        acw = torch.stack([ac_dev[i, s : s + total_len - 1] for i, s in zip(ep_idx, s_idx)], dim=0)
        dtw = torch.stack([dt_dev[i, s : s + total_len - 1] for i, s in zip(ep_idx, s_idx)], dim=0)

        with torch.no_grad():
            q_hist = qw[:, :HISTORY]
            q0, v0, _ = initializer(q_hist, acw[:, : HISTORY - 1], dtw[:, : HISTORY - 1])
            gam_hat, *_ = estimate_riemannian_history_damping(
                predictor, q_hist, dtw[:, : HISTORY - 1], deriv_order=deriv_order
            )
            gam_hat = gam_hat.clamp_min(0.0)
            v_cent = centered_velocity_5pt(qw, dtw, order=2)
            v_targ = v_cent[:, HISTORY - 2 :]
            q_targ = qw[:, HISTORY : HISTORY + horizon]

        q_cur, v_cur = q0, v0
        qs, vs = [], []
        for k in range(horizon):
            q_cur, v_cur, _ = predictor.step_qv(
                q_cur, v_cur, u=acw[:, HISTORY - 1 + k], dt=dtw[:, HISTORY - 1 + k],
                context=gam_hat, calibrated=True,
            )
            qs.append(q_cur)
            vs.append(v_cur)
        q_pred = torch.stack(qs, dim=1)
        v_pred = torch.stack(vs, dim=1)
        loss = (q_pred - q_targ).pow(2).mean() + (tau_ref * (v_pred - v_targ)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    return {
        "a": float(predictor.gamma_scale.item()),
        "c0": float(predictor.gamma_bias.item()),
    }


def train_conservative_stage1(
    mem_undamped: InMemoryEpisodePixels,
    q_dim: int,
    metric_enabled: bool,
    seed: int,
    device: torch.device,
    pixel_steps: int = 1800,
    latent_steps: int = 3000,
) -> tuple[FrameEncoder64, CausalVelocityInitializer, OPRPredictor, dict]:
    """End-to-end 64x64 pixel JEPA training + long-horizon latent refinement."""
    seed_everything(seed)
    pix_threads = torch.get_num_threads()
    encoder = FrameEncoder64(width=32, q_dim=q_dim).to(device)
    initializer = CausalVelocityInitializer(q_dim=q_dim).to(device)
    predictor = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=192, m_hidden=128, rank=4,
        dt=DT_DEFAULT, p_scale=1.0, n_fp_iters=2,
        metric_enabled=metric_enabled, transverse_enabled=True,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=max(8, q_dim // 2),
        damping_mode="scalar_exp",
    ).to(device)
    sigreg = load_sigreg().to(device)

    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": 3e-4},
            {"params": list(initializer.parameters()) + list(predictor.parameters()), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pixel_steps, eta_min=5e-5)
    rng = np.random.default_rng(seed + 101)
    tau_ref = 0.1
    t0 = time.time()

    # Phase 1a: End-to-End 64x64 pixel training
    encoder.train(); initializer.train(); predictor.train()
    for step in range(1, pixel_steps + 1):
        horizon = 4 if step <= 600 else (8 if step <= 1500 else 12)
        px_t, ac_t, dt_t, static_t = mem_undamped.sample_batch(32, horizon, rng, device)
        B, T = px_t.shape[:2]
        q_all = encoder(px_t.reshape(B * T, 3, 64, 64)).reshape(B, T, q_dim)

        q_hist = q_all[:, :HISTORY]
        q0, v0, corr = initializer(q_hist, ac_t[:, : HISTORY - 1], dt_t[:, : HISTORY - 1], static_t)
        v_cent = centered_velocity_5pt(q_all, dt_t, order=2)  # (B, T-4, d)
        q_cent = q_all[:, 2:-2]
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = q_all[:, HISTORY : HISTORY + horizon]

        q_cur, v_cur = q0, v0
        ctx_zero = q0.new_zeros((B, 1))
        qs, vs = [], []
        for k in range(horizon):
            q_cur, v_cur, _ = predictor.step_qv(
                q_cur, v_cur, u=ac_t[:, HISTORY - 1 + k], dt=dt_t[:, HISTORY - 1 + k], context=ctx_zero
            )
            qs.append(q_cur)
            vs.append(v_cur)
        q_pred = torch.stack(qs, dim=1)
        v_pred = torch.stack(vs, dim=1)

        loss_pos = (q_pred - q_targ).pow(2).mean()
        loss_mom = (tau_ref * (v_pred - v_targ)).pow(2).mean()
        phase_emb = torch.cat([q_cent, tau_ref * v_cent], dim=-1).transpose(0, 1)
        loss_reg = sigreg(phase_emb)
        loss = loss_pos + loss_mom + 0.25 * loss_reg + 1e-3 * corr.pow(2).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(initializer.parameters()) + list(predictor.parameters()), 1.0)
        opt.step()
        sched.step()

    pixel_sec = time.time() - t0
    print(f"[stage1 metric={metric_enabled}] pixel_steps={pixel_steps} done in {pixel_sec:.1f}s", flush=True)

    # Phase 1b: Pre-encode all training episodes & refine long-horizon dynamics (use 2 threads to avoid OpenMP barrier overhead on small MLPs!)
    q_ep = encode_all_episodes(encoder, mem_undamped, device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    ac_ep = torch.from_numpy(mem_undamped.actions)
    dt_ep = torch.from_numpy(mem_undamped.dt)
    q_dev, ac_dev, dt_dev = q_ep.to(device), ac_ep.to(device), dt_ep.to(device)
    N_ep, T_ep, _ = q_dev.shape

    opt_lat = torch.optim.AdamW(
        list(initializer.parameters()) + list(predictor.parameters()), lr=8e-4, weight_decay=1e-4
    )
    sched_lat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lat, T_max=latent_steps, eta_min=5e-5)
    t1 = time.time()
    for step in range(1, latent_steps + 1):
        horizon = 12 if step <= 1000 else (18 if step <= 2000 else 24)
        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, N_ep, size=64)
        s_i = rng.integers(0, T_ep - tot + 1, size=64)
        qw = torch.stack([q_dev[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        acw = torch.stack([ac_dev[i, s : s + tot - 1] for i, s in zip(ep_i, s_i)], dim=0)
        dtw = torch.stack([dt_dev[i, s : s + tot - 1] for i, s in zip(ep_i, s_i)], dim=0)

        q0, v0, corr = initializer(qw[:, :HISTORY], acw[:, : HISTORY - 1], dtw[:, : HISTORY - 1])
        v_cent = centered_velocity_5pt(qw, dtw, order=2)
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = qw[:, HISTORY : HISTORY + horizon]

        q_cur, v_cur = q0, v0
        ctx_zero = q0.new_zeros((64, 1))
        qs, vs = [], []
        for k in range(horizon):
            q_cur, v_cur, _ = predictor.step_qv(
                q_cur, v_cur, u=acw[:, HISTORY - 1 + k], dt=dtw[:, HISTORY - 1 + k], context=ctx_zero
            )
            qs.append(q_cur)
            vs.append(v_cur)
        q_pred = torch.stack(qs, dim=1)
        v_pred = torch.stack(vs, dim=1)
        loss = (q_pred - q_targ).pow(2).mean() + (tau_ref * (v_pred - v_targ)).pow(2).mean() + 1e-3 * corr.pow(2).mean()
        opt_lat.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(initializer.parameters()) + list(predictor.parameters()), 1.0)
        opt_lat.step()
        sched_lat.step()

    lat_sec = time.time() - t1
    print(f"[stage1 metric={metric_enabled}] latent_steps={latent_steps} done in {lat_sec:.1f}s", flush=True)
    cal_info = train_dae_and_deadzone(predictor, q_ep, dt_ep, device=device, steps=2000, seed=seed)
    predictor.kappa = 0.25
    predictor.beta_perp = 0.25
    predictor.n_fp_iters = 3
    if device.type == "cpu":
        torch.set_num_threads(pix_threads)
    info = {
        "pixel_train_sec": round(pixel_sec, 2),
        "latent_refine_sec": round(lat_sec, 2),
        "deadzone_calibration": cal_info,
    }
    return encoder, initializer, predictor, info


def train_parity_dissipative_direct(
    mem_train: InMemoryEpisodePixels,
    q_dim: int,
    seed: int,
    device: torch.device,
    pixel_steps: int = 1800,
    latent_steps: int = 3000,
) -> tuple[FrameEncoder64, CausalVelocityInitializer, OPRPredictor, FreeMLPTransition, dict]:
    """Tier-2: Train directly on damped videos (e.g. b > 0 ONLY, zero b=0 videos!) via Parity-OPR."""
    seed_everything(seed)
    pix_threads = torch.get_num_threads()
    encoder = FrameEncoder64(width=32, q_dim=q_dim).to(device)
    initializer = CausalVelocityInitializer(q_dim=q_dim).to(device)
    predictor = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=192, m_hidden=128, rank=4,
        dt=DT_DEFAULT, p_scale=1.0, n_fp_iters=2,
        metric_enabled=True, transverse_enabled=True,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=max(8, q_dim // 2),
        damping_mode="scalar_exp",
    ).to(device)
    # Auxiliary history rate head used during initial warmup, supervised to match Riemannian energy slope
    hist_gamma_head = nn.Sequential(
        nn.Linear(HISTORY * q_dim + 2 * (HISTORY - 1), 64),
        nn.GELU(),
        nn.Linear(64, 1),
        nn.Softplus(),
    ).to(device)
    with torch.no_grad():
        hist_gamma_head[-2].bias.fill_(-1.5)

    sigreg = load_sigreg().to(device)
    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": 3e-4},
            {"params": list(initializer.parameters()) + list(predictor.parameters()) + list(hist_gamma_head.parameters()), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pixel_steps, eta_min=5e-5)
    rng = np.random.default_rng(seed + 505)
    tau_ref = 0.1
    t0 = time.time()

    # Phase 1a: Forward + Time-Reversed Anti-Damped Parity Training from 64x64 pixels
    for step in range(1, pixel_steps + 1):
        horizon = 6 if step <= 800 else 12
        px_t, ac_t, dt_t, static_t = mem_train.sample_batch(32, horizon, rng, device)
        B, T = px_t.shape[:2]
        q_all = encoder(px_t.reshape(B * T, 3, 64, 64)).reshape(B, T, q_dim)

        q_hist = q_all[:, :HISTORY]
        q0, v0, corr = initializer(q_hist, ac_t[:, : HISTORY - 1], dt_t[:, : HISTORY - 1], static_t)
        centered_h = q_hist - q_hist[:, -1:]
        h_feat = torch.cat([centered_h.flatten(1), ac_t[:, : HISTORY - 1].flatten(1), dt_t[:, : HISTORY - 1].flatten(1)], dim=-1)
        gam_net = hist_gamma_head(h_feat)

        if step > 800:
            gam_riem, *_ = estimate_riemannian_history_damping(predictor, q_hist.detach(), dt_t[:, : HISTORY - 1], deriv_order=4)
            gam_riem = gam_riem.clamp_min(0.0)
            alpha_blend = min(1.0, (step - 800) / 800.0)
            gam_used = (1.0 - alpha_blend) * gam_net + alpha_blend * gam_riem
            loss_gam_cons = (gam_net - gam_riem).pow(2).mean()
        else:
            gam_used = gam_net
            loss_gam_cons = q0.new_zeros(())

        v_cent = centered_velocity_5pt(q_all, dt_t, order=2)  # aligned with q_all[:, 2:-2]
        q_cent = q_all[:, 2:-2]
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = q_all[:, HISTORY : HISTORY + horizon]

        # Forward damped rollout
        q_cur, v_cur = q0, v0
        qs, vs = [], []
        for k in range(horizon):
            q_cur, v_cur, _ = predictor.step_qv(
                q_cur, v_cur, u=ac_t[:, HISTORY - 1 + k], dt=dt_t[:, HISTORY - 1 + k], context=gam_used
            )
            qs.append(q_cur)
            vs.append(v_cur)
        q_pred = torch.stack(qs, dim=1)
        v_pred = torch.stack(vs, dim=1)

        # Time-Reversal Parity Split Loss: step BACKWARD from (q_{anchor+mid}, -v_{anchor+mid})
        # with anti-damping exp(+h/2 * gam_used) -> must reconstruct (q_{anchor}, -v_{anchor})!
        mid = horizon // 2
        anc_c = HISTORY - 3  # index in q_cent / v_cent corresponding to anchor frame HISTORY - 1 (frame 20)
        q_b, v_b = q_cent[:, anc_c + mid], -v_cent[:, anc_c + mid]
        for k in range(mid - 1, -1, -1):
            hk = dt_t[:, HISTORY - 1 + k].view(B, 1)
            wb = predictor.v_to_w(q_b, v_b)
            wb = torch.exp(+0.5 * hk * gam_used.clamp_max(2.0)) * wb
            pb = predictor.w_to_p(q_b, wb)
            q_b, pb, _ = predictor.step_conservative_qp(q_b, pb, ac_t[:, HISTORY - 1 + k], hk)
            wb = predictor.p_to_w(q_b, pb)
            wb = torch.exp(+0.5 * hk * gam_used.clamp_max(2.0)) * wb
            v_b = predictor.w_to_v(q_b, wb)
        loss_parity_rev = (q_b - q_cent[:, anc_c]).pow(2).mean() + (tau_ref * (v_b - (-v_cent[:, anc_c]))).pow(2).mean()

        loss_pos = (q_pred - q_targ).pow(2).mean()
        loss_mom = (tau_ref * (v_pred - v_targ)).pow(2).mean()
        phase_emb = torch.cat([q_cent, tau_ref * v_cent], dim=-1).transpose(0, 1)
        loss_reg = sigreg(phase_emb)
        loss = loss_pos + loss_mom + 0.5 * loss_parity_rev + 0.1 * loss_gam_cons + 0.25 * loss_reg + 1e-3 * corr.pow(2).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(initializer.parameters()) + list(predictor.parameters()) + list(hist_gamma_head.parameters()), 1.0
        )
        opt.step()
        sched.step()

    pixel_sec = time.time() - t0
    print(f"[parity] pixel_steps={pixel_steps} done in {pixel_sec:.1f}s", flush=True)

    # Phase 1b: Pre-encode & refine both Parity-OPR (H=20) AND FreeMLP control on exact same encodings!
    q_ep = encode_all_episodes(encoder, mem_train, device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    ac_ep = torch.from_numpy(mem_train.actions)
    dt_ep = torch.from_numpy(mem_train.dt)
    q_dev, ac_dev, dt_dev = q_ep.to(device), ac_ep.to(device), dt_ep.to(device)
    N_ep, T_ep, _ = q_dev.shape

    opt_lat = torch.optim.AdamW(list(initializer.parameters()) + list(predictor.parameters()), lr=6e-4, weight_decay=1e-4)
    sched_lat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lat, T_max=latent_steps, eta_min=5e-5)
    for step in range(1, latent_steps + 1):
        horizon = 14 if step <= 1200 else 22
        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, N_ep, size=64)
        s_i = rng.integers(0, T_ep - tot + 1, size=64)
        qw = torch.stack([q_dev[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        acw = torch.stack([ac_dev[i, s : s + tot - 1] for i, s in zip(ep_i, s_i)], dim=0)
        dtw = torch.stack([dt_dev[i, s : s + tot - 1] for i, s in zip(ep_i, s_i)], dim=0)

        q_hist = qw[:, :HISTORY]
        q0, v0, corr = initializer(q_hist, acw[:, : HISTORY - 1], dtw[:, : HISTORY - 1])
        with torch.no_grad():
            gam_riem, *_ = estimate_riemannian_history_damping(predictor, q_hist.detach(), dtw[:, : HISTORY - 1], deriv_order=4)
            gam_riem = gam_riem.clamp_min(0.0)
        v_cent = centered_velocity_5pt(qw, dtw, order=2)
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = qw[:, HISTORY : HISTORY + horizon]

        q_cur, v_cur = q0, v0
        qs, vs = [], []
        for k in range(horizon):
            q_cur, v_cur, _ = predictor.step_qv(q_cur, v_cur, u=acw[:, HISTORY - 1 + k], dt=dtw[:, HISTORY - 1 + k], context=gam_riem)
            qs.append(q_cur); vs.append(v_cur)
        q_pred, v_pred = torch.stack(qs, 1), torch.stack(vs, 1)

        mid = 8
        anc_c = HISTORY - 3
        q_b, v_b = qw[:, HISTORY - 1 + mid], -v_cent[:, anc_c + mid]
        for k in range(mid - 1, -1, -1):
            hk = dtw[:, HISTORY - 1 + k].view(64, 1)
            wb = torch.exp(+0.5 * hk * gam_riem.clamp_max(2.0)) * predictor.v_to_w(q_b, v_b)
            q_b, pb, _ = predictor.step_conservative_qp(q_b, predictor.w_to_p(q_b, wb), acw[:, HISTORY - 1 + k], hk)
            v_b = predictor.w_to_v(q_b, torch.exp(+0.5 * hk * gam_riem.clamp_max(2.0)) * predictor.p_to_w(q_b, pb))
        loss_rev = (q_b - qw[:, HISTORY - 1]).pow(2).mean() + (tau_ref * (v_b + v_cent[:, anc_c])).pow(2).mean()

        loss = (q_pred - q_targ).pow(2).mean() + (tau_ref * (v_pred - v_targ)).pow(2).mean() + 0.4 * loss_rev + 1e-3 * corr.pow(2).mean()
        opt_lat.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(initializer.parameters()) + list(predictor.parameters()), 1.0)
        opt_lat.step()
        sched_lat.step()

    # Train FreeMLP control on the EXACT SAME training encodings (e.g. b > 0 only)
    free_mlp = FreeMLPTransition(q_dim=q_dim).to(device)
    opt_mlp = torch.optim.AdamW(free_mlp.parameters(), lr=8e-4, weight_decay=1e-4)
    sched_mlp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mlp, T_max=2500, eta_min=5e-5)
    initializer.eval()
    for step in range(1, 2501):
        horizon = 14 if step <= 1000 else 22
        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, N_ep, size=64)
        s_i = rng.integers(0, T_ep - tot + 1, size=64)
        qw = torch.stack([q_dev[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        acw = torch.stack([ac_dev[i, s : s + tot - 1] for i, s in zip(ep_i, s_i)], dim=0)
        dtw = torch.stack([dt_dev[i, s : s + tot - 1] for i, s in zip(ep_i, s_i)], dim=0)
        with torch.no_grad():
            q0, v0, _ = initializer(qw[:, :HISTORY], acw[:, : HISTORY - 1], dtw[:, : HISTORY - 1])
            v_cent = centered_velocity_5pt(qw, dtw, order=2)
            v_targ = v_cent[:, HISTORY - 2 :]
            q_targ = qw[:, HISTORY : HISTORY + horizon]
        ctx_m = free_mlp.infer_ctx(qw[:, :HISTORY], acw[:, : HISTORY - 1], dtw[:, : HISTORY - 1])
        q_cur, v_cur = q0, v0
        qs, vs = [], []
        for k in range(horizon):
            q_cur, v_cur, _ = free_mlp.step_qv(q_cur, v_cur, acw[:, HISTORY - 1 + k], dtw[:, HISTORY - 1 + k], ctx_m)
            qs.append(q_cur); vs.append(v_cur)
        loss_m = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
        opt_mlp.zero_grad(); loss_m.backward(); opt_mlp.step(); sched_mlp.step()

    cal_info = train_dae_and_deadzone(predictor, q_ep, dt_ep, device=device, steps=2000, seed=seed)
    predictor.kappa = 0.25
    predictor.beta_perp = 0.25
    predictor.n_fp_iters = 3
    cal_port = calibrate_2scalar_port(predictor, initializer, q_ep, ac_ep, dt_ep, device=device, steps=600, seed=seed)
    if device.type == "cpu":
        torch.set_num_threads(pix_threads)
    return encoder, initializer, predictor, free_mlp, {
        "pixel_train_sec": round(pixel_sec, 2),
        "deadzone_calibration": cal_info,
        "port_calibration": cal_port,
    }


# ── Fitting Readout & Evaluating 320-Step Rollouts ──────────────────────────

@torch.no_grad()
def fit_knn_readout_from_memory(
    encoder: FrameEncoder64,
    initializer: CausalVelocityInitializer,
    mem_train: InMemoryEpisodePixels,
    device: torch.device,
) -> tuple[KNNReadout, float]:
    encoder.eval(); initializer.eval()
    q_ep = encode_all_episodes(encoder, mem_train, device)  # (N, 81, d)
    ac_ep = torch.from_numpy(mem_train.actions)
    dt_ep = torch.from_numpy(mem_train.dt)

    # Partition unique group_ids (288 fit / 96 selection when 384 groups)
    unique_groups = sorted(set(mem_train.group_ids.tolist()))
    perm = np.random.default_rng(5705).permutation(len(unique_groups))
    n_fit = int(round(0.75 * len(unique_groups)))
    fit_set = {unique_groups[i] for i in perm[:n_fit]}

    fit_x, fit_y, sel_x, sel_y = [], [], [], []
    # Collect causal features at anchors t = 20..80 (stride 2 for speed when N=2304, exact 61 when N=384)
    stride = 1 if len(mem_train.rows) <= 600 else 3
    anchors = list(range(HISTORY - 1, mem_train.max_frames, stride))
    for i, gid in enumerate(mem_train.group_ids.tolist()):
        qh = torch.stack([q_ep[i, t - HISTORY + 1 : t + 1] for t in anchors], dim=0).to(device)
        ach = torch.stack([ac_ep[i, t - HISTORY + 1 : t] for t in anchors], dim=0).to(device)
        dth = torch.stack([dt_ep[i, t - HISTORY + 1 : t] for t in anchors], dim=0).to(device)
        q0, v0, _ = initializer(qh, ach, dth)
        feats = torch.cat([q0, v0], dim=-1).cpu().numpy()
        lbls = targets_xyw(mem_train.states[i, anchors])
        if gid in fit_set:
            fit_x.append(feats); fit_y.append(lbls)
        else:
            sel_x.append(feats); sel_y.append(lbls)

    omega_scale = float(np.std(mem_train.states[..., 1]))
    readout = KNNReadout(
        np.concatenate(fit_x, 0), np.concatenate(fit_y, 0),
        np.concatenate(sel_x, 0), np.concatenate(sel_y, 0),
    )
    return readout, omega_scale


@torch.no_grad()
def evaluate_long_cohort(
    h5_path: Path,
    rows: list[dict],
    encoder: FrameEncoder64,
    initializer: CausalVelocityInitializer,
    model_obj: nn.Module,
    readout: KNNReadout,
    omega_scale: float,
    device: torch.device,
    variant: str,
    deriv_order: int = 4,
    max_horizon: int = 320,
) -> dict:
    """Evaluate 320-step (32s) autonomous rollouts from 21-frame RGB history ONLY."""
    encoder.eval(); initializer.eval(); model_obj.eval()
    N = len(rows)
    total_frames = HISTORY + max_horizon
    pred_phys = np.full((N, max_horizon + 1, 2), np.nan)
    teacher_phys = np.full((N, max_horizon + 1, 2), np.nan)
    truth_phys = np.empty((N, max_horizon + 1, 2), dtype=np.float64)
    est_gammas = np.zeros(N, dtype=np.float64)
    off_manifold_320 = np.zeros(N, dtype=np.float64)
    damping_arr = np.array([r["damping"] for r in rows], dtype=np.float64)
    band_arr = np.array([r["energy_band"] for r in rows], dtype=np.int64)

    batch_size = 64
    with h5py.File(h5_path, "r") as f:
        px_ds, ac_ds, dt_ds, st_ds = f["pixels"], f["action"], f["dt_frame"], f["state"]
        for s in range(0, N, batch_size):
            batch_rows = rows[s : s + batch_size]
            B = len(batch_rows)
            px_init = np.empty((B, HISTORY, 64, 64, 3), dtype=np.uint8)
            px_full = np.empty((B, total_frames, 64, 64, 3), dtype=np.uint8)
            ac_all = np.empty((B, total_frames - 1, 1), dtype=np.float32)
            dt_all = np.empty((B, total_frames - 1, 1), dtype=np.float32)
            for b_i, r in enumerate(batch_rows):
                off = r["offset"]
                px_full[b_i] = px_ds[off : off + total_frames]
                px_init[b_i] = px_full[b_i, :HISTORY]
                ac_all[b_i] = ac_ds[off : off + total_frames - 1]
                dt_all[b_i] = dt_ds[off : off + total_frames - 1]
                truth_phys[s + b_i] = st_ds[off + HISTORY - 1 : off + total_frames]

            # Encode full sequence for teacher quality check ONLY (never touches rollout!)
            q_full = encoder(
                torch.from_numpy(px_full).to(device).permute(0, 1, 4, 2, 3).reshape(B * total_frames, 3, 64, 64).float().div_(255.0)
            ).reshape(B, total_frames, -1)

            ac_t = torch.from_numpy(ac_all).to(device)
            dt_t = torch.from_numpy(dt_all).to(device)
            px_h_t = torch.from_numpy(px_init).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
            static = (px_h_t[:, -VEL_HISTORY:] == px_h_t[:, -1:]).flatten(1).all(1)

            q_hist = q_full[:, :HISTORY]
            q0, v0, _ = initializer(q_hist, ac_t[:, : HISTORY - 1], dt_t[:, : HISTORY - 1], static)

            # Teacher features (observed 21-frame causal encodings at every step)
            t_feats = []
            for k in range(max_horizon + 1):
                qt, vt, _ = initializer(q_full[:, k : k + HISTORY], ac_t[:, k : k + HISTORY - 1], dt_t[:, k : k + HISTORY - 1])
                t_feats.append(torch.cat([qt, vt], dim=-1))
            t_feats_np = torch.stack(t_feats, dim=1).cpu().numpy()
            teacher_phys[s : s + B], _ = readout.predict(t_feats_np)

            # Autonomous rollout from (q0, v0) ONLY!
            if isinstance(model_obj, FreeMLPTransition):
                ctx = model_obj.infer_ctx(q_hist, ac_t[:, : HISTORY - 1], dt_t[:, : HISTORY - 1])
                q_c, v_c = q0, v0
                r_feats = [torch.cat([q_c, v_c], dim=-1)]
                for k in range(max_horizon):
                    q_c, v_c, _ = model_obj.step_qv(q_c, v_c, ac_t[:, HISTORY - 1 + k], dt_t[:, HISTORY - 1 + k], ctx)
                    r_feats.append(torch.cat([q_c, v_c], dim=-1))
            else:
                assert isinstance(model_obj, OPRPredictor)
                orig_tau_r = float(model_obj.projector.tau_r.item()) if model_obj.projector is not None else 0.0
                orig_tau_v = float(model_obj.projector.tau_v.item()) if model_obj.projector is not None else 0.0
                orig_tr = model_obj.transverse_enabled

                if variant == "conservative_no_port":
                    ctx = q0.new_zeros((B, 1))
                    calibrated = False
                else:
                    gam_hat, *_ = estimate_riemannian_history_damping(
                        model_obj, q_hist, dt_t[:, : HISTORY - 1], deriv_order=deriv_order
                    )
                    gam_hat = gam_hat.clamp_min(0.0)
                    if variant == "calibrated":
                        gam_eff = F.relu(model_obj.gamma_scale * gam_hat + model_obj.gamma_bias)
                        ctx = gam_hat
                        calibrated = True
                    else:
                        gam_eff = gam_hat
                        ctx = gam_hat
                        calibrated = False
                    est_gammas[s : s + B] = gam_eff.squeeze(-1).cpu().numpy()

                if variant == "no_transverse":
                    model_obj.transverse_enabled = False
                elif variant == "no_deadzone" and model_obj.projector is not None:
                    model_obj.projector.tau_r.fill_(0.0)
                    model_obj.projector.tau_v.fill_(0.0)

                q_c, v_c = q0, v0
                r_feats = [torch.cat([q_c, v_c], dim=-1)]
                for k in range(max_horizon):
                    q_c, v_c, _ = model_obj.step_qv(
                        q_c, v_c, u=ac_t[:, HISTORY - 1 + k], dt=dt_t[:, HISTORY - 1 + k],
                        context=ctx, calibrated=calibrated,
                    )
                    r_feats.append(torch.cat([q_c, v_c], dim=-1))

                # Restore state
                model_obj.transverse_enabled = orig_tr
                if model_obj.projector is not None:
                    model_obj.projector.tau_r.fill_(orig_tau_r)
                    model_obj.projector.tau_v.fill_(orig_tau_v)

            r_feats_np = torch.stack(r_feats, dim=1).cpu().numpy()
            pred_b, nn_dist = readout.predict(r_feats_np)
            pred_phys[s : s + B] = pred_b
            off_manifold_320[s : s + B] = nn_dist[:, -1]

    # Summarize across horizons & damping regimes
    out = {"horizons": {}}
    for h in HORIZONS:
        all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth_phys[:, 1 : h + 1], omega_scale)
        teach_m = physical_and_motion_metrics(teacher_phys[:, 1 : h + 1], truth_phys[:, 1 : h + 1], omega_scale)
        by_b = {}
        for b_val in sorted(set(damping_arr.tolist())):
            m_b = damping_arr == b_val
            by_b[f"{b_val:g}"] = physical_and_motion_metrics(
                pred_phys[m_b, 1 : h + 1], truth_phys[m_b, 1 : h + 1], omega_scale
            )
        # Specifically track weak-damping high-energy band (b=0.05, band=3) where D2-C2 previously struggled!
        weak_hi = (damping_arr == 0.05) & (band_arr == 3)
        weak_hi_m = (
            physical_and_motion_metrics(pred_phys[weak_hi, 1 : h + 1], truth_phys[weak_hi, 1 : h + 1], omega_scale)
            if weak_hi.any() else None
        )
        out["horizons"][str(h)] = {
            "all": all_m,
            "teacher_angle_mae_rad": teach_m["angle_mae_rad"],
            "by_damping": by_b,
            "b005_energy_band3": weak_hi_m,
        }

    # Damping identifiability diagnostics
    b0_mask = damping_arr == 0.0
    b0_median = float(np.median(est_gammas[b0_mask])) if b0_mask.any() else None
    damping_rmse = float(np.sqrt(np.mean((est_gammas - damping_arr) ** 2)))
    corr = (
        float(np.corrcoef(est_gammas, damping_arr)[0, 1])
        if np.std(est_gammas) > 1e-8 and np.std(damping_arr) > 1e-8 else 0.0
    )
    h320_all = out["horizons"]["320"]["all"]
    n_tot = len(rows)
    stop_limit = int(round(0.10 * n_tot))
    out["damping_diagnostics"] = {
        "b0_gamma_median": b0_median,
        "gamma_vs_true_b_rmse": damping_rmse,
        "gamma_vs_true_b_pearson_r": corr,
        "median_by_true_b": {
            f"{b_val:g}": float(np.median(est_gammas[damping_arr == b_val]))
            for b_val in sorted(set(damping_arr.tolist()))
        },
        "knn_nn_dist_320_median": float(np.median(off_manifold_320)),
        "gates": {
            "stop_gate_le_10pct": h320_all["stopped_trajectory_count"] <= stop_limit,
            "zero_damping_gate_le_002": (b0_median <= 0.02) if b0_median is not None else None,
        },
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["staged", "parity_puredamped", "unstaged_all6"], required=True)
    parser.add_argument("--q-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    args.out.mkdir(parents=True, exist_ok=True)

    # Verify dataset SHA-256s
    actual_hashes = {
        "undamped": sha256_file(UNDAMPED_H5),
        "seen": sha256_file(SEEN_H5),
        "val_long": sha256_file(VAL_LONG_H5),
    }
    if (actual_hashes["undamped"] != EXPECTED_HASHES["undamped_full"]
            or actual_hashes["seen"] != EXPECTED_HASHES["seen_full"]
            or actual_hashes["val_long"] != EXPECTED_HASHES["val_long_full"]):
        raise ValueError(f"Dataset SHA-256 mismatch: {actual_hashes}")

    val_rows = load_episode_table(VAL_LONG_H5, "val")  # 384 trajectories x 341 frames
    test_rows = load_episode_table(SEEN_H5, "test")    # 768 trajectories x 341 frames

    summary = {
        "mode": args.mode,
        "q_dim": args.q_dim,
        "seed": args.seed,
        "device": str(device),
        "dataset_sha256": actual_hashes,
        "variants": {},
    }

    if args.mode == "staged":
        undamped_train_rows = load_episode_table(UNDAMPED_H5, "train")
        seen_train_rows = load_episode_table(SEEN_H5, "train")
        mem_undamped = InMemoryEpisodePixels(UNDAMPED_H5, undamped_train_rows, max_frames=81)
        mem_seen = InMemoryEpisodePixels(SEEN_H5, seen_train_rows, max_frames=81)

        # 1. Train OPR-WM (Riemannian + Deadzone Transverse + Riemannian History Port)
        enc_opr, init_opr, pred_opr, info_opr = train_conservative_stage1(
            mem_undamped, q_dim=args.q_dim, metric_enabled=True, seed=args.seed, device=device
        )
        q_seen_opr = encode_all_episodes(enc_opr, mem_seen, device)
        cal_opr = calibrate_2scalar_port(
            pred_opr, init_opr, q_seen_opr, torch.from_numpy(mem_seen.actions), torch.from_numpy(mem_seen.dt),
            device=device, seed=args.seed, deriv_order=4,
        )
        readout_opr, om_scale = fit_knn_readout_from_memory(enc_opr, init_opr, mem_undamped, device)
        summary["opr_train_info"] = {**info_opr, "port_2scalar": cal_opr, "knn_k": readout_opr.k}

        for vname, vcode, d_ord in [
            ("OPR_Conservative", "conservative_no_port", 4),
            ("OPR_NoTransverse_ZeroShot", "no_transverse", 4),
            ("OPR_NoDeadzone_ZeroShot", "no_deadzone", 4),
            ("OPR_Deadzone_Deg2_ZeroShot", "zeroshot", 2),
            ("OPR_Deadzone_ZeroShot", "zeroshot", 4),
            ("OPR_Deadzone_Calibrated", "calibrated", 4),
        ]:
            summary["variants"][vname] = {
                "val_384": evaluate_long_cohort(VAL_LONG_H5, val_rows, enc_opr, init_opr, pred_opr, readout_opr, om_scale, device, variant=vcode, deriv_order=d_ord),
                "test_768": evaluate_long_cohort(SEEN_H5, test_rows, enc_opr, init_opr, pred_opr, readout_opr, om_scale, device, variant=vcode, deriv_order=d_ord),
            }

        # 2. Train matched Euclidean Separable Control (M=I, no Riemannian metric, no transverse port)
        enc_sep, init_sep, pred_sep, info_sep = train_conservative_stage1(
            mem_undamped, q_dim=args.q_dim, metric_enabled=False, seed=args.seed, device=device
        )
        pred_sep.transverse_enabled = False
        q_seen_sep = encode_all_episodes(enc_sep, mem_seen, device)
        cal_sep = calibrate_2scalar_port(
            pred_sep, init_sep, q_seen_sep, torch.from_numpy(mem_seen.actions), torch.from_numpy(mem_seen.dt),
            device=device, seed=args.seed, deriv_order=2,
        )
        readout_sep, _ = fit_knn_readout_from_memory(enc_sep, init_sep, mem_undamped, device)
        summary["sep_train_info"] = {**info_sep, "port_2scalar": cal_sep, "knn_k": readout_sep.k}
        for vname, vcode in [("SepH_Conservative", "conservative_no_port"), ("SepH_EuclidPort_ZeroShot", "zeroshot"), ("SepH_EuclidPort_Calibrated", "calibrated")]:
            summary["variants"][vname] = {
                "val_384": evaluate_long_cohort(VAL_LONG_H5, val_rows, enc_sep, init_sep, pred_sep, readout_sep, om_scale, device, variant=vcode, deriv_order=2),
                "test_768": evaluate_long_cohort(SEEN_H5, test_rows, enc_sep, init_sep, pred_sep, readout_sep, om_scale, device, variant=vcode, deriv_order=2),
            }

    else:
        min_b = 0.0 if args.mode == "parity_puredamped" else -1.0
        train_rows = load_episode_table(SEEN_H5, "train", min_b=min_b)
        if args.mode == "parity_puredamped" and any(r["damping"] <= 0.0 for r in train_rows):
            raise RuntimeError("b=0 leaked into parity_puredamped training set!")
        mem_train = InMemoryEpisodePixels(SEEN_H5, train_rows, max_frames=81)

        enc, init_mod, pred_opr, free_mlp, info = train_parity_dissipative_direct(
            mem_train, q_dim=args.q_dim, seed=args.seed, device=device
        )
        readout, om_scale = fit_knn_readout_from_memory(enc, init_mod, mem_train, device)
        summary["train_info"] = {
            **info,
            "n_train_episodes": len(train_rows),
            "train_damping_regimes": sorted(set(r["damping"] for r in train_rows)),
            "knn_k": readout.k,
        }
        for vname, mod, vcode in [
            ("FreeMLP_Direct", free_mlp, "mlp"),
            ("OPR_Parity_ZeroShot", pred_opr, "zeroshot"),
            ("OPR_Parity_Calibrated", pred_opr, "calibrated"),
        ]:
            summary["variants"][vname] = {
                "val_384": evaluate_long_cohort(VAL_LONG_H5, val_rows, enc, init_mod, mod, readout, om_scale, device, variant=vcode, deriv_order=4),
                "test_768": evaluate_long_cohort(SEEN_H5, test_rows, enc, init_mod, mod, readout, om_scale, device, variant=vcode, deriv_order=4),
            }

    out_json = args.out / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()

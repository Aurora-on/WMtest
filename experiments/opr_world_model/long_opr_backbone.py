"""Shared Official-Backbone 32D OPR Visual World Model, Atomic Checkpointing & K0 Evaluator.

Aligns 100% with `official_comparison_launch_20261108T092500Z`:
  - Pinned upstream `ConvEncoder(embed_dim=192)` + `MLP(192, 2048, 32, BatchNorm1d)`
    with per-raw-time BatchNorm during training and frozen running stats in eval
  - `history_initializer` (`p_causal_last` + zero-init 21-frame MLP correction)
  - Joint `[q, p_ref]` `SIGReg(knots=17, num_proj=1024, weight=0.25)`
  - Normalized `OPRPredictor(latent_dim=32, v_hidden=512, m_hidden=256, rank=8)`
    with internal `COORD_SCALE = 3.5` so Tanh MLPs stay unsaturated and Picard contraction rho < 0.08
  - Atomic checkpoint save & seamless Slurm preemption/restart resume
  - Matched K0 `KNNReadout` (`FIT_GROUPS=288`, `SELECTION_SEED=5705`) + 320-step 4-cohort evaluation
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

from dpbench import models as pinned  # noqa: E402
from dpbench.comparison_models import build_comparison_model  # noqa: E402
pinned._builders()
from lehami.derivative import p_interp_series  # noqa: E402
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)
from server_dpbench_suite import (  # noqa: E402
    SEEN_H5,
    UNDAMPED_H5,
    VAL_LONG_H5,
    load_episode_table,
    physical_and_motion_metrics,
    sha256_file,
    targets_to_physics,
)

SINGLE_H5 = SSD / "staged_damping_d2_launch_20261106T064931Z/run/data_single/damping.h5"
HISTORY = 21
TARGET_TAIL = 2
DT_SEC = 0.1
COORD_SCALE = 3.5
HORIZONS = (32, 80, 160, 320)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save_torch(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def lr_factor(step: int, total_steps: int, warmup_steps: int = 500, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


class OfficialConvOPR32D(nn.Module):
    """Exact visual frontend of LeHamiComparison paired with 32D OPRPredictor."""

    def __init__(
        self,
        latent_dim: int = 32,
        embed_dim: int = 192,
        proj_hidden: int = 2048,
        init_hidden: int = 128,
        v_hidden: int = 512,
        m_hidden: int = 256,
        rank: int = 8,
        damping_mode: str = "scalar_exp",
        metric_enabled: bool = True,
        transverse_enabled: bool = True,
        coord_scale: float = COORD_SCALE,
    ):
        super().__init__()
        base_lehami = build_comparison_model({"kind": "lehami"}, device="cpu")
        self.latent_dim = latent_dim
        self.coord_scale = float(coord_scale)
        self.encoder = base_lehami.model.encoder
        self.projector = base_lehami.model.projector
        self.sigreg = base_lehami.sigreg
        self.history_initializer = base_lehami.history_initializer

        self.opr = OPRPredictor(
            latent_dim=latent_dim,
            action_dim=1,
            v_hidden=v_hidden,
            m_hidden=m_hidden,
            rank=rank,
            dt=1.0,
            p_scale=1.6,
            n_fp_iters=3,
            metric_enabled=metric_enabled,
            transverse_enabled=transverse_enabled,
            kappa=0.0,
            beta_perp=0.0,
            bottleneck_dim=16,
            damping_mode=damping_mode,
        )
        if self.opr.metric is not None:
            self.opr.metric.max_beta = 0.22

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: [B, T, 3, 64, 64] float in [0, 1]. Matches LeHamiComparison._encode."""
        B, T = pixels.shape[:2]
        normed = pixels.float().mul(2.0).sub(1.0)
        if self.training:
            return torch.stack(
                [self.projector(self.encoder(normed[:, i])) for i in range(T)],
                dim=1,
            )
        enc = self.encoder(normed.reshape(B * T, 3, 64, 64))
        return self.projector(enc).reshape(B, T, self.latent_dim)

    def initial_qp(self, z_history: torch.Tensor, past_actions: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        from lehami.derivative import p_causal_last
        B = z_history.shape[0]
        if past_actions is None:
            past_actions = z_history.new_zeros((B, HISTORY - 1, 1))
        corr = self.history_initializer(
            torch.cat([z_history.flatten(1), past_actions.to(z_history).flatten(1)], dim=-1)
        )
        p0 = p_causal_last(z_history[:, -4:], 1.0) + corr
        return z_history[:, -1], p0

    def estimate_damping_ledger(
        self,
        z_history: torch.Tensor,
        deriv_order: int = 4,
        cond_max: float = 30.0,
        force_2param: bool = False,
        return_info: bool = False,
    ):
        """Return M1 3-parameter ledger (gamma_frame_raw, lam, gamma_se[, info]).
        NOTE: gamma_frame_raw is unclamped; clamp to >= 0 only at the dissipation port.
        """
        B, T = z_history.shape[:2]
        qn_hist = z_history / self.coord_scale
        dt_ones = z_history.new_ones((B, T - 1, 1))
        return estimate_riemannian_history_damping(
            self.opr,
            qn_hist,
            dt_ones,
            deriv_order=deriv_order,
            cond_max=cond_max,
            force_2param=force_2param,
            return_info=return_info,
        )

    def estimate_gamma_frame(self, z_history: torch.Tensor, deriv_order: int = 4) -> torch.Tensor:
        """Return unclamped frame-clock damping rate gamma_frame = 0.1 * gamma_sec."""
        gam_frame, _, _ = self.estimate_damping_ledger(z_history, deriv_order=deriv_order)
        return gam_frame

    def rollout_from_qp(
        self,
        q0: torch.Tensor,
        p0: torch.Tensor,
        horizon: int,
        actions: torch.Tensor | None = None,
        gam_frame: torch.Tensor | None = None,
        calibrated: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out `horizon` frame steps (returning [B, horizon, d] predictions)."""
        B = q0.shape[0]
        s = self.coord_scale
        qc, vc = q0 / s, p0 / s
        if gam_frame is None:
            gam_frame = q0.new_zeros((B, 1))
        qs, ps = [], []
        for k in range(horizon):
            uk = actions[:, k] if actions is not None else None
            qc, vc, _ = self.opr.step_qv(qc, vc, u=uk, dt=1.0, context=gam_frame, calibrated=calibrated)
            qs.append(qc * s)
            ps.append(vc * s)
        return torch.stack(qs, dim=1), torch.stack(ps, dim=1)


class InMemoryEpisodeSampler:
    """Loads compact HDF5 split (~240 MB uint8) into host RAM once for zero-I/O GPU training."""

    def __init__(self, h5_path: Path, split: str, max_frames: int = 81, only_positive_damping: bool = False):
        rows = load_episode_table(h5_path, split)
        if only_positive_damping:
            rows = [r for r in rows if r["damping"] > 0.0]
        self.rows = rows
        N = len(rows)
        self.pixels = np.empty((N, max_frames, 64, 64, 3), dtype=np.uint8)
        self.states = np.empty((N, max_frames, 2), dtype=np.float64)
        self.damping = np.array([r["damping"] for r in rows], dtype=np.float64)
        self.energy_band = np.array([r["energy_band"] for r in rows], dtype=np.int64)
        with h5py.File(h5_path, "r") as f:
            px_ds, st_ds = f["pixels"], f["state"]
            for i, r in enumerate(rows):
                off = r["offset"]
                self.pixels[i] = px_ds[off : off + max_frames]
                self.states[i] = st_ds[off : off + max_frames]

    def sample_batch(self, rng: np.random.Generator, batch_size: int, total_frames: int, device: torch.device) -> torch.Tensor:
        max_start = self.pixels.shape[1] - total_frames
        ep_i = rng.integers(0, len(self.rows), size=batch_size)
        s_i = rng.integers(0, max_start + 1, size=batch_size) if max_start > 0 else np.zeros(batch_size, dtype=np.int64)
        arr = np.stack([self.pixels[e, s : s + total_frames] for e, s in zip(ep_i, s_i)], axis=0)
        return torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)


@torch.no_grad()
def encode_split_pixels(model: OfficialConvOPR32D, pixels_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Encode (N, T, 64, 64, 3) uint8 -> (N, T, d) float32 on CPU."""
    was_training = model.training
    model.eval()
    N, T = pixels_u8.shape[:2]
    out = torch.empty((N, T, model.latent_dim), dtype=torch.float32)
    for s in range(0, N, 32):
        chunk = torch.from_numpy(pixels_u8[s : s + 32]).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
        out[s : s + len(chunk)] = model.encode_pixels(chunk).cpu()
    model.train(was_training)
    return out


class MatchedK0Readout:
    """Matched K0 kNN readout selecting k in {1, 3, 5, 11, 25} on held-out train groups."""

    def __init__(self, features: np.ndarray, states: np.ndarray, seed: int = 5705):
        # features: (N, M, 64), states: (N, M, 2) [theta, omega]
        N = len(features)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(N)
        n_fit = min(288, max(int(0.8 * N), 1))
        fit_ids = perm[:n_fit]
        val_ids = perm[n_fit:] if n_fit < N else perm[: min(64, N)]

        X_fit = features[fit_ids].reshape(-1, features.shape[-1]).astype(np.float64)
        st_fit = states[fit_ids].reshape(-1, 2).astype(np.float64)
        Y_fit = np.stack([np.sin(st_fit[:, 0]), np.cos(st_fit[:, 0]), st_fit[:, 1]], axis=-1)

        self.x_mean = X_fit.mean(axis=0)
        self.x_scale = np.maximum(X_fit.std(axis=0), 1e-6)
        self.tree = cKDTree((X_fit - self.x_mean) / self.x_scale)
        self.y = Y_fit

        X_val = features[val_ids].reshape(-1, features.shape[-1]).astype(np.float64)
        st_val = states[val_ids].reshape(-1, 2).astype(np.float64)
        best_k, best_score = 11, float("inf")
        for k in (1, 3, 5, 11, 25):
            if k > len(X_fit):
                continue
            dist, ids = self.tree.query((X_val - self.x_mean) / self.x_scale, k=k, workers=4)
            if k == 1:
                ids = ids[:, None]
            pred_ph = targets_to_physics(self.y[ids].mean(1))
            ang = np.mean(np.abs(np.arctan2(np.sin(pred_ph[:, 0] - st_val[:, 0]), np.cos(pred_ph[:, 0] - st_val[:, 0]))))
            om = np.sqrt(np.mean((pred_ph[:, 1] - st_val[:, 1]) ** 2))
            score = ang + 0.1 * om
            if score < best_score:
                best_score, best_k = score, k
        self.k = best_k

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = features.reshape(-1, features.shape[-1]).astype(np.float64)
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
def fit_readout_from_sampler(model: OfficialConvOPR32D, sampler: InMemoryEpisodeSampler, device: torch.device) -> MatchedK0Readout:
    model.eval()
    z_all = encode_split_pixels(model, sampler.pixels, device)  # (N, 81, 32)
    # Extract causal 21-frame features at multiple anchors (t = 20, 35, 50, 65, 80) for dense phase coverage
    anchors = [20, 35, 50, 65, 80]
    feats, sts = [], []
    for a in anchors:
        if a >= z_all.shape[1]:
            continue
        zh = z_all[:, a - HISTORY + 1 : a + 1].to(device)
        q0, p0 = model.initial_qp(zh)
        feats.append(torch.cat([q0, p0], dim=-1).cpu().numpy())
        sts.append(sampler.states[:, a])
    return MatchedK0Readout(np.stack(feats, axis=1), np.stack(sts, axis=1))


def fit_tangent_projector_core(
    qf: torch.Tensor,
    vf: torch.Tensor,
    latent_dim: int,
    hidden_dim: int,
    bottleneck_dim: int,
    device: torch.device,
    seed: int,
    steps: int = 3500,
    w_jac: float = 0.003,
    n_jac_probes: int = 4,
    clean_recon_weight: float = 0.5,
    r_quantile: float = 0.99,
    v_quantile: float = 0.99,
    safety_mult: float = 1.25,
) -> tuple[DenoisingManifoldProjector, dict[str, float]]:
    """Shared self-supervised tangent projector trainer (default w_jac=0.003)."""
    seed_all(seed + 700)
    proj = DenoisingManifoldProjector(
        latent_dim=latent_dim, hidden_dim=hidden_dim, bottleneck_dim=bottleneck_dim
    ).to(device)
    q_std = qf.std(0, keepdim=True).clamp_min(1e-4)
    q_var_scalar = float(qf.var().clamp_min(1e-8).item())

    opt = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    rng = np.random.default_rng(seed + 701)
    for _ in range(steps):
        idx = rng.integers(0, len(qf), size=256)
        qb, vb = qf[idx], vf[idx]
        sig = torch.empty((256, 1), device=device).uniform_(0.02, 0.25) * q_std
        _, vp, _ = proj.jr_jvp_and_vjp(qb, vb)
        loss_recon = (
            (proj(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
            + float(clean_recon_weight) * (proj(qb) - qb).pow(2).mean()
        ) / q_var_scalar
        loss_vel = 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
        loss = loss_recon + loss_vel
        if w_jac > 0.0:
            # C1b: Hutchinson Jacobian Frobenius norm penalty E[||DA(q) eps||^2] via jr_jvp_and_vjp
            jac_acc = qb.new_zeros(())
            for _ in range(n_jac_probes):
                eps = torch.randn_like(qb)
                _, vp_e, _ = proj.jr_jvp_and_vjp(qb, eps)
                da_e = eps - vp_e
                jac_acc = jac_acc + da_e.pow(2).sum(dim=-1).mean()
            loss = loss + float(w_jac) * (jac_acc / float(n_jac_probes))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()

    proj.eval()
    sub = rng.choice(len(qf), size=min(16000, len(qf)), replace=False)
    cal = proj.calibrate_deadzone(
        qf[sub], vf[sub], r_quantile=r_quantile, v_quantile=v_quantile, safety_mult=safety_mult
    )
    return proj, cal


def fit_deadzone_projector(
    model: OfficialConvOPR32D,
    z_clean: torch.Tensor,
    device: torch.device,
    seed: int,
    steps: int = 3500,
    w_jac: float = 0.003,
    clean_recon_weight: float = 0.5,
) -> dict[str, float]:
    """Fit tangent-consistent DenoisingManifoldProjector on normalized training encodings."""
    qn = (z_clean / model.coord_scale).to(device)
    dt_ones = torch.ones((len(qn), qn.shape[1] - 1, 1), device=device)
    vn_mid = centered_velocity_5pt(qn, dt_ones, order=4)
    qn_mid = qn[:, 2:-2, :]
    qf = qn_mid.reshape(-1, model.latent_dim)
    vf = vn_mid.reshape(-1, model.latent_dim)

    proj, cal = fit_tangent_projector_core(
        qf=qf,
        vf=vf,
        latent_dim=model.latent_dim,
        hidden_dim=224,
        bottleneck_dim=16,
        device=device,
        seed=seed,
        steps=steps,
        w_jac=w_jac,
        clean_recon_weight=clean_recon_weight,
    )
    model.opr.projector = proj
    for p in model.opr.projector.parameters():
        p.requires_grad_(False)
    return cal


@torch.no_grad()
def evaluate_four_cohorts(
    model: OfficialConvOPR32D,
    readout: MatchedK0Readout,
    omega_scale: float,
    cohorts: dict[str, InMemoryEpisodeSampler],
    device: torch.device,
    use_damping: bool = True,
    calibrated: bool = False,
) -> dict[str, Any]:
    model.eval()
    opr64 = copy.deepcopy(model.opr).double().eval()
    s_coord = float(model.coord_scale)
    out = {}
    for cname, samp in cohorts.items():
        z_full = encode_split_pixels(model, samp.pixels, device)  # (N, 341, 32)
        N = len(samp.rows)
        H_max = 320
        truth = samp.states[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
        zh = z_full[:, :HISTORY].to(device)
        q0, p0 = model.initial_qp(zh)
        if use_damping and model.opr.damping_mode == "scalar_exp":
            gam_frame = model.estimate_gamma_frame(zh, deriv_order=4)
            gam_port = gam_frame.clamp_min(0.0)
            gam_eff = F.relu(model.opr.gamma_scale * gam_port + model.opr.gamma_bias) if calibrated else gam_port
            gam_sec_np = (gam_eff / DT_SEC).squeeze(-1).cpu().numpy()
        else:
            gam_frame = q0.new_zeros((N, 1))
            gam_sec_np = np.zeros(N, dtype=np.float64)

        qc = (q0 / s_coord).double()
        vc = (p0 / s_coord).double()
        gf64 = gam_frame.double()
        qs_list, ps_list = [], []
        for _ in range(H_max):
            qc, vc, _ = opr64.step_qv(qc, vc, dt=1.0, context=gf64, calibrated=calibrated)
            qs_list.append((qc * s_coord).float())
            ps_list.append((vc * s_coord).float())
        qs = torch.stack(qs_list, dim=1)
        ps = torch.stack(ps_list, dim=1)

        nonfinite_mask = (~torch.isfinite(qs).all(dim=-1)) | (~torch.isfinite(ps).all(dim=-1))
        nonfinite_step_events = int(nonfinite_mask.sum().item())
        nonfinite_trajectory_count = int(nonfinite_mask.any(dim=-1).sum().item())
        norm_gt_1e5_mask = (qs.double().norm(dim=-1) / s_coord) > 1e5

        init_feat = torch.cat([q0, p0], dim=-1).unsqueeze(1)
        roll_feat = torch.cat([qs, ps], dim=-1)
        feats_np = torch.cat([init_feat, roll_feat], dim=1).cpu().numpy()

        pred_phys, nn_dist = readout.predict(feats_np)
        res = {"horizons": {}}
        d_arr = samp.damping
        b_arr = samp.energy_band
        for h in HORIZONS:
            if h > truth.shape[1] - 1:
                continue
            all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)
            by_b = {
                f"{bv:g}": physical_and_motion_metrics(pred_phys[d_arr == bv, 1 : h + 1], truth[d_arr == bv, 1 : h + 1], omega_scale)
                for bv in sorted(set(d_arr.tolist()))
            }
            weak_hi = (d_arr == 0.05) & (b_arr == 3)
            res["horizons"][str(h)] = {
                "all": all_m,
                "by_damping": by_b,
                "b005_energy_band3": physical_and_motion_metrics(pred_phys[weak_hi, 1 : h + 1], truth[weak_hi, 1 : h + 1], omega_scale) if weak_hi.any() else None,
            }
        b0_mask = d_arr == 0.0
        nn_end_finite = nn_dist[np.isfinite(nn_dist[:, -1]), -1]
        res["damping_diagnostics"] = {
            "b0_gamma_median": float(np.median(gam_sec_np[b0_mask])) if b0_mask.any() else None,
            "gamma_vs_true_b_rmse": float(np.sqrt(np.mean((gam_sec_np - d_arr) ** 2))),
            "median_by_true_b": {f"{bv:g}": float(np.median(gam_sec_np[d_arr == bv])) for bv in sorted(set(d_arr.tolist()))},
            "knn_selected_k": int(readout.k),
            "knn_nn_dist_end_median": float(np.median(nn_end_finite)) if len(nn_end_finite) > 0 else None,
            "nonfinite_step_events": nonfinite_step_events,
            "nonfinite_trajectory_count": nonfinite_trajectory_count,
            "norm_gt_1e5_step_events": int(norm_gt_1e5_mask.sum().item()),
            "norm_gt_1e5_trajectory_count": int(norm_gt_1e5_mask.any(dim=-1).sum().item()),
        }
        out[cname] = res
    return out

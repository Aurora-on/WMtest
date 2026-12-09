"""Priority-1 Zero-Retraining Diagnostics & Reviewer Ablations on L1 (3 Seeds) + Official 20k Baselines.

Runs three strictly zero-retraining inference experiments on ladhpc L40 GPU:
  Block A — Context Window Frame-Length Sensitivity (K in {4, 5, 6, 7, 9, 11, 13, 15, 17, 21} frames):
      Evaluates how zero-shot damping estimation RMSE and 32-second (H=320) rollout accuracy
      scale from 0.15*T0 (4 frames = 0.3s) up to 1.0*T0 (21 frames = 2.0s), all anchored at t=20.
  Block B — Unlearned / Simple Damping Estimation Baselines (across LeWM-64D, LeHami-32D, and OPR-32D):
      1. PCA1_PeakLogDec       (classical peak-to-peak logarithmic decrement on PCA-1)
      2. PCA1_HilbertEnv       (analytic-signal Hilbert envelope log-linear decay on PCA-1)
      3. PCA2_PhaseEllipse     (unlearned 2D linear-oscillator phase-ellipse energy ratio on PCA-1 + v_PCA1)
      4. EuclidSpeed_Decay     (full-latent rolling RMS Euclidean speed log-linear decay)
      5. OPR_EuclidMetricAbl   (OPR V(q) + flat isotropic 1/2 c ||v||^2, ablating Riemannian metric G(q))
      6. LeHami_LearnedH_Ratio (LeHami 20k learned separable H directional power ratio)
      7. OPR_Riemannian_Ratio  (Ours: 4th-order Riemannian energy-loss ratio, 3 seeds)
      Reports both 6-regime damping estimation metrics AND 32s Test-Multi/Single/A rollout MAE.
  Block C — Test-A (Undamped 320-step) Error Root-Cause Decomposition across 3 Seeds:
      Decomposes Test-A / Test-Multi error across Stage1_PureRiem (pre-Stage2), Final_NoTransverse,
      WideDeadzone (2x, 4x tau), Default (1x tau), and Secular-R2 noise-floor gating, plus horizon-by-horizon
      (H=32, 80, 160, 320) comparison against official LeWM-20k & LeHami-20k and physical amplitude vs phase error split.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import hilbert
import torch
import torch.nn as nn
import torch.nn.functional as F

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

from dpbench.comparison_models import build_comparison_model  # noqa: E402
from long_opr_backbone import (  # noqa: E402
    DT_SEC,
    HISTORY,
    HORIZONS,
    SEEN_H5,
    SINGLE_H5,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    MatchedK0Readout,
    OfficialConvOPR32D,
    atomic_save_json,
    encode_split_pixels,
    fit_readout_from_sampler,
    physical_and_motion_metrics,
)
from lehami.derivative import p_causal_last  # noqa: E402
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)
from server_20k_matched_32d import FrozenNPZReadout, estimate_lehami_own_history_damping  # noqa: E402

L1_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
LEHAMI_CKPT = SSD / "official_comparison_launch_20261108T092500Z/runs/lehami/lehami_seed0/a/segments/0001/last.pt"
LEHAMI_READOUT = SSD / "official_comparison_launch_20261108T092500Z/runs/lehami/lehami_seed0/a/evaluation/readout.npz"
LEWM_CKPT = SSD / "official_comparison_launch_20261108T092500Z/runs/lewm/lewm_seed0/a/segments/0001/last.pt"
LEWM_READOUT = SSD / "official_comparison_launch_20261108T092500Z/runs/lewm/lewm_seed0/a/evaluation/readout.npz"
OUT_DIR = SSD / "opr_wm_20261202/results/p1_diagnostics"


def mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}


def damping_eval_dict(b_hat_sec: np.ndarray, b_true: np.ndarray, extra: dict | None = None) -> dict[str, Any]:
    b_hat = np.asarray(b_hat_sec, dtype=np.float64)
    b_tr = np.asarray(b_true, dtype=np.float64)
    b0_mask = b_tr == 0.0
    pos_mask = b_tr > 0.0
    out = {
        "rmse_all": float(np.sqrt(np.mean((b_hat - b_tr) ** 2))),
        "mae_all": float(np.mean(np.abs(b_hat - b_tr))),
        "rel_mae_pos": float(np.mean(np.abs(b_hat[pos_mask] - b_tr[pos_mask]) / b_tr[pos_mask])) if pos_mask.any() else None,
        "b0_median": float(np.median(b_hat[b0_mask])) if b0_mask.any() else None,
        "b0_p90": float(np.percentile(b_hat[b0_mask], 90)) if b0_mask.any() else None,
        "median_by_true_b": {
            f"{bv:g}": float(np.median(b_hat[b_tr == bv])) for bv in sorted(set(b_tr.tolist()))
        },
    }
    if extra:
        out.update(extra)
    return out


def load_l1_final_model(seed: int, device: torch.device) -> tuple[OfficialConvOPR32D, dict]:
    ck = torch.load(L1_DIR / f"seed_{seed}/final_model.pt", map_location="cpu", weights_only=False)
    model = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    # Stage 2 replaced projector with hidden_dim=224 and set kappa=0.05, beta_perp=0.18, n_fp_iters=3
    model.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    model.load_state_dict(ck["model"], strict=True)
    model.opr.kappa = 0.05
    model.opr.beta_perp = 0.18
    model.opr.n_fp_iters = 3
    model.to(device).eval()
    return model, ck


def load_l1_stage1_model(seed: int, device: torch.device) -> OfficialConvOPR32D:
    ck = torch.load(L1_DIR / f"seed_{seed}/stage1_latest.pt", map_location="cpu", weights_only=False)
    model = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    model.load_state_dict(ck["model"], strict=True)
    model.opr.kappa = 0.0
    model.opr.beta_perp = 0.0
    model.opr.n_fp_iters = 3
    model.to(device).eval()
    return model


@torch.no_grad()
def estimate_opr_variable_window(
    model: OfficialConvOPR32D,
    z_sub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate (gamma_frame, r2_secular) on a trailing window z_sub of length K >= 4."""
    B, K, d = z_sub.shape
    qn = z_sub / model.coord_scale
    if K >= 6:
        dt_ones = qn.new_ones((B, K - 1, 1))
        v_mid = centered_velocity_5pt(qn, dt_ones, order=4)  # (B, K-4, d)
        q_mid = qn[:, 2:-2, :]
    elif K >= 4:
        # 3-point central difference for short windows K in {4, 5} -> M = K - 2 >= 2 points
        v_mid = 0.5 * (qn[:, 2:, :] - qn[:, :-2, :])
        q_mid = qn[:, 1:-1, :]
    else:
        raise ValueError(f"Need K >= 4, got K={K}")

    M = q_mid.shape[1]
    u_mid = q_mid.new_zeros((B * M, model.opr.action_dim))
    qf = q_mid.reshape(B * M, d)
    vf = v_mid.reshape(B * M, d)
    wf = model.opr.v_to_w(qf, vf)
    w_norm2 = wf.pow(2).sum(dim=-1).reshape(B, M)
    v_pot = model.opr.V_net(torch.cat([qf, model.opr.act_emb(u_mid)], dim=-1)).reshape(B, M)
    energy = 0.5 * w_norm2 + v_pot

    inc = 0.5 * (w_norm2[:, :-1] + w_norm2[:, 1:])
    work = torch.cat([inc.new_zeros(B, 1), inc.cumsum(dim=1)], dim=1)
    wc = work - work.mean(dim=1, keepdim=True)
    ec = energy - energy.mean(dim=1, keepdim=True)
    cov = (wc * ec).sum(dim=1, keepdim=True)
    var_w = wc.pow(2).sum(dim=1, keepdim=True)
    var_e = ec.pow(2).sum(dim=1, keepdim=True)
    tot_w = work[:, -1:]
    active = (tot_w > 1e-6) & (var_w > 1e-12)
    gam_frame = torch.where(active, (-cov / var_w.clamp_min(1e-30)).clamp_min(0.0), torch.zeros_like(tot_w))
    r2 = torch.where(
        active & (var_e > 1e-12),
        ((-cov).clamp_min(0.0).pow(2) / (var_w * var_e).clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(tot_w),
    )
    return gam_frame, r2


@torch.no_grad()
def rollout_and_score_cohort(
    model: OfficialConvOPR32D,
    readout: MatchedK0Readout,
    omega_scale: float,
    z_hist21: torch.Tensor,
    truth_states: np.ndarray,
    d_arr: np.ndarray,
    b_arr: np.ndarray,
    q0: torch.Tensor,
    p0: torch.Tensor,
    gam_frame: torch.Tensor,
    calibrated: bool = False,
    tau_mult: float = 1.0,
    disable_transverse: bool = False,
    horizons: tuple[int, ...] = (32, 80, 160, 320),
    compute_phase_amp_split: bool = False,
) -> dict[str, Any]:
    opr64 = copy.deepcopy(model.opr).double().eval()
    if disable_transverse:
        opr64.kappa = 0.0
        opr64.beta_perp = 0.0
    elif opr64.projector is not None and tau_mult != 1.0:
        opr64.projector.tau_r.mul_(float(tau_mult))
        opr64.projector.tau_v.mul_(float(tau_mult))

    s_coord = float(model.coord_scale)
    H_max = max(horizons)
    qc = (q0 / s_coord).double()
    vc = (p0 / s_coord).double()
    gf64 = gam_frame.double()

    qs_list, ps_list = [], []
    diss_perp_total = torch.zeros(len(q0), dtype=torch.float64, device=q0.device)
    for _ in range(H_max):
        qn, vn, diag = opr64.step_qv(qc, vc, dt=1.0, context=gf64, calibrated=calibrated)
        bad = (~torch.isfinite(qn).all(-1)) | (~torch.isfinite(vn).all(-1)) | (qn.norm(dim=-1) > 1e5)
        if bad.any():
            qs_sub, vs_sub = qc[bad], vc[bad]
            gf_sub = gf64[bad]
            for _ in range(4):
                qs_sub, vs_sub, _ = opr64.step_qv(qs_sub, vs_sub, dt=0.25, context=gf_sub, calibrated=calibrated)
            still_bad = (~torch.isfinite(qs_sub).all(-1)) | (~torch.isfinite(vs_sub).all(-1)) | (qs_sub.norm(dim=-1) > 1e12)
            if still_bad.any():
                qs_sub = torch.where(still_bad.unsqueeze(-1), qc[bad], qs_sub)
                vs_sub = torch.where(still_bad.unsqueeze(-1), torch.zeros_like(vc[bad]), vs_sub)
            qn = qn.clone(); vn = vn.clone()
            qn[bad] = qs_sub; vn[bad] = vs_sub
        diss_perp_total += diag["diss_perp"]
        qc, vc = qn, vn
        qs_list.append((qc * s_coord).float())
        ps_list.append((vc * s_coord).float())

    qs = torch.stack(qs_list, dim=1)
    ps = torch.stack(ps_list, dim=1)
    init_feat = torch.cat([q0, p0], dim=-1).unsqueeze(1)
    roll_feat = torch.cat([qs, ps], dim=-1)
    feats_np = np.nan_to_num(torch.cat([init_feat, roll_feat], dim=1).cpu().numpy(), nan=0.0, posinf=1e6, neginf=-1e6)
    pred_phys, nn_dist = readout.predict(feats_np)

    gam_eff = F.relu(model.opr.gamma_scale * gam_frame + model.opr.gamma_bias) if calibrated else gam_frame
    gam_sec_np = (gam_eff / DT_SEC).squeeze(-1).cpu().numpy()

    res: dict[str, Any] = {"horizons": {}}
    for h in horizons:
        all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth_states[:, 1 : h + 1], omega_scale)
        by_b = {
            f"{bv:g}": physical_and_motion_metrics(pred_phys[d_arr == bv, 1 : h + 1], truth_states[d_arr == bv, 1 : h + 1], omega_scale)
            for bv in sorted(set(d_arr.tolist()))
        }
        res["horizons"][str(h)] = {"all": all_m, "by_damping": by_b}

    res["damping_diagnostics"] = damping_eval_dict(
        gam_sec_np,
        d_arr,
        extra={
            "mean_cum_diss_perp": float(diss_perp_total.mean().item()),
            "frac_trajs_touched_tube": float((diss_perp_total > 1e-10).float().mean().item()),
            "knn_nn_dist_end_median": float(np.nanmedian(nn_dist[:, -1])),
        },
    )

    if compute_phase_amp_split:
        # Decompose Test-A 320-step error into amplitude envelope ratio vs phase-shift error!
        # True mechanical energy per unit mass (g/L = 9.81): E = 9.81*(1 - cos(theta)) + 0.5*omega^2
        g_l = 9.81
        th_pr, om_pr = pred_phys[:, 1 : H_max + 1, 0], pred_phys[:, 1 : H_max + 1, 1]
        th_tr, om_tr = truth_states[:, 1 : H_max + 1, 0], truth_states[:, 1 : H_max + 1, 1]
        E_pr = g_l * (1.0 - np.cos(th_pr)) + 0.5 * (om_pr ** 2)
        E_tr = g_l * (1.0 - np.cos(th_tr)) + 0.5 * (om_tr ** 2)
        late_E_ratio = float(np.median((E_pr[:, -40:].mean(1) + 1e-8) / (E_tr[:, -40:].mean(1) + 1e-8)))
        late_amp_ratio = float(np.median((np.max(np.abs(th_pr[:, -40:]), axis=1) + 1e-6) / (np.max(np.abs(th_tr[:, -40:]), axis=1) + 1e-6)))
        # Best time-lag alignment in [-12, +12] frames on last 80 steps (measures pure phase/period drift!)
        aligned_late_maes = []
        raw_late_maes = []
        for i in range(len(th_tr)):
            raw_d = th_pr[i, -80:] - th_tr[i, -80:]
            raw_late_maes.append(float(np.mean(np.abs(np.arctan2(np.sin(raw_d), np.cos(raw_d))))))
            best = raw_late_maes[-1]
            for lag in range(-12, 13):
                s_pr = np.clip(np.arange(240, 320) + lag, 0, H_max - 1)
                d_lag = th_pr[i, s_pr] - th_tr[i, 240:320]
                m_lag = float(np.mean(np.abs(np.arctan2(np.sin(d_lag), np.cos(d_lag)))))
                if m_lag < best:
                    best = m_lag
            aligned_late_maes.append(best)
        res["phase_amp_decomposition"] = {
            "late_40step_energy_ratio_median": late_E_ratio,
            "late_40step_angle_amp_ratio_median": late_amp_ratio,
            "late_80step_raw_angle_mae": float(np.mean(raw_late_maes)),
            "late_80step_phase_aligned_angle_mae": float(np.mean(aligned_late_maes)),
            "phase_drift_share_of_late_error": float(1.0 - np.mean(aligned_late_maes) / max(np.mean(raw_late_maes), 1e-8)),
        }
    return res


# ── Simple Unlearned Damping Baselines (Fitted Strictly on Undamped Train PCA) ─

def fit_unlearned_pca_stats(z_und_tr: np.ndarray, dt_sec: float = 0.1) -> dict[str, np.ndarray]:
    """Fit mean, PCA-1 axis, and 1D harmonic variance ratio strictly on undamped train latents (N, T, d)."""
    # Compute 5-pt 4th-order velocity in physical seconds on undamped train
    qt = torch.from_numpy(z_und_tr).double()
    dts = torch.full((qt.shape[0], qt.shape[1] - 1, 1), dt_sec, dtype=torch.float64)
    vt = centered_velocity_5pt(qt, dts, order=4).numpy()  # (N, T-4, d)
    qm = z_und_tr[:, 2:-2, :].astype(np.float64)

    q_flat = qm.reshape(-1, qm.shape[-1])
    v_flat = vt.reshape(-1, vt.shape[-1])
    mean_q = q_flat.mean(axis=0, keepdims=True)
    qc = q_flat - mean_q
    _, _, vh = np.linalg.svd(qc, full_matrices=False)
    u1 = vh[0]  # (d,) 1st principal axis

    z1_tr = qc @ u1
    v1_tr = v_flat @ u1
    var_z1 = float(np.var(z1_tr)) + 1e-8
    var_v1 = float(np.var(v1_tr)) + 1e-8
    var_v_full = float(np.mean(np.sum(v_flat ** 2, axis=-1))) + 1e-8
    return {
        "mean_q": mean_q.squeeze(0),
        "u1": u1,
        "var_z1": var_z1,
        "var_v1": var_v1,
        "var_v_full": var_v_full,
    }


def compute_simple_damping_baselines(z_hist21: np.ndarray, pca_stats: dict, dt_sec: float = 0.1) -> dict[str, tuple[np.ndarray, dict]]:
    """Compute 4 zero-learning damping estimators on 21-frame latent histories (N, 21, d)."""
    N, T, d = z_hist21.shape
    mean_q = pca_stats["mean_q"]
    u1 = pca_stats["u1"]
    var_z1 = pca_stats["var_z1"]
    var_v1 = pca_stats["var_v1"]

    z1 = (z_hist21.astype(np.float64) - mean_q[None, None, :]) @ u1  # (N, 21)

    # 1. PCA1_PeakLogDec: classical peak-to-peak logarithmic decrement on |z1(t)|
    b_peak = np.zeros(N, dtype=np.float64)
    less_than_2_peaks = 0
    for i in range(N):
        sig = np.abs(z1[i])
        # Local maxima of |z1(t)| (half-cycle extrema of z1(t))
        peaks = [t for t in range(1, T - 1) if sig[t] > sig[t - 1] and sig[t] >= sig[t + 1] and sig[t] > 1e-4]
        if len(peaks) >= 2:
            t1, t2 = peaks[0], peaks[-1]
            if t2 > t1 and sig[t1] > sig[t2] > 1e-6:
                # Amplitude decays as exp(-b/2 * t) => b = 2/(dt*(t2-t1)) * ln(A1/A2)
                b_peak[i] = max(0.0, 2.0 * math.log(sig[t1] / sig[t2]) / ((t2 - t1) * dt_sec))
        else:
            less_than_2_peaks += 1

    # 2. PCA1_HilbertEnv: Hilbert analytic envelope log-linear regression on interior frames [3:-3]
    analytic = hilbert(z1, axis=1)
    env = np.abs(analytic)[:, 3:-3]  # (N, 15) trim Hilbert boundary edge ringing
    t_env = np.arange(env.shape[1], dtype=np.float64) * dt_sec
    tc = t_env - t_env.mean()
    log_env = np.log(np.maximum(env, 1e-6))
    slope_env = ((log_env - log_env.mean(1, keepdims=True)) * tc[None, :]).sum(1) / (tc ** 2).sum()
    b_hilbert = np.maximum(0.0, -2.0 * slope_env)

    # 3. PCA2_PhaseEllipse: Unlearned 1D harmonic oscillator energy ratio in (z1, v1)
    qt = torch.from_numpy(z_hist21).double()
    dts = torch.full((N, T - 1, 1), dt_sec, dtype=torch.float64)
    vt = centered_velocity_5pt(qt, dts, order=4).numpy()  # (N, 17, d)
    z1_m = z1[:, 2:-2]  # (N, 17)
    v1_m = vt @ u1  # (N, 17)
    K_lin = 0.5 * (v1_m ** 2) / var_v1
    V_lin = 0.5 * (z1_m ** 2) / var_z1
    E_lin = K_lin + V_lin  # (N, 17)
    two_K = 2.0 * K_lin
    inc = 0.5 * (two_K[:, :-1] + two_K[:, 1:]) * dt_sec
    work = np.concatenate([np.zeros((N, 1)), np.cumsum(inc, axis=1)], axis=1)
    wc = work - work.mean(1, keepdims=True)
    ec = E_lin - E_lin.mean(1, keepdims=True)
    cov = (wc * ec).sum(1)
    var_w = (wc ** 2).sum(1)
    b_ellipse = np.where((work[:, -1] > 1e-6) & (var_w > 1e-12), np.maximum(0.0, -cov / np.maximum(var_w, 1e-30)), 0.0)

    # 4. EuclidSpeed_Decay: Rolling 9-frame (~half-period 0.9s) RMS Euclidean latent speed log-linear slope
    speed_sq = np.sum(vt ** 2, axis=-1)  # (N, 17)
    # 9-point moving average of ||v||^2 over 17 velocity points -> 9 window values (0.8s span)
    win = 9
    cs = np.concatenate([np.zeros((N, 1)), np.cumsum(speed_sq, axis=1)], axis=1)
    rms_v2 = (cs[:, win:] - cs[:, :-win]) / float(win)  # (N, 9) ~ proportional to exp(-b * t)
    t_v = np.arange(rms_v2.shape[1], dtype=np.float64) * dt_sec
    tvc = t_v - t_v.mean()
    log_v2 = np.log(np.maximum(rms_v2, 1e-8))
    slope_v2 = ((log_v2 - log_v2.mean(1, keepdims=True)) * tvc[None, :]).sum(1) / (tvc ** 2).sum()
    b_speed = np.maximum(0.0, -slope_v2)

    return {
        "PCA1_PeakLogDec": (b_peak, {"frac_fewer_than_2_peaks": float(less_than_2_peaks / max(1, N))}),
        "PCA1_HilbertEnv": (b_hilbert, {}),
        "PCA2_PhaseEllipse": (b_ellipse, {}),
        "EuclidSpeed_RMSDecay": (b_speed, {}),
    }


@torch.no_grad()
def compute_opr_euclid_metric_ablation(
    model: OfficialConvOPR32D,
    z_und_tr: torch.Tensor,
    z_hist21: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Ablate Riemannian metric G(q) inside OPR energy ratio: keep learned V(q) but use isotropic 1/2 c ||v||^2."""
    # Calibrate isotropic constant c > 0 strictly on undamped train so Var(1/2 c ||v||^2) == Var(V(q))!
    qn_tr = (z_und_tr / model.coord_scale).to(device)
    dt_tr = torch.ones((len(qn_tr), qn_tr.shape[1] - 1, 1), device=device)
    v_tr = centered_velocity_5pt(qn_tr, dt_tr, order=4)
    qm_tr = qn_tr[:, 2:-2, :]
    B_tr, M_tr, d = qm_tr.shape
    u_zero_tr = qm_tr.new_zeros((B_tr * M_tr, 1))
    V_tr = model.opr.V_net(torch.cat([qm_tr.reshape(-1, d), model.opr.act_emb(u_zero_tr)], dim=-1)).reshape(B_tr, M_tr)
    v2_tr = 0.5 * v_tr.pow(2).sum(dim=-1)
    # Within-episode fluctuations: dV + c * d(1/2 ||v||^2) = 0 on undamped trajectories => OLS c = -Cov(V, v2)/Var(v2)
    Vc = V_tr - V_tr.mean(dim=1, keepdim=True)
    Kc = v2_tr - v2_tr.mean(dim=1, keepdim=True)
    c_iso = float((-(Vc * Kc).sum() / Kc.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-4).item())

    qn = (z_hist21.to(device) / model.coord_scale)
    B, T, _ = qn.shape
    dt_ones = torch.ones((B, T - 1, 1), device=device)
    vm = centered_velocity_5pt(qn, dt_ones, order=4)
    qm = qn[:, 2:-2, :]
    M = qm.shape[1]
    u_zero = qm.new_zeros((B * M, 1))
    Vp = model.opr.V_net(torch.cat([qm.reshape(-1, d), model.opr.act_emb(u_zero)], dim=-1)).reshape(B, M)
    two_K = c_iso * vm.pow(2).sum(dim=-1)
    E = 0.5 * two_K + Vp
    inc = 0.5 * (two_K[:, :-1] + two_K[:, 1:])
    work = torch.cat([inc.new_zeros(B, 1), inc.cumsum(dim=1)], dim=1)
    wc = work - work.mean(1, keepdim=True)
    ec = E - E.mean(1, keepdim=True)
    cov = (wc * ec).sum(1)
    var_w = wc.pow(2).sum(1)
    gam_frame = torch.where((work[:, -1] > 1e-6) & (var_w > 1e-12), (-cov / var_w.clamp_min(1e-30)).clamp_min(0.0), torch.zeros_like(cov))
    return (gam_frame / DT_SEC).cpu().numpy()


@torch.no_grad()
def evaluate_official_baselines_horizons(
    cohorts: dict[str, InMemoryEpisodeSampler],
    omega_scale: float,
    device: torch.device,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate official 20k LeWM & LeHami across H=(32, 80, 160, 320) AND return their encoded latents for Block B."""
    out = {}
    latents = {}

    for label, ck_path, ro_path in [
        ("LeHami_20k_Official", LEHAMI_CKPT, LEHAMI_READOUT),
        ("LeWM_20k_Official", LEWM_CKPT, LEWM_READOUT),
    ]:
        saved = torch.load(ck_path, map_location="cpu", weights_only=False)
        mod = build_comparison_model(saved["model_config"], device=device)
        mod.load_state_dict(saved["state_dict"], strict=True)
        mod.eval()
        ro = FrozenNPZReadout(ro_path)

        # Encode undamped train & test_multi_768 for Block B PCA baselines
        lat_pack = {}
        for k_name, samp in [("und_train", cohorts["und_train"]), ("test_multi_768", cohorts["test_multi_768"])]:
            N, T = samp.pixels.shape[:2]
            zs = []
            for s in range(0, N, 32):
                px = torch.from_numpy(samp.pixels[s : s + 32]).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
                zs.append(mod._encode(px).cpu().numpy())
            lat_pack[k_name] = np.concatenate(zs, axis=0)
        if label == "LeHami_20k_Official":
            zh_t = torch.from_numpy(lat_pack["test_multi_768"][:, :HISTORY]).float().to(device)
            gam_lh, _ = estimate_lehami_own_history_damping(mod, zh_t)
            lat_pack["lehami_own_H_b_hat"] = gam_lh.squeeze(-1).cpu().numpy()
        latents[label] = lat_pack

        # Rollout evaluation on Test-A, Test-Single, Test-Multi across H=(32, 80, 160, 320)
        out[label] = {}
        for cname in ("test_a_128", "test_single_128", "test_multi_768"):
            samp = cohorts[cname]
            N = len(samp.rows)
            H_max = 320
            truth = samp.states[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
            feats_chunks = []
            for s in range(0, N, 32):
                hist_px = torch.from_numpy(samp.pixels[s : s + 32, :HISTORY]).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
                fut_act = torch.zeros((len(hist_px), H_max, 1), device=device)
                past_act = torch.zeros((len(hist_px), HISTORY - 1, 1), device=device)
                feats_chunks.append(mod.rollout_features(hist_px, fut_act, past_act).cpu().numpy())
            feats_np = np.concatenate(feats_chunks, axis=0)
            pred_phys, _ = ro.predict(feats_np)
            h_dict = {}
            for h in HORIZONS:
                h_dict[str(h)] = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)
            # Also phase/amplitude split on Test-A!
            extra = {}
            if cname == "test_a_128":
                th_pr, om_pr = pred_phys[:, 1 : H_max + 1, 0], pred_phys[:, 1 : H_max + 1, 1]
                th_tr, om_tr = truth[:, 1 : H_max + 1, 0], truth[:, 1 : H_max + 1, 1]
                E_pr = 9.81 * (1.0 - np.cos(th_pr)) + 0.5 * (om_pr ** 2)
                E_tr = 9.81 * (1.0 - np.cos(th_tr)) + 0.5 * (om_tr ** 2)
                aligned_late = []
                raw_late = []
                for i in range(len(th_tr)):
                    rd = th_pr[i, -80:] - th_tr[i, -80:]
                    raw_late.append(float(np.mean(np.abs(np.arctan2(np.sin(rd), np.cos(rd))))))
                    best = raw_late[-1]
                    for lag in range(-12, 13):
                        s_pr = np.clip(np.arange(240, 320) + lag, 0, H_max - 1)
                        dl = th_pr[i, s_pr] - th_tr[i, 240:320]
                        ml = float(np.mean(np.abs(np.arctan2(np.sin(dl), np.cos(dl)))))
                        if ml < best:
                            best = ml
                    aligned_late.append(best)
                extra["phase_amp_decomposition"] = {
                    "late_40step_energy_ratio_median": float(np.median((E_pr[:, -40:].mean(1) + 1e-8) / (E_tr[:, -40:].mean(1) + 1e-8))),
                    "late_80step_raw_angle_mae": float(np.mean(raw_late)),
                    "late_80step_phase_aligned_angle_mae": float(np.mean(aligned_late)),
                    "phase_drift_share_of_late_error": float(1.0 - np.mean(aligned_late) / max(np.mean(raw_late), 1e-8)),
                }
            out[label][cname] = {"horizons": h_dict, **extra}
    return out, latents


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P1] Running Priority-1 zero-retraining diagnostics on device={device}", flush=True)

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    cohorts = {
        "und_train": und_tr,
        "test_a_128": InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=341),
        "test_single_128": InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=341),
        "test_multi_768": InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=341),
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341),
    }

    print("[P1] Step 1/4: Evaluating official 20k LeWM & LeHami horizons + extracting latents...", flush=True)
    official_horizons, baseline_latents = evaluate_official_baselines_horizons(cohorts, omega_scale, device)

    # Evaluate Simple Unlearned Baselines on LeWM-64D & LeHami-32D latent spaces
    simple_baselines_other_spaces = {}
    d_multi = cohorts["test_multi_768"].damping
    for b_label, pack in baseline_latents.items():
        pca_st = fit_unlearned_pca_stats(pack["und_train"], dt_sec=DT_SEC)
        sb = compute_simple_damping_baselines(pack["test_multi_768"][:, :HISTORY], pca_st, dt_sec=DT_SEC)
        simple_baselines_other_spaces[b_label] = {
            m_name: damping_eval_dict(b_hat, d_multi, extra=meta)
            for m_name, (b_hat, meta) in sb.items()
        }
        if "lehami_own_H_b_hat" in pack:
            simple_baselines_other_spaces[b_label]["LeHami_LearnedH_PowerRatio"] = damping_eval_dict(
                pack["lehami_own_H_b_hat"], d_multi
            )
    print(f"[P1] Completed baseline latent simple estimators ({time.time()-t0:.1f}s)", flush=True)

    # Now iterate over all 3 L1 seeds {0, 1, 2}
    K_LIST = [4, 5, 6, 7, 9, 11, 13, 15, 17, 21]
    block_a_per_seed: dict[str, Any] = {}
    block_b_per_seed: dict[str, Any] = {}
    block_c_per_seed: dict[str, Any] = {}

    for seed in (0, 1, 2):
        ts = time.time()
        print(f"\n[P1][seed={seed}] Loading final_model.pt & stage1_latest.pt...", flush=True)
        model_final, ck_meta = load_l1_final_model(seed, device)
        model_s1 = load_l1_stage1_model(seed, device)
        readout_final = fit_readout_from_sampler(model_final, und_tr, device)
        readout_s1 = fit_readout_from_sampler(model_s1, und_tr, device)

        z_und_final = encode_split_pixels(model_final, und_tr.pixels, device)
        if model_final.opr.projector is not None:
            qn_cal = (z_und_final / model_final.coord_scale).to(device)
            dt_ones = torch.ones((len(qn_cal), qn_cal.shape[1] - 1, 1), device=device)
            vn_cal = centered_velocity_5pt(qn_cal, dt_ones, order=4).reshape(-1, model_final.latent_dim)
            qf_cal = qn_cal[:, 2:-2, :].reshape(-1, model_final.latent_dim)
            sub_cal = np.random.default_rng(seed + 701).choice(len(qf_cal), size=min(16000, len(qf_cal)), replace=False)
            model_final.opr.projector.calibrate_deadzone(qf_cal[sub_cal], vn_cal[sub_cal], r_quantile=0.99, v_quantile=0.99, safety_mult=1.25)
        encoded_final = {
            cname: encode_split_pixels(model_final, cohorts[cname].pixels[:, :HISTORY], device)
            for cname in ("test_a_128", "test_single_128", "test_multi_768")
        }
        encoded_s1 = {
            cname: encode_split_pixels(model_s1, cohorts[cname].pixels[:, :HISTORY], device)
            for cname in ("test_a_128", "test_single_128", "test_multi_768")
        }

        # ── BLOCK A: Frame-Length Sensitivity K in {4, 5, 6, 7, 9, 11, 13, 15, 17, 21} ──
        ba_seed = {}
        zh_multi = encoded_final["test_multi_768"].to(device)
        zh_single = encoded_final["test_single_128"].to(device)
        zh_a = encoded_final["test_a_128"].to(device)

        # Note: check norm of history_initializer correction vs 4-frame p_causal_last
        q0_full21, p0_full21 = model_final.initial_qp(zh_multi)
        p0_sg4 = p_causal_last(zh_multi[:, -4:], 1.0)
        init_corr_rel = float(((p0_full21 - p0_sg4).norm(dim=-1) / p0_sg4.norm(dim=-1).clamp_min(1e-6)).median().item())

        for K in K_LIST:
            z_sub_m = zh_multi[:, HISTORY - K : HISTORY]
            z_sub_s = zh_single[:, HISTORY - K : HISTORY]
            z_sub_a = zh_a[:, HISTORY - K : HISTORY]

            # Strict K-frame causal state initialization (uses ONLY last 4 frames of z_sub!)
            q0_m, p0_m = z_sub_m[:, -1], p_causal_last(z_sub_m[:, -4:], 1.0)
            q0_s, p0_s = z_sub_s[:, -1], p_causal_last(z_sub_s[:, -4:], 1.0)
            q0_a, p0_a = z_sub_a[:, -1], p_causal_last(z_sub_a[:, -4:], 1.0)

            gf_m, r2_m = estimate_opr_variable_window(model_final, z_sub_m)
            gf_s, _ = estimate_opr_variable_window(model_final, z_sub_s)
            gf_a, _ = estimate_opr_variable_window(model_final, z_sub_a)

            res_m = rollout_and_score_cohort(
                model_final, readout_final, omega_scale, zh_multi,
                cohorts["test_multi_768"].states[:, HISTORY - 1 : HISTORY - 1 + 321],
                cohorts["test_multi_768"].damping, cohorts["test_multi_768"].energy_band,
                q0_m, p0_m, gf_m, horizons=(32, 320),
            )
            res_s = rollout_and_score_cohort(
                model_final, readout_final, omega_scale, zh_single,
                cohorts["test_single_128"].states[:, HISTORY - 1 : HISTORY - 1 + 321],
                cohorts["test_single_128"].damping, cohorts["test_single_128"].energy_band,
                q0_s, p0_s, gf_s, horizons=(32, 320),
            )
            res_a = rollout_and_score_cohort(
                model_final, readout_final, omega_scale, zh_a,
                cohorts["test_a_128"].states[:, HISTORY - 1 : HISTORY - 1 + 321],
                cohorts["test_a_128"].damping, cohorts["test_a_128"].energy_band,
                q0_a, p0_a, gf_a, horizons=(32, 320),
            )
            ba_seed[f"K_{K}"] = {
                "K_frames": K,
                "window_sec": round((K - 1) * DT_SEC, 2),
                "init_corr_rel_median_at_21": init_corr_rel,
                "damping_multi_768": res_m["damping_diagnostics"],
                "test_multi_320": res_m["horizons"]["320"]["all"],
                "test_single_320": res_s["horizons"]["320"]["all"],
                "test_a_320": res_a["horizons"]["320"]["all"],
            }
            print(
                f"[P1][seed={seed}][Block-A K={K:2d} ({(K-1)*0.1:.1f}s)] "
                f"b_RMSE={res_m['damping_diagnostics']['rmse_all']:.4f} | "
                f"Multi={res_m['horizons']['320']['all']['angle_mae_rad']:.4f}({res_m['horizons']['320']['all']['stopped_trajectory_count']}) | "
                f"Single={res_s['horizons']['320']['all']['angle_mae_rad']:.4f}",
                flush=True,
            )
        block_a_per_seed[f"seed_{seed}"] = ba_seed

        # ── BLOCK B: Simple Unlearned Damping Baselines in OPR Latent Space + Downstream Rollout ──
        pca_opr = fit_unlearned_pca_stats(z_und_final.numpy(), dt_sec=DT_SEC)
        sb_multi = compute_simple_damping_baselines(encoded_final["test_multi_768"].numpy(), pca_opr, dt_sec=DT_SEC)
        b_euc_metric = compute_opr_euclid_metric_ablation(model_final, z_und_final, encoded_final["test_multi_768"], device)
        gf_ours_m, r2_ours_m = estimate_opr_variable_window(model_final, zh_multi)
        b_ours_m = (gf_ours_m / DT_SEC).squeeze(-1).cpu().numpy()

        candidates_b = {
            "PCA1_PeakLogDec": sb_multi["PCA1_PeakLogDec"],
            "PCA1_HilbertEnv": sb_multi["PCA1_HilbertEnv"],
            "PCA2_PhaseEllipse": sb_multi["PCA2_PhaseEllipse"],
            "EuclidSpeed_RMSDecay": sb_multi["EuclidSpeed_RMSDecay"],
            "OPR_EuclidMetricAblation": (b_euc_metric, {}),
            "Ours_OPR_RiemannianRatio": (b_ours_m, {}),
        }
        bb_seed = {}
        q0_m21, p0_m21 = model_final.initial_qp(zh_multi)
        for est_name, (b_hat_arr, meta) in candidates_b.items():
            gf_cand = torch.from_numpy(b_hat_arr * DT_SEC).float().to(device).unsqueeze(-1)
            roll_m = rollout_and_score_cohort(
                model_final, readout_final, omega_scale, zh_multi,
                cohorts["test_multi_768"].states[:, HISTORY - 1 : HISTORY - 1 + 321],
                cohorts["test_multi_768"].damping, cohorts["test_multi_768"].energy_band,
                q0_m21, p0_m21, gf_cand, horizons=(32, 320),
            )
            bb_seed[est_name] = {
                "damping": damping_eval_dict(b_hat_arr, d_multi, extra=meta),
                "rollout_multi_320": roll_m["horizons"]["320"]["all"],
                "rollout_multi_by_b_320": {
                    k: v["angle_mae_rad"] for k, v in roll_m["horizons"]["320"]["by_damping"].items()
                },
            }
            print(
                f"[P1][seed={seed}][Block-B {est_name:24s}] "
                f"b_RMSE={bb_seed[est_name]['damping']['rmse_all']:.4f} "
                f"(b0_med={bb_seed[est_name]['damping']['b0_median']:.4f}, b1_med={bb_seed[est_name]['damping']['median_by_true_b']['1']:.4f}) | "
                f"Multi320={roll_m['horizons']['320']['all']['angle_mae_rad']:.4f}({roll_m['horizons']['320']['all']['stopped_trajectory_count']})",
                flush=True,
            )
        block_b_per_seed[f"seed_{seed}"] = bb_seed

        # ── BLOCK C: Test-A Root-Cause Decomposition & Zero-Retraining Adjustments ──
        bc_seed = {}
        q0_a21, p0_a21 = model_final.initial_qp(zh_a)
        q0_s21, p0_s21 = model_final.initial_qp(zh_single)
        gf_ours_a, r2_ours_a = estimate_opr_variable_window(model_final, zh_a)
        gf_ours_s, r2_ours_s = estimate_opr_variable_window(model_final, zh_single)

        zh_a_s1 = encoded_s1["test_a_128"].to(device)
        zh_m_s1 = encoded_s1["test_multi_768"].to(device)
        q0_a_s1, p0_a_s1 = model_s1.initial_qp(zh_a_s1)
        q0_m_s1, p0_m_s1 = model_s1.initial_qp(zh_m_s1)
        gf_s1_a, _ = estimate_opr_variable_window(model_s1, zh_a_s1)
        gf_s1_m, _ = estimate_opr_variable_window(model_s1, zh_m_s1)

        # Secular R^2 noise-floor gate: suppress micro-damping noise when secular R^2 < 0.35 or b_hat < 0.015 s^-1
        gf_gated_a = torch.where((r2_ours_a >= 0.35) & ((gf_ours_a / DT_SEC) >= 0.015), gf_ours_a, torch.zeros_like(gf_ours_a))
        gf_gated_m = torch.where((r2_ours_m >= 0.35) & ((gf_ours_m / DT_SEC) >= 0.015), gf_ours_m, torch.zeros_like(gf_ours_m))

        diag_arms = [
            ("Stage1_PureRiem_Conservative", model_s1, readout_s1, zh_a_s1, q0_a_s1, p0_a_s1, torch.zeros_like(gf_s1_a), zh_m_s1, q0_m_s1, p0_m_s1, torch.zeros_like(gf_s1_m), 1.0, True),
            ("Stage1_PureRiem_ZeroShot", model_s1, readout_s1, zh_a_s1, q0_a_s1, p0_a_s1, gf_s1_a, zh_m_s1, q0_m_s1, p0_m_s1, gf_s1_m, 1.0, True),
            ("Final_NoTransverse_Conservative", model_final, readout_final, zh_a, q0_a21, p0_a21, torch.zeros_like(gf_ours_a), zh_multi, q0_m21, p0_m21, torch.zeros_like(gf_ours_m), 1.0, True),
            ("Final_NoTransverse_ZeroShot", model_final, readout_final, zh_a, q0_a21, p0_a21, gf_ours_a, zh_multi, q0_m21, p0_m21, gf_ours_m, 1.0, True),
            ("Final_WideDeadzone_3x_ZeroShot", model_final, readout_final, zh_a, q0_a21, p0_a21, gf_ours_a, zh_multi, q0_m21, p0_m21, gf_ours_m, 3.0, False),
            ("Final_WideDeadzone_2x_ZeroShot", model_final, readout_final, zh_a, q0_a21, p0_a21, gf_ours_a, zh_multi, q0_m21, p0_m21, gf_ours_m, 2.0, False),
            ("Final_Default1x_Conservative", model_final, readout_final, zh_a, q0_a21, p0_a21, torch.zeros_like(gf_ours_a), zh_multi, q0_m21, p0_m21, torch.zeros_like(gf_ours_m), 1.0, False),
            ("Final_Default1x_ZeroShot", model_final, readout_final, zh_a, q0_a21, p0_a21, gf_ours_a, zh_multi, q0_m21, p0_m21, gf_ours_m, 1.0, False),
            ("Final_SecularGated_Wide2x_ZeroShot", model_final, readout_final, zh_a, q0_a21, p0_a21, gf_gated_a, zh_multi, q0_m21, p0_m21, gf_gated_m, 2.0, False),
        ]

        for arm_name, mod_use, ro_use, z_a_u, qa_u, pa_u, gfa_u, z_m_u, qm_u, pm_u, gfm_u, t_mult, dis_tr in diag_arms:
            ra = rollout_and_score_cohort(
                mod_use, ro_use, omega_scale, z_a_u,
                cohorts["test_a_128"].states[:, HISTORY - 1 : HISTORY - 1 + 321],
                cohorts["test_a_128"].damping, cohorts["test_a_128"].energy_band,
                qa_u, pa_u, gfa_u, tau_mult=t_mult, disable_transverse=dis_tr,
                horizons=(32, 80, 160, 320), compute_phase_amp_split=True,
            )
            rm = rollout_and_score_cohort(
                mod_use, ro_use, omega_scale, z_m_u,
                cohorts["test_multi_768"].states[:, HISTORY - 1 : HISTORY - 1 + 321],
                cohorts["test_multi_768"].damping, cohorts["test_multi_768"].energy_band,
                qm_u, pm_u, gfm_u, tau_mult=t_mult, disable_transverse=dis_tr,
                horizons=(32, 80, 160, 320),
            )
            bc_seed[arm_name] = {
                "test_a_horizons": {h: ra["horizons"][h]["all"] for h in ("32", "80", "160", "320")},
                "test_a_damping_and_tube": ra["damping_diagnostics"],
                "test_a_phase_amp_split": ra["phase_amp_decomposition"],
                "test_multi_320": rm["horizons"]["320"]["all"],
                "test_multi_damping": rm["damping_diagnostics"],
            }
            print(
                f"[P1][seed={seed}][Block-C {arm_name:34s}] "
                f"Test-A H32={ra['horizons']['32']['all']['angle_mae_rad']:.4f} H160={ra['horizons']['160']['all']['angle_mae_rad']:.4f} "
                f"H320={ra['horizons']['320']['all']['angle_mae_rad']:.4f}({ra['horizons']['320']['all']['stopped_trajectory_count']}) "
                f"[E_rat={ra['phase_amp_decomposition']['late_40step_energy_ratio_median']:.3f}, "
                f"phase_share={ra['phase_amp_decomposition']['phase_drift_share_of_late_error']:.2%}, "
                f"tube_touch={ra['damping_diagnostics']['frac_trajs_touched_tube']:.2%}] | "
                f"Multi320={rm['horizons']['320']['all']['angle_mae_rad']:.4f}({rm['horizons']['320']['all']['stopped_trajectory_count']})",
                flush=True,
            )
        block_c_per_seed[f"seed_{seed}"] = bc_seed
        print(f"[P1][seed={seed}] Completed in {time.time()-ts:.1f}s", flush=True)

    # ── Aggregate 3-Seed Mean ± Std Summaries ─────────────────────────────────
    agg_a = {}
    for K in K_LIST:
        kk = f"K_{K}"
        agg_a[kk] = {
            "K_frames": K,
            "window_sec": round((K - 1) * DT_SEC, 2),
            "b_rmse_all": mean_std([block_a_per_seed[f"seed_{s}"][kk]["damping_multi_768"]["rmse_all"] for s in (0, 1, 2)]),
            "b0_median": mean_std([block_a_per_seed[f"seed_{s}"][kk]["damping_multi_768"]["b0_median"] for s in (0, 1, 2)]),
            "b005_median": mean_std([block_a_per_seed[f"seed_{s}"][kk]["damping_multi_768"]["median_by_true_b"]["0.05"] for s in (0, 1, 2)]),
            "b02_median": mean_std([block_a_per_seed[f"seed_{s}"][kk]["damping_multi_768"]["median_by_true_b"]["0.2"] for s in (0, 1, 2)]),
            "b1_median": mean_std([block_a_per_seed[f"seed_{s}"][kk]["damping_multi_768"]["median_by_true_b"]["1"] for s in (0, 1, 2)]),
            "test_multi_320_mae": mean_std([block_a_per_seed[f"seed_{s}"][kk]["test_multi_320"]["angle_mae_rad"] for s in (0, 1, 2)]),
            "test_multi_320_stops": mean_std([block_a_per_seed[f"seed_{s}"][kk]["test_multi_320"]["stopped_trajectory_count"] for s in (0, 1, 2)]),
            "test_single_320_mae": mean_std([block_a_per_seed[f"seed_{s}"][kk]["test_single_320"]["angle_mae_rad"] for s in (0, 1, 2)]),
            "test_a_320_mae": mean_std([block_a_per_seed[f"seed_{s}"][kk]["test_a_320"]["angle_mae_rad"] for s in (0, 1, 2)]),
        }

    agg_b_opr = {}
    for est_name in block_b_per_seed["seed_0"].keys():
        agg_b_opr[est_name] = {
            "b_rmse_all": mean_std([block_b_per_seed[f"seed_{s}"][est_name]["damping"]["rmse_all"] for s in (0, 1, 2)]),
            "b_mae_all": mean_std([block_b_per_seed[f"seed_{s}"][est_name]["damping"]["mae_all"] for s in (0, 1, 2)]),
            "b0_median": mean_std([block_b_per_seed[f"seed_{s}"][est_name]["damping"]["b0_median"] for s in (0, 1, 2)]),
            "median_by_true_b": {
                bv: mean_std([block_b_per_seed[f"seed_{s}"][est_name]["damping"]["median_by_true_b"][bv] for s in (0, 1, 2)])
                for bv in ("0", "0.05", "0.1", "0.2", "0.5", "1")
            },
            "rollout_multi_320_mae": mean_std([block_b_per_seed[f"seed_{s}"][est_name]["rollout_multi_320"]["angle_mae_rad"] for s in (0, 1, 2)]),
            "rollout_multi_320_stops": mean_std([block_b_per_seed[f"seed_{s}"][est_name]["rollout_multi_320"]["stopped_trajectory_count"] for s in (0, 1, 2)]),
        }

    agg_c = {}
    for arm_name in block_c_per_seed["seed_0"].keys():
        agg_c[arm_name] = {
            "test_a_by_horizon": {
                h: mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_horizons"][h]["angle_mae_rad"] for s in (0, 1, 2)])
                for h in ("32", "80", "160", "320")
            },
            "test_a_320_stops": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_horizons"]["320"]["stopped_trajectory_count"] for s in (0, 1, 2)]),
            "test_a_late_energy_ratio": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_phase_amp_split"]["late_40step_energy_ratio_median"] for s in (0, 1, 2)]),
            "test_a_late_raw_mae": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_phase_amp_split"]["late_80step_raw_angle_mae"] for s in (0, 1, 2)]),
            "test_a_late_phase_aligned_mae": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_phase_amp_split"]["late_80step_phase_aligned_angle_mae"] for s in (0, 1, 2)]),
            "test_a_phase_drift_share": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_phase_amp_split"]["phase_drift_share_of_late_error"] for s in (0, 1, 2)]),
            "test_a_frac_touched_tube": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_a_damping_and_tube"]["frac_trajs_touched_tube"] for s in (0, 1, 2)]),
            "test_multi_320_mae": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_multi_320"]["angle_mae_rad"] for s in (0, 1, 2)]),
            "test_multi_320_stops": mean_std([block_c_per_seed[f"seed_{s}"][arm_name]["test_multi_320"]["stopped_trajectory_count"] for s in (0, 1, 2)]),
        }

    summary = {
        "suite": "P1_zero_retraining_diagnostics_and_ablations",
        "wall_sec": round(time.time() - t0, 2),
        "official_baselines_horizons": official_horizons,
        "block_a_context_frame_sensitivity": {
            "aggregate_3seed": agg_a,
            "per_seed": block_a_per_seed,
        },
        "block_b_simple_damping_baselines": {
            "opr_32d_3seed_aggregate": agg_b_opr,
            "other_20k_latent_spaces": simple_baselines_other_spaces,
            "opr_per_seed": block_b_per_seed,
        },
        "block_c_test_a_root_cause": {
            "aggregate_3seed": agg_c,
            "per_seed": block_c_per_seed,
        },
    }
    out_file = OUT_DIR / "summary.json"
    atomic_save_json(summary, out_file)
    print(f"\n[P1] ALL DIAGNOSTICS COMPLETED in {time.time()-t0:.1f}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()

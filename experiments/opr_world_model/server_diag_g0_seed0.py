"""G0 Zero-Training Diagnostic Script (Seed 0 Only, Undamped Train + Val-Long Only).

Strictly follows `OPR方法构造问题与改进_给执行AI_2026-12-08.md`:
  - ZERO training, ZERO Test-* access, seed 0 existing `final_model.pt` only.
  - Evaluates on `undamped.h5` (train) and `Val-Long` (`b=0` subset for G0 items 1-5,
    plus full `Val-Long` for zero-training M1 3-param ledger & SE-gating verification).

Outputs (stratified by `energy_band` in {0, 1, 2, 3}):
  1. Window energy flatness `std_t[K+V] / mean_t K` across velocity conventions:
       - `sg2_5pt`: 5-pt quadratic LSQ (= `p_interp_series`, training target)
       - `cd2_3pt`: 2nd-order central difference `(q_{t+1} - q_{t-1}) / (2h)` (integrator)
       - `fd4_5pt`: 5-pt 4th-order FD (current estimator)
       - `sg4_7pt`: 7-pt quartic Savitzky-Golay smoothing derivative (M2 noise-fallback check)
  2. M1 3-parameter regression `K_t = c - lam * V_t - gamma * W_t`:
       - `lam` distribution (ideal = 1.0), condition number & 2-param fallback rate
       - Zero-training M1 criterion check on `Val-Long` (all damping regimes):
         b=0 P90 (< 0.02 target), b=1 median (±3% target), vs old 2-param & SE-gated variants
  3. Initial energy error `(H(q0, p0) - mean_t H_t) / mean_t K`:
       - Current black-box `initial_qp` vs M3 candidate (frame-18 centered velocity + 2-step rollout)
  4. New absolute-`v_perp` deadzone gate trigger rate on real encodings (and Val-Long b=0 rollout),
     stratified by energy band.
  5. Deployment fixed-point iteration final residuals for `(dt, n_fp)` in
     {(1.0, 2), (1.0, 3), (0.5, 3), (0.5, 6)}.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

from long_opr_backbone import (  # noqa: E402
    DT_SEC,
    HISTORY,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    encode_split_pixels,
)
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)

L1_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/diag_g0_seed0"


def summary_stats(x: np.ndarray) -> dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"count": 0}
    return {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "rms": float(np.sqrt(np.mean(arr ** 2))),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
    }


def stratify_by_band(values: np.ndarray, bands: np.ndarray) -> dict[str, Any]:
    out = {"all": summary_stats(values)}
    for b in sorted(set(int(v) for v in bands.tolist())):
        out[f"band_{b}"] = summary_stats(values[bands == b])
    return out


def central_velocity_3pt_interior(q_seq: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
    """2nd-order central difference (q_{t+1} - q_{t-1}) / (2*dt) aligned with q_seq[:, 2:-2]."""
    return (q_seq[:, 3:-1] - q_seq[:, 1:-3]) / (2.0 * dt)


def savgol_velocity_7pt_deg4(q_seq: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
    """7-point quartic (4th-order) Savitzky-Golay smoothing first derivative aligned with q_seq[:, 3:-3].
    Exact weights: [22, -67, -58, 0, 58, 67, -22] / 252.
    """
    w = [22.0, -67.0, -58.0, 0.0, 58.0, 67.0, -22.0]
    T = q_seq.shape[1]
    out = torch.zeros_like(q_seq[:, 3 : T - 3])
    for m, wm in enumerate(w):
        if wm != 0.0:
            out = out + (wm / 252.0) * q_seq[:, m : T - 6 + m]
    return out / dt


@torch.no_grad()
def compute_kv_series(model: OfficialConvOPR32D, qn_mid: torch.Tensor, vn_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, M, d = qn_mid.shape
    qf = qn_mid.reshape(B * M, d)
    vf = vn_mid.reshape(B * M, d)
    wf = model.opr.v_to_w(qf, vf)
    K = 0.5 * wf.pow(2).sum(dim=-1).reshape(B, M).double()
    u_zero = qf.new_zeros((B * M, model.opr.action_dim))
    V = model.opr.V_net(torch.cat([qf, model.opr.act_emb(u_zero)], dim=-1)).reshape(B, M).double()
    return K, V


@torch.no_grad()
def diag_item1_flatness(model: OfficialConvOPR32D, z_win: torch.Tensor, bands: np.ndarray) -> dict[str, Any]:
    """Item 1: std_t[K+V] / mean_t K on 21-frame windows under each velocity convention."""
    B, T, _ = z_win.shape
    qn = z_win / model.coord_scale
    dt_ones = qn.new_ones((B, T - 1, 1))

    v_map = {
        "sg2_5pt": (qn[:, 2:-2], centered_velocity_5pt(qn, dt_ones, order=2)),
        "cd2_3pt": (qn[:, 2:-2], central_velocity_3pt_interior(qn, dt=1.0)),
        "fd4_5pt": (qn[:, 2:-2], centered_velocity_5pt(qn, dt_ones, order=4)),
        "sg4_7pt": (qn[:, 3:-3], savgol_velocity_7pt_deg4(qn, dt=1.0)),
    }
    out = {}
    for vname, (qm, vm) in v_map.items():
        K, V = compute_kv_series(model, qm, vm)
        H = K + V
        flatness = (H.std(dim=1, unbiased=False) / K.mean(dim=1).clamp_min(1e-12)).cpu().numpy()
        out[vname] = stratify_by_band(flatness, bands)
    return out


@torch.no_grad()
def diag_item2_ledger_and_m1(
    model: OfficialConvOPR32D,
    z_win: torch.Tensor,
    bands: np.ndarray,
    true_b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Item 2 + M1 zero-training check: lambda distribution, cond, 2p vs 3p vs SE-gated gamma."""
    B, T, _ = z_win.shape
    qn = z_win / model.coord_scale
    dt_ones = qn.new_ones((B, T - 1, 1))

    out: dict[str, Any] = {}
    for vname, v_override, d_order in [
        ("fd4_5pt", None, 4),
        ("sg2_5pt", None, 2),
        ("sg4_7pt", savgol_velocity_7pt_deg4(qn, dt=1.0), 4),
    ]:
        gam3_f, lam3, se3_f, info = estimate_riemannian_history_damping(
            model.opr,
            qn,
            dt_ones,
            deriv_order=d_order,
            cond_max=30.0,
            v_mid_override=v_override,
            return_info=True,
        )
        gam2_f = info["gamma_2p"]
        se2_f = info["gamma_2p_se"]
        r2_2p = info["r2_2p"]

        gam3_sec = (gam3_f / DT_SEC).squeeze(-1).cpu().numpy()
        gam2_sec = (gam2_f / DT_SEC).squeeze(-1).cpu().numpy()
        se3_sec = (se3_f / DT_SEC).squeeze(-1).cpu().numpy()
        lam_np = lam3.squeeze(-1).cpu().numpy()
        cond_np = info["cond"].squeeze(-1).cpu().numpy()
        fb_np = info["fallback_2p"].squeeze(-1).cpu().numpy()

        entry: dict[str, Any] = {
            "lam_by_band": stratify_by_band(lam_np, bands),
            "cond_stats": summary_stats(cond_np),
            "fallback_2p_frac": float(np.mean(fb_np)),
        }

        if true_b is not None:
            by_b = {}
            for bv in sorted(set(float(x) for x in true_b.tolist())):
                m = true_b == bv
                g3 = gam3_sec[m]
                g2 = gam2_sec[m]
                s3 = se3_sec[m]
                g3_clamp = np.maximum(g3, 0.0)
                g2_clamp = np.maximum(g2, 0.0)
                g3_se20 = (gate_damping_by_se(gam3_f[m], se3_f[m], z_thresh=2.0) / DT_SEC).squeeze(-1).cpu().numpy()
                g3_se25 = (gate_damping_by_se(gam3_f[m], se3_f[m], z_thresh=2.5) / DT_SEC).squeeze(-1).cpu().numpy()
                g2_r2 = np.where((r2_2p[m].squeeze(-1).cpu().numpy() >= 0.30) & (g2_clamp >= 0.012), g2_clamp, 0.0)
                by_b[f"{bv:g}"] = {
                    "count": int(m.sum()),
                    "lam_median": float(np.median(lam_np[m])),
                    "ols2_raw_median": float(np.median(g2)),
                    "ols2_clamp_rms": float(np.sqrt(np.mean((g2_clamp - bv) ** 2))),
                    "ols2_clamp_p90": float(np.quantile(g2_clamp, 0.90)),
                    "ols2_r2gate_rms": float(np.sqrt(np.mean((g2_r2 - bv) ** 2))),
                    "ols2_r2gate_nonzero_frac": float(np.mean(g2_r2 > 0.0)),
                    "ols3_raw_median": float(np.median(g3)),
                    "ols3_raw_rms": float(np.sqrt(np.mean((g3 - bv) ** 2))),
                    "ols3_raw_p90": float(np.quantile(g3, 0.90)),
                    "ols3_clamp_rms": float(np.sqrt(np.mean((g3_clamp - bv) ** 2))),
                    "ols3_clamp_p90": float(np.quantile(g3_clamp, 0.90)),
                    "ols3_se_median": float(np.median(s3)),
                    "ols3_se20_median": float(np.median(g3_se20)),
                    "ols3_se20_rms": float(np.sqrt(np.mean((g3_se20 - bv) ** 2))),
                    "ols3_se20_nonzero_frac": float(np.mean(g3_se20 > 0.0)),
                    "ols3_se25_median": float(np.median(g3_se25)),
                    "ols3_se25_rms": float(np.sqrt(np.mean((g3_se25 - bv) ** 2))),
                    "ols3_se25_nonzero_frac": float(np.mean(g3_se25 > 0.0)),
                }
            entry["by_true_b"] = by_b
            entry["all_ols2_clamp_rmse"] = float(np.sqrt(np.mean((np.maximum(gam2_sec, 0.0) - true_b) ** 2)))
            entry["all_ols3_clamp_rmse"] = float(np.sqrt(np.mean((np.maximum(gam3_sec, 0.0) - true_b) ** 2)))
            g3_se20_all = (gate_damping_by_se(gam3_f, se3_f, z_thresh=2.0) / DT_SEC).squeeze(-1).cpu().numpy()
            entry["all_ols3_se20_rmse"] = float(np.sqrt(np.mean((g3_se20_all - true_b) ** 2)))
        else:
            entry["gamma3_sec_by_band"] = stratify_by_band(gam3_sec, bands)
            entry["gamma2_sec_by_band"] = stratify_by_band(gam2_sec, bands)
            entry["se3_sec_by_band"] = stratify_by_band(se3_sec, bands)
        out[vname] = entry
    return out


@torch.no_grad()
def diag_item3_initial_energy_error(model: OfficialConvOPR32D, z_win: torch.Tensor, bands: np.ndarray) -> dict[str, Any]:
    """Item 3: (H(q0, p0) - mean_t H_t) / mean_t K for black-box initial_qp vs centered t=18 start."""
    B, T, _ = z_win.shape
    qn = z_win / model.coord_scale
    dt_ones = qn.new_ones((B, T - 1, 1))

    # Reference 17 interior points under fd4_5pt and sg2_5pt
    v_fd4 = centered_velocity_5pt(qn, dt_ones, order=4)
    v_sg2 = centered_velocity_5pt(qn, dt_ones, order=2)
    K_fd4, V_mid = compute_kv_series(model, qn[:, 2:-2], v_fd4)
    K_sg2, _ = compute_kv_series(model, qn[:, 2:-2], v_sg2)
    H_ref_fd4 = (K_fd4 + V_mid).mean(dim=1)
    K_mean_fd4 = K_fd4.mean(dim=1).clamp_min(1e-12)
    H_ref_sg2 = (K_sg2 + V_mid).mean(dim=1)
    K_mean_sg2 = K_sg2.mean(dim=1).clamp_min(1e-12)

    # 3a. Current black-box initial_qp at frame 20
    q0_bb, p0_bb = model.initial_qp(z_win)
    H0_bb = model.opr.H_cons_from_qv(q0_bb / model.coord_scale, p0_bb / model.coord_scale).double()

    # 3b. M3 candidate: start at frame 18 (index -3, last interior point of 5-pt stencil), roll 2 steps conservatively
    qc18 = qn[:, -3]
    vc18_fd4 = v_fd4[:, -1]
    H18_fd4 = model.opr.H_cons_from_qv(qc18, vc18_fd4).double()
    qc, vc = qc18.clone(), vc18_fd4.clone()
    z_ctx = qc.new_zeros((B, 1))
    for _ in range(2):
        for _ in range(2):
            qc, vc, _ = model.opr.step_qv(qc, vc, dt=0.5, context=z_ctx, calibrated=False)
    H20_m3_fd4 = model.opr.H_cons_from_qv(qc, vc).double()

    # 3c. M3 candidate with sg2_5pt velocity (matching current training convention)
    vc18_sg2 = v_sg2[:, -1]
    qc2, vc2 = qc18.clone(), vc18_sg2.clone()
    for _ in range(2):
        for _ in range(2):
            qc2, vc2, _ = model.opr.step_qv(qc2, vc2, dt=0.5, context=z_ctx, calibrated=False)
    H20_m3_sg2 = model.opr.H_cons_from_qv(qc2, vc2).double()

    def pack_err(H0: torch.Tensor, H_ref: torch.Tensor, K_mean: torch.Tensor) -> dict[str, Any]:
        rel_signed = ((H0 - H_ref) / K_mean).cpu().numpy()
        rel_abs = np.abs(rel_signed)
        return {
            "signed_by_band": stratify_by_band(rel_signed, bands),
            "abs_by_band": stratify_by_band(rel_abs, bands),
        }

    return {
        "blackbox_vs_fd4_ref": pack_err(H0_bb, H_ref_fd4, K_mean_fd4),
        "blackbox_vs_sg2_ref": pack_err(H0_bb, H_ref_sg2, K_mean_sg2),
        "m3_frame18_direct_fd4_vs_fd4_ref": pack_err(H18_fd4, H_ref_fd4, K_mean_fd4),
        "m3_frame18_roll2_fd4_vs_fd4_ref": pack_err(H20_m3_fd4, H_ref_fd4, K_mean_fd4),
        "m3_frame18_roll2_sg2_vs_sg2_ref": pack_err(H20_m3_sg2, H_ref_sg2, K_mean_sg2),
    }


@torch.no_grad()
def diag_item4_gate_triggers(
    model: OfficialConvOPR32D,
    z_seq: torch.Tensor,
    bands: np.ndarray,
    run_rollout: bool = False,
) -> dict[str, Any]:
    """Item 4: New absolute-v_perp deadzone gate trigger rates on real encodings (and optional rollout)."""
    B, T, d = z_seq.shape
    qn = z_seq / model.coord_scale
    dt_ones = qn.new_ones((B, T - 1, 1))
    vm = centered_velocity_5pt(qn, dt_ones, order=4)
    qm = qn[:, 2:-2]
    M = qm.shape[1]

    qf = qm.reshape(B * M, d)
    vf = vm.reshape(B * M, d)
    r_norm, v_perp, _ = model.opr.projector.jr_jvp_and_vjp(qf, vf)
    tr = float(model.opr.projector.tau_r.item())
    tv = float(model.opr.projector.tau_v.item())
    gate = model.opr.projector.deadzone_gate(r_norm, v_perp).reshape(B, M)
    rn = r_norm.reshape(B, M)
    vpn = v_perp.norm(dim=-1).reshape(B, M)

    trig_r = (rn > tr).float().cpu().numpy()
    trig_v = (vpn > tv).float().cpu().numpy()
    trig_any = (gate > 0.0).float().cpu().numpy()
    gate_np = gate.cpu().numpy()

    def band_rates(arr_bm: np.ndarray) -> dict[str, Any]:
        out = {
            "all": {
                "frame_trigger_rate": float(arr_bm.mean()),
                "traj_any_trigger_rate": float((arr_bm.max(axis=1) > 0.0).mean()),
            }
        }
        for b in sorted(set(int(v) for v in bands.tolist())):
            sub = arr_bm[bands == b]
            out[f"band_{b}"] = {
                "frame_trigger_rate": float(sub.mean()),
                "traj_any_trigger_rate": float((sub.max(axis=1) > 0.0).mean()),
            }
        return out

    res: dict[str, Any] = {
        "tau_r": tr,
        "tau_v": tv,
        "real_encoding_gate_any": band_rates(trig_any),
        "real_encoding_gate_r": band_rates(trig_r),
        "real_encoding_gate_v": band_rates(trig_v),
        "real_encoding_gate_mean_val_by_band": stratify_by_band(gate_np.mean(axis=1), bands),
        "real_encoding_v_perp_norm_p95_by_band": stratify_by_band(np.quantile(vpn.cpu().numpy(), 0.95, axis=1), bands),
    }

    if run_rollout:
        opr64 = model.opr.double()
        s = float(model.coord_scale)
        q0, p0 = model.initial_qp(z_seq[:, :HISTORY])
        qc, vc = (q0 / s).double(), (p0 / s).double()
        ctx = qc.new_zeros((B, 1))
        H_roll = 320
        step_trig = np.zeros((B, H_roll), dtype=np.float64)
        diss_tot = torch.zeros(B, dtype=torch.float64, device=qc.device)
        for k in range(H_roll):
            qc, vc, diag = opr64.step_qv(qc, vc, dt=1.0, context=ctx, calibrated=False)
            d_perp = diag["diss_perp"]
            diss_tot += d_perp
            step_trig[:, k] = (diag["gate_perp"] > 0.0).cpu().numpy()
        res["rollout_320_dt1_gate_any"] = band_rates(step_trig)
        res["rollout_320_dt1_cum_diss_perp"] = stratify_by_band(diss_tot.cpu().numpy(), bands)
        model.opr.float()

    return res


@torch.no_grad()
def diag_item5_fp_residuals(model: OfficialConvOPR32D, z_win: torch.Tensor, bands: np.ndarray) -> dict[str, Any]:
    """Item 5: Final fixed-point iteration residual under deployment (dt, n_fp_iters) configs."""
    B, T, d = z_win.shape
    qn = z_win / model.coord_scale
    dt_ones = qn.new_ones((B, T - 1, 1))
    vm = centered_velocity_5pt(qn, dt_ones, order=4)
    # Sample 4 frames per trajectory across the interior for representative states
    idxs = [0, 5, 10, 16]
    q0 = qn[:, 2:-2][:, idxs].reshape(-1, d).double()
    v0 = vm[:, idxs].reshape(-1, d).double()
    bands_rep = np.repeat(bands, len(idxs))

    opr64 = model.opr.double()
    u0 = q0.new_zeros((len(q0), opr64.action_dim))
    p0 = opr64.g_inv_mul(q0, v0)
    _, dV0 = opr64.potential_val_and_dq(q0, u0)
    st0 = opr64.metric.cached_state(q0)

    out = {}
    for dt_val, n_fp in [(1.0, 2), (1.0, 3), (0.5, 3), (0.5, 6)]:
        h_col = q0.new_full((len(q0), 1), float(dt_val))
        ph = p0 - 0.5 * h_col * dV0
        ph_prev = ph
        for _ in range(n_fp):
            ph_prev = ph
            _, dK0 = opr64.metric.kinetic_val_and_dq_cached(st0, ph)
            ph = p0 - 0.5 * h_col * (dV0 + dK0)
        p_res_abs = (ph - ph_prev).norm(dim=-1).cpu().numpy()
        p_res_rel = ((ph - ph_prev).norm(dim=-1) / ph.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()

        v0_half = opr64.metric.g_mul_cached(st0, ph)
        q1 = q0 + h_col * v0_half
        q1_prev = q1
        for _ in range(n_fp):
            q1_prev = q1
            st1 = opr64.metric.cached_state(q1)
            v1_half = opr64.metric.g_mul_cached(st1, ph)
            q1 = q0 + 0.5 * h_col * (v0_half + v1_half)
        q_res_abs = (q1 - q1_prev).norm(dim=-1).cpu().numpy()
        q_res_rel = ((q1 - q1_prev).norm(dim=-1) / q1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()

        key = f"dt{dt_val:g}_fp{n_fp}"
        out[key] = {
            "p_res_abs": stratify_by_band(p_res_abs, bands_rep),
            "p_res_rel": stratify_by_band(p_res_rel, bands_rep),
            "q_res_abs": stratify_by_band(q_res_abs, bands_rep),
            "q_res_rel": stratify_by_band(q_res_rel, bands_rep),
        }
    model.opr.float()
    return out


@torch.no_grad()
def compute_projector_jacobian_and_local_dim(
    projector: DenoisingManifoldProjector,
    q_pool: torch.Tensor,
    n_samples: int = 512,
    k_nn: int = 20,
    var_thresh: float = 0.99,
    sv_thresh: float = 0.5,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Z2 Items 1-2: Exact Jacobian singular-value effective rank & trace of DenoisingManifoldProjector,
    plus label-free local k-NN PCA reference dimension (99% variance) on identical real encodings.
    """
    N_pool, d = q_pool.shape
    rng = np.random.default_rng(seed)
    idx = rng.choice(N_pool, size=min(n_samples, N_pool), replace=False)
    q_sub = q_pool[idx]
    N_s = len(q_sub)

    # Exact Jacobian J_A(q) = I - J_r(q) via d analytical JVP passes through jr_jvp_and_vjp
    J_cols = []
    for j in range(d):
        ej = torch.zeros((N_s, d), dtype=q_sub.dtype, device=q_sub.device)
        ej[:, j] = 1.0
        _, vp_j, _ = projector.jr_jvp_and_vjp(q_sub, ej)
        J_cols.append(ej - vp_j)
    J_A = torch.stack(J_cols, dim=-1).double()  # (N_s, d, d)

    sv = torch.linalg.svdvals(J_A).cpu().numpy()  # (N_s, d) descending
    eff_rank = (sv > float(sv_thresh)).sum(axis=-1).astype(np.float64)
    traces = torch.diagonal(J_A, dim1=-2, dim2=-1).sum(dim=-1).cpu().numpy()

    # Label-free local 20-NN PCA reference dimension (99% variance) on the same encoding pool
    q_pool_np = q_pool.detach().cpu().numpy().astype(np.float64)
    q_sub_np = q_sub.detach().cpu().numpy().astype(np.float64)
    tree = cKDTree(q_pool_np)
    _, nn_ids = tree.query(q_sub_np, k=min(k_nn, N_pool), workers=4)
    local_dims = np.empty(N_s, dtype=np.float64)
    for i in range(N_s):
        nb = q_pool_np[nn_ids[i]]
        nb_c = nb - nb.mean(axis=0, keepdims=True)
        s_loc = np.linalg.svd(nb_c, compute_uv=False)
        eig = s_loc ** 2
        tot = float(eig.sum())
        if tot <= 1e-30:
            local_dims[i] = 0.0
        else:
            cum = np.cumsum(eig) / tot
            local_dims[i] = float(np.searchsorted(cum, var_thresh) + 1)

    return {
        "n_pool": int(N_pool),
        "n_samples": int(N_s),
        "latent_dim": int(d),
        "bottleneck_dim": int(projector.fc2.out_features),
        "sv_thresh": float(sv_thresh),
        "jacobian_eff_rank_gt05": summary_stats(eff_rank),
        "jacobian_trace": summary_stats(traces),
        "jacobian_top_sv_medians": [float(np.median(sv[:, k])) for k in range(min(12, d))],
        "local_pca_k": int(k_nn),
        "local_pca_var_thresh": float(var_thresh),
        "local_pca_dim": summary_stats(local_dims),
        "rank_minus_local_dim_median": float(np.median(eff_rank) - np.median(local_dims)),
    }


@torch.no_grad()
def diag_z2_l1_full(
    model: OfficialConvOPR32D,
    z_real_seq: torch.Tensor,
    z_val_b0_hist: torch.Tensor,
    n_substeps: int = 2,
    n_fp_iters: int = 6,
    z_thresh: float = 2.0,
) -> dict[str, Any]:
    """Full Z2 diagnostics for L1:
      1. Projector Jacobian effective rank (>0.5) & trace
      2. Label-free 20-NN local PCA 99% variance reference dim
      3. Real encoding ||J_r v|| / ||v|| median (4th-order 5-pt FD)
      4. 320-step rollout port behavior: gate P10/P50/P90, gate_r vs gate_v trigger share,
         ||r|| / tau_r median, per-transverse-half-step velocity turn angle (deg, median).
    """
    model.eval()
    s = float(model.coord_scale)
    qn_seq = z_real_seq / s
    B_r, T_r, d = qn_seq.shape
    dt_r = qn_seq.new_ones((B_r, T_r - 1, 1))
    vn_mid = centered_velocity_5pt(qn_seq, dt_r, order=4)
    qn_mid = qn_seq[:, 2:-2]
    qf = qn_mid.reshape(-1, d)
    vf = vn_mid.reshape(-1, d)

    rank_res = compute_projector_jacobian_and_local_dim(model.opr.projector, qf)

    # Item 3: ||J_r v|| / ||v|| on real encodings (fd4)
    r_real, vp_real, _ = model.opr.projector.jr_jvp_and_vjp(qf, vf)
    jr_v_ratio = (vp_real.norm(dim=-1) / vf.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()
    r_real_norm = r_real.squeeze(-1).cpu().numpy()

    # Item 4: 320-step rollout detailed transverse port instrumentation (M34_CentKFit_ConserveE_dt05_SE)
    import copy
    opr64 = copy.deepcopy(model.opr).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    opr64.transverse_conserve_energy = True
    opr64.tau_v_rel = 0.0

    qn_h = (z_val_b0_hist / s).double()
    N = qn_h.shape[0]
    dt_h = qn_h.new_ones((N, qn_h.shape[1] - 1, 1))
    gam_raw, _, se_t, info = estimate_riemannian_history_damping(opr64, qn_h, dt_h, deriv_order=4, return_info=True)
    gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
    K_int_mean = info["K_raw"].mean(dim=1).clamp_min(1e-12)

    # Frame-18 centered start + K_fit scaling + 2-frame roll to frame 20
    v_h = centered_velocity_5pt(qn_h, dt_h, order=4)
    qc, vc = qn_h[:, -3].clone(), v_h[:, -1].clone()
    k_fit_18 = info["K_fit"][:, -1]
    w18 = opr64.v_to_w(qc, vc)
    k_raw_18 = 0.5 * w18.pow(2).sum(dim=-1)
    valid_sc = (k_fit_18 > 1e-8) & (k_raw_18 > 0.05 * K_int_mean)
    ratio_sc = (k_fit_18.clamp_min(1e-12) / k_raw_18.clamp_min(1e-12)).sqrt().clamp(0.5, 1.5)
    vc = opr64.w_to_v(qc, w18 * torch.where(valid_sc, ratio_sc, torch.ones_like(ratio_sc)).unsqueeze(-1))

    dt_sub = 1.0 / float(n_substeps)
    for _ in range(2 * n_substeps):
        qc, vc, _ = opr64.step_qv(qc, vc, dt=dt_sub, context=gam_port, calibrated=False)

    tr = float(opr64.projector.tau_r.item())
    tv = float(opr64.projector.tau_v.item())
    H_max = 320
    gate_vals, gate_r_trig, gate_v_trig, gate_any_trig = [], [], [], []
    r_ratios, turn_w_degs, turn_v_degs = [], [], []

    def inspect_transverse(q_cur: torch.Tensor, w_cur: torch.Tensor, m_st: dict[str, torch.Tensor] | None):
        v_cur = opr64.metric.l_mul_cached(m_st, w_cur) if (opr64.metric is not None and m_st is not None) else opr64.w_to_v(q_cur, w_cur)
        r_norm, v_perp, _ = opr64.projector.jr_jvp_and_vjp(q_cur, v_cur)
        ex_r = F.relu(r_norm - tr)
        gr = ex_r.pow(2) / (ex_r.pow(2) + (tr + 1e-12) ** 2) if tr > 0 else torch.zeros_like(r_norm)
        vpn = (v_perp.pow(2).sum(dim=-1, keepdim=True) + 1e-20).sqrt()
        ex_v = F.relu(vpn - tv)
        gv = ex_v.pow(2) / (ex_v.pow(2) + (tv + 1e-12) ** 2) if tv > 0 else torch.zeros_like(r_norm)
        g = torch.maximum(gr, gv)
        w_after, _ = opr64.transverse_half_step(q_cur, w_cur, m_st=m_st)
        v_after = opr64.metric.l_mul_cached(m_st, w_after) if (opr64.metric is not None and m_st is not None) else opr64.w_to_v(q_cur, w_after)

        cos_w = ((w_cur * w_after).sum(dim=-1) / (w_cur.norm(dim=-1).clamp_min(1e-12) * w_after.norm(dim=-1).clamp_min(1e-12))).clamp(-1.0, 1.0)
        cos_v = ((v_cur * v_after).sum(dim=-1) / (v_cur.norm(dim=-1).clamp_min(1e-12) * v_after.norm(dim=-1).clamp_min(1e-12))).clamp(-1.0, 1.0)
        ang_w = torch.rad2deg(torch.acos(cos_w))
        ang_v = torch.rad2deg(torch.acos(cos_v))

        gate_vals.append(g.squeeze(-1).cpu().numpy())
        gate_r_trig.append((gr.squeeze(-1) > 0.0).cpu().numpy())
        gate_v_trig.append((gv.squeeze(-1) > 0.0).cpu().numpy())
        gate_any_trig.append((g.squeeze(-1) > 0.0).cpu().numpy())
        r_ratios.append((r_norm.squeeze(-1) / max(tr, 1e-12)).cpu().numpy())
        turn_w_degs.append(ang_w.cpu().numpy())
        turn_v_degs.append(ang_v.cpu().numpy())
        return w_after

    h_col = qc.new_full((N, 1), dt_sub)
    u_zero = qc.new_zeros((N, opr64.action_dim))
    for _ in range(H_max):
        for _ in range(n_substeps):
            st0 = opr64.metric.cached_state(qc) if opr64.metric is not None else None
            w = opr64.metric.l_inv_mul_cached(st0, vc) if st0 is not None else opr64.v_to_w(qc, vc)
            w, _ = opr64.physical_half_step(qc, w, h_col, gam_port, calibrated=False)
            w = inspect_transverse(qc, w, st0)
            p0 = opr64.metric.lt_inv_mul_cached(st0, w) if st0 is not None else opr64.w_to_p(qc, w)
            q1, p1, st1 = opr64.step_conservative_qp(qc, p0, u_zero, h_col, st0=st0)
            w1 = opr64.metric.lt_mul_cached(st1, p1) if st1 is not None else opr64.p_to_w(q1, p1)
            w1 = inspect_transverse(q1, w1, st1)
            w1, _ = opr64.physical_half_step(q1, w1, h_col, gam_port, calibrated=False)
            v1 = opr64.metric.l_mul_cached(st1, w1) if st1 is not None else opr64.w_to_v(q1, w1)
            qc, vc = q1, v1

    g_all = np.concatenate(gate_vals)
    gr_all = np.concatenate(gate_r_trig)
    gv_all = np.concatenate(gate_v_trig)
    ga_all = np.concatenate(gate_any_trig)
    rr_all = np.concatenate(r_ratios)
    tw_all = np.concatenate(turn_w_degs)
    tv_all = np.concatenate(turn_v_degs)

    return {
        "jacobian_and_local_dim": rank_res,
        "real_encoding_jr_v_over_v": summary_stats(jr_v_ratio),
        "real_encoding_r_norm_p99": float(np.quantile(r_real_norm, 0.99)),
        "tau_r": tr,
        "tau_v": tv,
        "rollout_320_port_behavior": {
            "n_trajs": int(N),
            "n_half_steps_per_traj": int(2 * n_substeps * H_max),
            "gate_val": summary_stats(g_all),
            "gate_any_trigger_frac": float(np.mean(ga_all)),
            "gate_r_trigger_frac": float(np.mean(gr_all)),
            "gate_v_trigger_frac": float(np.mean(gv_all)),
            "r_over_tau_r": summary_stats(rr_all),
            "turn_angle_w_deg": summary_stats(tw_all),
            "turn_angle_v_deg": summary_stats(tv_all),
        },
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[G0] Starting zero-training seed-0 diagnostics on device={device}", flush=True)

    # Load seed-0 final_model.pt (zero training)
    ckpt_path = L1_DIR / "seed_0/final_model.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    model.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    model.load_state_dict(ck["model"], strict=True)
    model.opr.kappa = 0.05
    model.opr.beta_perp = 0.18
    model.opr.n_fp_iters = 3
    model.to(device).eval()

    # Load ONLY undamped train + Val-Long (strictly zero Test-* access)
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=HISTORY)

    z_und_full = encode_split_pixels(model, und_tr.pixels, device).to(device)      # (N_tr, 81, 32)
    z_val_hist = encode_split_pixels(model, val_long.pixels, device).to(device)    # (384, 21, 32)

    # Recalibrate projector with the new absolute-v_perp deadzone gate (strictly on undamped train)
    qn_tr = z_und_full / model.coord_scale
    dt_tr = torch.ones((len(qn_tr), qn_tr.shape[1] - 1, 1), device=device)
    vn_tr = centered_velocity_5pt(qn_tr, dt_tr, order=4)
    qf_tr = qn_tr[:, 2:-2].reshape(-1, model.latent_dim)
    vf_tr = vn_tr.reshape(-1, model.latent_dim)
    rng = np.random.default_rng(20261208)
    sub = rng.choice(len(qf_tr), size=min(16000, len(qf_tr)), replace=False)
    new_dz = model.opr.projector.calibrate_deadzone(qf_tr[sub], vf_tr[sub], r_quantile=0.99, v_quantile=0.99, safety_mult=1.25)
    print(f"[G0] Recalibrated new absolute-v_perp deadzone: {new_dz} (ckpt old: {ck.get('deadzone')})", flush=True)

    # Extract 21-frame windows from undamped train (3 non-overlapping anchors per episode: 0, 30, 60)
    und_wins = torch.cat([z_und_full[:, s : s + HISTORY] for s in (0, 30, 60)], dim=0)
    und_bands = np.tile(und_tr.energy_band, 3)

    b0_mask = val_long.damping == 0.0
    z_val_b0 = z_val_hist[torch.from_numpy(b0_mask).to(device)]
    val_b0_bands = val_long.energy_band[b0_mask]

    results: dict[str, Any] = {
        "script": "server_diag_g0_seed0.py",
        "checkpoint": str(ckpt_path),
        "old_deadzone": ck.get("deadzone"),
        "new_deadzone_abs_vperp": new_dz,
        "item1_energy_flatness": {
            "undamped_train_windows": diag_item1_flatness(model, und_wins, und_bands),
            "val_long_b0": diag_item1_flatness(model, z_val_b0, val_b0_bands),
        },
        "item2_ledger_lambda_and_m1": {
            "undamped_train_windows": diag_item2_ledger_and_m1(model, und_wins, und_bands, true_b=None),
            "val_long_b0": diag_item2_ledger_and_m1(model, z_val_b0, val_b0_bands, true_b=None),
            "val_long_all_regimes": diag_item2_ledger_and_m1(model, z_val_hist, val_long.energy_band, true_b=val_long.damping),
        },
        "item3_initial_energy_error": {
            "undamped_train_windows": diag_item3_initial_energy_error(model, und_wins, und_bands),
            "val_long_b0": diag_item3_initial_energy_error(model, z_val_b0, val_b0_bands),
        },
        "item4_new_gate_trigger_rate": {
            "undamped_train_full81": diag_item4_gate_triggers(model, z_und_full, und_tr.energy_band, run_rollout=False),
            "val_long_b0": diag_item4_gate_triggers(model, z_val_b0, val_b0_bands, run_rollout=True),
        },
        "item5_fixed_point_residuals": {
            "undamped_train_windows": diag_item5_fp_residuals(model, und_wins, und_bands),
            "val_long_b0": diag_item5_fp_residuals(model, z_val_b0, val_b0_bands),
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out_path = OUT_DIR / "g0_seed0_summary.json"
    atomic_save_json(results, out_path)

    # Concise stdout report for rapid decision-making
    print("\n================ [G0 SUMMARY (seed 0)] ================", flush=True)
    print("1) Energy flatness std[K+V]/mean[K] (Val-Long b=0, median):", flush=True)
    for vname, vd in results["item1_energy_flatness"]["val_long_b0"].items():
        b_str = " ".join(f"B{b}={vd[f'band_{b}']['p50']:.4f}" for b in range(4) if f"band_{b}" in vd)
        print(f"   {vname:8s}: all={vd['all']['p50']:.4f} | {b_str}", flush=True)

    print("\n2) M1 3-param ledger on Val-Long (fd4_5pt):", flush=True)
    m1_fd4 = results["item2_ledger_lambda_and_m1"]["val_long_all_regimes"]["fd4_5pt"]
    lam_all = m1_fd4["lam_by_band"]["all"]
    print(f"   lambda: p10={lam_all['p10']:.3f} p50={lam_all['p50']:.3f} p90={lam_all['p90']:.3f} | fallback_2p={m1_fd4['fallback_2p_frac']:.1%}", flush=True)
    for bk, bd in m1_fd4["by_true_b"].items():
        print(
            f"   b={bk:4s}: ols2 med={bd['ols2_raw_median']:+.4f} p90={bd['ols2_clamp_p90']:.4f} "
            f"| ols3 med={bd['ols3_raw_median']:+.4f} p90={bd['ols3_clamp_p90']:.4f} se={bd['ols3_se_median']:.4f} "
            f"| SE2.0 med={bd['ols3_se20_median']:+.4f} nz={bd['ols3_se20_nonzero_frac']:.1%}",
            flush=True,
        )

    print("\n3) Initial energy |H(q0,p0) - mean H| / mean K (Val-Long b=0, median):", flush=True)
    for kname, kd in results["item3_initial_energy_error"]["val_long_b0"].items():
        ab = kd["abs_by_band"]
        b_str = " ".join(f"B{b}={ab[f'band_{b}']['p50']:.4f}" for b in range(4) if f"band_{b}" in ab)
        print(f"   {kname:34s}: all={ab['all']['p50']:.4f} | {b_str}", flush=True)

    print("\n4) New absolute-v_perp gate trigger rate on Val-Long b=0:", flush=True)
    g4 = results["item4_new_gate_trigger_rate"]["val_long_b0"]
    enc_g = g4["real_encoding_gate_any"]
    rol_g = g4["rollout_320_dt1_gate_any"]
    print("   Real encoding frame trigger: " + " ".join(f"B{b}={enc_g[f'band_{b}']['frame_trigger_rate']:.2%}" for b in range(4) if f"band_{b}" in enc_g), flush=True)
    print("   320-step rollout frame trig: " + " ".join(f"B{b}={rol_g[f'band_{b}']['frame_trigger_rate']:.2%}" for b in range(4) if f"band_{b}" in rol_g), flush=True)

    print("\n5) Fixed-point final relative residual (Val-Long b=0, p50 / p99):", flush=True)
    for cfg_k, cfg_d in results["item5_fixed_point_residuals"]["val_long_b0"].items():
        pr = cfg_d["p_res_rel"]["all"]
        qr = cfg_d["q_res_rel"]["all"]
        print(f"   {cfg_k:10s}: p_rel p50={pr['p50']:.2e} p99={pr['p99']:.2e} | q_rel p50={qr['p50']:.2e} p99={qr['p99']:.2e}", flush=True)

    print(f"\n[G0] Done in {results['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

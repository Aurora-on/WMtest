"""M3 (Centered Frame-18 Start) + M4 (Energy-Conserving Transverse Port) Zero-Training Verification.

Strictly follows `OPR方法构造问题与改进_给执行AI_2026-12-08.md` (Section 三, M3 & M4):
  - Evaluates any L1 seed-0 checkpoint (`final_model.pt` or M2 checkpoint) on `Val-Long` ONLY
    (unless `--include-test` is explicitly set for final one-shot test pass).
  - Isolates M3 (frame-18 centered fd4 velocity + 2-step rollout to frame 20, with & without
    optional ledger K_fit norm scaling) and M4 (energy-conserving `transverse_conserve_energy=True`,
    `diss_perp === 0`, vs legacy dissipative port, hybrid gate `tau_v + tau_v_rel*||v||`, and port-off).
  - Checks M3 & M4 criteria on `Val-Long`:
      * M3: G0 item 3 initial energy error drops; b=0 32s MAE & late unaligned MAE drop.
      * M4: b=0 late energy/amplitude ratio >= 0.97 (matching port-off) & 0 stops across all 6 damping regimes.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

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
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
    gate_damping_posterior_mean,
)
from server_exp_m2_seed0 import fit_readout_fd4_from_encoded  # noqa: E402
from server_verify_l1_layer23_fix import (  # noqa: E402
    compute_phase_amp_split,
    recalibrate_existing_projector_layer2,
)

L1_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_m34_seed0"


def _compute_z3_phase_lag_tracked(
    th_pr_b0: np.ndarray,
    th_tr_b0: np.ndarray,
    bands_b0: np.ndarray,
    ie_signed_b0: np.ndarray,
    ie_abs_b0: np.ndarray,
    H_max: int,
    max_lag: int = 40,
) -> dict[str, Any]:
    """Cycle-unwrapped Z3 phase lag up to +-40 frames: tracks local best lag across 8 progressive windows
    ([0..80], [40..120], ..., [240..320], <= +-9 frames increment per 40-frame advance < half period ~10.5f)
    so trajectories drifting beyond +-20 frames up to +-40 are captured without 1-period (~21f) aliasing on 0-lag trajectories.
    """
    anchors = [0, 40, 80, 120, 160, 200, 240]
    lags_b0 = []
    for i in range(len(th_tr_b0)):
        if not np.isfinite(th_pr_b0[i]).all():
            lags_b0.append(0)
            continue
        cur_lag = 0
        for w_start in anchors:
            lo = max(-int(max_lag), cur_lag - 9)
            hi = min(int(max_lag), cur_lag + 9)
            best_l, best_m = cur_lag, float("inf")
            base_idx = np.arange(w_start, w_start + 80)
            tr_seg = th_tr_b0[i, base_idx]
            for lag in range(lo, hi + 1):
                s_pr = np.clip(base_idx + lag, 0, H_max - 1)
                dl = th_pr_b0[i, s_pr] - tr_seg
                ml = float(np.mean(np.abs(np.arctan2(np.sin(dl), np.cos(dl)))))
                if ml < best_m:
                    best_m, best_l = ml, lag
            cur_lag = best_l
        lags_b0.append(cur_lag)
    lags_arr = np.asarray(lags_b0, dtype=np.float64)
    period_rel_err = lags_arr / 280.0
    rho_signed, p_signed = spearmanr(period_rel_err, ie_signed_b0)
    rho_abs, p_abs = spearmanr(np.abs(period_rel_err), ie_abs_b0)
    by_band_lag = {}
    for eb in sorted(set(int(v) for v in bands_b0.tolist())):
        m_eb = bands_b0 == eb
        med_lag = float(np.median(lags_arr[m_eb]))
        med_per = float(np.median(period_rel_err[m_eb]))
        by_band_lag[f"band_{eb}"] = {
            "count": int(m_eb.sum()),
            "lag_frames_median": med_lag,
            "period_rel_err_median": med_per,
            "period_rel_err_mean": float(np.mean(period_rel_err[m_eb])),
            "n_traj_abs_lag_ge_8": int((np.abs(lags_arr[m_eb]) >= 8).sum()),
            "n_traj_lag_ge_8": int((lags_arr[m_eb] >= 8).sum()),
            "n_traj_lag_le_neg8": int((lags_arr[m_eb] <= -8).sum()),
            "sign": ("+" if med_per > 0 else ("-" if med_per < 0 else "0")),
        }
    return {
        "center_frame": 280,
        "lag_search_range": [-int(max_lag), int(max_lag)],
        "all_lag_frames_median": float(np.median(lags_arr)),
        "all_period_rel_err_median": float(np.median(period_rel_err)),
        "n_traj_abs_lag_ge_8": int((np.abs(lags_arr) >= 8).sum()),
        "n_traj_lag_ge_8": int((lags_arr >= 8).sum()),
        "n_traj_lag_le_neg8": int((lags_arr <= -8).sum()),
        "by_energy_band": by_band_lag,
        "spearman_period_err_vs_signed_init_E_err": {
            "rho": float(rho_signed) if np.isfinite(rho_signed) else 0.0,
            "p_value": float(p_signed) if np.isfinite(p_signed) else 1.0,
        },
        "spearman_abs_period_err_vs_abs_init_E_err": {
            "rho": float(rho_abs) if np.isfinite(rho_abs) else 0.0,
            "p_value": float(p_abs) if np.isfinite(p_abs) else 1.0,
        },
        "per_traj_lag_frames": [int(x) for x in lags_b0],
    }


def _compute_z3_phase_lag(
    th_pr_b0: np.ndarray,
    th_tr_b0: np.ndarray,
    bands_b0: np.ndarray,
    ie_signed_b0: np.ndarray,
    ie_abs_b0: np.ndarray,
    H_max: int,
    max_lag: int,
) -> dict[str, Any]:
    lags_b0 = []
    for i in range(len(th_tr_b0)):
        if not np.isfinite(th_pr_b0[i]).all():
            lags_b0.append(0)
            continue
        best_lag, best_mae = 0, float("inf")
        for lag in range(-int(max_lag), int(max_lag) + 1):
            s_pr = np.clip(np.arange(240, 320) + lag, 0, H_max - 1)
            dl = th_pr_b0[i, s_pr] - th_tr_b0[i, 240:320]
            ml = float(np.mean(np.abs(np.arctan2(np.sin(dl), np.cos(dl)))))
            if ml < best_mae:
                best_mae, best_lag = ml, lag
        lags_b0.append(best_lag)
    lags_arr = np.asarray(lags_b0, dtype=np.float64)
    period_rel_err = lags_arr / 280.0
    rho_signed, p_signed = spearmanr(period_rel_err, ie_signed_b0)
    rho_abs, p_abs = spearmanr(np.abs(period_rel_err), ie_abs_b0)
    by_band_lag = {}
    for eb in sorted(set(int(v) for v in bands_b0.tolist())):
        m_eb = bands_b0 == eb
        med_lag = float(np.median(lags_arr[m_eb]))
        med_per = float(np.median(period_rel_err[m_eb]))
        by_band_lag[f"band_{eb}"] = {
            "count": int(m_eb.sum()),
            "lag_frames_median": med_lag,
            "period_rel_err_median": med_per,
            "period_rel_err_mean": float(np.mean(period_rel_err[m_eb])),
            "n_traj_abs_lag_ge_8": int((np.abs(lags_arr[m_eb]) >= 8).sum()),
            "n_traj_lag_ge_8": int((lags_arr[m_eb] >= 8).sum()),
            "n_traj_lag_le_neg8": int((lags_arr[m_eb] <= -8).sum()),
            "sign": ("+" if med_per > 0 else ("-" if med_per < 0 else "0")),
            "init_energy_rel_err_signed_median": float(np.median(ie_signed_b0[m_eb])),
            "init_energy_rel_err_abs_median": float(np.median(ie_abs_b0[m_eb])),
        }
    return {
        "center_frame": 280,
        "lag_search_range": [-int(max_lag), int(max_lag)],
        "all_lag_frames_median": float(np.median(lags_arr)),
        "all_period_rel_err_median": float(np.median(period_rel_err)),
        "n_traj_abs_lag_ge_8": int((np.abs(lags_arr) >= 8).sum()),
        "n_traj_lag_ge_8": int((lags_arr >= 8).sum()),
        "n_traj_lag_le_neg8": int((lags_arr <= -8).sum()),
        "by_energy_band": by_band_lag,
        "spearman_period_err_vs_signed_init_E_err": {
            "rho": float(rho_signed) if np.isfinite(rho_signed) else 0.0,
            "p_value": float(p_signed) if np.isfinite(p_signed) else 1.0,
        },
        "spearman_abs_period_err_vs_abs_init_E_err": {
            "rho": float(rho_abs) if np.isfinite(rho_abs) else 0.0,
            "p_value": float(p_abs) if np.isfinite(p_abs) else 1.0,
        },
        "per_traj_lag_frames": [int(x) for x in lags_b0],
        "per_traj_period_rel_err": [float(x) for x in period_rel_err.tolist()],
        "per_traj_init_energy_rel_err_signed": [float(x) for x in ie_signed_b0.tolist()],
        "per_traj_energy_band": [int(x) for x in bands_b0.tolist()],
    }


@torch.no_grad()
def evaluate_m34_arm(
    model: OfficialConvOPR32D,
    readout: MatchedK0Readout,
    omega_scale: float,
    cohorts: dict[str, InMemoryEpisodeSampler],
    encoded_cohorts: dict[str, torch.Tensor],
    device: torch.device,
    start_mode: str = "centered_f18",      # {"old_initial_qp", "centered_f18", "centered_f18_kfit"}
    damping_mode_eval: str = "ols3_se",    # {"none", "ols2", "ols3", "ols3_se", "ols3_se1.0", "ols3_trunc_norm"}
    z_thresh: float = 2.0,
    n_substeps: int = 2,
    n_fp_iters: int = 6,
    transverse_mode: str = "jacobian_proj",  # {"legacy_diss", "conserve_e", "hybrid_diss", "jacobian_proj", "off"}
    tau_v_rel: float = 0.05,
    beta_perp_override: float | None = None,
    transverse_position_proj: bool = False,
    kappa_override: float | None = None,
    position_projector_override=None,
    velocity_tangent_override=None,
    deriv_order: int = 4,
) -> dict[str, Any]:
    assert start_mode in ("old_initial_qp", "centered_f18", "centered_f18_kfit")
    assert damping_mode_eval in ("none", "ols2", "ols3", "ols3_se", "ols3_se1.0", "ols3_trunc_norm")
    assert transverse_mode in ("legacy_diss", "conserve_e", "hybrid_diss", "jacobian_proj", "off")

    model.eval()
    opr64 = copy.deepcopy(model.opr).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    opr64.transverse_position_proj = bool(transverse_position_proj)
    opr64.position_projector_override = position_projector_override
    opr64.velocity_tangent_override = velocity_tangent_override
    opr64.transverse_jacobian_proj = False
    if transverse_mode == "off":
        opr64.transverse_enabled = False
        opr64.beta_perp = 0.0
        opr64.kappa = 0.0
        opr64.transverse_conserve_energy = False
        opr64.transverse_position_proj = False
        opr64.tau_v_rel = 0.0
    elif transverse_mode == "legacy_diss":
        opr64.transverse_enabled = True
        opr64.transverse_conserve_energy = False
        opr64.tau_v_rel = 0.0
    elif transverse_mode == "hybrid_diss":
        opr64.transverse_enabled = True
        opr64.transverse_conserve_energy = False
        opr64.tau_v_rel = float(tau_v_rel)
    elif transverse_mode == "conserve_e":
        opr64.transverse_enabled = True
        opr64.transverse_conserve_energy = True
        opr64.tau_v_rel = 0.0
        if opr64.beta_perp <= 0.0:
            opr64.beta_perp = 0.18
    elif transverse_mode == "jacobian_proj":
        opr64.transverse_enabled = True
        opr64.transverse_jacobian_proj = True
        opr64.transverse_conserve_energy = False
        opr64.tau_v_rel = 0.0
    if beta_perp_override is not None and transverse_mode not in ("off", "jacobian_proj"):
        opr64.beta_perp = float(beta_perp_override)
    if kappa_override is not None:
        opr64.kappa = float(kappa_override)

    s_coord = float(model.coord_scale)
    dt_sub = 1.0 / float(n_substeps)
    out = {}

    for cname, samp in cohorts.items():
        z_full = encoded_cohorts[cname]
        N = len(samp.rows)
        H_max = 320
        truth = samp.states[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
        zh = z_full[:, :HISTORY].to(device)
        qn_hist = (zh / s_coord).double()
        dt_ones = qn_hist.new_ones((N, HISTORY - 1, 1))

        # 1. Estimate damping via M1 ledger (in float64 for cleanliness)
        force_2p = damping_mode_eval == "ols2"
        gam_raw, lam_t, se_t, info = estimate_riemannian_history_damping(
            opr64,
            qn_hist,
            dt_ones,
            deriv_order=deriv_order,
            cond_max=30.0,
            force_2param=force_2p,
            return_info=True,
        )
        if damping_mode_eval == "none":
            gam_port = torch.zeros_like(gam_raw)
        elif damping_mode_eval == "ols3_se":
            gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
        elif damping_mode_eval == "ols3_se1.0":
            gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=1.0)
        elif damping_mode_eval == "ols3_trunc_norm":
            gam_port = gate_damping_posterior_mean(gam_raw, se_t)
        else:
            gam_port = gam_raw.clamp_min(0.0)

        # Reference interior H_mean and K_mean for G0 Item-3 initial energy error
        H_int_mean = (info["K_raw"] + info["V_raw"]).mean(dim=1)
        K_int_mean = info["K_raw"].mean(dim=1).clamp_min(1e-12)

        # 2. Construct initial state (qc, vc) at frame 20 (t = HISTORY - 1)
        if start_mode == "old_initial_qp":
            q0_f, p0_f = model.initial_qp(zh)
            qc = (q0_f / s_coord).double()
            vc = (p0_f / s_coord).double()
        else:
            # M3: Start from frame 18 (index -3), centered velocity, optionally scale ||w|| to K_fit[18], roll 2 frames with gam_port
            v_mid = centered_velocity_5pt(qn_hist, dt_ones, order=deriv_order)
            qc = qn_hist[:, -3].clone()
            vc = v_mid[:, -1].clone()
            if start_mode == "centered_f18_kfit":
                k_fit_18 = info["K_fit"][:, -1]
                w18 = opr64.v_to_w(qc, vc)
                k_raw_18 = 0.5 * w18.pow(2).sum(dim=-1)
                valid_scale = (k_fit_18 > 1e-8) & (k_raw_18 > 0.05 * K_int_mean)
                ratio = (k_fit_18.clamp_min(1e-12) / k_raw_18.clamp_min(1e-12)).sqrt().clamp(0.5, 1.5)
                scale_col = torch.where(valid_scale, ratio, torch.ones_like(ratio)).unsqueeze(-1)
                vc = opr64.w_to_v(qc, w18 * scale_col)
            # Roll 2 frames from t=18 to t=20 using gam_port
            for _ in range(2 * n_substeps):
                qc, vc, _ = opr64.step_qv(qc, vc, dt=dt_sub, context=gam_port, calibrated=False)

        H_lat_0 = opr64.H_cons_from_qv(qc, vc)
        init_energy_rel_err_signed = ((H_lat_0 - H_int_mean) / K_int_mean).cpu().numpy()
        init_energy_rel_err = np.abs(init_energy_rel_err_signed)

        q0_out = (qc * s_coord).float()
        p0_out = (vc * s_coord).float()

        # 3. Roll out H_max = 320 frames (ZERO silent non-finite rescue; count & record in JSON)
        diss_perp_total = torch.zeros(N, dtype=torch.float64, device=device)
        gate_step_trig_count = torch.zeros(N, dtype=torch.int64, device=device)
        qs_list, ps_list, r_norm_list = [], [], []

        for _ in range(H_max):
            qn, vn = qc, vc
            step_diss_perp = torch.zeros(N, dtype=torch.float64, device=device)
            step_gate_max = torch.zeros(N, dtype=torch.float64, device=device)
            for _ in range(n_substeps):
                qn, vn, diag = opr64.step_qv(qn, vn, dt=dt_sub, context=gam_port, calibrated=False)
                step_diss_perp = step_diss_perp + diag["diss_perp"]
                step_gate_max = torch.maximum(step_gate_max, diag["gate_perp"])

            diss_perp_total += step_diss_perp
            gate_step_trig_count += (step_gate_max > 0.0).long()
            qc, vc = qn, vn
            if opr64.projector is not None:
                r_norm_list.append(opr64.projector.residual(qc).norm(dim=-1).float())
            qs_list.append((qc * s_coord).float())
            ps_list.append((vc * s_coord).float())

        qs = torch.stack(qs_list, dim=1)
        ps = torch.stack(ps_list, dim=1)
        nonfinite_mask = (~torch.isfinite(qs).all(dim=-1)) | (~torch.isfinite(ps).all(dim=-1))
        nonfinite_step_events = int(nonfinite_mask.sum().item())
        nonfinite_trajectory_count = int(nonfinite_mask.any(dim=-1).sum().item())
        norm_gt_1e5_mask = (qs.double().norm(dim=-1) / s_coord) > 1e5

        rollout_r_norm_med = None
        rollout_r_raw_med = None
        b0_rollout_r_norm_med = None
        b0_rollout_r_raw_med = None
        if r_norm_list:
            r_mat = torch.stack(r_norm_list, dim=1).cpu().numpy()  # (N, H_max) in normalized q units
            rf = r_mat[np.isfinite(r_mat)]
            if len(rf) > 0:
                rollout_r_norm_med = float(np.median(rf))
                rollout_r_raw_med = float(np.median(rf) * s_coord)
            b0_m_tmp = samp.damping == 0.0
            if b0_m_tmp.any():
                rf_b0 = r_mat[b0_m_tmp]
                rf_b0 = rf_b0[np.isfinite(rf_b0)]
                if len(rf_b0) > 0:
                    b0_rollout_r_norm_med = float(np.median(rf_b0))
                    b0_rollout_r_raw_med = float(np.median(rf_b0) * s_coord)

        init_feat = torch.cat([q0_out, p0_out], dim=-1).unsqueeze(1)
        roll_feat = torch.cat([qs, ps], dim=-1)
        feats_np = torch.cat([init_feat, roll_feat], dim=1).cpu().numpy()
        pred_phys, nn_dist = readout.predict(feats_np)

        d_arr = samp.damping
        b_arr = samp.energy_band
        res: dict[str, Any] = {"horizons": {}}
        for h in HORIZONS:
            all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)
            by_b = {
                f"{bv:g}": physical_and_motion_metrics(pred_phys[d_arr == bv, 1 : h + 1], truth[d_arr == bv, 1 : h + 1], omega_scale)
                for bv in sorted(set(d_arr.tolist()))
            }
            res["horizons"][str(h)] = {"all": all_m, "by_damping": by_b}

        b0_mask = d_arr == 0.0
        b1_mask = np.isclose(d_arr, 1.0)
        gam_raw_sec = (gam_raw / DT_SEC).squeeze(-1).cpu().numpy()
        gam_port_sec = (gam_port / DT_SEC).squeeze(-1).cpu().numpy()
        gate_step_np = gate_step_trig_count.cpu().numpy()
        diss_np = diss_perp_total.cpu().numpy()
        fallback_2p_frac = float(info["fallback_2p"].float().mean().item())
        nn_end_finite = nn_dist[np.isfinite(nn_dist[:, -1]), -1]

        port_by_band_b0 = {}
        if b0_mask.any():
            for eb in sorted(set(int(v) for v in b_arr.tolist())):
                m = b0_mask & (b_arr == eb)
                if m.any():
                    port_by_band_b0[f"band_{eb}"] = {
                        "frame_trigger_rate": float(gate_step_np[m].mean() / H_max),
                        "mean_cum_diss_perp": float(diss_np[m].mean()),
                    }

        res["diagnostics"] = {
            "start_mode": start_mode,
            "damping_mode_eval": damping_mode_eval,
            "transverse_mode": transverse_mode,
            "transverse_position_proj": bool(opr64.transverse_position_proj),
            "metric_enabled": bool(opr64.metric is not None),
            "kappa": float(opr64.kappa),
            "n_substeps": int(n_substeps),
            "n_fp_iters": int(n_fp_iters),
            "b0_init_energy_rel_err_median": float(np.median(init_energy_rel_err[b0_mask])) if b0_mask.any() else None,
            "b0_gamma_raw_p90": float(np.quantile(gam_raw_sec[b0_mask], 0.90)) if b0_mask.any() else None,
            "b0_gamma_port_p90": float(np.quantile(gam_port_sec[b0_mask], 0.90)) if b0_mask.any() else None,
            "b1_gamma_raw_median": float(np.median(gam_raw_sec[b1_mask])) if b1_mask.any() else None,
            "b1_gamma_port_median": float(np.median(gam_port_sec[b1_mask])) if b1_mask.any() else None,
            "gamma_port_vs_true_b_rmse": float(np.sqrt(np.mean((gam_port_sec - d_arr) ** 2))),
            "lam_median": float(np.median(lam_t.squeeze(-1).cpu().numpy())),
            "fallback_2p_frac": fallback_2p_frac,
            "mean_cum_diss_perp": float(diss_np.mean()) if np.isfinite(diss_np).all() else None,
            "max_cum_diss_perp": float(diss_np.max()) if np.isfinite(diss_np).all() else None,
            "port_by_band_b0": port_by_band_b0,
            "rollout_r_norm_normalized_median": rollout_r_norm_med,
            "rollout_r_norm_raw_z_median": rollout_r_raw_med,
            "b0_rollout_r_norm_normalized_median": b0_rollout_r_norm_med,
            "b0_rollout_r_norm_raw_z_median": b0_rollout_r_raw_med,
            "nonfinite_step_events": nonfinite_step_events,
            "nonfinite_trajectory_count": nonfinite_trajectory_count,
            "norm_gt_1e5_step_events": int(norm_gt_1e5_mask.sum().item()),
            "norm_gt_1e5_trajectory_count": int(norm_gt_1e5_mask.any(dim=-1).sum().item()),
            "knn_nn_dist_end_median": float(np.median(nn_end_finite)) if len(nn_end_finite) > 0 else None,
        }
        if b0_mask.any():
            b0_nonfinite = int((~np.isfinite(pred_phys[b0_mask, 1 : H_max + 1])).any(axis=(1, 2)).sum())
            if b0_nonfinite == 0:
                ps_b0 = compute_phase_amp_split(pred_phys[b0_mask], truth[b0_mask], H_max)
            else:
                ps_b0 = {
                    "late_40step_phys_energy_ratio_median": None,
                    "late_80step_raw_angle_mae": None,
                    "late_80step_phase_aligned_angle_mae": None,
                    "phase_drift_share": None,
                    "b0_nonfinite_trajectory_count": b0_nonfinite,
                }
            th_pr_b0 = pred_phys[b0_mask, 1 : H_max + 1, 0]
            th_tr_b0 = truth[b0_mask, 1 : H_max + 1, 0]
            bands_b0 = b_arr[b0_mask]
            ie_signed_b0 = init_energy_rel_err_signed[b0_mask]
            ie_abs_b0 = init_energy_rel_err[b0_mask]
            ps_b0["z3_phase_lag_analysis"] = _compute_z3_phase_lag(
                th_pr_b0, th_tr_b0, bands_b0, ie_signed_b0, ie_abs_b0, H_max, max_lag=20
            )
            ps_b0["z3_phase_lag_analysis_pm40"] = _compute_z3_phase_lag(
                th_pr_b0, th_tr_b0, bands_b0, ie_signed_b0, ie_abs_b0, H_max, max_lag=40
            )
            ps_b0["z3_phase_lag_tracked_pm40"] = _compute_z3_phase_lag_tracked(
                th_pr_b0, th_tr_b0, bands_b0, ie_signed_b0, ie_abs_b0, H_max, max_lag=40
            )
            res["phase_amp_split_b0"] = ps_b0
        out[cname] = res
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=L1_DIR / "seed_0/final_model.pt")
    p.add_argument("--tag", type=str, default="final_model_s0")
    p.add_argument("--readout-mode", type=str, default="fd4", choices=["fd4", "old"])
    p.add_argument("--recalibrate-dz", action="store_true", help="Recalibrate projector deadzone using absolute-v_perp (needed for old final_model.pt).")
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--final-only", action="store_true", help="Run only the locked Val-Long winner + conservative control (for final one-shot Test pass).")
    p.add_argument("--z-thresh", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[M34] Starting tag={args.tag} ckpt={args.ckpt} readout={args.readout_mode} on {device}", flush=True)

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    cohorts: dict[str, InMemoryEpisodeSampler] = {
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341),
    }
    if args.include_test:
        cohorts["test_a_128"] = InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=341)
        cohorts["test_single_128"] = InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=341)
        cohorts["test_multi_768"] = InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=341)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    mod.load_state_dict(ck["model"], strict=True)
    mod.opr.kappa = 0.05
    mod.opr.n_fp_iters = 6
    mod.opr.transverse_jacobian_proj = True
    mod.to(device).eval()

    z_und = encode_split_pixels(mod, und_tr.pixels, device)
    if args.recalibrate_dz:
        dz = recalibrate_existing_projector_layer2(mod, z_und, device)
        print(f"[M34] Recalibrated deadzone: {dz}", flush=True)
    else:
        print(f"[M34] Using ckpt deadzone: tau_r={mod.opr.projector.tau_r.item():.5f}", flush=True)

    readout = fit_readout_fd4_from_encoded(z_und, und_tr.states) if args.readout_mode == "fd4" else fit_readout_from_sampler(mod, und_tr, device)
    encoded_cohorts = {
        cname: encode_split_pixels(mod, samp.pixels[:, :HISTORY], device)
        for cname, samp in cohorts.items()
    }

    if args.final_only:
        configs = [
            ("CentF18_Cons",  "centered_f18",      "none",    "jacobian_proj", 2, 6),
            ("CentF18_SE20",  "centered_f18",      "ols3_se", "jacobian_proj", 2, 6),
            ("CentKFit_SE20", "centered_f18_kfit", "ols3_se", "jacobian_proj", 2, 6),
        ]
    else:
        configs = [
            ("CentF18_PortOff_Cons", "centered_f18",      "none",    "off",           2, 6),
            ("CentF18_Cons",         "centered_f18",      "none",    "jacobian_proj", 2, 6),
            ("CentF18_SE20",         "centered_f18",      "ols3_se", "jacobian_proj", 2, 6),
            ("CentKFit_SE20",        "centered_f18_kfit", "ols3_se", "jacobian_proj", 2, 6),
        ]

    arms: dict[str, Any] = {}
    print(f"\n================ [M34 VAL-LONG SUMMARY ({args.tag}, readout={args.readout_mode})] ================", flush=True)
    for name, sm, dm, tm, nsub, nfp in configs:
        res = evaluate_m34_arm(
            mod, readout, omega_scale, cohorts, encoded_cohorts, device,
            start_mode=sm, damping_mode_eval=dm, z_thresh=args.z_thresh,
            n_substeps=nsub, n_fp_iters=nfp, transverse_mode=tm,
        )
        arms[name] = res
        vl = res["val_long_384"]
        v320 = vl["horizons"]["320"]["all"]
        v160_b0 = vl["horizons"]["160"]["by_damping"]["0"]
        v320_b0 = vl["horizons"]["320"]["by_damping"]["0"]
        ps = vl["phase_amp_split_b0"]
        dg = vl["diagnostics"]
        print(
            f"  {name:24s} | Val320={v320['angle_mae_rad']}({v320['stopped_trajectory_count']}) "
            f"| b0: H160={v160_b0['angle_mae_rad']} H320={v320_b0['angle_mae_rad']}({v320_b0['stopped_trajectory_count']}) "
            f"lateRaw={ps['late_80step_raw_angle_mae']} E_rat={ps['late_40step_phys_energy_ratio_median']} "
            f"| initE={dg['b0_init_energy_rel_err_median']:.4f} nonfinite={dg['nonfinite_trajectory_count']}/{dg['nonfinite_step_events']}",
            flush=True,
        )

        if args.include_test:
            a320 = res["test_a_128"]["horizons"]["320"]["all"]
            s320 = res["test_single_128"]["horizons"]["320"]["all"]
            m320 = res["test_multi_768"]["horizons"]["320"]["all"]
            er_a = res["test_a_128"]["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
            brmse_m = res["test_multi_768"]["diagnostics"]["gamma_port_vs_true_b_rmse"]
            print(
                f"    -> TEST: Test-A={a320['angle_mae_rad']:.4f}({a320['stopped_trajectory_count']}) [E_rat={er_a:.3f}] "
                f"| Test-Single={s320['angle_mae_rad']:.4f}({s320['stopped_trajectory_count']}) "
                f"| Test-Multi={m320['angle_mae_rad']:.4f}({m320['stopped_trajectory_count']}) [b_RMSE={brmse_m:.4f}]",
                flush=True,
            )

    out_summary = {
        "suite": "M34_CenteredStart_ConserveEnergyPort_Seed0",
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "readout_mode": args.readout_mode,
        "include_test": bool(args.include_test),
        "wall_sec": round(time.time() - t0, 2),
        "arms": arms,
    }
    suffix = "_with_test" if args.include_test else ""
    out_path = args.out / f"summary_m34_{args.tag}_{args.readout_mode}{suffix}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[M34] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

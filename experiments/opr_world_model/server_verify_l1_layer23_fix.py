"""Seed-0 Val-Long Verification of Layer-2/3 Disentangled Arms + M1 3-Parameter Ledger & SE Gate.

Incorporates all three fixes from `OPR方法构造问题与改进_给执行AI_2026-12-08.md` (Section 四) + M1:
  1. Disentangles `n_substeps` (1 vs 2) and `n_fp_iters` (3 vs 6) into separate arms
     so integrator tightening is cleanly attributable.
  2. Every arm reports:
       - transverse port trigger rate stratified by `energy_band` (frame-level & traj-level),
       - cumulative `diss_perp` (overall & by `energy_band`),
       - non-finite state rescue counts (`substep_rescue_events/trajs`, `hard_freeze_events/trajs`),
       - M1 3-parameter ledger diagnostics (`b=0` P90, `b=1` median, `lam` median, fallback rate).
  3. Evaluates and selects arms strictly on `Val-Long` (seed 0 by default); `Test-*` cohorts are
     only evaluated if `--include-test` is explicitly passed for the final one-shot test run.
  4. Replaces the hand-tuned `R^2 >= 0.30 & gamma >= 0.012` threshold with M1's scale- and
     noise-adaptive SE gate `gate_damping_by_se(gamma, gamma_se, z_thresh=2.0)`.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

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
    TARGET_TAIL,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    MatchedK0Readout,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    encode_split_pixels,
    fit_deadzone_projector,
    fit_readout_from_sampler,
    p_interp_series,
    physical_and_motion_metrics,
    seed_all,
)
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)

L1_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/l1_layer23_verification"


def mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}


def recalibrate_existing_projector_layer2(model: OfficialConvOPR32D, z_clean: torch.Tensor, device: torch.device) -> dict[str, float]:
    """Recalibrate existing projector's (tau_r, tau_v) using the absolute-v_perp deadzone."""
    qn = (z_clean / model.coord_scale).to(device)
    dt_ones = torch.ones((len(qn), qn.shape[1] - 1, 1), device=device)
    vn_mid = centered_velocity_5pt(qn, dt_ones, order=4)
    qn_mid = qn[:, 2:-2, :]
    qf = qn_mid.reshape(-1, model.latent_dim)
    vf = vn_mid.reshape(-1, model.latent_dim)
    rng = np.random.default_rng(20261208)
    sub = rng.choice(len(qf), size=min(16000, len(qf)), replace=False)
    return model.opr.projector.calibrate_deadzone(qf[sub], vf[sub], r_quantile=0.99, v_quantile=0.99, safety_mult=1.25)


def rollout_substep_train(
    model: OfficialConvOPR32D,
    q0: torch.Tensor,
    p0: torch.Tensor,
    horizon: int,
    n_substeps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable conservative rollout using `n_substeps` per frame step (`dt = 1.0 / n_substeps`)."""
    B = q0.shape[0]
    s = model.coord_scale
    qc, vc = q0 / s, p0 / s
    dt_sub = 1.0 / float(n_substeps)
    zero_ctx = q0.new_zeros((B, 1))
    qs, ps = [], []
    for _ in range(horizon):
        for _ in range(n_substeps):
            qc, vc, _ = model.opr.step_qv(qc, vc, u=None, dt=dt_sub, context=zero_ctx, calibrated=False)
        qs.append(qc * s)
        ps.append(vc * s)
    return torch.stack(qs, dim=1), torch.stack(ps, dim=1)


def compute_phase_amp_split(pred_phys: np.ndarray, truth: np.ndarray, H_max: int) -> dict[str, float]:
    """Split late-window error into amplitude/energy retention vs phase drift on b=0 trajectories."""
    th_pr, om_pr = pred_phys[:, 1 : H_max + 1, 0], pred_phys[:, 1 : H_max + 1, 1]
    th_tr, om_tr = truth[:, 1 : H_max + 1, 0], truth[:, 1 : H_max + 1, 1]
    E_pr = 9.81 * (1.0 - np.cos(th_pr)) + 0.5 * (om_pr ** 2)
    E_tr = 9.81 * (1.0 - np.cos(th_tr)) + 0.5 * (om_tr ** 2)
    raw_late, aligned_late = [], []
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
    return {
        "late_40step_phys_energy_ratio_median": float(
            np.median((E_pr[:, -40:].mean(1) + 1e-8) / (E_tr[:, -40:].mean(1) + 1e-8))
        ),
        "late_80step_raw_angle_mae": float(np.mean(raw_late)),
        "late_80step_phase_aligned_angle_mae": float(np.mean(aligned_late)),
        "phase_drift_share": float(1.0 - np.mean(aligned_late) / max(np.mean(raw_late), 1e-8)),
    }


@torch.no_grad()
def evaluate_cohorts_substep(
    model: OfficialConvOPR32D,
    readout: MatchedK0Readout,
    omega_scale: float,
    cohorts: dict[str, InMemoryEpisodeSampler],
    encoded_cohorts: dict[str, torch.Tensor],
    device: torch.device,
    damping_mode_eval: str = "ols3_se",  # {"none", "ols2", "ols3", "ols3_se"}
    z_thresh: float = 2.0,
    n_substeps: int = 1,
    n_fp_iters: int = 3,
) -> dict[str, Any]:
    assert damping_mode_eval in ("none", "ols2", "ols3", "ols3_se")
    model.eval()
    opr64 = copy.deepcopy(model.opr).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    s_coord = float(model.coord_scale)
    dt_sub = 1.0 / float(n_substeps)
    out = {}

    for cname, samp in cohorts.items():
        z_full = encoded_cohorts[cname]
        N = len(samp.rows)
        H_max = 320
        truth = samp.states[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
        zh = z_full[:, :HISTORY].to(device)
        q0, p0 = model.initial_qp(zh)

        qn_hist = zh / model.coord_scale
        dt_ones = qn_hist.new_ones((N, HISTORY - 1, 1))
        if damping_mode_eval == "none":
            gam_raw = q0.new_zeros((N, 1))
            gam_port = q0.new_zeros((N, 1))
            lam_np = np.ones(N, dtype=np.float64)
            se_sec_np = np.zeros(N, dtype=np.float64)
            fallback_frac = 0.0
        else:
            force_2p = damping_mode_eval == "ols2"
            gam_raw, lam_t, se_t, info = estimate_riemannian_history_damping(
                model.opr,
                qn_hist,
                dt_ones,
                deriv_order=4,
                cond_max=30.0,
                force_2param=force_2p,
                return_info=True,
            )
            if damping_mode_eval == "ols3_se":
                gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
            else:
                gam_port = gam_raw.clamp_min(0.0)
            lam_np = lam_t.squeeze(-1).cpu().numpy()
            se_sec_np = (se_t / DT_SEC).squeeze(-1).cpu().numpy()
            fallback_frac = float(info["fallback_2p"].float().mean().item())

        gam_raw_sec_np = (gam_raw / DT_SEC).squeeze(-1).cpu().numpy()
        gam_port_sec_np = (gam_port / DT_SEC).squeeze(-1).cpu().numpy()

        qc = (q0 / s_coord).double()
        vc = (p0 / s_coord).double()
        gf64 = gam_port.double()

        H_lat_0 = opr64.H_cons_from_qv(qc, vc)
        diss_perp_total = torch.zeros(N, dtype=torch.float64, device=device)
        gate_step_trig_count = torch.zeros(N, dtype=torch.int64, device=device)
        substep_rescue_count = torch.zeros(N, dtype=torch.int64, device=device)
        hard_freeze_count = torch.zeros(N, dtype=torch.int64, device=device)
        qs_list, ps_list = [], []

        for _ in range(H_max):
            qn, vn = qc, vc
            step_diss_perp = torch.zeros(N, dtype=torch.float64, device=device)
            step_gate_max = torch.zeros(N, dtype=torch.float64, device=device)
            for _ in range(n_substeps):
                qn, vn, diag = opr64.step_qv(qn, vn, dt=dt_sub, context=gf64, calibrated=False)
                step_diss_perp = step_diss_perp + diag["diss_perp"]
                step_gate_max = torch.maximum(step_gate_max, diag["gate_perp"])

            bad = (~torch.isfinite(qn).all(-1)) | (~torch.isfinite(vn).all(-1)) | (qn.norm(dim=-1) > 1e5)
            if bad.any():
                substep_rescue_count += bad.long()
                qs_sub, vs_sub = qc[bad], vc[bad]
                gf_sub = gf64[bad]
                sub_diss = torch.zeros(int(bad.sum().item()), dtype=torch.float64, device=device)
                sub_gate = torch.zeros(int(bad.sum().item()), dtype=torch.float64, device=device)
                for _ in range(4 * n_substeps):
                    qs_sub, vs_sub, d_sub = opr64.step_qv(qs_sub, vs_sub, dt=0.25 * dt_sub, context=gf_sub, calibrated=False)
                    sub_diss = sub_diss + d_sub["diss_perp"]
                    sub_gate = torch.maximum(sub_gate, d_sub["gate_perp"])
                still_bad = (~torch.isfinite(qs_sub).all(-1)) | (~torch.isfinite(vs_sub).all(-1)) | (qs_sub.norm(dim=-1) > 1e12)
                if still_bad.any():
                    bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                    hard_freeze_count[bad_idx[still_bad]] += 1
                    qs_sub = torch.where(still_bad.unsqueeze(-1), qc[bad], qs_sub)
                    vs_sub = torch.where(still_bad.unsqueeze(-1), torch.zeros_like(vc[bad]), vs_sub)
                qn = qn.clone(); vn = vn.clone()
                qn[bad] = qs_sub; vn[bad] = vs_sub
                step_diss_perp = step_diss_perp.clone()
                step_gate_max = step_gate_max.clone()
                step_diss_perp[bad] = torch.nan_to_num(sub_diss, nan=0.0, posinf=0.0, neginf=0.0)
                step_gate_max[bad] = torch.nan_to_num(sub_gate, nan=0.0, posinf=1.0, neginf=0.0)

            diss_perp_total += step_diss_perp
            gate_step_trig_count += (step_gate_max > 0.0).long()
            qc, vc = qn, vn
            qs_list.append((qc * s_coord).float())
            ps_list.append((vc * s_coord).float())

        H_lat_end = opr64.H_cons_from_qv(qc, vc)
        v_min_est = float(opr64.V_net(torch.cat([qc, opr64.act_emb(qc.new_zeros((N, 1)))], dim=-1)).min().item())
        lat_E_retention = float(torch.median((H_lat_end - v_min_est + 1e-6) / (H_lat_0 - v_min_est + 1e-6)).item())

        qs = torch.stack(qs_list, dim=1)
        ps = torch.stack(ps_list, dim=1)
        init_feat = torch.cat([q0, p0], dim=-1).unsqueeze(1)
        roll_feat = torch.cat([qs, ps], dim=-1)
        feats_np = np.nan_to_num(torch.cat([init_feat, roll_feat], dim=1).cpu().numpy(), nan=0.0, posinf=1e6, neginf=-1e6)
        pred_phys, nn_dist = readout.predict(feats_np)

        res: dict[str, Any] = {"horizons": {}}
        d_arr = samp.damping
        b_arr = samp.energy_band
        for h in HORIZONS:
            all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)
            by_b = {
                f"{bv:g}": physical_and_motion_metrics(pred_phys[d_arr == bv, 1 : h + 1], truth[d_arr == bv, 1 : h + 1], omega_scale)
                for bv in sorted(set(d_arr.tolist()))
            }
            res["horizons"][str(h)] = {"all": all_m, "by_damping": by_b}

        # Detailed per-band port trigger rate & cumulative diss_perp (Fix #2)
        gate_step_np = gate_step_trig_count.cpu().numpy()
        diss_np = diss_perp_total.cpu().numpy()
        sub_resc_np = substep_rescue_count.cpu().numpy()
        freeze_np = hard_freeze_count.cpu().numpy()

        def pack_port_by_band(mask: np.ndarray | None = None) -> dict[str, Any]:
            idx = np.ones(N, dtype=bool) if mask is None else mask
            out_b = {
                "all": {
                    "frame_trigger_rate": float(gate_step_np[idx].mean() / H_max) if idx.any() else 0.0,
                    "traj_trigger_rate": float((gate_step_np[idx] > 0).mean()) if idx.any() else 0.0,
                    "mean_cum_diss_perp": float(diss_np[idx].mean()) if idx.any() else 0.0,
                    "median_cum_diss_perp": float(np.median(diss_np[idx])) if idx.any() else 0.0,
                }
            }
            for eb in sorted(set(int(v) for v in b_arr.tolist())):
                m = idx & (b_arr == eb)
                if not m.any():
                    continue
                out_b[f"band_{eb}"] = {
                    "count": int(m.sum()),
                    "frame_trigger_rate": float(gate_step_np[m].mean() / H_max),
                    "traj_trigger_rate": float((gate_step_np[m] > 0).mean()),
                    "mean_cum_diss_perp": float(diss_np[m].mean()),
                    "median_cum_diss_perp": float(np.median(diss_np[m])),
                }
            return out_b

        b0_mask = d_arr == 0.0
        b1_mask = np.isclose(d_arr, 1.0)
        res["diagnostics"] = {
            "damping_mode_eval": damping_mode_eval,
            "n_substeps": int(n_substeps),
            "n_fp_iters": int(n_fp_iters),
            "b0_gamma_raw_median": float(np.median(gam_raw_sec_np[b0_mask])) if b0_mask.any() else None,
            "b0_gamma_raw_p90": float(np.quantile(gam_raw_sec_np[b0_mask], 0.90)) if b0_mask.any() else None,
            "b0_gamma_port_median": float(np.median(gam_port_sec_np[b0_mask])) if b0_mask.any() else None,
            "b0_gamma_port_p90": float(np.quantile(gam_port_sec_np[b0_mask], 0.90)) if b0_mask.any() else None,
            "b1_gamma_raw_median": float(np.median(gam_raw_sec_np[b1_mask])) if b1_mask.any() else None,
            "b1_gamma_port_median": float(np.median(gam_port_sec_np[b1_mask])) if b1_mask.any() else None,
            "gamma_port_vs_true_b_rmse": float(np.sqrt(np.mean((gam_port_sec_np - d_arr) ** 2))),
            "gamma_raw_vs_true_b_rmse": float(np.sqrt(np.mean((gam_raw_sec_np - d_arr) ** 2))),
            "median_raw_by_true_b": {f"{bv:g}": float(np.median(gam_raw_sec_np[d_arr == bv])) for bv in sorted(set(d_arr.tolist()))},
            "median_port_by_true_b": {f"{bv:g}": float(np.median(gam_port_sec_np[d_arr == bv])) for bv in sorted(set(d_arr.tolist()))},
            "lam_median": float(np.median(lam_np)),
            "se_sec_median": float(np.median(se_sec_np)),
            "fallback_2p_frac": fallback_frac,
            "port_by_band_all": pack_port_by_band(None),
            "port_by_band_b0": pack_port_by_band(b0_mask) if b0_mask.any() else None,
            "frac_trajs_touched_tube": float((gate_step_np > 0).mean()),
            "mean_cum_diss_perp": float(diss_np.mean()),
            "max_cum_diss_perp": float(diss_np.max()),
            "nonfinite_substep_rescue_events": int(sub_resc_np.sum()),
            "nonfinite_substep_rescue_trajs": int((sub_resc_np > 0).sum()),
            "nonfinite_hard_freeze_events": int(freeze_np.sum()),
            "nonfinite_hard_freeze_trajs": int((freeze_np > 0).sum()),
            "latent_H_retention_median": lat_E_retention,
            "knn_nn_dist_end_median": float(np.nanmedian(nn_dist[:, -1])),
        }

        if b0_mask.any():
            res["phase_amp_split_b0"] = compute_phase_amp_split(pred_phys[b0_mask], truth[b0_mask], H_max)
        out[cname] = res
    return out


def run_layer23_harmonization(
    seed: int,
    z_und_cpu: torch.Tensor,
    model_s1: OfficialConvOPR32D,
    device: torch.device,
    dae_steps: int = 3500,
    harm_steps: int = 2800,
    n_substeps: int = 2,
    n_fp_iters: int = 6,
) -> tuple[OfficialConvOPR32D, dict[str, float]]:
    """Run Stage-2 pure-latent harmonization from frozen Stage-1 visual encoder."""
    model = copy.deepcopy(model_s1).to(device)
    model.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for p in model.projector.parameters():
        p.requires_grad_(False)
    for p in model.history_initializer.parameters():
        p.requires_grad_(False)

    dz_cal = fit_deadzone_projector(model, z_und_cpu, device=device, seed=seed, steps=dae_steps)
    print(f"[L23][seed={seed}] Layer-2 Deadzone calibrated: {dz_cal}", flush=True)

    model.opr.kappa = 0.05
    model.opr.beta_perp = 0.18
    model.opr.n_fp_iters = n_fp_iters
    for p in model.opr.parameters():
        p.requires_grad_(True)
    for p in model.opr.projector.parameters():
        p.requires_grad_(False)
    model.opr.gamma_scale.requires_grad_(False)
    model.opr.gamma_bias.requires_grad_(False)

    trainable = [p for p in model.opr.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1.0e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=harm_steps, eta_min=8e-6)

    z_und_dev = z_und_cpu.to(device)
    p_und_sg = p_interp_series(z_und_dev, 1.0)
    rng = np.random.default_rng(50000 + seed)
    t_h0 = time.time()

    for step in range(1, harm_steps + 1):
        H_long = 32 if step <= 600 else (44 if step <= 1400 else 56)
        H_short = 32

        tot_l = HISTORY + H_long + TARGET_TAIL
        ep_l = rng.integers(0, len(z_und_dev), size=32)
        s_l = rng.integers(0, z_und_dev.shape[1] - tot_l + 1, size=32)
        zw_l = torch.stack([z_und_dev[i, s : s + tot_l] for i, s in zip(ep_l, s_l)], dim=0)
        pw_l = torch.stack([p_und_sg[i, s : s + tot_l] for i, s in zip(ep_l, s_l)], dim=0)
        with torch.no_grad():
            q0_l, p0_l = model.initial_qp(zw_l[:, :HISTORY])
        qp_l, pp_l = rollout_substep_train(model, q0_l, p0_l, horizon=H_long, n_substeps=n_substeps)
        loss_long = F.mse_loss(qp_l, zw_l[:, HISTORY : HISTORY + H_long]) + F.mse_loss(pp_l, pw_l[:, HISTORY : HISTORY + H_long])

        tot_s = HISTORY + H_short + TARGET_TAIL
        ep_s = rng.integers(0, len(z_und_dev), size=32)
        s_s = rng.integers(0, z_und_dev.shape[1] - tot_s + 1, size=32)
        zw_s = torch.stack([z_und_dev[i, s : s + tot_s] for i, s in zip(ep_s, s_s)], dim=0)
        pw_s = torch.stack([p_und_sg[i, s : s + tot_s] for i, s in zip(ep_s, s_s)], dim=0)
        with torch.no_grad():
            q0_s, p0_s = model.initial_qp(zw_s[:, :HISTORY])
        qp_s, pp_s = rollout_substep_train(model, q0_s, p0_s, horizon=H_short, n_substeps=n_substeps)
        loss_short = F.mse_loss(qp_s, zw_s[:, HISTORY : HISTORY + H_short]) + F.mse_loss(pp_s, pw_s[:, HISTORY : HISTORY + H_short])

        H_bwd = 24
        t_end = HISTORY + H_short - 1
        q_end = zw_s[:, t_end]
        p_end_neg = -pw_s[:, t_end]
        qb_pred, pb_neg_pred = rollout_substep_train(model, q_end, p_end_neg, horizon=H_bwd, n_substeps=n_substeps)
        idx_bwd = [t_end - k for k in range(1, H_bwd + 1)]
        q_bwd_gt = zw_s[:, idx_bwd]
        p_bwd_neg_gt = -pw_s[:, idx_bwd]
        loss_bwd = F.mse_loss(qb_pred, q_bwd_gt) + F.mse_loss(pb_neg_pred, p_bwd_neg_gt)

        loss = 0.55 * loss_long + 0.30 * loss_short + 0.15 * loss_bwd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        opt.step()
        sch.step()

        if step % 700 == 0 or step == harm_steps:
            print(
                f"[L23][seed={seed}] harm step {step}/{harm_steps} H_long={H_long} "
                f"loss={loss.item():.5f} (long={loss_long.item():.5f} short={loss_short.item():.5f} bwd={loss_bwd.item():.5f}) "
                f"elapsed={time.time()-t_h0:.1f}s",
                flush=True,
            )

    model.eval()
    return model, dz_cal


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--include-test", action="store_true", help="Also run Test-* cohorts (keep False during Val-Long arm selection).")
    p.add_argument("--skip-harmonize", action="store_true", help="Only run zero-retrain arms (fast Val-Long check for M1 + dt/fp split).")
    p.add_argument("--z-thresh", type=float, default=2.0, help="SE gate z-threshold for M1.")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[L23] Starting verification on device={device} seeds={args.seeds} "
        f"include_test={args.include_test} skip_harmonize={args.skip_harmonize} z_thresh={args.z_thresh}",
        flush=True,
    )

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))

    cohorts: dict[str, InMemoryEpisodeSampler] = {
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341),
    }
    if args.include_test:
        cohorts["test_a_128"] = InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=341)
        cohorts["test_single_128"] = InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=341)
        cohorts["test_multi_768"] = InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=341)

    per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        ts = time.time()
        print(f"\n================ [L23] SEED {seed} ================", flush=True)
        ck_f = torch.load(L1_DIR / f"seed_{seed}/final_model.pt", map_location="cpu", weights_only=False)
        mod_f = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
        mod_f.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
        mod_f.load_state_dict(ck_f["model"], strict=True)
        mod_f.opr.kappa = 0.05
        mod_f.opr.beta_perp = 0.18
        mod_f.opr.n_fp_iters = 3
        mod_f.to(device).eval()

        z_und = encode_split_pixels(mod_f, und_tr.pixels, device)
        readout = fit_readout_from_sampler(mod_f, und_tr, device)
        encoded_cohorts = {
            cname: encode_split_pixels(mod_f, samp.pixels[:, :HISTORY], device)
            for cname, samp in cohorts.items()
        }

        cal_l2_only = recalibrate_existing_projector_layer2(mod_f, z_und, device)
        print(f"[L23][seed={seed}] Layer2-only recalibrated on final_model.pt: {cal_l2_only} (old was {ck_f['deadzone']})", flush=True)

        # Disentangled zero-retrain arms: isolate ledger (OLS2 vs M1 OLS3 vs M1 SE-gate),
        # isolate n_fp_iters (3 -> 6 at dt=1.0), isolate n_substeps (1 -> 2 at fp=3), and combined (2 substeps, 6 fp).
        arms_seed: dict[str, Any] = {
            "L2_dt1_fp3_Cons": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="none", n_substeps=1, n_fp_iters=3,
            ),
            "L2_dt1_fp3_OLS2": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols2", n_substeps=1, n_fp_iters=3,
            ),
            "L2_dt1_fp3_M1_OLS3": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3", n_substeps=1, n_fp_iters=3,
            ),
            "L2_dt1_fp3_M1_SEGate": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=1, n_fp_iters=3,
            ),
            "L2_dt1_fp6_M1_SEGate": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=1, n_fp_iters=6,
            ),
            "L2_dt05_fp3_M1_SEGate": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=2, n_fp_iters=3,
            ),
            "L2_dt05_fp6_M1_SEGate": evaluate_cohorts_substep(
                mod_f, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=2, n_fp_iters=6,
            ),
        }

        cal_l23 = None
        if not args.skip_harmonize:
            ck_s1 = torch.load(L1_DIR / f"seed_{seed}/stage1_latest.pt", map_location="cpu", weights_only=False)
            mod_s1 = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
            mod_s1.load_state_dict(ck_s1["model"], strict=True)
            mod_s1.to(device).eval()

            mod_l23, cal_l23 = run_layer23_harmonization(
                seed=seed, z_und_cpu=z_und, model_s1=mod_s1, device=device,
                dae_steps=3500, harm_steps=2800, n_substeps=2, n_fp_iters=6,
            )
            atomic_save_torch(
                {"model": mod_l23.state_dict(), "deadzone": cal_l23, "n_substeps": 2, "n_fp_iters": 6},
                args.out / f"seed_{seed}_layer23_model.pt",
            )

            arms_seed["L23_Harm_dt05_fp3_Cons"] = evaluate_cohorts_substep(
                mod_l23, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="none", n_substeps=2, n_fp_iters=3,
            )
            arms_seed["L23_Harm_dt05_fp6_Cons"] = evaluate_cohorts_substep(
                mod_l23, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="none", n_substeps=2, n_fp_iters=6,
            )
            arms_seed["L23_Harm_dt05_fp6_M1_OLS3"] = evaluate_cohorts_substep(
                mod_l23, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3", n_substeps=2, n_fp_iters=6,
            )
            arms_seed["L23_Harm_dt05_fp6_M1_SEGate"] = evaluate_cohorts_substep(
                mod_l23, readout, omega_scale, cohorts, encoded_cohorts, device,
                damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=2, n_fp_iters=6,
            )

        print(f"\n[L23][seed={seed}] Val-Long (384) H=320 summary:", flush=True)
        for aname, ad in arms_seed.items():
            vl = ad["val_long_384"]
            v320 = vl["horizons"]["320"]["all"]
            vb0 = vl["horizons"]["320"]["by_damping"]["0"]
            dg = vl["diagnostics"]
            er = vl["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
            pb0 = dg["port_by_band_b0"]
            b_trig = " ".join(f"B{b}:{pb0[f'band_{b}']['frame_trigger_rate']:.1%}" for b in range(4) if f"band_{b}" in pb0)
            print(
                f"  {aname:28s} | ValAll={v320['angle_mae_rad']:.4f}({v320['stopped_trajectory_count']}) "
                f"| b0={vb0['angle_mae_rad']:.4f}({vb0['stopped_trajectory_count']}) E_rat={er:.3f} "
                f"| b0_p90={dg['b0_gamma_port_p90']:.4f} b1_med={dg['b1_gamma_port_median']:.3f} "
                f"| diss={dg['mean_cum_diss_perp']:.4f} resc={dg['nonfinite_substep_rescue_events']}/{dg['nonfinite_hard_freeze_events']} "
                f"| trig[{b_trig}]",
                flush=True,
            )

        per_seed[f"seed_{seed}"] = {
            "seed": seed,
            "wall_sec": round(time.time() - ts, 2),
            "cal_layer2_only": cal_l2_only,
            "cal_layer23": cal_l23,
            "arms": arms_seed,
        }

    # Aggregate across requested seeds (fixed missing ["all"] key bug)
    agg = {}
    arm_names = list(next(iter(per_seed.values()))["arms"].keys())
    for aname in arm_names:
        agg_entry: dict[str, Any] = {
            "val_long_by_horizon": {
                h: mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["horizons"][h]["all"]["angle_mae_rad"] for s in args.seeds])
                for h in ("32", "80", "160", "320")
            },
            "val_long_b0_320_mae": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["horizons"]["320"]["by_damping"]["0"]["angle_mae_rad"] for s in args.seeds]),
            "val_long_320_stops": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["horizons"]["320"]["all"]["stopped_trajectory_count"] for s in args.seeds]),
            "val_long_b0_E_ratio": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"] for s in args.seeds]),
            "val_long_b0_gamma_port_p90": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["diagnostics"]["b0_gamma_port_p90"] for s in args.seeds]),
            "val_long_b1_gamma_port_med": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["diagnostics"]["b1_gamma_port_median"] for s in args.seeds]),
            "val_long_mean_cum_diss_perp": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["diagnostics"]["mean_cum_diss_perp"] for s in args.seeds]),
            "val_long_rescue_events": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["diagnostics"]["nonfinite_substep_rescue_events"] for s in args.seeds]),
            "val_long_hard_freeze_events": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["val_long_384"]["diagnostics"]["nonfinite_hard_freeze_events"] for s in args.seeds]),
        }
        if args.include_test:
            agg_entry["test_a_320_mae"] = mean_std([per_seed[f"seed_{s}"]["arms"][aname]["test_a_128"]["horizons"]["320"]["all"]["angle_mae_rad"] for s in args.seeds])
            agg_entry["test_single_320_mae"] = mean_std([per_seed[f"seed_{s}"]["arms"][aname]["test_single_128"]["horizons"]["320"]["all"]["angle_mae_rad"] for s in args.seeds])
            agg_entry["test_multi_320_mae"] = mean_std([per_seed[f"seed_{s}"]["arms"][aname]["test_multi_768"]["horizons"]["320"]["all"]["angle_mae_rad"] for s in args.seeds])
        agg[aname] = agg_entry

    out_summary = {
        "suite": "L1_Layer23_ValLong_Disentangled_M1",
        "seeds": args.seeds,
        "include_test": bool(args.include_test),
        "z_thresh": float(args.z_thresh),
        "wall_sec": round(time.time() - t0, 2),
        "aggregate": agg,
        "per_seed": per_seed,
    }
    out_path = args.out / ("summary_with_test.json" if args.include_test else "summary_val_long_seed0.json")
    atomic_save_json(out_summary, out_path)
    print(f"\n[L23] COMPLETED in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Item 3: Position Projection `q1 <- A(q1)` Pre-Check, Stage-2 In-Loop Training & Val-Long Evaluation.

Strictly follows `OPR结构修改四项_给执行AI_2026-12-10.md` (第 3 项):
  1. Runs on the version retained after Item 2 (`--no-metric` if Item 2 passed, else metric-enabled).
  2. Zero-training pre-check on real clean encodings:
       ratio = |(A(q) - q) . v_hat| / ||A(q) - q||
     If median > 0.3, increases `clean_recon_weight` in `fit_tangent_projector_core` (testing [2.0, 5.0, 10.0, 20.0])
     and records all before/after values transparently before proceeding.
  3. Trains Stage 2 (800 steps, horizons 24/32/44, w_flat=2.0, lr=2e-4) with `transverse_position_proj=True`
     (`q1 <- A(q1)` immediately after `step_conservative_qp`, recomputing `st1` if metric is enabled,
     followed by velocity `jacobian_proj`, `kappa=0.0`) active inside `step_qv` during training rollouts.
  4. Evaluates strictly on `Val-Long` (`CentKFit_SE20`, `CentF18_SE20`, `CentF18_Cons`, 2 substeps, 6 fp iters,
     zero silent non-finite rescue), reporting:
       - Triple criterion (`b0_320 <= 0.205`, `stops == 0/384`, `late_80step_phase_aligned_angle_mae <= 0.098`)
       - Rollout `||r||` median vs real encoding `||r||`
       - Per-energy-band period error and `#(|lag| >= 8 frames)` using Z3 with `+-40` frame search window.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

from long_opr_backbone import (  # noqa: E402
    HISTORY,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    encode_split_pixels,
    fit_tangent_projector_core,
)
from opr_models import DenoisingManifoldProjector, centered_velocity_5pt  # noqa: E402
from server_diag_g0_seed0 import compute_projector_jacobian_and_local_dim  # noqa: E402
from server_exp_c1a_seed0 import (  # noqa: E402
    L1_DIR,
    measure_one_step_and_projector_stats,
    measure_transverse_idempotence,
    train_stage2_c1_c2,
)
from server_exp_m2_seed0 import fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402

OUT_DIR = SSD / "opr_wm_20261202/results/exp_item0_3_seed0"


@torch.no_grad()
def eval_tangential_drift(proj: DenoisingManifoldProjector, qf: torch.Tensor, vf: torch.Tensor) -> dict[str, Any]:
    aq = proj(qf)
    dq = aq - qf
    dq_norm = dq.norm(dim=-1)
    v_norm = vf.norm(dim=-1)
    valid = (dq_norm > 1e-12) & (v_norm > 1e-12)
    cos_abs = ((dq[valid] * vf[valid]).sum(dim=-1).abs() / (dq_norm[valid] * v_norm[valid])).cpu().numpy()
    rn = dq_norm.cpu().numpy()
    return {
        "n_points": int(len(qf)),
        "n_valid": int(valid.sum().item()),
        "tangential_share_p10": float(np.quantile(cos_abs, 0.10)),
        "tangential_share_p50": float(np.median(cos_abs)),
        "tangential_share_p90": float(np.quantile(cos_abs, 0.90)),
        "tangential_share_mean": float(np.mean(cos_abs)),
        "r_norm_normalized_p50": float(np.median(rn)),
        "r_norm_normalized_p99": float(np.quantile(rn, 0.99)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", type=str, default="item3_posproj")
    p.add_argument("--s1-dir", type=Path, default=L1_DIR)
    p.add_argument("--no-metric", action="store_true")
    p.add_argument("--w-jac", type=float, default=0.003)
    p.add_argument("--horizons", type=int, nargs=3, default=[24, 32, 44])
    p.add_argument("--harm-steps", type=int, default=800)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    metric_enabled = not bool(args.no_metric)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Item3] Starting tag={args.tag} seed={args.seed} metric_enabled={metric_enabled} on {device}", flush=True)

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)
    cohorts = {"val_long_384": val_long}

    s1_ckpt_path = args.s1_dir / f"seed_{args.seed}/stage1_latest.pt"
    ck_s1 = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
    mod_s1 = OfficialConvOPR32D(
        latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp", metric_enabled=metric_enabled
    )
    mod_s1.load_state_dict(ck_s1["model"], strict=True)
    mod_s1.to(device).eval()

    z_und = encode_split_pixels(mod_s1, und_tr.pixels, device)
    b0_val_mask = val_long.damping == 0.0
    z_val_b0 = encode_split_pixels(mod_s1, val_long.pixels[b0_val_mask], device)

    s_coord = float(mod_s1.coord_scale)
    qn_tr = (z_und / s_coord).to(device)
    dt_tr = torch.ones((len(qn_tr), qn_tr.shape[1] - 1, 1), device=device)
    vn_tr = centered_velocity_5pt(qn_tr, dt_tr, order=4)
    qf_tr = qn_tr[:, 2:-2].reshape(-1, 32)
    vf_tr = vn_tr.reshape(-1, 32)

    qn_vb0 = (z_val_b0 / s_coord).to(device)
    dt_vb0 = torch.ones((len(qn_vb0), qn_vb0.shape[1] - 1, 1), device=device)
    vn_vb0 = centered_velocity_5pt(qn_vb0, dt_vb0, order=4)
    qf_vb0 = qn_vb0[:, 2:-2].reshape(-1, 32)
    vf_vb0 = vn_vb0.reshape(-1, 32)

    # ── Zero-Training Pre-Check on Tangential Component of A(q) - q ──
    candidate_weights = [0.5, 2.0, 5.0, 10.0, 20.0]
    precheck_trials: list[dict[str, Any]] = []
    chosen_proj = None
    chosen_cal = None
    chosen_w_clean = 0.5

    for w_clean in candidate_weights:
        proj_c, cal_c = fit_tangent_projector_core(
            qf=qf_tr,
            vf=vf_tr,
            latent_dim=32,
            hidden_dim=224,
            bottleneck_dim=16,
            device=device,
            seed=args.seed,
            steps=args.dae_steps,
            w_jac=args.w_jac,
            clean_recon_weight=w_clean,
        )
        td_tr = eval_tangential_drift(proj_c, qf_tr, vf_tr)
        td_val = eval_tangential_drift(proj_c, qf_vb0, vf_vb0)
        rk_c = compute_projector_jacobian_and_local_dim(proj_c, qf_tr)
        trial_rec = {
            "clean_recon_weight": w_clean,
            "deadzone": cal_c,
            "undamped_train": td_tr,
            "val_long_b0": td_val,
            "eff_rank_p50": rk_c["jacobian_eff_rank_gt05"]["p50"],
            "trace_p50": rk_c["jacobian_trace"]["p50"],
        }
        precheck_trials.append(trial_rec)
        print(
            f"[Item3 Pre-Check] clean_recon_w={w_clean:g} | train |(A(q)-q).v_hat|/||A(q)-q|| p50={td_tr['tangential_share_p50']:.4f} "
            f"| val_b0 p50={td_val['tangential_share_p50']:.4f} | r_norm_p50={td_tr['r_norm_normalized_p50']:.5f} "
            f"| eff_rank_p50={trial_rec['eff_rank_p50']:.1f}",
            flush=True,
        )
        chosen_proj, chosen_cal, chosen_w_clean = proj_c, cal_c, w_clean
        # Check criterion on both train and Val-Long b=0 real encodings: median <= 0.3
        if max(td_tr["tangential_share_p50"], td_val["tangential_share_p50"]) <= 0.3:
            break

    precheck_info = {
        "threshold_median": 0.3,
        "refit_triggered": chosen_w_clean > 0.5,
        "selected_clean_recon_weight": chosen_w_clean,
        "trials": precheck_trials,
    }

    # ── Stage-2 Training with `transverse_position_proj=True` and `kappa=0.0` Inside Training Loop ──
    ckpt_out = args.out / f"seed_{args.seed}_{args.tag}.pt"
    t_s2 = time.time()
    mod, dz_cal, train_log = train_stage2_c1_c2(
        seed=args.seed,
        z_und_cpu=z_und,
        model_s1=mod_s1,
        device=device,
        transverse_mode="jacobian_proj",
        w_jac=args.w_jac,
        horizons=tuple(args.horizons),
        dae_steps=args.dae_steps,
        harm_steps=args.harm_steps,
        w_flat=args.w_flat,
        lr=args.lr,
        kappa=0.0,
        position_proj=True,
        clean_recon_weight=chosen_w_clean,
        prefit_projector=(chosen_proj, chosen_cal),
        ckpt_prefix=ckpt_out,
    )
    stage2_train_wall_sec = round(time.time() - t_s2, 2)
    atomic_save_torch(
        {
            "model": mod.state_dict(),
            "deadzone": dz_cal,
            "metric_enabled": metric_enabled,
            "transverse_mode": "jacobian_proj",
            "position_proj": True,
            "kappa": 0.0,
            "w_jac": args.w_jac,
            "clean_recon_weight": chosen_w_clean,
            "horizons": list(args.horizons),
        },
        ckpt_out,
    )

    readout_fd4 = fit_readout_fd4_from_encoded(z_und, und_tr.states)
    encoded_cohorts = {"val_long_384": encode_split_pixels(mod, val_long.pixels[:, :HISTORY], device)}
    proj_rank = compute_projector_jacobian_and_local_dim(mod.opr.projector, qf_tr)
    idemp = measure_transverse_idempotence(mod, z_und.to(device))
    one_step_and_proj = measure_one_step_and_projector_stats(
        mod, z_und, val_long.pixels[b0_val_mask], val_long.energy_band[b0_val_mask], device, n_substeps=2, n_fp_iters=6
    )

    eval_configs = [
        ("CentF18_Cons",  "centered_f18",      "none"),
        ("CentF18_SE20",  "centered_f18",      "ols3_se"),
        ("CentKFit_SE20", "centered_f18_kfit", "ols3_se"),
    ]
    arms: dict[str, Any] = {}
    print(f"\n================ [{args.tag} SUMMARY (seed {args.seed}, metric_enabled={metric_enabled})] ================", flush=True)
    for ename, sm, dm in eval_configs:
        res = evaluate_m34_arm(
            mod, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            start_mode=sm, damping_mode_eval=dm, z_thresh=2.0,
            n_substeps=2, n_fp_iters=6, transverse_mode="jacobian_proj",
            transverse_position_proj=True, kappa_override=0.0,
        )
        arms[ename] = res
        vl = res["val_long_384"]
        h320_all = vl["horizons"]["320"]["all"]
        h320_b0 = vl["horizons"]["320"]["by_damping"]["0"]
        ps = vl["phase_amp_split_b0"]
        dg = vl["diagnostics"]
        z3_40 = ps["z3_phase_lag_analysis_pm40"]
        print(
            f"  {ename:14s} | ValAll320={h320_all['angle_mae_rad']}({h320_all['stopped_trajectory_count']}) "
            f"| b0_320={h320_b0['angle_mae_rad']}({h320_b0['stopped_trajectory_count']}) "
            f"lateRaw={ps['late_80step_raw_angle_mae']} lateAligned={ps['late_80step_phase_aligned_angle_mae']} "
            f"| b_RMSE={dg['gamma_port_vs_true_b_rmse']:.4f} "
            f"r_med(norm/raw)={dg['b0_rollout_r_norm_normalized_median']}/{dg['b0_rollout_r_norm_raw_z_median']} "
            f"lag>=8(pm40)={z3_40['n_traj_abs_lag_ge_8']}/64 nonfinite={dg['nonfinite_trajectory_count']}/{dg['nonfinite_step_events']}",
            flush=True,
        )

    ckfit = arms["CentKFit_SE20"]["val_long_384"]
    b0_mae = ckfit["horizons"]["320"]["by_damping"]["0"]["angle_mae_rad"]
    stops_all = ckfit["horizons"]["320"]["all"]["stopped_trajectory_count"]
    nf_all = ckfit["diagnostics"]["nonfinite_trajectory_count"]
    late_aligned = ckfit["phase_amp_split_b0"]["late_80step_phase_aligned_angle_mae"]
    criterion_passed = (
        (nf_all == 0)
        and (b0_mae is not None and b0_mae <= 0.205)
        and (stops_all == 0)
        and (late_aligned is not None and late_aligned <= 0.098)
    )

    out_summary = {
        "suite": f"Item3_PositionProj_{args.tag}",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "metric_enabled": metric_enabled,
        "position_proj": True,
        "effective_kappa": 0.0,
        "ckpt": str(ckpt_out),
        "precheck_tangential_drift": precheck_info,
        "stage2_train_wall_sec": stage2_train_wall_sec,
        "deadzone": dz_cal,
        "projector_rank": proj_rank,
        "transverse_idempotence": idemp,
        "one_step_and_projector_stats": one_step_and_proj,
        "criterion_check": {
            "b0_320_angle_mae_rad": b0_mae,
            "b0_320_target_max": 0.205,
            "stopped_trajectory_count": stops_all,
            "stopped_target": 0,
            "nonfinite_trajectory_count": nf_all,
            "late_80step_phase_aligned_angle_mae": late_aligned,
            "late_80step_phase_aligned_target_max": 0.098,
            "passed_all_three": bool(criterion_passed),
        },
        "train_log": train_log,
        "arms": arms,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = args.out / f"summary_{args.tag}_seed{args.seed}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[Item3] Criterion passed={criterion_passed} | COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

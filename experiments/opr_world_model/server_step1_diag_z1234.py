"""Step 1 Combined Zero-Training Diagnostics: Z1, Z2, Z3, Z4 (strictly Val-Long, ZERO Test-*).

Follows `OPR下一步诊断与构造_给执行AI_2026-12-09.md` (第一步):
  - Z1: Missing attribution arms on L1 3 retrained checkpoints (Val-Long):
        M3_CentF18_LegacyPort_dt05_SE, M3_CentF18_PortOff_dt05_Cons,
        M34_CentF18_ConserveE_dt05_halfbeta_SE (beta_perp=0.09), plus reference arms.
  - Z2: Projector Jacobian effective rank (>0.5) & trace vs label-free 20-NN local PCA
        (99% variance) on L1 (seed 0 retrained) & L3 (seed 0 exp_m5_l3_seed0);
        plus L1 real-encoding ||J_r v|| / ||v|| and 320-step rollout port statistics.
  - Z3: Phase lag (frames -> relative period error) by energy band + Spearman rank correlation
        with per-trajectory initial energy error (extracted on L1 Val-Long b=0).
  - Z4: Damping gating trade-off curve on L1 (3 retrained seeds) & L2 (3 refined seeds) Val-Long:
        clamp-only vs SE 1.0 vs SE 2.0 vs truncated-normal posterior mean, reporting b=0, 0.05, 0.1.
"""
from __future__ import annotations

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

from long_l3_anisotropic_cartpole_20k import HighCapEncoder64, encode_pixels_all, load_or_build_dataset  # noqa: E402
from long_opr_backbone import (  # noqa: E402
    HISTORY,
    SEEN_H5,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    encode_split_pixels,
)
from opr_models import DenoisingManifoldProjector, OPRPredictor  # noqa: E402
from server_anisotropic_cartpole import DT as L3_DT  # noqa: E402
from server_diag_g0_seed0 import (  # noqa: E402
    compute_projector_jacobian_and_local_dim,
    diag_z2_l1_full,
)
from server_exp_m2_seed0 import fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402
from server_exp_m5_l3_seed0 import TangentProjectedCayleyPort  # noqa: E402

M2_DIR = SSD / "opr_wm_20261202/results/exp_m2_seed0"
L2_DIR = SSD / "opr_wm_20261202/results/exp_l2_m134_verify"
L3_RUN_DIR = SSD / "opr_wm_20261202/long_runs/l3_anisotropic_cartpole_15k"
L3_M5_DIR = SSD / "opr_wm_20261202/results/exp_m5_l3_seed0"
OUT_DIR = SSD / "opr_wm_20261202/results/diag_step1_z1234"


def load_l1_or_l2_model(ckpt_path: Path, device: torch.device) -> OfficialConvOPR32D:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    mod.load_state_dict(ck["model"], strict=True)
    mod.opr.kappa = 0.05
    mod.opr.beta_perp = 0.18
    mod.opr.n_fp_iters = 6
    mod.to(device).eval()
    return mod


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Z1234] Starting Step-1 zero-training diagnostics (Z1, Z2, Z3, Z4) on {device}", flush=True)

    # Load ONLY train splits (for readout & Z2 real encodings) + Val-Long (strictly zero Test-*)
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    seen_pos_tr = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81, only_positive_damping=True)
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)
    cohorts = {"val_long_384": val_long}

    results: dict[str, Any] = {
        "suite": "Step1_ZeroTraining_Diagnostics_Z1_Z2_Z3_Z4",
        "z1_l1_attribution": {},
        "z2_projector_rank_and_port": {},
        "z3_phase_lag_summary": {},
        "z4_gating_tradeoff": {"l1": {}, "l2": {}},
    }

    # ── L1 3 retrained seeds: Z1 + Z2 (seed 0) + Z3 + Z4 (L1) ──────────────────
    for seed in (0, 1, 2):
        ckpt = M2_DIR / f"seed_{seed}_m2_m4conserve_wflat2.pt"
        print(f"\n[Z1234][L1 seed={seed}] Loading {ckpt}", flush=True)
        mod = load_l1_or_l2_model(ckpt, device)
        z_und = encode_split_pixels(mod, und_tr.pixels, device)
        readout = fit_readout_fd4_from_encoded(z_und, und_tr.states)
        z_val_hist = encode_split_pixels(mod, val_long.pixels[:, :HISTORY], device)
        enc_cohorts = {"val_long_384": z_val_hist}

        # Z1 missing arms + reference arms
        z1_configs = [
            ("M3_CentF18_LegacyPort_dt05_SE",          "centered_f18",      "ols3_se", "legacy_diss", 2, 6, None),
            ("M3_CentF18_PortOff_dt05_Cons",           "centered_f18",      "none",    "off",         2, 6, None),
            ("M34_CentF18_ConserveE_dt05_halfbeta_SE", "centered_f18",      "ols3_se", "conserve_e",  2, 6, 0.09),
            ("M34_CentF18_ConserveE_dt05_SE_ref",      "centered_f18",      "ols3_se", "conserve_e",  2, 6, 0.18),
            ("M34_CentKFit_ConserveE_dt05_SE_ref",     "centered_f18_kfit", "ols3_se", "conserve_e",  2, 6, 0.18),
        ]
        z1_seed = {}
        for aname, sm, dm, tm, nsub, nfp, bp in z1_configs:
            r = evaluate_m34_arm(
                mod, readout, omega_scale, cohorts, enc_cohorts, device,
                start_mode=sm, damping_mode_eval=dm, z_thresh=2.0,
                n_substeps=nsub, n_fp_iters=nfp, transverse_mode=tm, beta_perp_override=bp,
            )["val_long_384"]
            z1_seed[aname] = r
            h320_all = r["horizons"]["320"]["all"]
            h320_b0 = r["horizons"]["320"]["by_damping"]["0"]
            er = r["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
            print(
                f"  [Z1 s={seed}] {aname:40s} | ValAll={h320_all['angle_mae_rad']:.4f}({h320_all['stopped_trajectory_count']:2d}) "
                f"| b0={h320_b0['angle_mae_rad']:.4f}({h320_b0['stopped_trajectory_count']:2d}) E_rat={er:.3f} "
                f"diss={r['diagnostics']['mean_cum_diss_perp']:.4f}",
                flush=True,
            )
        results["z1_l1_attribution"][f"seed_{seed}"] = z1_seed

        # Z3 summary extracted cleanly from both CentF18 and CentKFit
        results["z3_phase_lag_summary"][f"seed_{seed}"] = {
            "CentF18_SE": z1_seed["M34_CentF18_ConserveE_dt05_SE_ref"]["phase_amp_split_b0"]["z3_phase_lag_analysis"],
            "CentKFit_SE": z1_seed["M34_CentKFit_ConserveE_dt05_SE_ref"]["phase_amp_split_b0"]["z3_phase_lag_analysis"],
        }
        if seed == 0:
            for ktag in ("CentF18_SE", "CentKFit_SE"):
                z3d = results["z3_phase_lag_summary"]["seed_0"][ktag]
                bstr = " ".join(
                    f"B{b}={z3d['by_energy_band'][f'band_{b}']['period_rel_err_median']:+.4f}({z3d['by_energy_band'][f'band_{b}']['lag_frames_median']:+.1f}f)"
                    for b in range(4)
                )
                print(
                    f"  [Z3 s=0 {ktag:11s}] {bstr} | "
                    f"rho(per,signed_initE)={z3d['spearman_period_err_vs_signed_init_E_err']['rho']:+.3f} "
                    f"rho(|per|,|initE|)={z3d['spearman_abs_period_err_vs_abs_init_E_err']['rho']:+.3f}",
                    flush=True,
                )

        # Z2 on L1 seed 0
        if seed == 0:
            b0_mask = val_long.damping == 0.0
            z_val_b0_h = z_val_hist[torch.from_numpy(b0_mask)].to(device)
            z2_l1 = diag_z2_l1_full(mod, z_und.to(device), z_val_b0_h, n_substeps=2, n_fp_iters=6, z_thresh=2.0)
            results["z2_projector_rank_and_port"]["l1_seed_0"] = z2_l1
            jl = z2_l1["jacobian_and_local_dim"]
            pb = z2_l1["rollout_320_port_behavior"]
            print(
                f"  [Z2 L1 s=0] eff_rank(>0.5) p50={jl['jacobian_eff_rank_gt05']['p50']:.1f} p90={jl['jacobian_eff_rank_gt05']['p90']:.1f} "
                f"| trace p50={jl['jacobian_trace']['p50']:.2f} | local_20NN_PCA99 p50={jl['local_pca_dim']['p50']:.1f} "
                f"| ||J_r v||/||v|| p50={z2_l1['real_encoding_jr_v_over_v']['p50']:.4f}",
                flush=True,
            )
            print(
                f"  [Z2 L1 s=0 rollout] gate p10/p50/p90={pb['gate_val']['p10']:.4f}/{pb['gate_val']['p50']:.4f}/{pb['gate_val']['p90']:.4f} "
                f"| trig_r={pb['gate_r_trigger_frac']:.1%} trig_v={pb['gate_v_trigger_frac']:.1%} "
                f"| ||r||/tau_r p50={pb['r_over_tau_r']['p50']:.2f} "
                f"| turn_deg(w/v) p50={pb['turn_angle_w_deg']['p50']:.2f}/{pb['turn_angle_v_deg']['p50']:.2f}",
                flush=True,
            )

        # Z4 on L1 seed (reuse SE2.0 from Z1, run clamp, se1.0, trunc_norm)
        z4_l1_seed = {"se2.0": z1_seed["M34_CentKFit_ConserveE_dt05_SE_ref"]}
        for gname, dmode in [("clamp", "ols3"), ("se1.0", "ols3_se1.0"), ("trunc_norm", "ols3_trunc_norm")]:
            z4_l1_seed[gname] = evaluate_m34_arm(
                mod, readout, omega_scale, cohorts, enc_cohorts, device,
                start_mode="centered_f18_kfit", damping_mode_eval=dmode, z_thresh=2.0,
                n_substeps=2, n_fp_iters=6, transverse_mode="conserve_e",
            )["val_long_384"]
        results["z4_gating_tradeoff"]["l1"][f"seed_{seed}"] = z4_l1_seed
        for gname in ("clamp", "se1.0", "se2.0", "trunc_norm"):
            r = z4_l1_seed[gname]
            h320 = r["horizons"]["320"]
            print(
                f"  [Z4 L1 s={seed}] {gname:10s} | all={h320['all']['angle_mae_rad']:.4f}({h320['all']['stopped_trajectory_count']:2d}) "
                f"| b0={h320['by_damping']['0']['angle_mae_rad']:.4f} "
                f"b0.05={h320['by_damping']['0.05']['angle_mae_rad']:.4f} "
                f"b0.1={h320['by_damping']['0.1']['angle_mae_rad']:.4f} "
                f"| b_RMSE={r['diagnostics']['gamma_port_vs_true_b_rmse']:.4f}",
                flush=True,
            )

    # ── Z4 on L2 3 refined checkpoints (Val-Long) ──────────────────────────────
    for seed in (0, 1, 2):
        ckpt_l2 = L2_DIR / f"puredamped_only_seed_{seed}_m2parity.pt"
        print(f"\n[Z1234][L2 seed={seed}] Loading {ckpt_l2}", flush=True)
        mod_l2 = load_l1_or_l2_model(ckpt_l2, device)
        z_tr_l2 = encode_split_pixels(mod_l2, seen_pos_tr.pixels, device)
        readout_l2 = fit_readout_fd4_from_encoded(z_tr_l2, seen_pos_tr.states)
        z_val_l2 = encode_split_pixels(mod_l2, val_long.pixels[:, :HISTORY], device)
        enc_cohorts_l2 = {"val_long_384": z_val_l2}

        z4_l2_seed = {}
        for gname, dmode in [("clamp", "ols3"), ("se1.0", "ols3_se1.0"), ("se2.0", "ols3_se"), ("trunc_norm", "ols3_trunc_norm")]:
            r = evaluate_m34_arm(
                mod_l2, readout_l2, omega_scale, cohorts, enc_cohorts_l2, device,
                start_mode="centered_f18_kfit", damping_mode_eval=dmode, z_thresh=2.0,
                n_substeps=2, n_fp_iters=6, transverse_mode="conserve_e",
            )["val_long_384"]
            z4_l2_seed[gname] = r
            h320 = r["horizons"]["320"]
            print(
                f"  [Z4 L2 s={seed}] {gname:10s} | all={h320['all']['angle_mae_rad']:.4f}({h320['all']['stopped_trajectory_count']:2d}) "
                f"| b0={h320['by_damping']['0']['angle_mae_rad']:.4f} "
                f"b0.05={h320['by_damping']['0.05']['angle_mae_rad']:.4f} "
                f"b0.1={h320['by_damping']['0.1']['angle_mae_rad']:.4f} "
                f"| b_RMSE={r['diagnostics']['gamma_port_vs_true_b_rmse']:.4f}",
                flush=True,
            )
        results["z4_gating_tradeoff"]["l2"][f"seed_{seed}"] = z4_l2_seed

    # ── Z2 on L3 seed 0 (first two items: Jacobian effective rank & 20-NN local PCA) ──
    print("\n[Z1234][Z2 L3 seed=0] Loading exp_m5_l3_seed0 checkpoint", flush=True)
    l3_data = load_or_build_dataset(L3_RUN_DIR / "cartpole_dataset_cache.npz", n_tr=160, n_te=48)
    ck_s1_l3 = torch.load(L3_RUN_DIR / "seed_0/stage1_latest.pt", map_location="cpu", weights_only=False)
    ck_m5_l3 = torch.load(L3_M5_DIR / "seed_0_m5_v2_model.pt", map_location="cpu", weights_only=False)

    q_dim_l3 = 24
    enc_l3 = HighCapEncoder64(q_dim=q_dim_l3).to(device)
    enc_l3.load_state_dict(ck_s1_l3["enc"], strict=True)
    enc_l3.eval()

    opr_l3 = OPRPredictor(
        latent_dim=q_dim_l3, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=L3_DT, p_scale=1.0, n_fp_iters=4, metric_enabled=True, transverse_enabled=True,
        kappa=0.25, beta_perp=0.25, bottleneck_dim=12, damping_mode="cayley_lowrank",
        context_dim=1, cayley_rank=1, transverse_conserve_energy=True, cayley_unit_direction=True,
    ).to(device)
    opr_l3.cayley_port = TangentProjectedCayleyPort(latent_dim=q_dim_l3, rank=1, hidden_dim=96).to(device)
    opr_l3.load_state_dict(ck_m5_l3["opr"], strict=True)
    opr_l3.eval()

    # Use train encodings (128 train groups, same pool projector was fit on)
    q_l3_tr = encode_pixels_all(enc_l3, l3_data["train"]["pixels"][: 128 * 4], device).to(device)
    q_l3_pool = q_l3_tr[:, 2:-2].reshape(-1, q_dim_l3)
    z2_l3 = compute_projector_jacobian_and_local_dim(opr_l3.projector, q_l3_pool)
    results["z2_projector_rank_and_port"]["l3_seed_0"] = z2_l3
    print(
        f"  [Z2 L3 s=0] eff_rank(>0.5) p50={z2_l3['jacobian_eff_rank_gt05']['p50']:.1f} p90={z2_l3['jacobian_eff_rank_gt05']['p90']:.1f} "
        f"| trace p50={z2_l3['jacobian_trace']['p50']:.2f} | local_20NN_PCA99 p50={z2_l3['local_pca_dim']['p50']:.1f}",
        flush=True,
    )

    results["wall_sec"] = round(time.time() - t0, 2)
    out_path = OUT_DIR / "z1234_summary.json"
    atomic_save_json(results, out_path)
    print(f"\n[Z1234] ALL STEP-1 DIAGNOSTICS COMPLETED in {results['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

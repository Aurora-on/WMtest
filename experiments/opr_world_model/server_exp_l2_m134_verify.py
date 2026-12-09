"""Priority-2 Verification: Zero-Retraining M1 + M3 + M4 Audit on L2 Pure-Damped & Unstaged Checkpoints (3 Seeds).

Directly tests the deferred hypothesis in `OPR方法构造问题与改进_给执行AI_2026-12-08.md`:
  "L2 纯耗散训练：等 M1、M2 完成后再看，现有偏差很可能就是比例失配。"

Evaluates all 6 existing 20,000-step L2 checkpoints (`puredamped_only` seeds {0,1,2} — trained with
ZERO `b=0` videos — and `unstaged_all6` seeds {0,1,2}) with ZERO weight updates:
  1. Measures the M1 3-parameter ledger kinetic-to-potential ratio `lambda` (`p10, p50, p90`) and
     compares 2-parameter (`OLS2`) vs 3-parameter (`M1 OLS3` & `M1 SE(2.0)`) damping estimates across
     all 6 true damping regimes `b in {0, 0.05, 0.1, 0.2, 0.5, 1.0}` (specifically testing `b=0` false
     positives and `b=1.0` underestimation `0.75-0.89 -> ~1.00`).
  2. Evaluates 4 progression arms on `Val-Long (384)`, `Test-A (128, unseen b=0!)`, `Test-Single (128)`,
     and `Test-Multi (768)`, fitting readouts strictly on each route's own training split (`seen_pos`
     for `puredamped_only`, `seen_all6` for `unstaged_all6`, zero `b=0` leakage!):
       - `Legacy_OLS2_OldStart_dt1`      : Original L2 zero-shot protocol (2-param OLS2, old initial_qp, legacy port, dt=1, fp=3)
       - `M1_SEGate_OldStart_dt1_fp6`    : M1 3-param ledger + SE(2.0) gate + fp=6 (isolating M1 + solver tightening)
       - `M134_CentF18_ConserveE_dt05_SE`: M1 + M3 (frame-18 centered fd4) + M4 (norm-preserving port, dt=0.5, fp=6)
       - `M134_CentKFit_ConserveE_dt05_SE`: Locked L1 winner configuration (M1 + M3 CentKFit + M4 ConserveE, dt=0.5, fp=6)
"""
from __future__ import annotations

import json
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
    DT_SEC,
    HISTORY,
    SEEN_H5,
    SINGLE_H5,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    encode_split_pixels,
    fit_readout_from_sampler,
)
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)
from server_exp_m2_seed0 import fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402
from server_verify_l1_layer23_fix import mean_std, recalibrate_existing_projector_layer2  # noqa: E402

L2_DIR = SSD / "opr_wm_20261202/long_runs/l2_parity_tier2_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_l2_m134_verify"


@torch.no_grad()
def audit_l2_ledger(model: OfficialConvOPR32D, z_hist: torch.Tensor, true_b: np.ndarray, device: torch.device) -> dict[str, Any]:
    N = len(z_hist)
    qn = (z_hist[:, :HISTORY].to(device) / float(model.coord_scale)).double()
    opr64 = model.opr.double().eval()
    dt_ones = qn.new_ones((N, HISTORY - 1, 1))

    g2_f, _, se2_f, _ = estimate_riemannian_history_damping(
        opr64, qn, dt_ones, deriv_order=4, cond_max=30.0, force_2param=True, return_info=True
    )
    g3_f, lam3, se3_f, info3 = estimate_riemannian_history_damping(
        opr64, qn, dt_ones, deriv_order=4, cond_max=30.0, force_2param=False, return_info=True
    )
    g3_se_f = gate_damping_by_se(g3_f, se3_f, z_thresh=2.0)

    g2 = np.maximum(g2_f.squeeze(-1).cpu().numpy() / DT_SEC, 0.0)
    g3_raw = g3_f.squeeze(-1).cpu().numpy() / DT_SEC
    g3 = np.maximum(g3_raw, 0.0)
    g3_se = g3_se_f.squeeze(-1).cpu().numpy() / DT_SEC
    lam_np = lam3.squeeze(-1).cpu().numpy()
    fb_frac = float(info3["fallback_2p"].float().mean().item())

    H_int = (info3["K_raw"] + info3["V_raw"]).cpu().numpy()
    K_int = np.maximum(info3["K_raw"].mean(dim=1).cpu().numpy(), 1e-12)
    flat_med = float(np.median(np.std(H_int, axis=1) / K_int))

    by_b = {}
    for bv in sorted(set(true_b.tolist())):
        m = true_b == bv
        by_b[f"{bv:g}"] = {
            "ols2_median": float(np.median(g2[m])),
            "ols2_p90": float(np.quantile(g2[m], 0.90)),
            "m1_ols3_raw_median": float(np.median(g3_raw[m])),
            "m1_ols3_clamp_p90": float(np.quantile(g3[m], 0.90)),
            "m1_se20_median": float(np.median(g3_se[m])),
            "m1_se20_nonzero_frac": float(np.mean(g3_se[m] > 0.0)),
        }

    return {
        "window_flatness_fd4_median": flat_med,
        "lambda_quantiles": {
            "p10": float(np.quantile(lam_np, 0.10)),
            "p50": float(np.quantile(lam_np, 0.50)),
            "p90": float(np.quantile(lam_np, 0.90)),
        },
        "fallback_2p_frac": fb_frac,
        "ols2_rmse": float(np.sqrt(np.mean((g2 - true_b) ** 2))),
        "m1_ols3_rmse": float(np.sqrt(np.mean((g3 - true_b) ** 2))),
        "m1_se20_rmse": float(np.sqrt(np.mean((g3_se - true_b) ** 2))),
        "by_true_b": by_b,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[L2-M134] Starting zero-retraining M1+M3+M4 verification across all 6 L2 checkpoints on {device}", flush=True)

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    del und_tr

    seen_pos = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81, only_positive_damping=True)
    seen_all6 = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81, only_positive_damping=False)
    cohorts = {
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341),
        "test_a_128": InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=341),
        "test_single_128": InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=341),
        "test_multi_768": InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=341),
    }

    all_routes: dict[str, Any] = {}
    for route, tr_samp in [("puredamped_only", seen_pos), ("unstaged_all6", seen_all6)]:
        per_seed: dict[str, Any] = {}
        print(f"\n==================== ROUTE: {route} ====================", flush=True)
        for seed in (0, 1, 2):
            ts = time.time()
            ckpt_p = L2_DIR / f"{route}_seed_{seed}/final_model.pt"
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
            mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
            mod.load_state_dict(ck["model"], strict=True)
            mod.opr.kappa = 0.05
            mod.opr.beta_perp = 0.18
            mod.to(device).eval()

            # Encode strictly route's own training split (zero b=0 leakage for puredamped_only!)
            z_tr = encode_split_pixels(mod, tr_samp.pixels, device)
            dz_new = recalibrate_existing_projector_layer2(mod, z_tr, device)
            readout_old = fit_readout_from_sampler(mod, tr_samp, device)
            readout_fd4 = fit_readout_fd4_from_encoded(z_tr, tr_samp.states)

            encoded_cohorts = {
                cname: encode_split_pixels(mod, samp.pixels[:, :HISTORY], device)
                for cname, samp in cohorts.items()
            }

            ledger_val = audit_l2_ledger(mod, encoded_cohorts["val_long_384"], cohorts["val_long_384"].damping, device)
            ledger_multi = audit_l2_ledger(mod, encoded_cohorts["test_multi_768"], cohorts["test_multi_768"].damping, device)

            print(
                f"[{route}][s={seed}] lam_p50={ledger_val['lambda_quantiles']['p50']:.4f} flat={ledger_val['window_flatness_fd4_median']:.4f} | "
                f"Val b=1 med: OLS2={ledger_val['by_true_b']['1']['ols2_median']:.4f} -> M1={ledger_val['by_true_b']['1']['m1_se20_median']:.4f} | "
                f"Val b_RMSE: OLS2={ledger_val['ols2_rmse']:.4f} -> M1_SE={ledger_val['m1_se20_rmse']:.4f}",
                flush=True,
            )

            arms = {
                "Legacy_OLS2_OldStart_dt1": evaluate_m34_arm(
                    mod, readout_old, omega_scale, cohorts, encoded_cohorts, device,
                    start_mode="old_initial_qp", damping_mode_eval="ols2",
                    n_substeps=1, n_fp_iters=3, transverse_mode="legacy_diss",
                ),
                "M1_SEGate_OldStart_dt1_fp6": evaluate_m34_arm(
                    mod, readout_old, omega_scale, cohorts, encoded_cohorts, device,
                    start_mode="old_initial_qp", damping_mode_eval="ols3_se", z_thresh=2.0,
                    n_substeps=1, n_fp_iters=6, transverse_mode="legacy_diss",
                ),
                "M134_CentF18_ConserveE_dt05_SE": evaluate_m34_arm(
                    mod, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
                    start_mode="centered_f18", damping_mode_eval="ols3_se", z_thresh=2.0,
                    n_substeps=2, n_fp_iters=6, transverse_mode="conserve_e",
                ),
                "M134_CentKFit_ConserveE_dt05_SE": evaluate_m34_arm(
                    mod, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
                    start_mode="centered_f18_kfit", damping_mode_eval="ols3_se", z_thresh=2.0,
                    n_substeps=2, n_fp_iters=6, transverse_mode="conserve_e",
                ),
            }

            for aname, ares in arms.items():
                va = ares["val_long_384"]["horizons"]["320"]["all"]
                ta = ares["test_a_128"]["horizons"]["320"]["all"]
                ts_m = ares["test_single_128"]["horizons"]["320"]["all"]
                tm = ares["test_multi_768"]["horizons"]["320"]["all"]
                er = ares["test_a_128"]["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
                print(
                    f"  {aname:32s} | Val={va['angle_mae_rad']:.4f}({va['stopped_trajectory_count']}) "
                    f"| Test-A(b=0)={ta['angle_mae_rad']:.4f}({ta['stopped_trajectory_count']}) [E_rat={er:.3f}] "
                    f"| Single={ts_m['angle_mae_rad']:.4f} | Multi={tm['angle_mae_rad']:.4f}({tm['stopped_trajectory_count']})",
                    flush=True,
                )

            per_seed[f"seed_{seed}"] = {
                "seed": seed,
                "deadzone_recal": dz_new,
                "ledger_val_long": ledger_val,
                "ledger_test_multi": ledger_multi,
                "arms": arms,
                "wall_sec": round(time.time() - ts, 2),
            }

        arm_names = list(per_seed["seed_0"]["arms"].keys())
        agg_arms: dict[str, Any] = {}
        for aname in arm_names:
            agg_arms[aname] = {
                cname: {
                    "h320_angle_mae": mean_std([per_seed[f"seed_{s}"]["arms"][aname][cname]["horizons"]["320"]["all"]["angle_mae_rad"] for s in (0, 1, 2)]),
                    "h320_stops": mean_std([float(per_seed[f"seed_{s}"]["arms"][aname][cname]["horizons"]["320"]["all"]["stopped_trajectory_count"]) for s in (0, 1, 2)]),
                    "b_rmse": mean_std([per_seed[f"seed_{s}"]["arms"][aname][cname]["diagnostics"]["gamma_port_vs_true_b_rmse"] for s in (0, 1, 2)]),
                }
                for cname in cohorts.keys()
            }
            agg_arms[aname]["test_a_E_rat"] = mean_std([
                per_seed[f"seed_{s}"]["arms"][aname]["test_a_128"]["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
                for s in (0, 1, 2)
            ])

        agg_ledger = {
            "lambda_p50_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["lambda_quantiles"]["p50"] for s in (0, 1, 2)]),
            "ols2_b1_med_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["by_true_b"]["1"]["ols2_median"] for s in (0, 1, 2)]),
            "m1_se20_b1_med_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["by_true_b"]["1"]["m1_se20_median"] for s in (0, 1, 2)]),
            "ols2_rmse_multi": mean_std([per_seed[f"seed_{s}"]["ledger_test_multi"]["ols2_rmse"] for s in (0, 1, 2)]),
            "m1_se20_rmse_multi": mean_std([per_seed[f"seed_{s}"]["ledger_test_multi"]["m1_se20_rmse"] for s in (0, 1, 2)]),
        }

        all_routes[route] = {
            "aggregate_3seed_ledger": agg_ledger,
            "aggregate_3seed_arms": agg_arms,
            "per_seed": per_seed,
        }

    out_path = OUT_DIR / "summary_l2_m134_3seed.json"
    atomic_save_json(
        {
            "suite": "L2_ZeroRetrain_M1_M3_M4_Verification_3Seeds",
            "wall_sec": round(time.time() - t0, 2),
            "routes": all_routes,
        },
        out_path,
    )
    print(f"\n[L2-M134] COMPLETED all 6 checkpoints in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Aggregate 3-seed (seeds 0, 1, 2) master tables for L1 (M1-M4) and L3 (M5-v2) using standard library only."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

RES_DIR = Path(__file__).resolve().parent / "server_received" / "results"


def mean_std(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = sum(vals) / float(n)
    var = sum((v - m) ** 2 for v in vals) / float(n)
    return {"mean": m, "std": math.sqrt(var), "per_seed": vals}


def aggregate_l1_m1234() -> dict[str, Any]:
    m2_dir = RES_DIR / "exp_m2_seed0"
    m34_dir = RES_DIR / "exp_m34_seed0"

    m2_seeds = {}
    m34_seeds = {}
    for s in (0, 1, 2):
        # Seed 0 saved without _s0 in filename, seeds 1, 2 saved with _seed{s} or _s{s}; check exact patterns
        m2_candidates = [
            m2_dir / f"summary_m2_m4conserve_seed{s}_wflat2.json",
        ]
        m34_candidates = [
            m34_dir / f"summary_m34_m2_m4conserve_s{s}_w2_fd4_with_test.json",
            m34_dir / f"summary_m34_m2_m4conserve_w2_fd4_with_test.json" if s == 0 else Path("/nonexistent"),
        ]
        m2_p = next(p for p in m2_candidates if p.exists())
        m34_p = next(p for p in m34_candidates if p.exists())
        m2_seeds[s] = json.loads(m2_p.read_text())
        m34_seeds[s] = json.loads(m34_p.read_text())

    cohorts = ["val_long_384", "test_a_128", "test_single_128", "test_multi_768"]
    horizons = ["32", "80", "160", "320"]
    arm_names = list(m34_seeds[0]["arms"].keys())

    agg_arms: dict[str, Any] = {}
    for arm in arm_names:
        agg_arms[arm] = {}
        for c in cohorts:
            if c not in m34_seeds[0]["arms"][arm]:
                continue
            agg_arms[arm][c] = {
                "horizons": {
                    h: {
                        "angle_mae_rad": mean_std([m34_seeds[s]["arms"][arm][c]["horizons"][h]["all"]["angle_mae_rad"] for s in (0, 1, 2)]),
                        "omega_rmse_rad_s": mean_std([m34_seeds[s]["arms"][arm][c]["horizons"][h]["all"]["omega_rmse_rad_s"] for s in (0, 1, 2)]),
                        "stops": mean_std([float(m34_seeds[s]["arms"][arm][c]["horizons"][h]["all"]["stopped_trajectory_count"]) for s in (0, 1, 2)]),
                    }
                    for h in horizons
                },
                "b_rmse": mean_std([m34_seeds[s]["arms"][arm][c]["diagnostics"]["gamma_port_vs_true_b_rmse"] for s in (0, 1, 2)]),
                "diss_perp_mean": mean_std([m34_seeds[s]["arms"][arm][c]["diagnostics"]["mean_cum_diss_perp"] for s in (0, 1, 2)]),
            }
            if "0" in m34_seeds[0]["arms"][arm][c]["horizons"]["320"]["by_damping"]:
                agg_arms[arm][c]["b0_h320_angle_mae"] = mean_std([
                    m34_seeds[s]["arms"][arm][c]["horizons"]["320"]["by_damping"]["0"]["angle_mae_rad"]
                    for s in (0, 1, 2)
                ])
            if "phase_amp_split_b0" in m34_seeds[0]["arms"][arm][c] and m34_seeds[0]["arms"][arm][c]["phase_amp_split_b0"]:
                agg_arms[arm][c]["b0_late_energy_ratio_med"] = mean_std([
                    m34_seeds[s]["arms"][arm][c]["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
                    for s in (0, 1, 2)
                ])
            if "gamma_port_median_by_b" in m34_seeds[0]["arms"][arm][c]["diagnostics"]:
                b_keys = list(m34_seeds[0]["arms"][arm][c]["diagnostics"]["gamma_port_median_by_b"].keys())
                agg_arms[arm][c]["gamma_port_median_by_b"] = {
                    bk: mean_std([m34_seeds[s]["arms"][arm][c]["diagnostics"]["gamma_port_median_by_b"][bk] for s in (0, 1, 2)])
                    for bk in b_keys
                }

    out = {
        "suite": "L1_M1_M2_M3_M4_Full_3Seed_Master_Summary",
        "seeds": [0, 1, 2],
        "m2_diagnostics_3seed": {
            "flatness_fd4_val_b0_p50": mean_std([
                m2_seeds[s]["g0_after_m2"]["item1_energy_flatness"]["val_long_b0"]["fd4_5pt"]["all"]["p50"]
                for s in (0, 1, 2)
            ]),
            "lambda_p50_val": mean_std([
                m2_seeds[s]["g0_after_m2"]["item2_ledger_lambda_and_m1"]["val_long_all_regimes"]["fd4_5pt"]["lam_by_band"]["all"]["p50"]
                for s in (0, 1, 2)
            ]),
        },
        "arms_3seed": agg_arms,
    }
    out_p = m34_dir / "summary_l1_m1234_3seed_master.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved L1 3-seed master summary -> {out_p}")
    return out


def aggregate_m5_l3() -> dict[str, Any]:
    m5_dir = RES_DIR / "exp_m5_l3_seed0"
    seeds_data = {
        s: json.loads((m5_dir / f"summary_m5_v2_seed{s}_with_test.json").read_text())
        for s in (0, 1, 2)
    }

    agg_splits: dict[str, Any] = {}
    for sp in ("val_32grp", "test_48grp"):
        arm_names = list(seeds_data[0]["splits"][sp]["arms"].keys())
        agg_arms = {}
        for arm in arm_names:
            keys = [
                "all_x_mae",
                "all_phi_mae",
                "all_px_conserved_mae",
                "all_ptheta_mae",
                "damped_cart_px_retention_ratio",
                "damped_late_phi_mae",
                "undamped_phi_mae",
                "b0_gamma_port_nonzero_frac",
                "lam_median",
            ]
            agg_arms[arm] = {k: mean_std([seeds_data[s]["splits"][sp]["arms"][arm][k] for s in (0, 1, 2)]) for k in keys}
        agg_splits[sp] = {
            "bhat_orthogonality_ex_deg": mean_std([
                seeds_data[s]["splits"][sp]["bhat_tangent_angles"]["angle_Bhat_vs_e_x_whitened"]["median_deg"]
                for s in (0, 1, 2)
            ]),
            "bhat_vs_etheta_perp_dual_deg": mean_std([
                seeds_data[s]["splits"][sp]["bhat_tangent_angles"]["angle_Bhat_vs_e_theta_perp_dual"]["median_deg"]
                for s in (0, 1, 2)
            ]),
            "arms": agg_arms,
        }

    out = {
        "suite": "L3_M5_v2_TangentProjected_UnitCayley_Full_3Seed_Master_Summary",
        "seeds": [0, 1, 2],
        "splits_3seed": agg_splits,
    }
    out_p = m5_dir / "summary_m5_v2_3seed_master.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved M5-L3-v2 3-seed master summary -> {out_p}")
    return out


if __name__ == "__main__":
    aggregate_l1_m1234()
    aggregate_m5_l3()

"""Diagnose why C3 encoder-straightening (R1, R4) worsened 70-step physical MAE,
and numerically verify Theorem 1 (Equilibrium Impossibility) on LeHami baseline a0k.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CURV_DIR = ROOT / "experiments" / "lehami_curvature_term_20261127"


def analyze_arm(group: str, name: str) -> dict:
    folder = CURV_DIR / group / name
    d = np.load(folder / "samples.npz")
    summ = json.loads((folder / "summary.json").read_text())
    drift = json.loads((folder / "drift.json").read_text()) if (folder / "drift.json").exists() else {}
    g1 = json.loads((folder / "G1.json").read_text()) if (folder / "G1.json").exists() else {}

    # Measure intrinsic parameterization speed ||dq/dx|| across x bins on held-out episodes
    mask = d["split"] > 0
    x = d["x"][mask, 0]
    v = d["v"][mask, 0]
    vel_q = d["vel"][mask]  # centered latent velocity (q_{t+1}-q_{t-1})/2
    ep_err = d["ep_err"][mask]  # 1-step error [err_q (32), err_p (32)]
    dp_true = d["dp"][mask]

    # Estimate local speed ratio ||vel_q|| / |v| where |v| > 20th percentile
    fast = np.abs(v) > np.quantile(np.abs(v), 0.25)
    metric_speed = np.linalg.norm(vel_q[fast], axis=1) / np.abs(v[fast])
    bins = np.quantile(x[fast], np.linspace(0, 1, 21))
    bin_means = []
    for i in range(20):
        bm = (x[fast] >= bins[i]) & (x[fast] <= bins[i + 1])
        if bm.sum() > 10:
            bin_means.append(float(np.median(metric_speed[bm])))
    bin_means = np.array(bin_means)
    intrinsic_speed_cv = float(np.std(bin_means) / (np.mean(bin_means) + 1e-12))
    intrinsic_speed_max_min_ratio = float(np.max(bin_means) / (np.min(bin_means) + 1e-12))

    # Theorem 1 check near physical equilibrium x approx 0 (|x| < 0.05 * std(x))
    eq_mask = np.abs(x) < 0.08 * np.std(x)
    v2_eq = v[eq_mask] ** 2
    dp_eq_norm = np.linalg.norm(dp_true[eq_mask], axis=1)
    err_p_eq_norm = np.linalg.norm(ep_err[eq_mask, 32:], axis=1)
    corr_v2_true_dp = float(np.corrcoef(v2_eq, dp_eq_norm)[0, 1])
    corr_v2_err_p = float(np.corrcoef(v2_eq, err_p_eq_norm)[0, 1])
    eq_rel_p_err = float(np.sqrt(np.mean(np.sum(ep_err[eq_mask, 32:] ** 2, axis=1))) /
                         np.sqrt(np.mean(np.sum(dp_true[eq_mask] ** 2, axis=1))))

    held = summ["held"]["combined"]
    v2_p_err_var_gain = float(held["position_matched"]["err_p"] - held["quadratic"]["err_p"])
    return {
        "arm": name,
        "turn_median_deg": float(held["turn"][0]),
        "v2_tangent_share": float(held["tangent_share"]),
        "v2_normal_share": float(held["normal_share"]),
        "acc_noise_floor": float(held["acc_noise"]),
        "dp_noise_floor": float(held["dp_noise"]),
        "causal_start_rel_err_q_p": held.get("causal_rms"),
        "intrinsic_speed_cv_across_x": intrinsic_speed_cv,
        "intrinsic_speed_max_min_ratio": intrinsic_speed_max_min_ratio,
        "one_step_p_rel_rms": float(held["center_rms"][1]),
        "one_step_q_rel_rms": float(held["center_rms"][0]),
        "v2_p_err_var_explained": v2_p_err_var_gain,
        "readout_mae_step0": drift.get("readout_mae0"),
        "drift_ratio_70": drift.get("ratio", {}).get("70"),
        "drift_ratio_280": drift.get("ratio", {}).get("280"),
        "official_70step_pos_mae": g1.get("metrics", {}).get("pos_mae_70") if "metrics" in g1 else g1.get("pos_mae_70"),
        "equilibrium_check": {
            "n_samples": int(eq_mask.sum()),
            "corr_v2_vs_true_dp_norm": corr_v2_true_dp,
            "corr_v2_vs_lehami_p_err_norm": corr_v2_err_p,
            "equilibrium_rel_p_err_rms": eq_rel_p_err,
        },
    }


def main():
    out = {}
    for grp, arm in [("C1", "a0k"), ("C3", "R1"), ("C3", "R3"), ("C3", "R4"), ("C1", "m1k"), ("C3", "R5")]:
        out[arm] = analyze_arm(grp, arm)
    c3_sum = json.loads((CURV_DIR / "C3" / "summary.json").read_text())
    out["c3_runs_overview"] = {
        k: {
            "turn_x1": v.get("turn_x1"),
            "readout_multiple": v.get("readout_multiple"),
            "tangent_share": v.get("tangent"),
            "acc_noise": v.get("noise"),
            "causal_start_rms": v.get("causal"),
            "dn_changes": v.get("dn_changes"),
            "mae70_change": v.get("mae70_change"),
        }
        for k, v in c3_sum.get("runs", {}).items()
    }
    dest = Path(__file__).parent / "c3_diagnosis.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

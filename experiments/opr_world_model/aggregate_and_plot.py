"""Aggregate all verified ladhpc server results (S-D1, S-D2, S-D3, S-C1) and render SVG overview."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RECV = HERE / "server_received" / "results"


def mean_std(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "values": [float(x) for x in arr],
    }


def aggregate_dpbench_seeds(dirs: list[Path], variants: list[str]) -> dict:
    data = [json.loads((d / "summary.json").read_text()) for d in dirs]
    out = {}
    for v in variants:
        out[v] = {}
        for split in ("val_384", "test_768"):
            h320_mae = [d["variants"][v][split]["horizons"]["320"]["all"]["angle_mae_rad"] for d in data]
            h320_om = [d["variants"][v][split]["horizons"]["320"]["all"]["omega_rmse_rad_s"] for d in data]
            h320_stops = [d["variants"][v][split]["horizons"]["320"]["all"]["stopped_trajectory_count"] for d in data]
            b0_mae = [d["variants"][v][split]["horizons"]["320"]["by_damping"]["0"]["angle_mae_rad"] for d in data]
            b0_stops = [d["variants"][v][split]["horizons"]["320"]["by_damping"]["0"]["stopped_trajectory_count"] for d in data]
            b005_mae = [d["variants"][v][split]["horizons"]["320"]["by_damping"]["0.05"]["angle_mae_rad"] for d in data]
            b02_mae = [d["variants"][v][split]["horizons"]["320"]["by_damping"]["0.2"]["angle_mae_rad"] for d in data]
            b1_mae = [d["variants"][v][split]["horizons"]["320"]["by_damping"]["1"]["angle_mae_rad"] for d in data]
            b005_hi = [d["variants"][v][split]["horizons"]["320"]["b005_energy_band3"]["angle_mae_rad"] for d in data]
            gam_rmse = [d["variants"][v][split]["damping_diagnostics"]["gamma_vs_true_b_rmse"] for d in data]
            b0_gam = [d["variants"][v][split]["damping_diagnostics"]["b0_gamma_median"] for d in data]
            out[v][split] = {
                "angle_mae_320": mean_std(h320_mae),
                "omega_rmse_320": mean_std(h320_om),
                "stops_320": mean_std(h320_stops),
                "b0_mae_320": mean_std(b0_mae),
                "b0_stops_320": mean_std(b0_stops),
                "b005_mae_320": mean_std(b005_mae),
                "b02_mae_320": mean_std(b02_mae),
                "b1_mae_320": mean_std(b1_mae),
                "b005_band3_mae_320": mean_std(b005_hi),
                "gamma_rmse": mean_std(gam_rmse),
                "b0_gamma_median": mean_std(b0_gam),
            }
    return out


def build_svg(agg: dict, out_svg: Path):
    """Render clean 3-panel SVG summary of the server experiments."""
    sd1 = agg["S_D1_d16_3seed"]
    sd2 = agg["S_D2_puredamped_3seed"]
    sd3 = agg["S_D3_anisotropic_cartpole"]["aggregate"]

    # Panel 1: 768-trajectory 32s Multi-Damping Test MAE & Stalls (Historical vs High-Dim Controls vs OPR-WM)
    m20k = agg["S_D1_matched_20k_32d"]["arms"]
    p1_items = [
        ("LeWM (20k, 64D)", 0.525, 10, "#94a3b8"),
        ("LeHami (20k, 32D)", m20k["LeHami_20k_Original"]["test_multi_768"]["horizons"]["320"]["all"]["angle_mae_rad"], m20k["LeHami_20k_Original"]["test_multi_768"]["horizons"]["320"]["all"]["stopped_trajectory_count"], "#64748b"),
        ("Ours-2D (49189)", 0.393, 451, "#f59e0b"),
        ("SepH-16D+Euc", sd1["SepH_EuclidPort_ZeroShot"]["test_768"]["angle_mae_320"]["mean"], round(sd1["SepH_EuclidPort_ZeroShot"]["test_768"]["stops_320"]["mean"]), "#ef4444"),
        ("LeHami+OPR-Plug", m20k["LeHami_20k_PlugPlay_OPR"]["test_multi_768"]["horizons"]["320"]["all"]["angle_mae_rad"], m20k["LeHami_20k_PlugPlay_OPR"]["test_multi_768"]["horizons"]["320"]["all"]["stopped_trajectory_count"], "#0284c7"),
        ("OPR-32D (20k)", m20k["OPR_32D_ZeroShot"]["test_multi_768"]["horizons"]["320"]["all"]["angle_mae_rad"], m20k["OPR_32D_ZeroShot"]["test_multi_768"]["horizons"]["320"]["all"]["stopped_trajectory_count"], "#2563eb"),
    ]

    # Panel 2: Tier-2 Unstaged / Purely-Damped Parity-Decoupled Training (768-traj 32s Multi-Regime Test MAE)
    sd2_all6 = agg["S_D2_unstaged_all6_fast"]
    p2_items = [
        ("FreeMLP (All6 Direct)", sd2_all6["FreeMLP_Direct"]["test_768"]["horizons"]["320"]["all"]["angle_mae_rad"], sd2_all6["FreeMLP_Direct"]["test_768"]["horizons"]["320"]["all"]["stopped_trajectory_count"], "#94a3b8"),
        ("FreeMLP (b&gt;0 Only)", sd2["FreeMLP_Direct"]["test_768"]["angle_mae_320"]["mean"], round(sd2["FreeMLP_Direct"]["test_768"]["stops_320"]["mean"]), "#ef4444"),
        ("OPR-Parity (b&gt;0 Only)", sd2["OPR_Parity_ZeroShot"]["test_768"]["angle_mae_320"]["mean"], round(sd2["OPR_Parity_ZeroShot"]["test_768"]["stops_320"]["mean"]), "#10b981"),
        ("OPR-Parity (All6 Direct)", sd2_all6["OPR_Parity_ZeroShot"]["test_768"]["horizons"]["320"]["all"]["angle_mae_rad"], sd2_all6["OPR_Parity_ZeroShot"]["test_768"]["horizons"]["320"]["all"]["stopped_trajectory_count"], "#059669"),
    ]

    # Panel 3: Tier-3 Pivot-Damped Cart-Pole (Damped Late Pole Phi MAE vs Conserved Cart Momentum p_x MAE)
    p3_items = [
        ("SepH (Conserv.)", sd3["SepH_Conservative"]["damped_late_phi_mae"]["mean"], sd3["SepH_Conservative"]["all_px_conserved_mae"]["mean"], "#94a3b8"),
        ("OPR-Conservative", sd3["OPR_Conservative"]["damped_late_phi_mae"]["mean"], sd3["OPR_Conservative"]["all_px_conserved_mae"]["mean"], "#64748b"),
        ("OPR-ScalarPort", sd3["OPR_ScalarPort"]["damped_late_phi_mae"]["mean"], sd3["OPR_ScalarPort"]["all_px_conserved_mae"]["mean"], "#f97316"),
        ("OPR-CayleyRank1", sd3["OPR_CayleyRank1"]["damped_late_phi_mae"]["mean"], sd3["OPR_CayleyRank1"]["all_px_conserved_mae"]["mean"], "#7c3aed"),
    ]

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 390" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        '<rect width="1140" height="390" fill="#f8fafc" rx="12"/>',
        '<text x="570" y="30" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">OPR-WM 服务器（ladhpc）三大耗散层级实测总览（64×64 像素端到端 · 零物理/阻尼标签）</text>',
    ]

    # Card 1
    lines.append('<rect x="18" y="48" width="368" height="324" fill="#ffffff" stroke="#e2e8f0" rx="10"/>')
    lines.append('<text x="202" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">A. Tier-1：六档阻尼 32 秒测试集（768 条）</text>')
    lines.append('<text x="202" y="90" text-anchor="middle" font-size="11" fill="#64748b">全段角 MAE (rad，越低越好) · 括号标注停滞条数/768</text>')
    max_p1 = max(0.6, max(x[1] for x in p1_items) * 1.15)
    for i, (lbl, val, stops, col) in enumerate(p1_items):
        y = 114 + i * 41
        w = min(190.0, (val / max_p1) * 190.0)
        lines.append(f'<text x="136" y="{y+13}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">{lbl}</text>')
        lines.append(f'<rect x="144" y="{y}" width="{w:.1f}" height="18" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{150+w:.1f}" y="{y+13}" font-size="11" font-weight="600" fill="#0f172a">{val:.3f} ({stops})</text>')

    # Card 2
    lines.append('<rect x="400" y="48" width="352" height="324" fill="#ffffff" stroke="#e2e8f0" rx="10"/>')
    lines.append('<text x="576" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">B. Tier-2：无保守预训练宇称解耦学习</text>')
    lines.append('<text x="576" y="90" text-anchor="middle" font-size="11" fill="#64748b">768 条六档测试集 32 秒角 MAE · 括号标注停滞数/768</text>')
    max_p2 = max(0.8, max(x[1] for x in p2_items) * 1.18)
    for i, (lbl, val, stops, col) in enumerate(p2_items):
        y = 118 + i * 58
        w = min(160.0, (val / max_p2) * 160.0)
        lines.append(f'<text x="542" y="{y+15}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">{lbl}</text>')
        lines.append(f'<rect x="550" y="{y}" width="{w:.1f}" height="20" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{556+w:.1f}" y="{y+15}" font-size="11" font-weight="600" fill="#0f172a">{val:.3f} ({stops})</text>')

    # Card 3
    lines.append('<rect x="766" y="48" width="356" height="324" fill="#ffffff" stroke="#e2e8f0" rx="10"/>')
    lines.append('<text x="944" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#1e293b">C. Tier-3：局部耗散 Cart-Pole（3 种子均值）</text>')
    lines.append('<text x="944" y="90" text-anchor="middle" font-size="11" fill="#64748b">深色：阻尼末段摆角 φ MAE · 浅色：守恒动量 p_x MAE</text>')
    max_p3 = max(0.20, max(max(x[1], x[2]) for x in p3_items) * 1.2)
    for i, (lbl, phi_e, px_e, col) in enumerate(p3_items):
        y = 112 + i * 62
        w_phi = min(168.0, (phi_e / max_p3) * 168.0)
        w_px = min(168.0, (px_e / max_p3) * 168.0)
        lines.append(f'<text x="894" y="{y+13}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">{lbl}</text>')
        lines.append(f'<rect x="902" y="{y}" width="{w_phi:.1f}" height="15" fill="{col}" rx="3"/>')
        lines.append(f'<text x="{908+w_phi:.1f}" y="{y+12}" font-size="10.5" font-weight="600" fill="#0f172a">φ: {phi_e:.3f}</text>')
        lines.append(f'<rect x="902" y="{y+18}" width="{w_px:.1f}" height="15" fill="{col}" fill-opacity="0.42" rx="3"/>')
        lines.append(f'<text x="{908+w_px:.1f}" y="{y+30}" font-size="10.5" fill="#334155">p_x: {px_e:.3f}</text>')

    lines.append("</svg>")
    out_svg.write_text("\n".join(lines) + "\n")


def main():
    sd1_dirs = [RECV / f"dp_staged_d16_s{s}" for s in (0, 1, 2)]
    sd1_variants = [
        "SepH_Conservative",
        "SepH_EuclidPort_ZeroShot",
        "SepH_EuclidPort_Calibrated",
        "OPR_Conservative",
        "OPR_NoTransverse_ZeroShot",
        "OPR_NoDeadzone_ZeroShot",
        "OPR_Deadzone_Deg2_ZeroShot",
        "OPR_Deadzone_ZeroShot",
        "OPR_Deadzone_Calibrated",
    ]
    sd1_agg = aggregate_dpbench_seeds(sd1_dirs, sd1_variants)
    sd1_d32 = json.loads((RECV / "dp_staged_d32_s0/summary.json").read_text())["variants"]
    matched_20k = json.loads((RECV / "matched_20k_32d/summary.json").read_text())

    sd2_dirs = [RECV / f"dp_puredamped_d16_s{s}" for s in (0, 1, 2)]
    sd2_variants = ["FreeMLP_Direct", "OPR_Parity_ZeroShot", "OPR_Parity_Calibrated"]
    sd2_agg = aggregate_dpbench_seeds(sd2_dirs, sd2_variants)
    sd2_all6_fast = json.loads((RECV / "dp_unstaged_all6_fast/summary.json").read_text())["variants"]
    sd2_all6_s0 = json.loads((RECV / "dp_unstaged_all6_d16_s0/summary.json").read_text())["variants"]

    cp_full = RECV / "anisotropic_cartpole/summary.json"
    if cp_full.exists():
        sd3 = json.loads(cp_full.read_text())
    else:
        per_seed = {}
        for s in (0, 1, 2):
            ds = json.loads((RECV / f"anisotropic_cartpole_s{s}/summary.json").read_text())
            per_seed[f"seed_{s}"] = ds["per_seed"][f"seed_{s}"]
        arms = list(per_seed["seed_0"].keys())
        metrics = ["all_x_mae", "all_phi_mae", "all_px_conserved_mae", "all_ptheta_mae", "damped_cart_px_retention_ratio", "damped_late_phi_mae", "undamped_phi_mae"]
        agg_cp = {
            a: {m: mean_std([per_seed[f"seed_{s}"][a][m] for s in (0, 1, 2)]) for m in metrics}
            for a in arms
        }
        sd3 = {"seeds": [0, 1, 2], "aggregate": agg_cp, "per_seed": per_seed}
    sc1_ckpts = json.loads((RECV / "lehami_five_env/summary_ckpts.json").read_text())
    e2e_ms = json.loads((RECV / "lehami_five_env/summary_e2e64_mass_spring.json").read_text())
    e2e_cp = json.loads((RECV / "lehami_five_env/summary_e2e64_cart_pole.json").read_text())
    sc1_e2e = {
        "wall_sec": e2e_ms["wall_sec"] + e2e_cp["wall_sec"],
        "results": {**e2e_ms["results"], **e2e_cp["results"]},
    }

    # Aggregate 3-seed a0k and a0m in S-C1
    sc1_multi_seed = {}
    for prefix in ("a0k", "a0m"):
        keys = [f"{prefix}_s{s}" for s in (0, 1, 2)]
        arms = list(sc1_ckpts["results"][keys[0]]["arms"].keys())
        sc1_multi_seed[prefix] = {}
        for arm in arms:
            sc1_multi_seed[prefix][arm] = {}
            for sp in ("test_K", "x1_4K"):
                sc1_multi_seed[prefix][arm][sp] = {
                    m: mean_std([sc1_ckpts["results"][k]["arms"][arm][sp][m] for k in keys])
                    for m in ("mean_mae", "end_mae", "off_manifold_x", "late_amp_ratio")
                }

    master = {
        "S_D1_matched_20k_32d": matched_20k,
        "S_D1_d16_3seed": sd1_agg,
        "S_D1_d32_s0": sd1_d32,
        "S_D2_puredamped_3seed": sd2_agg,
        "S_D2_unstaged_all6_fast": sd2_all6_fast,
        "S_D2_unstaged_all6_thread12": sd2_all6_s0,
        "S_D3_anisotropic_cartpole": sd3,
        "S_C1_five_env_3seed_agg": sc1_multi_seed,
        "S_C1_five_env_raw": sc1_ckpts,
        "S_C1_e2e64": sc1_e2e,
    }
    out_json = HERE / "opr_master_summary.json"
    out_json.write_text(json.dumps(master, indent=2) + "\n")
    build_svg(master, HERE / "opr_server_overview.svg")

    # Compute full directory SHA256SUMS
    sums = []
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sums.append(f"{h}  {p.relative_to(HERE)}")
    (HERE / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"Wrote {out_json}, opr_server_overview.svg, and SHA256SUMS ({len(sums)} files).")


if __name__ == "__main__":
    main()

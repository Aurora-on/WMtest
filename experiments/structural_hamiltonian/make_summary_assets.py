"""Generate vector SVG summary figure and SHA256SUMS for structural_hami_20261202."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def make_svg():
    lat = json.loads((HERE / "latent_benchmark_results.json").read_text())
    pp = json.loads((HERE / "plugplay_and_twostage_results.json").read_text())
    e2e = json.loads((HERE / "e2e_pixel_results.json").read_text())

    # Panel A: 2x2 Factorial on Mass-Spring (a0k): x = 1-step v^2 error RMS, y = log10(270-step drift ratio)
    # Panel B: End-to-End Pixel Training 70-step MAE & 280-step Drift comparison
    w, h = 920, 400
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        # Title
        '<text x="460" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#1e293b">结构改进哈密顿世界模型：正交消融（左）与端到端像素训练对比（右）</text>',
    ]

    # --- Panel A: Mass-Spring 2x2 Factorial (x: v2_rms 0.15..0.55, y: log10(Drift-270) 1.0..4.6) ---
    px0, py0, pw, ph = 75, 60, 360, 280
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    lines.append(f'<text x="{px0 + pw/2}" y="{py0 - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#334155">A. 质量-弹簧 (a0k) 2×2 结构消融：向心项误差 vs 270步离面漂移</text>')
    lines.append(f'<text x="{px0 + pw/2}" y="{py0 + ph + 38}" text-anchor="middle" font-size="12" fill="#475569">一步速度平方动量误差 (v² RMS / Δp RMS，越左越好 →)</text>')
    lines.append(f'<text x="{px0 - 48}" y="{py0 + ph/2}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 {px0 - 48} {py0 + ph/2})">第 270 步离面漂移倍数 (对数坐标，越低越好)</text>')

    import math
    def map_x(v):  # 0.15 -> px0, 0.55 -> px0 + pw
        return px0 + (v - 0.15) / (0.55 - 0.15) * pw
    def map_y(d):  # log10(d) from 1.0 (10x) to 4.6 (40000x)
        ld = math.log10(max(d, 1.0))
        return py0 + ph - (ld - 1.0) / (4.6 - 1.0) * ph

    # Grid lines
    for xv in [0.2, 0.3, 0.4, 0.5]:
        xx = map_x(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{xx:.1f}" y="{py0+ph+16}" text-anchor="middle" font-size="11" fill="#64748b">{xv:.1f}</text>')
    for dv, dlbl in [(10, "10x"), (100, "100x"), (1000, "10³x"), (10000, "10⁴x")]:
        yy = map_y(dv)
        lines.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{dlbl}</text>')

    a0k = lat["a0k"]["models"]
    pts = [
        ("B0: LeHami (可分离)", a0k["B0_SeparableH"]["one_step"]["v2_p_err_rel_rms"], a0k["B0_SeparableH"]["extension_4K"]["drift_ratio_end"], "#ef4444", -12, -10, "end"),
        ("S1: 仅黎曼度规", a0k["S1_RiemannianH"]["one_step"]["v2_p_err_rel_rms"], a0k["S1_RiemannianH"]["extension_4K"]["drift_ratio_end"], "#f59e0b", 10, -8, "start"),
        ("S2: 仅法向稳定", a0k["S2_TransverseSepH"]["one_step"]["v2_p_err_rel_rms"], a0k["S2_TransverseSepH"]["extension_4K"]["drift_ratio_end"], "#3b82f6", -10, -10, "end"),
        ("S3: 黎曼+法向稳定 (本文)", a0k["S3_RiemTransverseH"]["one_step"]["v2_p_err_rel_rms"], a0k["S3_RiemTransverseH"]["extension_4K"]["drift_ratio_end"], "#10b981", 10, 16, "start"),
        ("B1: 自由 MLP", a0k["B1_FreeMLP"]["one_step"]["v2_p_err_rel_rms"], a0k["B1_FreeMLP"]["extension_4K"]["drift_ratio_end"], "#64748b", 10, -8, "start"),
    ]
    # Arrows from B0 -> S1, B0 -> S2, and to S3
    bx, by = map_x(pts[0][1]), map_y(pts[0][2])
    s1x, s1y = map_x(pts[1][1]), map_y(pts[1][2])
    s2x, s2y = map_x(pts[2][1]), map_y(pts[2][2])
    s3x, s3y = map_x(pts[3][1]), map_y(pts[3][2])
    lines.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{s1x:.1f}" y2="{s1y:.1f}" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="4,3"/>')
    lines.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{s2x:.1f}" y2="{s2y:.1f}" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="4,3"/>')
    lines.append(f'<line x1="{s1x:.1f}" y1="{s1y:.1f}" x2="{s3x:.1f}" y2="{s3y:.1f}" stroke="#10b981" stroke-width="1.5" stroke-dasharray="4,3"/>')
    lines.append(f'<line x1="{s2x:.1f}" y1="{s2y:.1f}" x2="{s3x:.1f}" y2="{s3y:.1f}" stroke="#10b981" stroke-width="1.5" stroke-dasharray="4,3"/>')

    for lbl, xv, dv, col, dx, dy, anc in pts:
        cx, cy = map_x(xv), map_y(dv)
        r = 7 if "S3" in lbl else 5.5
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        fw = "bold" if "S3" in lbl else "normal"
        lines.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" font-size="11" font-weight="{fw}" fill="{col}">{lbl}</text>')

    # --- Panel B: End-to-End Pixel Training & Official Plug-and-Play 70-step Physical MAE ---
    qx0, qy0, qw, qh = 510, 60, 375, 280
    lines.append(f'<rect x="{qx0}" y="{qy0}" width="{qw}" height="{qh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    lines.append(f'<text x="{qx0 + qw/2}" y="{qy0 - 10}" text-anchor="middle" font-size="13" font-weight="600" fill="#334155">B. 端到端像素训练 &amp; 官方检查点第 70 步物理位置 MAE</text>')

    bars = [
        ("端到端 FreeMLP\n(末段塌缩 Amp=0)", e2e["E2E_FreeMLP"]["test_70"]["pos_mae_mean"], "#94a3b8"),
        ("端到端 Stage1\n纯黎曼度规", pp["twostage_e2e"]["Stage1_RiemannianH"]["test_70"]["pos_mae_mean"], "#f59e0b"),
        ("端到端 LeHami\n(Drift=4548x)", e2e["E2E_LeHami"]["test_70"]["pos_mae_mean"], "#ef4444"),
        ("端到端 两阶段 S3\n(Drift=169x, -72%)", pp["twostage_e2e"]["TwoStage_RiemTransverseH"]["test_70"]["pos_mae_mean"], "#10b981"),
        ("官方100ep LeHami\n原检查点", pp["official_plug_and_play"]["a0k"]["Official_LeHami_Frozen"]["test_K"]["pos_mae_end"], "#dc2626"),
        ("官方100ep+即插即用\n法向稳定 (-46%)", pp["official_plug_and_play"]["a0k"]["Official_LeHami_PlugPlay_Transverse"]["test_K"]["pos_mae_end"], "#059669"),
    ]
    max_val = 0.50
    for yv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        yy = qy0 + qh - (yv / max_val) * qh
        lines.append(f'<line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{qx0-6}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yv:.1f}</text>')

    bw = 38
    gap = (qw - len(bars) * bw) / (len(bars) + 1)
    for i, (blbl, val, col) in enumerate(bars):
        bx_i = qx0 + gap + i * (bw + gap)
        bh_i = min(val / max_val, 1.0) * qh
        by_i = qy0 + qh - bh_i
        lines.append(f'<rect x="{bx_i:.1f}" y="{by_i:.1f}" width="{bw}" height="{bh_i:.1f}" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{bx_i + bw/2:.1f}" y="{by_i - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{val:.4f}</text>')
        parts = blbl.split("\n")
        for pi, part in enumerate(parts):
            lines.append(f'<text x="{bx_i + bw/2:.1f}" y="{qy0 + qh + 15 + pi*13}" text-anchor="middle" font-size="9.5" fill="#475569">{part}</text>')

    # Divider between E2E (left 4 bars) and Official 100ep endpoint MAE (right 2 bars)
    div_x = qx0 + gap * 4.5 + bw * 4
    lines.append(f'<line x1="{div_x:.1f}" y1="{qy0+8}" x2="{div_x:.1f}" y2="{qy0+qh}" stroke="#94a3b8" stroke-dasharray="4,4"/>')
    lines.append(f'<text x="{qx0 + (div_x - qx0)/2:.1f}" y="{qy0+18}" text-anchor="middle" font-size="10" fill="#64748b">从像素端到端 (Mean MAE)</text>')
    lines.append(f'<text x="{div_x + (qx0 + qw - div_x)/2:.1f}" y="{qy0+18}" text-anchor="middle" font-size="10" fill="#64748b">官方检查点 (Endpoint)</text>')

    lines.append("</svg>")
    svg_path = HERE / "ablation_overview.svg"
    svg_path.write_text("\n".join(lines))
    return svg_path


def write_hashes():
    rows = []
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            rows.append(f"{h}  {p.name}")
    (HERE / "SHA256SUMS").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    svg = make_svg()
    write_hashes()
    print("Wrote", svg, "and SHA256SUMS")

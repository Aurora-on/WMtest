"""Step 2 (C1b) Verification: Data-Driven Projector Rank via Jacobian Frobenius Penalty on L1 & L3.

Uses the EXACT SAME `fit_tangent_projector_core` function and identical `w_jac` weight on BOTH:
  - L1 seed 0 (`d=32, bottleneck=16`, frozen encoder from `stage1_latest.pt`)
  - L3 seed 0 (`d=24, bottleneck=12`, frozen encoder from `l3_anisotropic_cartpole_15k/seed_0/stage1_latest.pt`)

C1b criteria (from `OPR下一步诊断与构造_给执行AI_2026-12-09.md`):
  1. Effective rank (>0.5) median within 0.5 of Z2 local 20-NN PCA (99% variance) reference dim.
  2. Clean reconstruction residual `||r(q)||` P99 <= 2x baseline (`w_jac=0` / existing projector).
  3. Same code & same `w_jac` weight for L1 and L3, without changing bottleneck dim or specifying target rank.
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
    UNDAMPED_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    encode_split_pixels,
    fit_tangent_projector_core,
)
from opr_models import DenoisingManifoldProjector, centered_velocity_5pt  # noqa: E402
from server_anisotropic_cartpole import DT as L3_DT  # noqa: E402
from server_diag_g0_seed0 import compute_projector_jacobian_and_local_dim  # noqa: E402

L1_RUN_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
M2_DIR = SSD / "opr_wm_20261202/results/exp_m2_seed0"
L3_RUN_DIR = SSD / "opr_wm_20261202/long_runs/l3_anisotropic_cartpole_15k"
L3_M5_DIR = SSD / "opr_wm_20261202/results/exp_m5_l3_seed0"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_c1b_projector_rank"


@torch.no_grad()
def eval_projector(proj: DenoisingManifoldProjector, qf: torch.Tensor, vf: torch.Tensor) -> dict[str, Any]:
    jl = compute_projector_jacobian_and_local_dim(proj, qf)
    r_norm, vp, _ = proj.jr_jvp_and_vjp(qf, vf)
    rn_np = r_norm.squeeze(-1).cpu().numpy()
    jr_v_ratio = (vp.norm(dim=-1) / vf.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()

    # Check idempotence on random tangent-ish vectors: ||DA(DA v) - DA v|| / ||DA v||
    rng = np.random.default_rng(20261209)
    idx = rng.choice(len(qf), size=min(2048, len(qf)), replace=False)
    qs = qf[idx]
    eps = torch.randn_like(qs)
    _, vp1, _ = proj.jr_jvp_and_vjp(qs, eps)
    da1 = eps - vp1
    _, vp2, _ = proj.jr_jvp_and_vjp(qs, da1)
    da2 = da1 - vp2
    idemp_rand = ((da2 - da1).norm(dim=-1) / da1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()

    vs = vf[idx]
    _, vp_v1, _ = proj.jr_jvp_and_vjp(qs, vs)
    dav1 = vs - vp_v1
    _, vp_v2, _ = proj.jr_jvp_and_vjp(qs, dav1)
    dav2 = dav1 - vp_v2
    idemp_vel = ((dav2 - dav1).norm(dim=-1) / dav1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()

    return {
        "jacobian_and_local_dim": jl,
        "r_norm_p50": float(np.median(rn_np)),
        "r_norm_p99": float(np.quantile(rn_np, 0.99)),
        "jr_v_over_v_p50": float(np.median(jr_v_ratio)),
        "jr_v_over_v_p90": float(np.quantile(jr_v_ratio, 0.90)),
        "idempotence_rand_p50": float(np.median(idemp_rand)),
        "idempotence_vel_p50": float(np.median(idemp_vel)),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[C1b] Starting shared Jacobian-norm penalty sweep on L1 & L3 (seed 0) on {device}", flush=True)

    # 1. Load L1 seed 0 real encodings + baseline projector
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    ck_l1 = torch.load(M2_DIR / "seed_0_m2_m4conserve_wflat2.pt", map_location="cpu", weights_only=False)
    mod_l1 = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    mod_l1.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    mod_l1.load_state_dict(ck_l1["model"], strict=True)
    mod_l1.to(device).eval()

    z_l1 = encode_split_pixels(mod_l1, und_tr.pixels, device).to(device)
    qn_l1 = z_l1 / mod_l1.coord_scale
    dt_l1 = torch.ones((len(qn_l1), qn_l1.shape[1] - 1, 1), device=device)
    vn_l1 = centered_velocity_5pt(qn_l1, dt_l1, order=4)
    qf_l1 = qn_l1[:, 2:-2].reshape(-1, 32)
    vf_l1 = vn_l1.reshape(-1, 32)
    base_l1 = eval_projector(mod_l1.opr.projector, qf_l1, vf_l1)
    base_l1_r99 = base_l1["r_norm_p99"]
    print(
        f"[C1b][L1 base] rank_p50={base_l1['jacobian_and_local_dim']['jacobian_eff_rank_gt05']['p50']:.1f} "
        f"local_dim={base_l1['jacobian_and_local_dim']['local_pca_dim']['p50']:.1f} "
        f"trace={base_l1['jacobian_and_local_dim']['jacobian_trace']['p50']:.2f} "
        f"r_p99={base_l1_r99:.5f} jr_v={base_l1['jr_v_over_v_p50']:.4f} idemp_r={base_l1['idempotence_rand_p50']:.3f}",
        flush=True,
    )

    # 2. Load L3 seed 0 real encodings + baseline projector
    l3_data = load_or_build_dataset(L3_RUN_DIR / "cartpole_dataset_cache.npz", n_tr=160, n_te=48)
    ck_s1_l3 = torch.load(L3_RUN_DIR / "seed_0/stage1_latest.pt", map_location="cpu", weights_only=False)
    ck_m5_l3 = torch.load(L3_M5_DIR / "seed_0_m5_v2_model.pt", map_location="cpu", weights_only=False)
    enc_l3 = HighCapEncoder64(q_dim=24).to(device)
    enc_l3.load_state_dict(ck_s1_l3["enc"], strict=True)
    enc_l3.eval()
    q_l3 = encode_pixels_all(enc_l3, l3_data["train"]["pixels"][: 128 * 4], device).to(device)
    dt_l3 = torch.full((len(q_l3), q_l3.shape[1] - 1, 1), L3_DT, device=device)
    v_l3 = centered_velocity_5pt(q_l3, dt_l3, order=4)
    qf_l3 = q_l3[:, 2:-2].reshape(-1, 24)
    vf_l3 = v_l3.reshape(-1, 24)
    proj_l3_base = DenoisingManifoldProjector(latent_dim=24, hidden_dim=192, bottleneck_dim=12).to(device)
    proj_l3_sd = {k[len("projector."):]: v for k, v in ck_m5_l3["opr"].items() if k.startswith("projector.")}
    proj_l3_base.load_state_dict(proj_l3_sd, strict=True)
    proj_l3_base.eval()
    base_l3 = eval_projector(proj_l3_base, qf_l3, vf_l3)
    base_l3_r99 = base_l3["r_norm_p99"]
    print(
        f"[C1b][L3 base] rank_p50={base_l3['jacobian_and_local_dim']['jacobian_eff_rank_gt05']['p50']:.1f} "
        f"local_dim={base_l3['jacobian_and_local_dim']['local_pca_dim']['p50']:.1f} "
        f"trace={base_l3['jacobian_and_local_dim']['jacobian_trace']['p50']:.2f} "
        f"r_p99={base_l3_r99:.5f} jr_v={base_l3['jr_v_over_v_p50']:.4f} idemp_r={base_l3['idempotence_rand_p50']:.3f}",
        flush=True,
    )

    # 3. Sweep identical w_jac across BOTH L1 and L3 with identical code
    w_grid = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    sweep: dict[str, Any] = {}
    for wj in w_grid:
        tag = f"wjac_{wj:g}"
        proj_l1, cal_l1 = fit_tangent_projector_core(
            qf_l1, vf_l1, latent_dim=32, hidden_dim=224, bottleneck_dim=16,
            device=device, seed=0, steps=3500, w_jac=wj,
        )
        res_l1 = eval_projector(proj_l1, qf_l1, vf_l1)
        res_l1["deadzone"] = cal_l1
        res_l1["r_p99_ratio_vs_base"] = res_l1["r_norm_p99"] / base_l1_r99

        proj_l3, cal_l3 = fit_tangent_projector_core(
            qf_l3, vf_l3, latent_dim=24, hidden_dim=192, bottleneck_dim=12,
            device=device, seed=0, steps=3500, w_jac=wj,
            r_quantile=0.985, v_quantile=0.985, safety_mult=1.3,
        )
        res_l3 = eval_projector(proj_l3, qf_l3, vf_l3)
        res_l3["deadzone"] = cal_l3
        res_l3["r_p99_ratio_vs_base"] = res_l3["r_norm_p99"] / base_l3_r99

        sweep[tag] = {"w_jac": wj, "l1": res_l1, "l3": res_l3}
        atomic_save_torch({"projector": proj_l1.state_dict(), "deadzone": cal_l1, "w_jac": wj}, OUT_DIR / f"l1_s0_proj_{tag}.pt")
        atomic_save_torch({"projector": proj_l3.state_dict(), "deadzone": cal_l3, "w_jac": wj}, OUT_DIR / f"l3_s0_proj_{tag}.pt")

        l1_rk = res_l1["jacobian_and_local_dim"]["jacobian_eff_rank_gt05"]["p50"]
        l1_tr = res_l1["jacobian_and_local_dim"]["jacobian_trace"]["p50"]
        l1_ld = res_l1["jacobian_and_local_dim"]["local_pca_dim"]["p50"]
        l3_rk = res_l3["jacobian_and_local_dim"]["jacobian_eff_rank_gt05"]["p50"]
        l3_tr = res_l3["jacobian_and_local_dim"]["jacobian_trace"]["p50"]
        l3_ld = res_l3["jacobian_and_local_dim"]["local_pca_dim"]["p50"]
        pass_l1 = (abs(l1_rk - l1_ld) <= 0.5) and (res_l1["r_p99_ratio_vs_base"] <= 2.0)
        pass_l3 = (abs(l3_rk - l3_ld) <= 0.5) and (res_l3["r_p99_ratio_vs_base"] <= 2.0)
        print(
            f"[C1b] {tag:12s} | L1: rk={l1_rk:.1f}(tr={l1_tr:.2f}) r99x={res_l1['r_p99_ratio_vs_base']:.2f} jr_v={res_l1['jr_v_over_v_p50']:.4f} idemp={res_l1['idempotence_rand_p50']:.3f} [{'PASS' if pass_l1 else 'FAIL'}] "
            f"| L3: rk={l3_rk:.1f}(tr={l3_tr:.2f}) r99x={res_l3['r_p99_ratio_vs_base']:.2f} jr_v={res_l3['jr_v_over_v_p50']:.4f} idemp={res_l3['idempotence_rand_p50']:.3f} [{'PASS' if pass_l3 else 'FAIL'}]",
            flush=True,
        )

    out = {
        "suite": "Step2_C1b_Projector_Jacobian_Rank_Sweep",
        "wall_sec": round(time.time() - t0, 2),
        "baseline": {"l1": base_l1, "l3": base_l3},
        "sweep": sweep,
    }
    out_path = OUT_DIR / "c1b_sweep_summary.json"
    atomic_save_json(out, out_path)
    print(f"\n[C1b] COMPLETED in {out['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

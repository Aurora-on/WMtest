"""Item 3 Revised Pre-Check + Zero-Training Local-kNN Position Projection Evaluation (Val-Long, Seed 0).

Implements User Instructions (2026-12-10, Point 3):
  1. Two-condition Pre-Check on clean real encodings (`Val-Long` b=0 + `undamped.h5` train):
       (a) Tangential drift share: `|(P(q) - q) . v_hat| / ||P(q) - q||`
       (b) Clean encoding residual vs 1-step conservative off-surface deviation:
           `||q_{t+1} - P(q_{t+1})||` vs `||q_hat_{t+1} - P(q_hat_{t+1})||` (and vs 1-step normal error),
           requiring clean residual << 1-step off-surface deviation.
     Evaluated for both the neural projector `A(q)` (including higher `clean_recon_weight` trials)
     and training-encoding `16`-NN local PCA projection `Pi_16NN(q)`.
  2. Zero-Training `Val-Long` (384 trajectories, 320 steps) Rollout Evaluation:
     Replaces `A(q)` with training-encoding `16`-NN local PCA projection (`Pi_16NN`, strictly fit on
     `undamped.h5` train interior encodings, zero labels, zero `Val-Long` leakage) to test directly
     whether position projection (`q1 <- Pi(q1)`) helps or hurts before any Stage-2 retraining:
       - `VelOnly_Base`: checkpoint's velocity-only baseline (`position_proj=False`)
       - `PosProj_NeuralA_VelBase`: `q1 <- A(q1)` (`kappa=0`) + checkpoint's velocity port
       - `PosProj_16NN_medDim_VelBase`: `q1 <- Pi_16NN(q1)` (median local PCA dim) + checkpoint's velocity port
       - `PosProj_16NN_medDim_Vel16NN`: `q1 <- Pi_16NN(q1)` + `v <- T_16NN^T T_16NN v` (full replacement of `A(q)`)
       - `PosProj_16NN_adap99_Vel16NN`: per-neighborhood adaptive 99%-variance 16-NN local PCA for both `q` and `v`
"""
from __future__ import annotations

import argparse
import copy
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
    encode_split_pixels,
    fit_tangent_projector_core,
)
from opr_models import DenoisingManifoldProjector, OPRPredictor, centered_velocity_5pt  # noqa: E402
from server_exp_m2_seed0 import fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402

OUT_DIR = SSD / "opr_wm_20261202/results/exp_item0_3_seed0"


def q_stats(a: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(a, dtype=np.float64).reshape(-1)
    nf = int((~np.isfinite(arr)).sum())
    af = arr[np.isfinite(arr)]
    if len(af) == 0:
        return {"count": int(len(arr)), "nonfinite_count": nf, "p10": None, "p50": None, "p90": None, "mean": None}
    return {
        "count": int(len(arr)),
        "nonfinite_count": nf,
        "p10": float(np.quantile(af, 0.10)),
        "p50": float(np.median(af)),
        "p90": float(np.quantile(af, 0.90)),
        "mean": float(np.mean(af)),
    }


class LocalKNNPCAProjectorGPU:
    """Exact float64 GPU k-NN local PCA position & tangent velocity projector on clean training cloud."""

    def __init__(self, q_cloud: torch.Tensor, k: int = 16, fixed_dim: int | None = None, var_thresh: float = 0.99):
        # q_cloud: (N_cloud, d) float64 on device
        self.q_cloud = q_cloud.detach().double()
        self.cloud_norm2 = self.q_cloud.pow(2).sum(dim=-1)  # (N_cloud,)
        self.k = int(k)
        self.fixed_dim = int(fixed_dim) if fixed_dim is not None else None
        self.var_thresh = float(var_thresh)

    @torch.no_grad()
    def _local_mean_and_vt(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # q: (B, d) float64
        qd = q.double()
        # Exact squared Euclidean distance without precision loss via cdist
        dists = torch.cdist(qd, self.q_cloud, compute_mode="donot_use_mm_for_euclid_dist")  # (B, N_cloud)
        _, idx = torch.topk(dists, k=self.k, dim=-1, largest=False, sorted=True)  # (B, k)
        nb = self.q_cloud[idx]  # (B, k, d)
        mean = nb.mean(dim=1)   # (B, d)
        centered = nb - mean.unsqueeze(1)  # (B, k, d)
        _, s, vt = torch.linalg.svd(centered, full_matrices=False)  # s: (B, k), vt: (B, k, d)
        if self.fixed_dim is not None:
            dims = torch.full((len(qd),), self.fixed_dim, dtype=torch.int64, device=qd.device)
        else:
            var = s.pow(2)
            tot = var.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            cum = torch.cumsum(var, dim=-1) / tot
            dims = (cum < self.var_thresh).sum(dim=-1) + 1
            dims = dims.clamp(min=1, max=min(self.k - 1, qd.shape[-1] - 1))
        return mean, vt, dims

    @torch.no_grad()
    def project_q(self, q: torch.Tensor) -> torch.Tensor:
        out_dtype = q.dtype
        qd = q.double()
        finite = torch.isfinite(qd).all(dim=-1)
        if not finite.any():
            return q
        qf = qd[finite]
        out_f = torch.empty_like(qf)
        chunk = 1024
        for s in range(0, len(qf), chunk):
            qc = qf[s : s + chunk]
            mean, vt, dims = self._local_mean_and_vt(qc)
            diff = qc - mean  # (C, d)
            if self.fixed_dim is not None:
                tb = vt[:, : self.fixed_dim, :]  # (C, r, d)
                coef = torch.einsum("cd,crd->cr", diff, tb)
                proj = mean + torch.einsum("cr,crd->cd", coef, tb)
            else:
                max_r = int(dims.max().item())
                tb = vt[:, :max_r, :]  # (C, max_r, d)
                mask = (torch.arange(max_r, device=qc.device).unsqueeze(0) < dims.unsqueeze(1)).double()  # (C, max_r)
                coef = torch.einsum("cd,crd->cr", diff, tb) * mask
                proj = mean + torch.einsum("cr,crd->cd", coef, tb)
            out_f[s : s + chunk] = proj
        if finite.all():
            return out_f.to(out_dtype)
        res = qd.clone()
        res[finite] = out_f
        return res.to(out_dtype)

    @torch.no_grad()
    def project_v(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out_dtype = v.dtype
        qd = q.double()
        vd = v.double()
        finite = torch.isfinite(qd).all(dim=-1) & torch.isfinite(vd).all(dim=-1)
        if not finite.any():
            return v
        qf, vf = qd[finite], vd[finite]
        out_v = torch.empty_like(vf)
        chunk = 1024
        for s in range(0, len(qf), chunk):
            qc, vc = qf[s : s + chunk], vf[s : s + chunk]
            _, vt, dims = self._local_mean_and_vt(qc)
            if self.fixed_dim is not None:
                tb = vt[:, : self.fixed_dim, :]
                coef = torch.einsum("cd,crd->cr", vc, tb)
                vtan = torch.einsum("cr,crd->cd", coef, tb)
            else:
                max_r = int(dims.max().item())
                tb = vt[:, :max_r, :]
                mask = (torch.arange(max_r, device=qc.device).unsqueeze(0) < dims.unsqueeze(1)).double()
                coef = torch.einsum("cd,crd->cr", vc, tb) * mask
                vtan = torch.einsum("cr,crd->cd", coef, tb)
            out_v[s : s + chunk] = vtan
        if finite.all():
            return out_v.to(out_dtype)
        res = vd.clone()
        res[finite] = out_v
        return res.to(out_dtype)


@torch.no_grad()
def step_conservative_one_frame(opr64: OPRPredictor, q_t: torch.Tensor, v_t: torch.Tensor, n_substeps: int = 2) -> torch.Tensor:
    op = copy.deepcopy(opr64).double().eval()
    op.transverse_enabled = False
    op.transverse_jacobian_proj = False
    op.transverse_conserve_energy = False
    op.transverse_position_proj = False
    op.kappa = 0.0
    op.beta_perp = 0.0
    dt_sub = 1.0 / float(n_substeps)
    z_ctx = q_t.new_zeros((len(q_t), 1))
    q, v = q_t, v_t
    for _ in range(n_substeps):
        q, v, _ = op.step_qv(q, v, u=None, dt=dt_sub, context=z_ctx, calibrated=False)
    return q


@torch.no_grad()
def evaluate_precheck_for_projector(
    proj_fn,
    q_real_next: torch.Tensor,
    v_real_next: torch.Tensor,
    q_pred_1step: torch.Tensor,
    knn_ref_d1: LocalKNNPCAProjectorGPU,
) -> dict[str, Any]:
    # 1. Clean encoding residual & tangential drift share on Val-Long b=0
    p_real = proj_fn(q_real_next)
    dq_real = p_real - q_real_next
    r_real_norm = dq_real.norm(dim=-1)
    v_norm = v_real_next.norm(dim=-1)
    valid = (r_real_norm > 1e-12) & (v_norm > 1e-12)
    tan_share = ((dq_real[valid] * v_real_next[valid]).sum(dim=-1).abs() / (r_real_norm[valid] * v_norm[valid])).cpu().numpy()

    # 2. 1-step conservative off-surface residual measured by the SAME projector & by reference 16-NN local PCA
    p_pred = proj_fn(q_pred_1step)
    r_pred_norm = (p_pred - q_pred_1step).norm(dim=-1)

    # Actual 1-step off-surface distance of q_pred_1step from the training manifold (16-NN d=1)
    d16_pred = (q_pred_1step - knn_ref_d1.project_q(q_pred_1step)).norm(dim=-1)
    # And how close P(q_pred_1step) lands to the training manifold!
    d16_after_proj = (p_pred - knn_ref_d1.project_q(p_pred)).norm(dim=-1)

    r_real_np = r_real_norm.cpu().numpy()
    r_pred_np = r_pred_norm.cpu().numpy()
    d16_pred_np = d16_pred.cpu().numpy()
    d16_after_np = d16_after_proj.cpu().numpy()

    return {
        "tangential_drift_share": q_stats(tan_share),
        "clean_real_residual_norm": q_stats(r_real_np),
        "one_step_pred_residual_norm": q_stats(r_pred_np),
        "clean_over_one_step_own_residual_ratio": q_stats(r_real_np / np.maximum(r_pred_np, 1e-15)),
        "clean_residual_over_1step_16nn_offsurface_ratio": q_stats(r_real_np / np.maximum(d16_pred_np, 1e-15)),
        "after_proj_16nn_offsurface_over_before_ratio": q_stats(d16_after_np / np.maximum(d16_pred_np, 1e-15)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--no-metric", action="store_true")
    p.add_argument("--base-transverse-mode", type=str, default="jacobian_proj", choices=["jacobian_proj", "conserve_e"])
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    metric_enabled = not bool(args.no_metric)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Item3-ZeroTrain] Starting tag={args.tag} ckpt={args.ckpt} metric_enabled={metric_enabled} "
        f"base_mode={args.base_transverse_mode} on {device}",
        flush=True,
    )

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mod = OfficialConvOPR32D(
        latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp", metric_enabled=metric_enabled
    )
    mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    mod.load_state_dict(ck["model"], strict=True)
    mod.opr.kappa = 0.05
    mod.opr.n_fp_iters = 6
    if args.base_transverse_mode == "jacobian_proj":
        mod.opr.transverse_jacobian_proj = True
        mod.opr.transverse_conserve_energy = False
        mod.opr.beta_perp = 0.0
    else:
        mod.opr.transverse_jacobian_proj = False
        mod.opr.transverse_conserve_energy = True
        mod.opr.beta_perp = 0.18
    mod.to(device).eval()

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)
    cohorts = {"val_long_384": val_long}

    s_coord = float(mod.coord_scale)
    z_und = encode_split_pixels(mod, und_tr.pixels, device)
    qn_tr = (z_und.to(device).double() / s_coord)
    dt_tr = torch.ones((len(qn_tr), qn_tr.shape[1] - 1, 1), dtype=torch.float64, device=device)
    vn_tr = centered_velocity_5pt(qn_tr, dt_tr, order=4)
    q_train_cloud = qn_tr[:, 2:-2].reshape(-1, 32)  # (29568, 32) float64 on GPU

    # Determine median 20-NN local PCA dim (99% variance) on training cloud (label-free)
    knn20_tmp = LocalKNNPCAProjectorGPU(q_train_cloud, k=20, fixed_dim=None, var_thresh=0.99)
    rng = np.random.default_rng(20261210)
    sub_idx = torch.from_numpy(rng.choice(len(q_train_cloud), size=2048, replace=False)).to(device)
    _, _, dims_20nn = knn20_tmp._local_mean_and_vt(q_train_cloud[sub_idx])
    med_dim = int(torch.median(dims_20nn).item())
    print(f"[Item3-ZeroTrain] 20-NN 99% local PCA median dim on train cloud = {med_dim}", flush=True)

    knn_med = LocalKNNPCAProjectorGPU(q_train_cloud, k=16, fixed_dim=med_dim, var_thresh=0.99)
    knn_d2 = LocalKNNPCAProjectorGPU(q_train_cloud, k=16, fixed_dim=2, var_thresh=0.99)
    knn_adap99 = LocalKNNPCAProjectorGPU(q_train_cloud, k=16, fixed_dim=None, var_thresh=0.99)

    # ── Part A: Revised Two-Condition Pre-Check on Val-Long b=0 (64 trajectories) ──
    b0_mask = val_long.damping == 0.0
    z_b0 = encode_split_pixels(mod, val_long.pixels[b0_mask], device).to(device).double() / s_coord
    dt_b0 = torch.ones((len(z_b0), z_b0.shape[1] - 1, 1), dtype=torch.float64, device=device)
    v_b0 = centered_velocity_5pt(z_b0, dt_b0, order=4)  # (64, 337, 32)
    q_b0 = z_b0[:, 2:-2]

    # Subsample 8 evenly-spaced transitions per trajectory -> 512 transitions for crisp, fast pre-check
    t_idx = [10, 50, 90, 130, 170, 210, 250, 290]
    qt_sub = q_b0[:, t_idx, :].reshape(-1, 32)
    vt_sub = v_b0[:, t_idx, :].reshape(-1, 32)
    t_next = [t + 1 for t in t_idx]
    q_real_next = q_b0[:, t_next, :].reshape(-1, 32)
    v_real_next = v_b0[:, t_next, :].reshape(-1, 32)
    q_pred_1step = step_conservative_one_frame(mod.opr, qt_sub, vt_sub, n_substeps=2)

    proj64 = copy.deepcopy(mod.opr.projector).double().eval()
    precheck: dict[str, Any] = {
        "ckpt_neural_projector": evaluate_precheck_for_projector(proj64, q_real_next, v_real_next, q_pred_1step, knn_med),
        "knn_16nn_med_dim": evaluate_precheck_for_projector(knn_med.project_q, q_real_next, v_real_next, q_pred_1step, knn_med),
        "knn_16nn_dim2": evaluate_precheck_for_projector(knn_d2.project_q, q_real_next, v_real_next, q_pred_1step, knn_med),
        "knn_16nn_adap99": evaluate_precheck_for_projector(knn_adap99.project_q, q_real_next, v_real_next, q_pred_1step, knn_med),
        "refit_clean_weight_sweep": {},
    }

    # Check if increasing `clean_recon_weight` in `fit_tangent_projector_core` can make neural clean residual << 1-step deviation
    qf_tr_f32 = q_train_cloud.float()
    vf_tr_f32 = vn_tr.reshape(-1, 32).float()
    for w_cl in (2.0, 10.0, 50.0):
        pr_w, _ = fit_tangent_projector_core(
            qf=qf_tr_f32, vf=vf_tr_f32, latent_dim=32, hidden_dim=224, bottleneck_dim=16,
            device=device, seed=0, steps=3500, w_jac=0.003, clean_recon_weight=w_cl,
        )
        precheck["refit_clean_weight_sweep"][f"w_clean_{w_cl:g}"] = evaluate_precheck_for_projector(
            pr_w.double().eval(), q_real_next, v_real_next, q_pred_1step, knn_med
        )

    for k_pc, v_pc in precheck.items():
        if k_pc == "refit_clean_weight_sweep":
            for kw, vw in v_pc.items():
                print(
                    f"[PreCheck][{kw:14s}] tan_share_p50={vw['tangential_drift_share']['p50']:.4f} | "
                    f"clean_r_p50={vw['clean_real_residual_norm']['p50']:.5f} vs 1step_16nn_p50="
                    f"{vw['clean_residual_over_1step_16nn_offsurface_ratio']['p50']:.3f}x | "
                    f"clean/own_1step={vw['clean_over_one_step_own_residual_ratio']['p50']:.3f} | "
                    f"after_proj_16nn/before={vw['after_proj_16nn_offsurface_over_before_ratio']['p50']:.3f}",
                    flush=True,
                )
        else:
            print(
                f"[PreCheck][{k_pc:21s}] tan_share_p50={v_pc['tangential_drift_share']['p50']:.4f} | "
                f"clean_r_p50={v_pc['clean_real_residual_norm']['p50']:.5f} vs 1step_16nn_p50="
                f"{v_pc['clean_residual_over_1step_16nn_offsurface_ratio']['p50']:.3f}x | "
                f"clean/own_1step={v_pc['clean_over_one_step_own_residual_ratio']['p50']:.3f} | "
                f"after_proj_16nn/before={v_pc['after_proj_16nn_offsurface_over_before_ratio']['p50']:.3f}",
                flush=True,
            )

    # ── Part B: Zero-Training Val-Long (384 trajs, 320 steps) Rollout Evaluation ──
    readout_fd4 = fit_readout_fd4_from_encoded(z_und, und_tr.states)
    encoded_cohorts = {"val_long_384": encode_split_pixels(mod, val_long.pixels[:, :HISTORY], device)}

    variants = [
        ("VelOnly_Base",              args.base_transverse_mode, False, 0.05, None,               None),
        ("PosProj_NeuralA_VelBase",   args.base_transverse_mode, True,  0.0,  None,               None),
        ("PosProj_16NN_med_VelBase",  args.base_transverse_mode, True,  0.0,  knn_med.project_q,   None),
        ("PosProj_16NN_d2_VelBase",   args.base_transverse_mode, True,  0.0,  knn_d2.project_q,    None),
        ("PosProj_16NN_med_Vel16NN",  "jacobian_proj",           True,  0.0,  knn_med.project_q,   knn_med.project_v),
        ("PosProj_16NN_adap99_Vel16NN", "jacobian_proj",         True,  0.0,  knn_adap99.project_q, knn_adap99.project_v),
    ]
    eval_arms = [
        ("CentF18_Cons",  "centered_f18",      "none"),
        ("CentF18_SE20",  "centered_f18",      "ols3_se"),
        ("CentKFit_SE20", "centered_f18_kfit", "ols3_se"),
    ]

    rollout_results: dict[str, Any] = {}
    print(f"\n================ [ZERO-TRAINING POSITION PROJECTION EVAL ({args.tag})] ================", flush=True)
    for vname, tmode, pos_on, kap, pos_ov, vel_ov in variants:
        v_arms = {}
        for aname, sm, dm in eval_arms:
            res = evaluate_m34_arm(
                mod, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
                start_mode=sm, damping_mode_eval=dm, z_thresh=2.0,
                n_substeps=2, n_fp_iters=6, transverse_mode=tmode,
                transverse_position_proj=pos_on, kappa_override=kap,
                position_projector_override=pos_ov, velocity_tangent_override=vel_ov,
            )
            v_arms[aname] = res
        rollout_results[vname] = v_arms
        ck_vl = v_arms["CentKFit_SE20"]["val_long_384"]
        h_all = ck_vl["horizons"]["320"]["all"]
        h_b0 = ck_vl["horizons"]["320"]["by_damping"]["0"]
        ps = ck_vl["phase_amp_split_b0"]
        dg = ck_vl["diagnostics"]
        print(
            f"  {vname:28s} | CentKFit_SE20: all320={h_all['angle_mae_rad']}({h_all['stopped_trajectory_count']}) "
            f"| b0_320={h_b0['angle_mae_rad']}({h_b0['stopped_trajectory_count']}) "
            f"lateAligned={ps['late_80step_phase_aligned_angle_mae']} E_rat={ps['late_40step_phys_energy_ratio_median']} "
            f"| b_RMSE={dg['gamma_port_vs_true_b_rmse']:.4f} nonfinite={dg['nonfinite_trajectory_count']}/{dg['nonfinite_step_events']}",
            flush=True,
        )

    out_summary = {
        "suite": f"Item3_ZeroTrain_KNN_PositionProj_{args.tag}",
        "ckpt": str(args.ckpt),
        "metric_enabled": metric_enabled,
        "base_transverse_mode": args.base_transverse_mode,
        "train_cloud_20nn_99_median_dim": med_dim,
        "precheck_two_conditions": precheck,
        "zero_train_rollout_variants": rollout_results,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = args.out / f"summary_item3_zerotrain_knn_{args.tag}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[Item3-ZeroTrain] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

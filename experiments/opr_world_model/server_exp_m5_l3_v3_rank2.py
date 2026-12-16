"""M5-L3-v3: Rank-Regularized Iterated Tangent Filter for Anisotropic Cart-Pole Directional Dissipation.

Targets the exact normal-space leakage diagnosed in M5-v2 (`README.md` Section 2.3):
  - In M5-v2, `opr.projector` on L3 (`d=24, bottleneck=12`) was trained with `w_jac=0.0` (effective rank 3-4,
    3rd singular value 0.89), allowing ~80% of `||B_hat(q)||^2` to leak into the 22D normal space
    (`angle_to_2D_plane ~ 46-66 deg`, `angle_vs_e_theta_perp ~ 46-65 deg`), which inflated `gamma_hat` by
    `1 / cos^2(alpha)` (requiring a `.clamp(0.0, 12.0)` cap in M5-v2), broke friction monotonicity, and
    increased `b_theta=0` false-positive braking.
  - Fix (100% label-free, no specified manifold dimension, `bottleneck_dim=12` unchanged, fixed M5-v2
    conservative backbone so `OPR_Conservative` and `OPR_Scalar_M1_SE` are bitwise controlled):
      1. Fits `tan_projector` on `q_tr` (128 train groups) via shared `fit_tangent_projector_core(..., w_jac)`.
      2. Projects `B_raw(q)` through `DA_tan(q)` `n_tan_iters` times (`v <- DA_tan(q)^k v`, default `k=3`)
         so sub-leading normal singular values (`~0.23-0.45`) shrink cubically (`~0.012-0.09`) while the
         2D physical tangent singular values (`~0.95-1.04`) remain `O(1)`.
      3. Adds a self-supervised tangent-alignment loss on raw `v_b0 = L(q) B_raw(q)` (`||(I - DA_tan) v_b0||^2 / ||v_b0||^2`)
         so `B_raw(q)` itself lies in `im(DA_tan(q))` rather than amplifying near-null directions upon unit normalization.
      4. Removes the `.clamp(0.0, 12.0)` upper cap on `gam_ctx` during port training (using `SE(2.0)` gate
         consistently in training & evaluation, with zero silent non-finite rescue and explicit non-finite counts in JSON).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch

SSD = Path("/home/weizhixin/ssd")
L3_DIR = SSD / "opr_wm_20261202/long_runs/l3_anisotropic_cartpole_15k"
M5_V2_DIR = SSD / "opr_wm_20261202/results/exp_m5_l3_seed0"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_m5_l3_v3_rank2"

from long_l3_anisotropic_cartpole_20k import HighCapEncoder64, encode_pixels_all, load_or_build_dataset  # noqa: E402
from long_opr_backbone import atomic_save_json, atomic_save_torch, fit_tangent_projector_core, seed_all  # noqa: E402
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    LowRankCayleyPort,
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)
from server_anisotropic_cartpole import B_REGIMES, DT, HISTORY  # noqa: E402
from server_diag_g0_seed0 import compute_projector_jacobian_and_local_dim  # noqa: E402
from server_exp_m5_l3_seed0 import compute_bhat_tangent_angles  # noqa: E402


class IteratedTangentCayleyPort(LowRankCayleyPort):
    """Context-free unit-direction Cayley port filtered by `k`-iterated Jacobian `DA_tan(q)^k`."""

    def __init__(self, latent_dim: int, rank: int = 1, hidden_dim: int = 96, n_tan_iters: int = 3):
        super().__init__(latent_dim=latent_dim, context_dim=1, rank=rank, hidden_dim=hidden_dim, unit_direction_only=True)
        self.n_tan_iters = int(n_tan_iters)
        self._owner_ref: list[OPRPredictor] = []
        self._tan_proj_ref: list[DenoisingManifoldProjector] = []

    def bind_owner_and_projector(self, owner: OPRPredictor, tan_proj: DenoisingManifoldProjector):
        self._owner_ref = [owner]
        self._tan_proj_ref = [tan_proj]

    def raw_normal_energy_ratio(self, q: torch.Tensor) -> torch.Tensor:
        """Self-supervised normal leakage ratio `||(I - DA_tan(q)) L(q) B_raw(q)||^2 / ||L(q) B_raw(q)||^2`."""
        owner = self._owner_ref[0]
        tan_proj = self._tan_proj_ref[0]
        B_raw = self.net(q).view(q.shape[0], self.latent_dim, self.rank)
        ratios = []
        for j in range(self.rank):
            v_b0 = owner.w_to_v(q, B_raw[:, :, j])
            _, v_perp, _ = tan_proj.jr_jvp_and_vjp(q, v_b0)
            ratios.append((v_perp.pow(2).sum(dim=-1) / (v_b0.pow(2).sum(dim=-1) + 1e-12)).mean())
        return torch.stack(ratios).mean()

    def direction_B_hat(self, q: torch.Tensor) -> torch.Tensor:
        B_raw = self.net(q).view(q.shape[0], self.latent_dim, self.rank)
        if self._owner_ref and self._tan_proj_ref:
            owner = self._owner_ref[0]
            tan_proj = self._tan_proj_ref[0]
            cols = []
            for j in range(self.rank):
                bj = B_raw[:, :, j]
                v_b = owner.w_to_v(q, bj)
                for _ in range(self.n_tan_iters):
                    _, v_perp, _ = tan_proj.jr_jvp_and_vjp(q, v_b)
                    v_b = v_b - v_perp
                b_tan = owner.v_to_w(q, v_b)
                cols.append(b_tan)
            B_proj = torch.stack(cols, dim=-1)
        else:
            B_proj = B_raw
        col_norm = (B_proj.pow(2).sum(dim=1, keepdim=True) + 1e-16).sqrt()
        return B_proj / col_norm


def evaluate_l3_split_strict(
    name: str,
    opr: OPRPredictor,
    q_split: torch.Tensor,
    canon_split: np.ndarray,
    b_split: np.ndarray,
    decode_canon,
    device: torch.device,
    damping_mode_eval: str = "proj_ols3_se",
    z_thresh: float = 2.0,
) -> dict[str, Any]:
    """Evaluate L3 split with ZERO silent non-finite rescue; counts & writes non-finite states to JSON."""
    H_eval = 75
    truth = canon_split[:, HISTORY - 1 : HISTORY - 1 + H_eval + 1]
    qh = q_split[:, :HISTORY]
    dtw = qh.new_full((len(qh), HISTORY - 1, 1), DT)

    with torch.no_grad():
        fallback_frac = 0.0
        if damping_mode_eval == "none":
            gam_raw = torch.zeros((len(qh), 1), device=device)
            gam_port = torch.zeros((len(qh), 1), device=device)
            lam_t = torch.ones((len(qh), 1), device=device)
        elif damping_mode_eval == "scalar_ols3_se":
            gam_raw, lam_t, se_t, info = estimate_riemannian_history_damping(
                opr, qh, dtw, deriv_order=4, cond_max=30.0, return_info=True
            )
            gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
            fallback_frac = float(info["fallback_2p"].float().mean().item())
        elif damping_mode_eval in ("proj_ols3", "proj_ols3_se"):
            gam_raw, lam_t, se_t, info = estimate_riemannian_history_damping(
                opr, qh, dtw, deriv_order=4, cond_max=30.0, projected_port=opr.cayley_port, return_info=True
            )
            fallback_frac = float(info["fallback_2p"].float().mean().item())
            if damping_mode_eval == "proj_ols3_se":
                gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
            else:
                gam_port = gam_raw.clamp_min(0.0)
        else:
            raise ValueError(damping_mode_eval)

        v_mid = centered_velocity_5pt(qh, dtw, order=4)
        qc, vc = qh[:, -3].clone(), v_mid[:, -1].clone()
        for _ in range(2):
            qc, vc, _ = opr.step_qv(qc, vc, dt=DT, context=gam_port)

        r_f = [torch.cat([qc, vc], -1)]
        for _ in range(H_eval):
            qc, vc, _ = opr.step_qv(qc, vc, dt=DT, context=gam_port)
            r_f.append(torch.cat([qc, vc], -1))
        roll_t = torch.stack(r_f, 1)  # (N, H_eval+1, 2d)
        nonfinite_mask = ~torch.isfinite(roll_t).all(dim=-1)
        nonfinite_step_events = int(nonfinite_mask.sum().item())
        nonfinite_traj_count = int(nonfinite_mask.any(dim=-1).sum().item())
        roll_np = roll_t.cpu().numpy()

    if nonfinite_traj_count > 0:
        return {
            "arm": name,
            "nonfinite_trajectory_count": nonfinite_traj_count,
            "nonfinite_step_events": nonfinite_step_events,
            "all_x_mae": None,
            "all_phi_mae": None,
            "damped_cart_px_retention_ratio": None,
            "damped_late_phi_mae": None,
            "undamped_phi_mae": None,
        }

    pred_c = decode_canon(roll_np)
    damped_m = b_split >= 0.15
    und_m = b_split == 0.0
    gam_raw_np = gam_raw.squeeze(-1).cpu().numpy()
    gam_port_np = gam_port.squeeze(-1).cpu().numpy()
    med_by_b = {f"{bv:g}": float(np.median(gam_port_np[b_split == bv])) for bv in B_REGIMES}
    med_vals = [med_by_b[f"{bv:g}"] for bv in B_REGIMES]
    is_monotonic = all(med_vals[i] <= med_vals[i + 1] + 1e-12 for i in range(len(med_vals) - 1)) and (med_vals[-1] > med_vals[1])

    return {
        "arm": name,
        "nonfinite_trajectory_count": 0,
        "nonfinite_step_events": 0,
        "fallback_2p_frac": fallback_frac,
        "all_x_mae": float(np.mean(np.abs(pred_c[:, 1:, 0] - truth[:, 1:, 0]))),
        "all_phi_mae": float(np.mean(np.abs(pred_c[:, 1:, 1] - truth[:, 1:, 1]))),
        "all_px_conserved_mae": float(np.mean(np.abs(pred_c[:, 1:, 2] - truth[:, 1:, 2]))),
        "all_ptheta_mae": float(np.mean(np.abs(pred_c[:, 1:, 3] - truth[:, 1:, 3]))),
        "damped_cart_px_retention_ratio": float(
            np.sqrt(np.mean(pred_c[damped_m, -25:, 2] ** 2) / np.mean(truth[damped_m, -25:, 2] ** 2))
        ),
        "damped_late_phi_mae": float(np.mean(np.abs(pred_c[damped_m, -25:, 1] - truth[damped_m, -25:, 1]))),
        "undamped_phi_mae": float(np.mean(np.abs(pred_c[und_m, 1:, 1] - truth[und_m, 1:, 1]))),
        "b0_gamma_port_nonzero_frac": float(np.mean(gam_port_np[und_m] > 0.0)),
        "b0_gamma_raw_p90": float(np.quantile(gam_raw_np[und_m], 0.90)),
        "gamma_port_median_by_b": med_by_b,
        "gamma_port_monotonic_in_b": bool(is_monotonic),
        "lam_median": float(np.median(lam_t.squeeze(-1).cpu().numpy())),
        "by_b_theta": {
            f"{bv:g}": {
                "x_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 0] - truth[b_split == bv, 1:, 0]))),
                "phi_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 1] - truth[b_split == bv, 1:, 1]))),
                "px_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 2] - truth[b_split == bv, 1:, 2]))),
            }
            for bv in B_REGIMES
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", type=str, default="v3_wjac001_iter3")
    p.add_argument("--w-jac", type=float, default=0.01)
    p.add_argument("--n-tan-iters", type=int, default=3)
    p.add_argument("--w-align", type=float, default=0.2)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--port-steps", type=int, default=2000)
    p.add_argument("--horizons", type=int, nargs=3, default=[20, 36, 54])
    p.add_argument("--train-se-thresh", type=float, default=2.0)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed)
    print(
        f"[M5-L3-v3] Starting seed={args.seed} tag={args.tag} w_jac={args.w_jac:g} "
        f"n_tan_iters={args.n_tan_iters} w_align={args.w_align:g} horizons={args.horizons} "
        f"train_se={args.train_se_thresh:g} include_test={args.include_test} on {device}",
        flush=True,
    )

    data = load_or_build_dataset(L3_DIR / "cartpole_dataset_cache.npz", n_tr=160, n_te=48)
    ck_s1 = torch.load(L3_DIR / f"seed_{args.seed}/stage1_latest.pt", map_location="cpu", weights_only=False)
    bck = torch.load(M5_V2_DIR / f"seed_{args.seed}_cons_backbone_v2.pt", map_location="cpu", weights_only=False)

    q_dim = 24
    encoder = HighCapEncoder64(q_dim=q_dim).to(device)
    encoder.load_state_dict(ck_s1["enc"], strict=True)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    n_reg = len(B_REGIMES)
    n_tr_sub = 128 * n_reg
    q_tr_all = encode_pixels_all(encoder, data["train"]["pixels"], device).to(device)
    q_tr = q_tr_all[:n_tr_sub]
    canon_tr_all = data["train"]["canon"]
    q_val = q_tr_all[n_tr_sub:]
    b_val = data["train"]["b_theta"][n_tr_sub:]
    canon_val = canon_tr_all[n_tr_sub:]
    kin_val = data["train"]["kin"][n_tr_sub:]

    # Build OPR with identical frozen conservative backbone from M5-v2
    opr_m5 = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=DT, p_scale=1.0, n_fp_iters=4, metric_enabled=True, transverse_enabled=True,
        kappa=0.25, beta_perp=0.25, bottleneck_dim=12, damping_mode="cayley_lowrank",
        context_dim=1, cayley_rank=1, transverse_conserve_energy=True, cayley_unit_direction=True,
    ).to(device)
    opr_m5.metric.max_beta = 0.30
    opr_m5.cayley_port = IteratedTangentCayleyPort(
        latent_dim=q_dim, rank=1, hidden_dim=96, n_tan_iters=args.n_tan_iters
    ).to(device)
    b_sd = {k: v for k, v in bck["opr"].items() if not k.startswith("cayley_port.")}
    opr_m5.load_state_dict(b_sd, strict=False)

    dtw_tr_all = q_tr.new_full((q_tr.shape[0], q_tr.shape[1] - 1, 1), DT)
    v_tr_fd4 = centered_velocity_5pt(q_tr, dtw_tr_all, order=4)
    qf_tr = q_tr[:, 2:-2].reshape(-1, q_dim).detach()
    vf_tr = v_tr_fd4.reshape(-1, q_dim).detach()

    model_ckpt = args.out / f"seed_{args.seed}_{args.tag}_model.pt"
    if args.eval_only and model_ckpt.exists():
        mck = torch.load(model_ckpt, map_location=device, weights_only=False)
        tan_proj = DenoisingManifoldProjector(latent_dim=q_dim, hidden_dim=192, bottleneck_dim=12).to(device)
        tan_proj.load_state_dict(mck["tan_projector"], strict=True)
        tan_proj.eval()
        opr_m5.cayley_port.load_state_dict(mck["cayley_port"], strict=True)
        opr_m5.cayley_port.bind_owner_and_projector(opr_m5, tan_proj)
        opr_m5.eval()
        tan_cal = mck["tan_projector_deadzone"]
        print(f"[M5-L3-v3] Loaded saved checkpoint {model_ckpt}", flush=True)
    else:
        # 1. Fit rank-regularized tangent filter `tan_proj` on 128 train groups (zero labels, bottleneck=12 unchanged)
        tan_proj, tan_cal = fit_tangent_projector_core(
            qf=qf_tr,
            vf=vf_tr,
            latent_dim=q_dim,
            hidden_dim=192,
            bottleneck_dim=12,
            device=device,
            seed=args.seed,
            steps=args.dae_steps,
            w_jac=args.w_jac,
            r_quantile=0.985,
            v_quantile=0.985,
            safety_mult=1.3,
        )
        for param in tan_proj.parameters():
            param.requires_grad_(False)
        tan_proj.eval()
        opr_m5.cayley_port.bind_owner_and_projector(opr_m5, tan_proj)

        for param in opr_m5.parameters():
            param.requires_grad_(False)
        for param in opr_m5.cayley_port.parameters():
            param.requires_grad_(True)

        opt_p = torch.optim.AdamW(opr_m5.cayley_port.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(1, args.port_steps), eta_min=5e-5)
        rng = np.random.default_rng(73000 + args.seed)
        tau_ref = DT
        h1, h2, h3 = args.horizons

        for step in range(1, args.port_steps + 1):
            frac = step / float(max(args.port_steps, 1))
            H = h1 if frac <= 0.35 else (h2 if frac <= 0.70 else h3)
            tot = HISTORY + H + 2
            ep_i = rng.integers(0, q_tr.shape[0], size=64)
            s_i = rng.integers(0, q_tr.shape[1] - tot + 1, size=64)
            qw = torch.stack([q_tr[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
            qh = qw[:, :HISTORY]
            dtw_h = qh.new_full((64, HISTORY - 1, 1), DT)

            # ZERO upper clamp on gam_ctx; uses gate_damping_by_se consistently with evaluation
            with torch.no_grad():
                gam_raw, _, se_t = estimate_riemannian_history_damping(
                    opr_m5, qh, dtw_h, deriv_order=4, cond_max=30.0, projected_port=opr_m5.cayley_port
                )
                gam_ctx = gate_damping_by_se(gam_raw, se_t, z_thresh=args.train_se_thresh)

            q0 = torch.stack([q_tr[i, s + HISTORY - 3] for i, s in zip(ep_i, s_i)], 0)
            v0 = torch.stack([v_tr_fd4[i, s + HISTORY - 5] for i, s in zip(ep_i, s_i)], 0)
            q_targ = torch.stack([q_tr[i, s + HISTORY - 2 : s + HISTORY - 2 + H + 2] for i, s in zip(ep_i, s_i)], 0)
            v_targ = torch.stack([v_tr_fd4[i, s + HISTORY - 4 : s + HISTORY - 4 + H + 2] for i, s in zip(ep_i, s_i)], 0)

            qc, vc = q0, v0
            qs, vs = [], []
            for _ in range(H + 2):
                qc, vc, _ = opr_m5.step_qv(qc, vc, dt=DT, context=gam_ctx)
                qs.append(qc)
                vs.append(vc)

            l_traj = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            q_align_sub = qw[:, ::4, :].reshape(-1, q_dim)
            l_align = opr_m5.cayley_port.raw_normal_energy_ratio(q_align_sub)
            lp = l_traj + float(args.w_align) * l_align

            opt_p.zero_grad(set_to_none=True)
            lp.backward()
            torch.nn.utils.clip_grad_norm_(opr_m5.cayley_port.parameters(), 1.0)
            opt_p.step()
            sch_p.step()

            if step % 500 == 0 or step == args.port_steps:
                nz = float((gam_ctx > 0).float().mean().item())
                g_pos = float(gam_ctx[gam_ctx > 0].median().item()) if (gam_ctx > 0).any() else 0.0
                print(
                    f"[M5-L3-v3] port step {step}/{args.port_steps} H={H} loss={lp.item():.5f} "
                    f"(traj={l_traj.item():.5f} align={l_align.item():.4f}) nz={nz:.1%} pos_gam_med={g_pos:.3f}",
                    flush=True,
                )

        opr_m5.eval()
        atomic_save_torch(
            {
                "cayley_port": opr_m5.cayley_port.state_dict(),
                "tan_projector": tan_proj.state_dict(),
                "tan_projector_deadzone": tan_cal,
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            },
            model_ckpt,
        )

    tan_rank_info = compute_projector_jacobian_and_local_dim(tan_proj, qf_tr)
    print(
        f"[M5-L3-v3] tan_projector eff_rank_p50={tan_rank_info['jacobian_eff_rank_gt05']['p50']:.1f} "
        f"trace_p50={tan_rank_info['jacobian_trace']['p50']:.2f} local_pca_p50={tan_rank_info['local_pca_dim']['p50']:.1f}",
        flush=True,
    )

    # Diagnostic kNN canonical probe (identical to M5-v2)
    anchors = list(range(HISTORY - 1, q_tr.shape[1] - 2, 2))
    fit_feats, fit_targets = [], []
    for i in range(q_tr.shape[0]):
        q_a = q_tr[i, anchors]
        v_a = v_tr_fd4[i, [a - 2 for a in anchors]]
        fit_feats.append(torch.cat([q_a, v_a], -1).cpu().numpy())
        fit_targets.append(canon_tr_all[i, anchors])
    X_tr = np.concatenate(fit_feats, 0)
    Y_tr = np.concatenate(fit_targets, 0)
    xm, xs = X_tr.mean(0), np.maximum(X_tr.std(0), 1e-6)
    tree = cKDTree((X_tr - xm) / xs)

    def decode_canon(feats_np: np.ndarray) -> np.ndarray:
        flat = feats_np.reshape(-1, feats_np.shape[-1])
        dist, ids = tree.query((flat - xm) / xs, k=15, workers=4)
        w = 1.0 / (dist + 1e-6)
        w = w / w.sum(1, keepdims=True)
        return (Y_tr[ids] * w[..., None]).sum(1).reshape(*feats_np.shape[:-1], 4)

    opr_scalar = copy.deepcopy(opr_m5).to(device)
    opr_scalar.damping_mode = "scalar_exp"
    opr_scalar.eval()

    splits_to_eval = [("val_32grp", q_val, canon_val, b_val, kin_val)]
    if args.include_test:
        q_te = encode_pixels_all(encoder, data["test"]["pixels"], device).to(device)
        splits_to_eval.append(("test_48grp", q_te, data["test"]["canon"], data["test"]["b_theta"], data["test"]["kin"]))

    all_results: dict[str, Any] = {}
    for sp_name, q_sp, c_sp, b_sp, k_sp in splits_to_eval:
        sp_arms = {
            "OPR_Conservative": evaluate_l3_split_strict("OPR_Conservative", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "none"),
            "OPR_Scalar_M1_SE": evaluate_l3_split_strict("OPR_Scalar_M1_SE", opr_scalar, q_sp, c_sp, b_sp, decode_canon, device, "scalar_ols3_se", 2.0),
            "OPR_M5_CayleyR1_OLS3": evaluate_l3_split_strict("OPR_M5_CayleyR1_OLS3", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3"),
            "OPR_M5_CayleyR1_SE15": evaluate_l3_split_strict("OPR_M5_CayleyR1_SE15", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se", 1.5),
            "OPR_M5_CayleyR1_SE20": evaluate_l3_split_strict("OPR_M5_CayleyR1_SE20", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se", 2.0),
            "OPR_M5_CayleyR1_SE25": evaluate_l3_split_strict("OPR_M5_CayleyR1_SE25", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se", 2.5),
        }
        angles = compute_bhat_tangent_angles(encoder, opr_m5, k_sp, device, n_samples=256)
        all_results[sp_name] = {"arms": sp_arms, "bhat_tangent_angles": angles}

        print(f"\n================ [M5-L3-v3 {sp_name} SUMMARY (seed {args.seed}, {args.tag})] ================", flush=True)
        for aname, ad in sp_arms.items():
            print(
                f"  {aname:24s} | b0_phi={ad['undamped_phi_mae']} (nz={ad.get('b0_gamma_port_nonzero_frac', 0):.1%}) "
                f"| damped_late_phi={ad['damped_late_phi_mae']} | all_phi={ad['all_phi_mae']} "
                f"| x={ad['all_x_mae']} | px_ret={ad['damped_cart_px_retention_ratio']} "
                f"| gam_by_b={ad.get('gamma_port_median_by_b')} mono={ad.get('gamma_port_monotonic_in_b')} "
                f"| nf={ad['nonfinite_trajectory_count']}",
                flush=True,
            )
        print(
            f"  B_hat angles: vs e_theta={angles['angle_Bhat_vs_e_theta_whitened']['median_deg']:.1f}deg | "
            f"vs e_theta_perp(dual)={angles['angle_Bhat_vs_e_theta_perp_dual']['median_deg']:.1f}deg | "
            f"vs e_x={angles['angle_Bhat_vs_e_x_whitened']['median_deg']:.1f}deg | "
            f"to 2D plane={angles['angle_Bhat_to_2D_tangent_plane']['median_deg']:.1f}deg | "
            f"L*B_hat vs dq/dtheta={angles['angle_LBhat_vs_dq_dtheta_latent']['median_deg']:.1f}deg",
            flush=True,
        )

    out_summary = {
        "suite": f"M5_L3_v3_IteratedRank2Tangent_{args.tag}",
        "seed": args.seed,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "include_test": bool(args.include_test),
        "tan_projector_deadzone": tan_cal,
        "tan_projector_rank": tan_rank_info,
        "wall_sec": round(time.time() - t0, 2),
        "splits": all_results,
    }
    suffix = "_with_test" if args.include_test else "_val"
    out_path = args.out / f"summary_m5_v3_{args.tag}_seed{args.seed}{suffix}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[M5-L3-v3] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

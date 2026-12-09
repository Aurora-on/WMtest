"""Priority-2 Follow-Up: Frozen-Encoder M1 + M2 (Dissipative Work-Energy Flatness) + M4 Parity Stage-2 on L2 Pure-Damped (3 Seeds).

Directly completes the L2 verification in `OPR方法构造问题与改进_给执行AI_2026-12-08.md`:
  1. `server_exp_l2_m134_verify.py` (zero-retraining audit) confirmed that L2 `puredamped_only` checkpoints
     suffered a ~29% K:V scale mismatch (`lam_p50 in [1.18, 1.48]`, `flat in [0.31, 0.49]`) because L2 was
     originally trained with `sg2` velocities and 2-parameter `OLS2` damping (which underestimated `gamma`
     by ~20%, causing the conservative core to leak energy internally: `Test-A E_rat ~ 0.77`).
  2. Here we freeze L2 `puredamped_only`'s existing 20,000-step visual encoder across all 3 seeds `{0, 1, 2}`
     and run a 700-step Stage-2 parity refinement using **100% damped (`b > 0`) videos ONLY (`seen_pos`,
     ZERO `b = 0` videos, ZERO damping labels!)** with:
       - Unified `fd4_5pt` centered velocities (`order=4`, no black-box `initial_qp`) + `n_substeps=2` (`dt=0.5`);
       - M4 energy-conserving transverse projection (`transverse_conserve_energy=True`);
       - Unbiased M1 3-parameter damping estimate `gamma_M1` in both forward (`exp(-h/2 gamma)`) and
         time-reversed anti-damped (`exp(+h/2 gamma)`) parity rollouts;
       - **Dissipative Work-Compensated Energy-Flatness Regularizer (`M2-Parity`)**:
             E_comp(t) = K(q_t, v_t) + V(q_t) + sg(gamma_M1) * W(t),   W(t) = int_0^t ||w||^2 d_tau,
             L_flat_diss = mean_i [ Var_t(E_comp,i(t)) / (mean_t K_i,t)^2 ],
         which reduces identically to M2's `Var_t[K + V] / mean[K]^2` when `b = 0`, and drives `lambda -> 1.0`
         plus curvature flatness even when 100% of training trajectories are dissipative!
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
import torch.nn.functional as F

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
    atomic_save_torch,
    encode_split_pixels,
    fit_deadzone_projector,
    seed_all,
)
from opr_models import (  # noqa: E402
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)
from server_exp_l2_m134_verify import audit_l2_ledger  # noqa: E402
from server_exp_m2_seed0 import fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402
from server_verify_l1_layer23_fix import mean_std  # noqa: E402

L2_DIR = SSD / "opr_wm_20261202/long_runs/l2_parity_tier2_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_l2_m134_verify"


def dissipative_work_flatness_loss(
    model: OfficialConvOPR32D,
    qn_mid: torch.Tensor,
    vn_mid: torch.Tensor,
    gam_frame_detached: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Dissipative generalization of M2 flatness: Var_t[K_t + V_t + sg(gamma) * W_t] / (mean_t K_t)^2."""
    B, M, d = qn_mid.shape
    qf = qn_mid.reshape(B * M, d)
    vf = vn_mid.reshape(B * M, d)
    wf = model.opr.v_to_w(qf, vf)
    w_norm2 = wf.pow(2).sum(dim=-1).reshape(B, M)
    K = 0.5 * w_norm2
    u_zero = qf.new_zeros((B * M, model.opr.action_dim))
    V = model.opr.V_net(torch.cat([qf, model.opr.act_emb(u_zero)], dim=-1)).reshape(B, M)

    inc = 0.5 * (w_norm2[:, :-1] + w_norm2[:, 1:])  # dt_frame = 1.0
    W = torch.cat([inc.new_zeros(B, 1), inc.cumsum(dim=1)], dim=1)
    E_comp = K + V + gam_frame_detached.clamp_min(0.0) * W

    var_E = E_comp.var(dim=1, unbiased=False)
    mean_K = K.mean(dim=1).clamp_min(1e-5)
    ratio = var_E / mean_K.pow(2)
    med_std_ratio = float(ratio.detach().clamp_min(0.0).sqrt().median().item())
    return ratio.mean(), med_std_ratio


def rollout_damped_or_antidamped_substep(
    model: OfficialConvOPR32D,
    q0_raw: torch.Tensor,
    v0_raw: torch.Tensor,
    gam_frame: torch.Tensor,
    horizon: int,
    n_substeps: int = 2,
    anti_damped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable substepped Strang rollout with either -gamma (forward) or +gamma (time-reversed parity)."""
    s = float(model.coord_scale)
    qc = q0_raw / s
    vc = v0_raw / s
    dt_sub = 1.0 / float(n_substeps)
    h_col = qc.new_full((len(qc), 1), dt_sub)
    u_zero = qc.new_zeros((len(qc), 1))
    sign = +1.0 if anti_damped else -1.0
    half_factor = torch.exp((0.5 * sign * dt_sub) * gam_frame.clamp_min(0.0))  # (B, 1)

    qs, vs = [], []
    opr = model.opr
    for _ in range(horizon):
        for _ in range(n_substeps):
            st0 = opr.metric.cached_state(qc) if opr.metric is not None else None
            w = (opr.metric.l_inv_mul_cached(st0, vc) if st0 is not None else opr.v_to_w(qc, vc)) * half_factor
            w, _ = opr.transverse_half_step(qc, w, m_st=st0, return_gate=False)
            p0 = opr.metric.lt_inv_mul_cached(st0, w) if st0 is not None else opr.w_to_p(qc, w)

            qc, p1, st1 = opr.step_conservative_qp(qc, p0, u_zero, h_col, st0=st0)

            w1 = opr.metric.lt_mul_cached(st1, p1) if st1 is not None else opr.p_to_w(qc, p1)
            w1, _ = opr.transverse_half_step(qc, w1, m_st=st1, return_gate=False)
            w1 = w1 * half_factor
            vc = opr.metric.l_mul_cached(st1, w1) if st1 is not None else opr.w_to_v(qc, w1)
        qs.append(qc * s)
        vs.append(vc * s)
    return torch.stack(qs, dim=1), torch.stack(vs, dim=1)


def refine_l2_seed(
    route: str,
    seed: int,
    tr_samp: InMemoryEpisodeSampler,
    cohorts: dict[str, InMemoryEpisodeSampler],
    omega_scale: float,
    harm_steps: int,
    w_flat: float,
    device: torch.device,
) -> dict[str, Any]:
    ts = time.time()
    ckpt_p = L2_DIR / f"{route}_seed_{seed}/parity_latest.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    mod.load_state_dict(ck["model"], strict=False)
    mod.to(device).eval()

    ckpt_out_p = OUT_DIR / f"{route}_seed_{seed}_m2parity.pt"
    if ckpt_out_p.exists():
        ck_m2 = torch.load(ckpt_out_p, map_location="cpu", weights_only=False)
        from opr_models import DenoisingManifoldProjector
        mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
        mod.load_state_dict(ck_m2["model"], strict=True)
        mod.opr.kappa = 0.05
        mod.opr.beta_perp = 0.18
        mod.opr.n_fp_iters = 3
        mod.opr.transverse_conserve_energy = True
        mod.to(device).eval()
        z_tr = encode_split_pixels(mod, tr_samp.pixels, device)
        dz_cal = ck_m2["deadzone"]
        print(f"[L2-M2Parity][{route}][s={seed}] Loaded cached refined ckpt from {ckpt_out_p}", flush=True)
    else:
        for p in mod.encoder.parameters():
            p.requires_grad_(False)
        for p in mod.projector.parameters():
            p.requires_grad_(False)
        for p in mod.history_initializer.parameters():
            p.requires_grad_(False)

        # Encode strictly route's own training split (100% b > 0 for puredamped_only, ZERO b=0 videos!)
        z_tr = encode_split_pixels(mod, tr_samp.pixels, device)  # (N, 81, 32) on CPU
        dz_cal = fit_deadzone_projector(mod, z_tr, device=device, seed=seed, steps=3000)

        mod.opr.kappa = 0.05
        mod.opr.beta_perp = 0.18
        mod.opr.n_fp_iters = 3
        mod.opr.transverse_conserve_energy = True
        for p in mod.opr.parameters():
            p.requires_grad_(True)
        for p in mod.opr.projector.parameters():
            p.requires_grad_(False)
        mod.opr.gamma_scale.data.fill_(1.0)
        mod.opr.gamma_bias.data.fill_(0.0)
        mod.opr.gamma_scale.requires_grad_(False)
        mod.opr.gamma_bias.requires_grad_(False)

        trainable = [p for p in mod.opr.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=2.2e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=harm_steps, eta_min=1e-5)

        z_dev = z_tr.to(device)
        N, T_tot, _ = z_dev.shape
        dt_all = torch.ones((N, T_tot - 1, 1), device=device, dtype=z_dev.dtype)
        v_fd4 = centered_velocity_5pt(z_dev, dt_all, order=4)  # (N, 77, 32) aligned with z_dev[:, 2:-2]
        s_coord = float(mod.coord_scale)

        rng = np.random.default_rng(71000 + seed)
        B_sz = 48
        dt_hist = torch.ones((B_sz, HISTORY - 1, 1), device=device, dtype=z_dev.dtype)

        for step in range(1, harm_steps + 1):
            H_fwd = 20 if step <= int(0.45 * harm_steps) else 32
            H_bwd = 16
            max_s = T_tot - 3 - 18 - H_fwd
            ep_i = rng.integers(0, N, size=B_sz)
            s_i = rng.integers(0, max_s + 1, size=B_sz)

            z_hist = torch.stack([z_dev[e, s : s + HISTORY] for e, s in zip(ep_i, s_i)], dim=0)
            qn_hist = z_hist / s_coord
            vn_hist_mid = torch.stack([v_fd4[e, s : s + HISTORY - 4] for e, s in zip(ep_i, s_i)], dim=0) / s_coord

            with torch.no_grad():
                gam_m1, _, _ = estimate_riemannian_history_damping(
                    mod.opr, qn_hist, dt_hist, deriv_order=4, cond_max=30.0, v_mid_override=vn_hist_mid
                )
                gam_frame = gam_m1.clamp(0.0, 0.25)

            t_anc = s_i + 18
            q_anc = torch.stack([z_dev[e, ta] for e, ta in zip(ep_i, t_anc)], dim=0)
            v_anc = torch.stack([v_fd4[e, ta - 2] for e, ta in zip(ep_i, t_anc)], dim=0)

            qt_f = torch.stack([z_dev[e, ta + 1 : ta + 1 + H_fwd] for e, ta in zip(ep_i, t_anc)], dim=0)
            vt_f = torch.stack([v_fd4[e, ta - 1 : ta - 1 + H_fwd] for e, ta in zip(ep_i, t_anc)], dim=0)

            qt_b = torch.stack([z_dev[e, [ta - k for k in range(1, H_bwd + 1)]] for e, ta in zip(ep_i, t_anc)], dim=0)
            vt_b = -torch.stack([v_fd4[e, [ta - 2 - k for k in range(1, H_bwd + 1)]] for e, ta in zip(ep_i, t_anc)], dim=0)

            qp_f, vp_f = rollout_damped_or_antidamped_substep(
                mod, q_anc, v_anc, gam_frame, horizon=H_fwd, n_substeps=2, anti_damped=False
            )
            qp_b, vp_b = rollout_damped_or_antidamped_substep(
                mod, q_anc, -v_anc, gam_frame, horizon=H_bwd, n_substeps=2, anti_damped=True
            )

            loss_fwd = F.mse_loss(qp_f, qt_f) + F.mse_loss(vp_f, vt_f)
            loss_bwd = F.mse_loss(qp_b, qt_b) + F.mse_loss(vp_b, vt_b)
            loss_flat, med_std = dissipative_work_flatness_loss(mod, qn_hist[:, 2:-2], vn_hist_mid, gam_frame)

            loss = loss_fwd + 0.6 * loss_bwd + float(w_flat) * loss_flat
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.8)
            opt.step()
            sch.step()

            if step % 200 == 0 or step == harm_steps:
                print(
                    f"[L2-M2Parity][{route}][s={seed}] step {step}/{harm_steps} H={H_fwd} "
                    f"fwd={loss_fwd.item():.5f} bwd={loss_bwd.item():.5f} flat={loss_flat.item():.5f} "
                    f"stdE/K={med_std:.4f} gam_med={float(gam_frame.median().item()*10):.3f} t={time.time()-ts:.1f}s",
                    flush=True,
                )

        mod.eval()
        atomic_save_torch(
            {"route": route, "seed": seed, "model": mod.state_dict(), "deadzone": dz_cal},
            ckpt_out_p,
        )

    readout_fd4 = fit_readout_fd4_from_encoded(z_tr, tr_samp.states)
    encoded_cohorts = {
        cname: encode_split_pixels(mod, samp.pixels[:, :HISTORY], device)
        for cname, samp in cohorts.items()
    }
    ledger_val = audit_l2_ledger(mod, encoded_cohorts["val_long_384"], cohorts["val_long_384"].damping, device)
    ledger_multi = audit_l2_ledger(mod, encoded_cohorts["test_multi_768"], cohorts["test_multi_768"].damping, device)

    print(
        f"[L2-M2Parity][{route}][s={seed}] POST-M2: lam_p50={ledger_val['lambda_quantiles']['p50']:.4f} "
        f"flat={ledger_val['window_flatness_fd4_median']:.4f} | Val b=0 SE_FP={ledger_val['by_true_b']['0']['m1_se20_nonzero_frac']:.1%} "
        f"b=1 med={ledger_val['by_true_b']['1']['m1_se20_median']:.4f} | Multi b_RMSE={ledger_multi['m1_se20_rmse']:.4f}",
        flush=True,
    )

    arms = {
        "M1234_CentF18_ConserveE_dt05_SE": evaluate_m34_arm(
            mod, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            start_mode="centered_f18", damping_mode_eval="ols3_se", z_thresh=2.0,
            n_substeps=2, n_fp_iters=6, transverse_mode="conserve_e",
        ),
        "M1234_CentKFit_ConserveE_dt05_SE": evaluate_m34_arm(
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
            f"  {aname:33s} | Val={va['angle_mae_rad']:.4f}({va['stopped_trajectory_count']}) "
            f"| Test-A(b=0)={ta['angle_mae_rad']:.4f}({ta['stopped_trajectory_count']}) [E_rat={er:.3f}] "
            f"| Single={ts_m['angle_mae_rad']:.4f} | Multi={tm['angle_mae_rad']:.4f}({tm['stopped_trajectory_count']})",
            flush=True,
        )

    return {
        "seed": seed,
        "deadzone_cal": dz_cal,
        "ledger_val_long": ledger_val,
        "ledger_test_multi": ledger_multi,
        "arms": arms,
        "wall_sec": round(time.time() - ts, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--route", type=str, default="puredamped_only", choices=["puredamped_only", "unstaged_all6"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--harm-steps", type=int, default=700)
    p.add_argument("--w-flat", type=float, default=2.0)
    args = p.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    del und_tr

    only_pos = args.route == "puredamped_only"
    tr_samp = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81, only_positive_damping=only_pos)
    cohorts = {
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341),
        "test_a_128": InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=341),
        "test_single_128": InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=341),
        "test_multi_768": InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=341),
    }

    per_seed: dict[str, Any] = {}
    for s in args.seeds:
        per_seed[f"seed_{s}"] = refine_l2_seed(
            args.route, s, tr_samp, cohorts, omega_scale, args.harm_steps, args.w_flat, device
        )

    arm_names = list(per_seed[f"seed_{args.seeds[0]}"]["arms"].keys())
    agg_arms: dict[str, Any] = {}
    for aname in arm_names:
        agg_arms[aname] = {
            cname: {
                "h320_angle_mae": mean_std([per_seed[f"seed_{s}"]["arms"][aname][cname]["horizons"]["320"]["all"]["angle_mae_rad"] for s in args.seeds]),
                "h320_stops": mean_std([float(per_seed[f"seed_{s}"]["arms"][aname][cname]["horizons"]["320"]["all"]["stopped_trajectory_count"]) for s in args.seeds]),
                "b_rmse": mean_std([per_seed[f"seed_{s}"]["arms"][aname][cname]["diagnostics"]["gamma_port_vs_true_b_rmse"] for s in args.seeds]),
            }
            for cname in cohorts.keys()
        }
        agg_arms[aname]["test_a_E_rat"] = mean_std([
            per_seed[f"seed_{s}"]["arms"][aname]["test_a_128"]["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
            for s in args.seeds
        ])

    agg_ledger = {
        "lambda_p50_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["lambda_quantiles"]["p50"] for s in args.seeds]),
        "flat_fd4_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["window_flatness_fd4_median"] for s in args.seeds]),
        "m1_se20_b0_fp_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["by_true_b"]["0"]["m1_se20_nonzero_frac"] for s in args.seeds]),
        "m1_se20_b1_med_val": mean_std([per_seed[f"seed_{s}"]["ledger_val_long"]["by_true_b"]["1"]["m1_se20_median"] for s in args.seeds]),
        "m1_se20_rmse_multi": mean_std([per_seed[f"seed_{s}"]["ledger_test_multi"]["m1_se20_rmse"] for s in args.seeds]),
    }

    seed_tag = "3seed" if args.seeds == [0, 1, 2] else ("s" + "_".join(str(s) for s in args.seeds))
    out_path = OUT_DIR / f"summary_l2_{args.route}_m2parity_{seed_tag}.json"
    atomic_save_json(
        {
            "suite": f"L2_FrozenEncoder_M1234_ParityRefine_{args.route}_3Seeds",
            "route": args.route,
            "only_positive_damping_zero_b0_videos": only_pos,
            "seeds": args.seeds,
            "harm_steps": args.harm_steps,
            "w_flat": args.w_flat,
            "wall_sec": round(time.time() - t0, 2),
            "aggregate_3seed_ledger": agg_ledger,
            "aggregate_3seed_arms": agg_arms,
            "per_seed": per_seed,
        },
        out_path,
    )
    print(f"\n[L2-M2Parity] COMPLETED {args.route} 3 seeds in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

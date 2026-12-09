"""M2 Experiment (Seed 0, Val-Long Only): Unified 4th-Order Velocity + Energy Flatness Regularizer.

Strictly follows `OPR方法构造问题与改进_给执行AI_2026-12-08.md` (Section 三, M2):
  - Starts from existing frozen Stage-1 visual encoder (`l1_dpbench_staged_20k/seed_0/stage1_latest.pt`).
  - Unifies velocity convention across Stage-2 targets, training rollouts, deadzone calibration,
    and M1 3-parameter damping estimator using `centered_velocity_5pt(..., order=4)` + `n_substeps=2`.
  - Adds undamped-window energy flatness loss: `Var_t[K + V] / (mean_t K)^2`.
  - Evaluates strictly on `Val-Long` (zero `Test-*` access), reporting:
      * G0 items 1-5 on the M2 checkpoint (checking Item 1 -> ~1% target & M1 b=0 P90 < 0.02, b=1 ±3%)
      * Val-Long 320-step rollout metrics at H in {32, 80, 160, 320} (checking b=0 at 16s & 32s)
      * Per-band port trigger rates, cumulative `diss_perp`, and non-finite rescue counts.
"""
from __future__ import annotations

import argparse
import copy
import json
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
    HORIZONS,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    MatchedK0Readout,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    encode_split_pixels,
    fit_deadzone_projector,
    fit_readout_from_sampler,
    seed_all,
)
from opr_models import (  # noqa: E402
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)
from server_diag_g0_seed0 import (  # noqa: E402
    diag_item1_flatness,
    diag_item2_ledger_and_m1,
    diag_item3_initial_energy_error,
    diag_item4_gate_triggers,
    diag_item5_fp_residuals,
)
from server_verify_l1_layer23_fix import (  # noqa: E402
    evaluate_cohorts_substep,
    rollout_substep_train,
)

L1_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_m2_seed0"


@torch.no_grad()
def fit_readout_fd4_from_encoded(
    z_all: torch.Tensor,
    states: np.ndarray,
    anchors: list[int] | None = None,
) -> MatchedK0Readout:
    """Fit matched K0 readout on [q_t, v_fd4_t] strictly from undamped train encodings."""
    if anchors is None:
        anchors = [20, 35, 50, 65, 78]
    N, T, _ = z_all.shape
    dt_ones = torch.ones((N, T - 1, 1), dtype=z_all.dtype)
    v_fd4 = centered_velocity_5pt(z_all, dt_ones, order=4)  # aligned with z_all[:, 2:-2]
    feats, sts = [], []
    for a in anchors:
        if a < 2 or a > T - 3:
            continue
        feats.append(torch.cat([z_all[:, a], v_fd4[:, a - 2]], dim=-1).cpu().numpy())
        sts.append(states[:, a])
    return MatchedK0Readout(np.stack(feats, axis=1), np.stack(sts, axis=1))


def energy_flatness_loss(model: OfficialConvOPR32D, qn_win: torch.Tensor, vn_win: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute mean_b [ Var_t(K_t + V_t) / (mean_t K_t)^2 ] over (B, M, d) interior windows."""
    B, M, d = qn_win.shape
    qf = qn_win.reshape(B * M, d)
    vf = vn_win.reshape(B * M, d)
    wf = model.opr.v_to_w(qf, vf)
    K = 0.5 * wf.pow(2).sum(dim=-1).reshape(B, M)
    u_zero = qf.new_zeros((B * M, model.opr.action_dim))
    V = model.opr.V_net(torch.cat([qf, model.opr.act_emb(u_zero)], dim=-1)).reshape(B, M)
    H = K + V
    var_H = H.var(dim=1, unbiased=False)
    mean_K = K.mean(dim=1).clamp_min(1e-5)
    ratio = var_H / mean_K.pow(2)
    med_std_ratio = float(ratio.detach().clamp_min(0.0).sqrt().median().item())
    return ratio.mean(), med_std_ratio


def train_m2_stage2(
    seed: int,
    z_und_cpu: torch.Tensor,
    model_s1: OfficialConvOPR32D,
    device: torch.device,
    dae_steps: int = 3500,
    harm_steps: int = 1600,
    n_substeps: int = 2,
    n_fp_iters: int = 3,
    w_flat: float = 2.0,
    lr: float = 2.0e-4,
    beta_perp: float = 0.18,
    kappa: float = 0.05,
    conserve_e: bool = False,
    ckpt_prefix: Path | None = None,
) -> tuple[OfficialConvOPR32D, dict[str, float], list[dict[str, float]]]:
    """Run M2 Stage-2: frozen encoder, unified fd4_5pt velocity, 2 substeps, energy flatness loss.
    Batches forward (48) + time-reversed backward (16) rollouts into a single batched rollout per step.
    """
    model = copy.deepcopy(model_s1).to(device)
    model.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for p in model.projector.parameters():
        p.requires_grad_(False)
    for p in model.history_initializer.parameters():
        p.requires_grad_(False)

    dz_cal = fit_deadzone_projector(model, z_und_cpu, device=device, seed=seed, steps=dae_steps)
    print(f"[M2][seed={seed}] Deadzone calibrated (fd4_5pt): {dz_cal}", flush=True)

    model.opr.kappa = float(kappa)
    model.opr.beta_perp = float(beta_perp)
    model.opr.n_fp_iters = int(n_fp_iters)
    model.opr.transverse_conserve_energy = bool(conserve_e)
    for p in model.opr.parameters():
        p.requires_grad_(True)
    for p in model.opr.projector.parameters():
        p.requires_grad_(False)
    model.opr.gamma_scale.requires_grad_(False)
    model.opr.gamma_bias.requires_grad_(False)

    trainable = [p for p in model.opr.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=harm_steps, eta_min=8e-6)

    z_und_dev = z_und_cpu.to(device)  # (N, 81, 32)
    N, T_tot, _ = z_und_dev.shape
    dt_ones = torch.ones((N, T_tot - 1, 1), device=device, dtype=z_und_dev.dtype)
    v_und_fd4 = centered_velocity_5pt(z_und_dev, dt_ones, order=4)  # (N, 77, 32) aligned with z[:, 2:-2]
    qn_und_mid = z_und_dev[:, 2:-2] / model.coord_scale
    vn_und_mid = v_und_fd4 / model.coord_scale
    M_win = HISTORY - 4  # 17 interior points per 21-frame window

    rng = np.random.default_rng(60000 + seed)
    t_h0 = time.time()
    history_log: list[dict[str, float]] = []

    for step in range(1, harm_steps + 1):
        frac = step / float(max(harm_steps, 1))
        H = 24 if frac <= 0.40 else (32 if frac <= 0.80 else 44)
        n_fwd, n_bwd = 48, 16

        # Forward batch: t0 in [2, T_tot - 3 - H]
        max_t0 = T_tot - 3 - H
        ep_f = rng.integers(0, N, size=n_fwd)
        t0_f = rng.integers(2, max_t0 + 1, size=n_fwd)
        q0_f = torch.stack([z_und_dev[i, t] for i, t in zip(ep_f, t0_f)], dim=0)
        v0_f = torch.stack([v_und_fd4[i, t - 2] for i, t in zip(ep_f, t0_f)], dim=0)
        qt_f = torch.stack([z_und_dev[i, t + 1 : t + 1 + H] for i, t in zip(ep_f, t0_f)], dim=0)
        vt_f = torch.stack([v_und_fd4[i, t - 1 : t - 1 + H] for i, t in zip(ep_f, t0_f)], dim=0)

        # Backward time-reversed batch: t_end in [2 + H, T_tot - 3]
        ep_b = rng.integers(0, N, size=n_bwd)
        te_b = rng.integers(2 + H, T_tot - 2, size=n_bwd)
        q0_b = torch.stack([z_und_dev[i, te] for i, te in zip(ep_b, te_b)], dim=0)
        v0_b = -torch.stack([v_und_fd4[i, te - 2] for i, te in zip(ep_b, te_b)], dim=0)
        qt_b = torch.stack([z_und_dev[i, [te - k for k in range(1, H + 1)]] for i, te in zip(ep_b, te_b)], dim=0)
        vt_b = -torch.stack([v_und_fd4[i, [te - 2 - k for k in range(1, H + 1)]] for i, te in zip(ep_b, te_b)], dim=0)

        # Single batched differentiable rollout for forward + backward
        q0_all = torch.cat([q0_f, q0_b], dim=0)
        v0_all = torch.cat([v0_f, v0_b], dim=0)
        qp_all, vp_all = rollout_substep_train(model, q0_all, v0_all, horizon=H, n_substeps=n_substeps)
        loss_fwd = F.mse_loss(qp_all[:n_fwd], qt_f) + F.mse_loss(vp_all[:n_fwd], vt_f)
        loss_bwd = F.mse_loss(qp_all[n_fwd:], qt_b) + F.mse_loss(vp_all[n_fwd:], vt_b)

        # Energy flatness regularizer on random 21-frame undamped windows (17 interior points)
        ep_w = rng.integers(0, N, size=64)
        s_w = rng.integers(0, qn_und_mid.shape[1] - M_win + 1, size=64)
        qf_w = torch.stack([qn_und_mid[i, s : s + M_win] for i, s in zip(ep_w, s_w)], dim=0)
        vf_w = torch.stack([vn_und_mid[i, s : s + M_win] for i, s in zip(ep_w, s_w)], dim=0)
        loss_flat, med_flat = energy_flatness_loss(model, qf_w, vf_w)

        loss = 0.80 * loss_fwd + 0.20 * loss_bwd + float(w_flat) * loss_flat
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        opt.step()
        sch.step()

        if step % 100 == 0 or step == harm_steps:
            rec = {
                "step": step,
                "H": H,
                "loss": float(loss.item()),
                "loss_fwd": float(loss_fwd.item()),
                "loss_bwd": float(loss_bwd.item()),
                "loss_flat": float(loss_flat.item()),
                "med_std_H_over_K": med_flat,
                "elapsed_sec": round(time.time() - t_h0, 1),
            }
            history_log.append(rec)
            print(
                f"[M2][seed={seed}] step {step}/{harm_steps} H={H} loss={rec['loss']:.5f} "
                f"(fwd={rec['loss_fwd']:.5f} bwd={rec['loss_bwd']:.5f} "
                f"flat={rec['loss_flat']:.5f} stdH/K={med_flat:.4f}) t={rec['elapsed_sec']:.1f}s",
                flush=True,
            )
        if ckpt_prefix is not None and (step % 400 == 0):
            atomic_save_torch(
                {"step": step, "model": model.state_dict(), "deadzone": dz_cal, "conserve_e": bool(conserve_e)},
                ckpt_prefix.with_name(f"{ckpt_prefix.stem}_step{step}.pt"),
            )

    model.eval()
    return model, dz_cal, history_log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--harm-steps", type=int, default=800)
    p.add_argument("--n-substeps", type=int, default=2)
    p.add_argument("--n-fp-train", type=int, default=3)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--conserve-e", action="store_true", help="Enable M4 energy-conserving transverse port during Stage-2.")
    p.add_argument("--tag", type=str, default="m2")
    p.add_argument("--z-thresh", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[M2] Starting tag={args.tag} seed={args.seed} w_flat={args.w_flat} "
        f"n_substeps={args.n_substeps} n_fp_train={args.n_fp_train} conserve_e={args.conserve_e} on {device}",
        flush=True,
    )

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)
    cohorts = {"val_long_384": val_long}

    ck_s1 = torch.load(L1_DIR / f"seed_{args.seed}/stage1_latest.pt", map_location="cpu", weights_only=False)
    mod_s1 = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    mod_s1.load_state_dict(ck_s1["model"], strict=True)
    mod_s1.to(device).eval()

    z_und = encode_split_pixels(mod_s1, und_tr.pixels, device)  # (N, 81, 32) on CPU
    z_val_hist = encode_split_pixels(mod_s1, val_long.pixels[:, :HISTORY], device)
    encoded_cohorts = {"val_long_384": z_val_hist}

    # Fit both matched K0 readouts (fd4_5pt matched to M2, plus legacy initial_qp readout for reference)
    readout_fd4 = fit_readout_fd4_from_encoded(z_und, und_tr.states)
    readout_old = fit_readout_from_sampler(mod_s1, und_tr, device)

    ckpt_out = args.out / f"seed_{args.seed}_{args.tag}_wflat{args.w_flat:g}.pt"
    mod_m2, dz_cal, train_log = train_m2_stage2(
        seed=args.seed,
        z_und_cpu=z_und,
        model_s1=mod_s1,
        device=device,
        dae_steps=args.dae_steps,
        harm_steps=args.harm_steps,
        n_substeps=args.n_substeps,
        n_fp_iters=args.n_fp_train,
        w_flat=args.w_flat,
        lr=args.lr,
        conserve_e=args.conserve_e,
        ckpt_prefix=ckpt_out,
    )
    atomic_save_torch(
        {
            "model": mod_m2.state_dict(),
            "deadzone": dz_cal,
            "w_flat": args.w_flat,
            "n_substeps": args.n_substeps,
            "n_fp_train": args.n_fp_train,
            "conserve_e": bool(args.conserve_e),
        },
        ckpt_out,
    )

    # 1. Run G0 diagnostics on the M2 model (Val-Long b=0 & full Val-Long, zero Test access)
    z_und_dev = z_und.to(device)
    z_val_dev = z_val_hist.to(device)
    und_wins = torch.cat([z_und_dev[:, s : s + HISTORY] for s in (0, 30, 60)], dim=0)
    und_bands = np.tile(und_tr.energy_band, 3)
    b0_mask = val_long.damping == 0.0
    z_val_b0 = z_val_dev[torch.from_numpy(b0_mask).to(device)]
    val_b0_bands = val_long.energy_band[b0_mask]

    g0_after_m2 = {
        "item1_energy_flatness": {
            "undamped_train_windows": diag_item1_flatness(mod_m2, und_wins, und_bands),
            "val_long_b0": diag_item1_flatness(mod_m2, z_val_b0, val_b0_bands),
        },
        "item2_ledger_lambda_and_m1": {
            "val_long_all_regimes": diag_item2_ledger_and_m1(mod_m2, z_val_dev, val_long.energy_band, true_b=val_long.damping),
        },
        "item3_initial_energy_error": {
            "val_long_b0": diag_item3_initial_energy_error(mod_m2, z_val_b0, val_b0_bands),
        },
        "item4_new_gate_trigger_rate": {
            "val_long_b0": diag_item4_gate_triggers(mod_m2, z_val_b0, val_b0_bands, run_rollout=True),
        },
        "item5_fixed_point_residuals": {
            "val_long_b0": diag_item5_fp_residuals(mod_m2, z_val_b0, val_b0_bands),
        },
    }

    # 2. Evaluate M2 on Val-Long (strictly M2 alone: old initial_qp start, comparing readout_fd4 & readout_old)
    arms = {
        "M2_OldStart_Cons_fd4RO": evaluate_cohorts_substep(
            mod_m2, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            damping_mode_eval="none", n_substeps=args.n_substeps, n_fp_iters=6,
        ),
        "M2_OldStart_OLS2_fd4RO": evaluate_cohorts_substep(
            mod_m2, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            damping_mode_eval="ols2", n_substeps=args.n_substeps, n_fp_iters=6,
        ),
        "M2_OldStart_M1_OLS3_fd4RO": evaluate_cohorts_substep(
            mod_m2, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            damping_mode_eval="ols3", n_substeps=args.n_substeps, n_fp_iters=6,
        ),
        "M2_OldStart_M1_SEGate_fd4RO": evaluate_cohorts_substep(
            mod_m2, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=args.n_substeps, n_fp_iters=6,
        ),
        "M2_OldStart_M1_SEGate_oldRO": evaluate_cohorts_substep(
            mod_m2, readout_old, omega_scale, cohorts, encoded_cohorts, device,
            damping_mode_eval="ols3_se", z_thresh=args.z_thresh, n_substeps=args.n_substeps, n_fp_iters=6,
        ),
    }

    print("\n================ [M2 SUMMARY (seed 0, Val-Long)] ================", flush=True)
    f1 = g0_after_m2["item1_energy_flatness"]["val_long_b0"]["fd4_5pt"]
    print(
        f"G0 Item 1 (fd4_5pt std[K+V]/mean[K], Val-Long b=0): all={f1['all']['p50']:.4f} | "
        + " ".join(f"B{b}={f1[f'band_{b}']['p50']:.4f}" for b in range(4)),
        flush=True,
    )
    m1 = g0_after_m2["item2_ledger_lambda_and_m1"]["val_long_all_regimes"]["fd4_5pt"]
    print(
        f"M1 Ledger (fd4_5pt): lam_p50={m1['lam_by_band']['all']['p50']:.4f} | "
        f"b=0 ols2_p90={m1['by_true_b']['0']['ols2_clamp_p90']:.4f} ols3_p90={m1['by_true_b']['0']['ols3_clamp_p90']:.4f} "
        f"se20_nz={m1['by_true_b']['0']['ols3_se20_nonzero_frac']:.1%} | "
        f"b=1 ols2_med={m1['by_true_b']['1']['ols2_raw_median']:.4f} ols3_med={m1['by_true_b']['1']['ols3_raw_median']:.4f}",
        flush=True,
    )
    for aname, ad in arms.items():
        vl = ad["val_long_384"]
        v160_b0 = vl["horizons"]["160"]["by_damping"]["0"]["angle_mae_rad"]
        v320_b0 = vl["horizons"]["320"]["by_damping"]["0"]["angle_mae_rad"]
        v320_all = vl["horizons"]["320"]["all"]["angle_mae_rad"]
        stops = vl["horizons"]["320"]["all"]["stopped_trajectory_count"]
        er = vl["phase_amp_split_b0"]["late_40step_phys_energy_ratio_median"]
        dg = vl["diagnostics"]
        print(
            f"  {aname:28s} | ValAll320={v320_all:.4f}({stops}) | b0: H160={v160_b0:.4f} H320={v320_b0:.4f} E_rat={er:.3f} "
            f"| b_RMSE={dg['gamma_port_vs_true_b_rmse']:.4f} diss={dg['mean_cum_diss_perp']:.4f} "
            f"resc={dg['nonfinite_substep_rescue_events']}/{dg['nonfinite_hard_freeze_events']}",
            flush=True,
        )

    out_summary = {
        "suite": "M2_Unified_FD4_EnergyFlatness_Seed0_ValLong",
        "args": vars(args) | {"out": str(args.out)},
        "ckpt": str(ckpt_out),
        "deadzone": dz_cal,
        "train_log": train_log,
        "g0_after_m2": g0_after_m2,
        "arms": arms,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = args.out / f"summary_{args.tag}_seed{args.seed}_wflat{args.w_flat:g}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[M2] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

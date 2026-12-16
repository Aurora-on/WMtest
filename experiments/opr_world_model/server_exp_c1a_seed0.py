"""Step 2 (C1a) & Step 3 (C2) Training & Val-Long Verification (Seed 0, Strictly Val-Long).

Follows `OPR下一步诊断与构造_给执行AI_2026-12-09.md`:
  - C1a: Replaces `transverse_half_step` with direct tangent projection `v <- DA(q) v`,
    whiten & norm-rescale (`transverse_jacobian_proj=True`, no gate, no `beta_perp`, `diss_perp===0`),
    keeping deadzone potential `kappa=0.05` unchanged (one change at a time).
    Uses the C1b Jacobian-regularized projector (`w_jac`) and trains 800 steps with identical
    `train_m2_stage2` settings (`n_substeps=2, n_fp_train=3, w_flat=2.0, lr=2e-4`, H=24/32/44).
  - C2: Runs on the finalized Step-2 configuration (`--transverse-mode` either `jacobian_proj`
    or `conserve_e`) with extended rollout horizons `--horizons 24 44 76`.
  - Evaluates strictly on `Val-Long` (unless `--include-test` is explicitly set for the final
    one-shot Test pass), reporting all pass criteria AND idempotence (twice vs once transverse step).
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
)
from opr_models import DenoisingManifoldProjector, centered_velocity_5pt  # noqa: E402
from server_diag_g0_seed0 import compute_projector_jacobian_and_local_dim  # noqa: E402
from server_exp_m2_seed0 import energy_flatness_loss, fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402
from server_verify_l1_layer23_fix import rollout_substep_train  # noqa: E402

L1_DIR = SSD / "opr_wm_20261202/long_runs/l1_dpbench_staged_20k"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_c1_c2_seed0"


@torch.no_grad()
def measure_transverse_idempotence(model: OfficialConvOPR32D, z_seq: torch.Tensor) -> dict[str, float]:
    """Compare applying transverse_half_step TWICE vs ONCE on real encoding states."""
    opr64 = copy.deepcopy(model.opr).double().eval()
    s = float(model.coord_scale)
    qn = (z_seq / s).double()
    B, T, d = qn.shape
    dt_ones = qn.new_ones((B, T - 1, 1))
    vn = centered_velocity_5pt(qn, dt_ones, order=4)
    qf = qn[:, 2:-2].reshape(-1, d)
    vf = vn.reshape(-1, d)
    rng = np.random.default_rng(20261209)
    idx = rng.choice(len(qf), size=min(4096, len(qf)), replace=False)
    qs, vs = qf[idx], vf[idx]
    ws = opr64.v_to_w(qs, vs)

    # Also test off-manifold perturbed velocities (typical rollout state)
    ws_pert = ws + 0.1 * ws.norm(dim=-1, keepdim=True) * F.normalize(torch.randn_like(ws), dim=-1)

    def _diff(q_in: torch.Tensor, w_in: torch.Tensor) -> tuple[float, float, float, float]:
        w1, _ = opr64.transverse_half_step(q_in, w_in)
        w2, _ = opr64.transverse_half_step(q_in, w1)
        dw_rel = ((w2 - w1).norm(dim=-1) / w1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()
        v1 = opr64.w_to_v(q_in, w1)
        v2 = opr64.w_to_v(q_in, w2)
        dv_rel = ((v2 - v1).norm(dim=-1) / v1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()
        return (
            float(np.median(dw_rel)),
            float(np.quantile(dw_rel, 0.90)),
            float(np.median(dv_rel)),
            float(np.quantile(dv_rel, 0.90)),
        )

    w_p50, w_p90, v_p50, v_p90 = _diff(qs, ws)
    wp_p50, wp_p90, vp_p50, vp_p90 = _diff(qs, ws_pert)
    return {
        "real_vel_w_twice_vs_once_p50": w_p50,
        "real_vel_w_twice_vs_once_p90": w_p90,
        "real_vel_v_twice_vs_once_p50": v_p50,
        "real_vel_v_twice_vs_once_p90": v_p90,
        "perturbed_vel_w_twice_vs_once_p50": wp_p50,
        "perturbed_vel_w_twice_vs_once_p90": wp_p90,
        "perturbed_vel_v_twice_vs_once_p50": vp_p50,
        "perturbed_vel_v_twice_vs_once_p90": vp_p90,
    }


@torch.no_grad()
def measure_one_step_and_projector_stats(
    model: OfficialConvOPR32D,
    z_und_seq: torch.Tensor,
    val_b0_pixels: np.ndarray,
    val_b0_bands: np.ndarray,
    device: torch.device,
    n_substeps: int = 2,
    n_fp_iters: int = 6,
) -> dict[str, Any]:
    """Measure 1-step momentum/velocity relative error on Val-Long b=0, real ||r(q)||, and tangential drift ratio |(A(q)-q).v_hat|/||A(q)-q||."""
    model.eval()
    opr64 = copy.deepcopy(model.opr).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    s_coord = float(model.coord_scale)
    d = model.latent_dim

    # 1. Real clean training encoding ||r(q)|| and tangential drift ratio |(A(q)-q) . v_hat| / ||A(q)-q||
    qn_tr = (z_und_seq.to(device).double() / s_coord)
    dt_tr = torch.ones((len(qn_tr), qn_tr.shape[1] - 1, 1), dtype=torch.float64, device=device)
    vn_tr = centered_velocity_5pt(qn_tr, dt_tr, order=4)
    qf_tr = qn_tr[:, 2:-2].reshape(-1, d)
    vf_tr = vn_tr.reshape(-1, d)

    aq_tr = opr64.projector(qf_tr)
    dq_tr = aq_tr - qf_tr  # A(q) - q = -r(q)
    dq_norm = dq_tr.norm(dim=-1)
    v_norm = vf_tr.norm(dim=-1)
    valid_tv = (dq_norm > 1e-12) & (v_norm > 1e-12)
    tan_frac = (
        ((dq_tr[valid_tv] * vf_tr[valid_tv]).sum(dim=-1).abs() / (dq_norm[valid_tv] * v_norm[valid_tv]))
        .cpu()
        .numpy()
    )
    r_tr_np = dq_norm.cpu().numpy()

    # 2. Val-Long b=0 1-step velocity & canonical momentum relative error
    z_b0 = encode_split_pixels(model, val_b0_pixels, device).to(device).double() / s_coord  # (64, 341, 32)
    dt_b0 = torch.ones((len(z_b0), z_b0.shape[1] - 1, 1), dtype=torch.float64, device=device)
    v_b0 = centered_velocity_5pt(z_b0, dt_b0, order=4)  # (64, 337, 32)
    q_b0 = z_b0[:, 2:-2]

    M_st = q_b0.shape[1] - 1  # 336 transitions per trajectory
    q_t = q_b0[:, :-1].reshape(-1, d)
    v_t = v_b0[:, :-1].reshape(-1, d)
    q_tp1 = q_b0[:, 1:].reshape(-1, d)
    v_tp1 = v_b0[:, 1:].reshape(-1, d)

    # Trajectory-level RMS velocity/momentum denominator (avoids 0/0 blowup at turning points) and pointwise denominator
    v_traj_rms = v_b0[:, 1:].norm(dim=-1).pow(2).mean(dim=1, keepdim=True).sqrt().expand(-1, M_st).reshape(-1)
    p_tp1 = opr64.g_inv_mul(q_tp1, v_tp1)
    p_traj_rms = p_tp1.reshape(len(z_b0), M_st, d).norm(dim=-1).pow(2).mean(dim=1, keepdim=True).sqrt().expand(-1, M_st).reshape(-1)

    dt_sub = 1.0 / float(n_substeps)
    zero_ctx = q_t.new_zeros((len(q_t), 1))
    qc, vc = q_t, v_t
    for _ in range(n_substeps):
        qc, vc, _ = opr64.step_qv(qc, vc, u=None, dt=dt_sub, context=zero_ctx, calibrated=False)
    pc = opr64.g_inv_mul(qc, vc)

    dv_err = (vc - v_tp1).norm(dim=-1)
    dp_err = (pc - p_tp1).norm(dim=-1)
    q_err = (qc - q_tp1).norm(dim=-1)

    v_rel_pt = (dv_err / v_tp1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()
    p_rel_pt = (dp_err / p_tp1.norm(dim=-1).clamp_min(1e-12)).cpu().numpy()
    v_rel_rms = (dv_err / v_traj_rms.clamp_min(1e-12)).cpu().numpy()
    p_rel_rms = (dp_err / p_traj_rms.clamp_min(1e-12)).cpu().numpy()
    q_step_len = (q_tp1 - q_t).norm(dim=-1).clamp_min(1e-12)
    q_rel_step = (q_err / q_step_len).cpu().numpy()

    def _qdict(a: np.ndarray) -> dict[str, Any]:
        nf = int((~np.isfinite(a)).sum())
        af = a[np.isfinite(a)]
        if len(af) == 0:
            return {"nonfinite_count": nf, "p10": None, "p50": None, "p90": None, "mean": None}
        return {
            "nonfinite_count": nf,
            "p10": float(np.quantile(af, 0.10)),
            "p50": float(np.quantile(af, 0.50)),
            "p90": float(np.quantile(af, 0.90)),
            "mean": float(np.mean(af)),
        }

    bands_rep = np.repeat(val_b0_bands, M_st)
    by_band_p_rel = {f"band_{b}": _qdict(p_rel_pt[bands_rep == b]) for b in (0, 1, 2, 3)}
    return {
        "real_train_r_norm_normalized": _qdict(r_tr_np),
        "real_train_r_norm_raw_z": _qdict(r_tr_np * s_coord),
        "projector_tangential_drift_ratio_abs_cos": _qdict(tan_frac),
        "val_b0_one_step_canonical_momentum_rel_err_pointwise": _qdict(p_rel_pt),
        "val_b0_one_step_canonical_momentum_rel_err_by_band": by_band_p_rel,
        "val_b0_one_step_canonical_momentum_rel_err_vs_traj_rms": _qdict(p_rel_rms),
        "val_b0_one_step_velocity_rel_err_pointwise": _qdict(v_rel_pt),
        "val_b0_one_step_velocity_rel_err_vs_traj_rms": _qdict(v_rel_rms),
        "val_b0_one_step_position_err_over_step_len": _qdict(q_rel_step),
    }


def train_stage2_c1_c2(
    seed: int,
    z_und_cpu: torch.Tensor,
    model_s1: OfficialConvOPR32D,
    device: torch.device,
    transverse_mode: str,
    w_jac: float,
    horizons: tuple[int, int, int],
    dae_steps: int = 3500,
    harm_steps: int = 800,
    n_substeps: int = 2,
    n_fp_iters: int = 3,
    w_flat: float = 2.0,
    lr: float = 2.0e-4,
    kappa: float = 0.05,
    beta_perp: float = 0.18,
    position_proj: bool = False,
    clean_recon_weight: float = 0.5,
    prefit_projector: tuple[DenoisingManifoldProjector, dict[str, float]] | None = None,
    ckpt_prefix: Path | None = None,
) -> tuple[OfficialConvOPR32D, dict[str, float], list[dict[str, float]]]:
    assert transverse_mode in ("jacobian_proj", "conserve_e", "off")
    model = copy.deepcopy(model_s1).to(device)
    model.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for p in model.projector.parameters():
        p.requires_grad_(False)
    for p in model.history_initializer.parameters():
        p.requires_grad_(False)

    if prefit_projector is not None:
        proj_mod, dz_cal = prefit_projector
        model.opr.projector = copy.deepcopy(proj_mod).to(device).eval()
        for p in model.opr.projector.parameters():
            p.requires_grad_(False)
        print(f"[C1/C2][seed={seed}] Using pre-fitted projector (clean_recon_weight={clean_recon_weight:g}): {dz_cal}", flush=True)
    else:
        dz_cal = fit_deadzone_projector(
            model,
            z_und_cpu,
            device=device,
            seed=seed,
            steps=dae_steps,
            w_jac=w_jac,
            clean_recon_weight=clean_recon_weight,
        )
        print(f"[C1/C2][seed={seed}] Projector fit (w_jac={w_jac:g}, clean_recon_w={clean_recon_weight:g}): {dz_cal}", flush=True)

    model.opr.kappa = 0.0 if position_proj else float(kappa)
    model.opr.n_fp_iters = int(n_fp_iters)
    model.opr.transverse_position_proj = bool(position_proj)
    if transverse_mode == "jacobian_proj":
        model.opr.transverse_enabled = True
        model.opr.transverse_jacobian_proj = True
        model.opr.transverse_conserve_energy = False
        model.opr.beta_perp = 0.0
    elif transverse_mode == "conserve_e":
        model.opr.transverse_enabled = True
        model.opr.transverse_jacobian_proj = False
        model.opr.transverse_conserve_energy = True
        model.opr.beta_perp = float(beta_perp)
    else:
        model.opr.transverse_enabled = False
        model.opr.transverse_jacobian_proj = False
        model.opr.transverse_conserve_energy = False
        model.opr.transverse_position_proj = False
        model.opr.beta_perp = 0.0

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
    v_und_fd4 = centered_velocity_5pt(z_und_dev, dt_ones, order=4)
    qn_und_mid = z_und_dev[:, 2:-2] / model.coord_scale
    vn_und_mid = v_und_fd4 / model.coord_scale
    M_win = HISTORY - 4

    h1, h2, h3 = horizons
    rng = np.random.default_rng(60000 + seed)
    t_h0 = time.time()
    history_log: list[dict[str, float]] = []

    for step in range(1, harm_steps + 1):
        frac = step / float(max(harm_steps, 1))
        H = h1 if frac <= 0.40 else (h2 if frac <= 0.80 else h3)
        n_fwd, n_bwd = 48, 16

        # Forward batch: t0 in [2, T_tot - 3 - H]  (for T_tot=81, H=76 => t0 == 2, exact upper limit!)
        max_t0 = T_tot - 3 - H
        assert max_t0 >= 2, f"H={H} exceeds max usable horizon {T_tot - 5} for T_tot={T_tot}"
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

        q0_all = torch.cat([q0_f, q0_b], dim=0)
        v0_all = torch.cat([v0_f, v0_b], dim=0)
        qp_all, vp_all = rollout_substep_train(model, q0_all, v0_all, horizon=H, n_substeps=n_substeps)
        loss_fwd = F.mse_loss(qp_all[:n_fwd], qt_f) + F.mse_loss(vp_all[:n_fwd], vt_f)
        loss_bwd = F.mse_loss(qp_all[n_fwd:], qt_b) + F.mse_loss(vp_all[n_fwd:], vt_b)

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
                f"[C1/C2][{transverse_mode}] step {step}/{harm_steps} H={H} loss={rec['loss']:.5f} "
                f"(fwd={rec['loss_fwd']:.5f} bwd={rec['loss_bwd']:.5f} flat={rec['loss_flat']:.5f} "
                f"stdH/K={med_flat:.4f}) t={rec['elapsed_sec']:.1f}s",
                flush=True,
            )
        if ckpt_prefix is not None and (step % 400 == 0):
            atomic_save_torch(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "deadzone": dz_cal,
                    "transverse_mode": transverse_mode,
                    "w_jac": w_jac,
                    "horizons": list(horizons),
                },
                ckpt_prefix.with_name(f"{ckpt_prefix.stem}_step{step}.pt"),
            )

    model.eval()
    return model, dz_cal, history_log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--s1-dir", type=Path, default=L1_DIR)
    p.add_argument("--no-metric", action="store_true", help="Disable Riemannian metric G(q) (must match Stage-1 checkpoint).")
    p.add_argument("--position-proj", action="store_true", help="Enable q1 <- A(q1) position projection inside step_qv and set kappa=0.")
    p.add_argument("--kappa", type=float, default=0.05)
    p.add_argument("--clean-recon-weight", type=float, default=0.5)
    p.add_argument("--transverse-mode", type=str, default="jacobian_proj", choices=["jacobian_proj", "conserve_e", "off"])
    p.add_argument("--w-jac", type=float, default=0.003)
    p.add_argument("--horizons", type=int, nargs=3, default=[24, 32, 44])
    p.add_argument("--harm-steps", type=int, default=800)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--ckpt-override", type=Path, default=None)
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    metric_enabled = not bool(args.no_metric)
    eff_kappa = 0.0 if args.position_proj else float(args.kappa)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[C1/C2] Starting tag={args.tag} seed={args.seed} metric_enabled={metric_enabled} "
        f"mode={args.transverse_mode} pos_proj={args.position_proj} kappa={eff_kappa:g} "
        f"w_jac={args.w_jac:g} clean_recon_w={args.clean_recon_weight:g} horizons={args.horizons} "
        f"include_test={args.include_test} on {device}",
        flush=True,
    )

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    cohorts: dict[str, InMemoryEpisodeSampler] = {
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341),
    }
    if args.include_test:
        cohorts["test_a_128"] = InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=341)
        cohorts["test_single_128"] = InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=341)
        cohorts["test_multi_768"] = InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=341)

    ckpt_out = args.ckpt_override if args.ckpt_override is not None else (args.out / f"seed_{args.seed}_{args.tag}.pt")
    stage2_train_wall_sec = 0.0
    if args.eval_only and ckpt_out.exists():
        ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
        mod = OfficialConvOPR32D(
            latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp", metric_enabled=metric_enabled
        )
        mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
        mod.load_state_dict(ck["model"], strict=True)
        mod.opr.kappa = eff_kappa
        mod.opr.n_fp_iters = 6
        mod.opr.transverse_position_proj = bool(args.position_proj)
        if args.transverse_mode == "jacobian_proj":
            mod.opr.transverse_enabled = True
            mod.opr.transverse_jacobian_proj = True
            mod.opr.transverse_conserve_energy = False
            mod.opr.beta_perp = 0.0
        elif args.transverse_mode == "conserve_e":
            mod.opr.transverse_enabled = True
            mod.opr.transverse_jacobian_proj = False
            mod.opr.transverse_conserve_energy = True
            mod.opr.beta_perp = 0.18
        else:
            mod.opr.transverse_enabled = False
            mod.opr.transverse_jacobian_proj = False
            mod.opr.transverse_conserve_energy = False
            mod.opr.beta_perp = 0.0
        mod.to(device).eval()
        dz_cal = ck["deadzone"]
        train_log = []
        z_und = encode_split_pixels(mod, und_tr.pixels, device)
    else:
        s1_ckpt_path = args.s1_dir / f"seed_{args.seed}/stage1_latest.pt"
        ck_s1 = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
        mod_s1 = OfficialConvOPR32D(
            latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp", metric_enabled=metric_enabled
        )
        mod_s1.load_state_dict(ck_s1["model"], strict=True)
        mod_s1.to(device).eval()
        z_und = encode_split_pixels(mod_s1, und_tr.pixels, device)

        t_s2 = time.time()
        mod, dz_cal, train_log = train_stage2_c1_c2(
            seed=args.seed,
            z_und_cpu=z_und,
            model_s1=mod_s1,
            device=device,
            transverse_mode=args.transverse_mode,
            w_jac=args.w_jac,
            horizons=tuple(args.horizons),
            dae_steps=args.dae_steps,
            harm_steps=args.harm_steps,
            w_flat=args.w_flat,
            lr=args.lr,
            kappa=eff_kappa,
            position_proj=args.position_proj,
            clean_recon_weight=args.clean_recon_weight,
            ckpt_prefix=ckpt_out,
        )
        stage2_train_wall_sec = round(time.time() - t_s2, 2)
        atomic_save_torch(
            {
                "model": mod.state_dict(),
                "deadzone": dz_cal,
                "metric_enabled": metric_enabled,
                "transverse_mode": args.transverse_mode,
                "position_proj": bool(args.position_proj),
                "kappa": eff_kappa,
                "w_jac": args.w_jac,
                "clean_recon_weight": args.clean_recon_weight,
                "horizons": list(args.horizons),
            },
            ckpt_out,
        )

    readout_fd4 = fit_readout_fd4_from_encoded(z_und, und_tr.states)
    encoded_cohorts = {
        cname: encode_split_pixels(mod, samp.pixels[:, :HISTORY], device)
        for cname, samp in cohorts.items()
    }

    # Projector rank + idempotence + 1-step momentum relative error + tangential drift stats
    qn_und = (z_und / mod.coord_scale).to(device)
    proj_rank = compute_projector_jacobian_and_local_dim(mod.opr.projector, qn_und[:, 2:-2].reshape(-1, 32))
    idemp = measure_transverse_idempotence(mod, z_und.to(device))
    val_samp = cohorts["val_long_384"]
    b0_val_mask = val_samp.damping == 0.0
    one_step_and_proj = measure_one_step_and_projector_stats(
        mod, z_und, val_samp.pixels[b0_val_mask], val_samp.energy_band[b0_val_mask], device, n_substeps=2, n_fp_iters=6
    )

    import json as _json
    s1_prog_path = args.s1_dir / f"seed_{args.seed}/progress.json"
    stage1_wall_sec = None
    if s1_prog_path.exists():
        try:
            stage1_wall_sec = float(_json.loads(s1_prog_path.read_text()).get("elapsed_sec"))
        except Exception:
            stage1_wall_sec = None

    eval_configs = [
        ("CentF18_Cons",  "centered_f18",      "none"),
        ("CentF18_SE20",  "centered_f18",      "ols3_se"),
        ("CentKFit_SE20", "centered_f18_kfit", "ols3_se"),
    ]
    arms: dict[str, Any] = {}
    print(f"\n================ [{args.tag} SUMMARY (seed {args.seed})] ================", flush=True)
    print(
        f"  Projector: eff_rank_p50={proj_rank['jacobian_eff_rank_gt05']['p50']:.1f} "
        f"trace_p50={proj_rank['jacobian_trace']['p50']:.2f} local_dim={proj_rank['local_pca_dim']['p50']:.1f} "
        f"| tan_drift_p50={one_step_and_proj['projector_tangential_drift_ratio_abs_cos']['p50']:.4f} "
        f"| 1-step mom rel p50={one_step_and_proj['val_b0_one_step_canonical_momentum_rel_err_pointwise']['p50']:.4f} "
        f"(vs RMS={one_step_and_proj['val_b0_one_step_canonical_momentum_rel_err_vs_traj_rms']['p50']:.4f})",
        flush=True,
    )
    for ename, sm, dm in eval_configs:
        res = evaluate_m34_arm(
            mod, readout_fd4, omega_scale, cohorts, encoded_cohorts, device,
            start_mode=sm, damping_mode_eval=dm, z_thresh=2.0,
            n_substeps=2, n_fp_iters=6, transverse_mode=args.transverse_mode,
            transverse_position_proj=args.position_proj,
            kappa_override=eff_kappa,
        )
        arms[ename] = res
        vl = res["val_long_384"]
        h320_all = vl["horizons"]["320"]["all"]
        h320_b0 = vl["horizons"]["320"]["by_damping"]["0"]
        ps = vl["phase_amp_split_b0"]
        dg = vl["diagnostics"]
        z3_40 = ps["z3_phase_lag_analysis_pm40"]
        print(
            f"  {ename:14s} | ValAll320={h320_all['angle_mae_rad']}({h320_all['stopped_trajectory_count']}) "
            f"| b0_320={h320_b0['angle_mae_rad']}({h320_b0['stopped_trajectory_count']}) "
            f"lateRaw={ps['late_80step_raw_angle_mae']} lateAligned={ps['late_80step_phase_aligned_angle_mae']} "
            f"E_rat={ps['late_40step_phys_energy_ratio_median']} | b_RMSE={dg['gamma_port_vs_true_b_rmse']:.4f} "
            f"r_med(norm/raw)={dg['b0_rollout_r_norm_normalized_median']:.4f}/{dg['b0_rollout_r_norm_raw_z_median']:.4f} "
            f"lag>=8(pm40)={z3_40['n_traj_abs_lag_ge_8']}/64 nonfinite={dg['nonfinite_trajectory_count']}/{dg['nonfinite_step_events']}",
            flush=True,
        )
        if args.include_test:
            a320 = res["test_a_128"]["horizons"]["320"]["all"]
            s320 = res["test_single_128"]["horizons"]["320"]["all"]
            m320 = res["test_multi_768"]["horizons"]["320"]["all"]
            print(
                f"    -> TEST: A={a320['angle_mae_rad']}({a320['stopped_trajectory_count']}) "
                f"| Single={s320['angle_mae_rad']}({s320['stopped_trajectory_count']}) "
                f"| Multi={m320['angle_mae_rad']}({m320['stopped_trajectory_count']}) "
                f"[b_RMSE={res['test_multi_768']['diagnostics']['gamma_port_vs_true_b_rmse']:.4f}]",
                flush=True,
            )

    out_summary = {
        "suite": f"Step2_Step3_{args.tag}",
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "metric_enabled": metric_enabled,
        "position_proj": bool(args.position_proj),
        "effective_kappa": eff_kappa,
        "ckpt": str(ckpt_out),
        "stage1_wall_sec": stage1_wall_sec,
        "stage2_train_wall_sec": stage2_train_wall_sec,
        "deadzone": dz_cal,
        "projector_rank": proj_rank,
        "transverse_idempotence": idemp,
        "one_step_and_projector_stats": one_step_and_proj,
        "train_log": train_log,
        "arms": arms,
        "wall_sec": round(time.time() - t0, 2),
    }
    suffix = "_with_test" if args.include_test else ""
    out_path = args.out / f"summary_{args.tag}_seed{args.seed}{suffix}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[C1/C2] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

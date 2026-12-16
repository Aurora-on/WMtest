"""Long-Training GPU Suite L1: 20,000-Step End-to-End 32D OPR-WM (3 Seeds, Official Protocol).

Matches `official_comparison_launch_20261108T092500Z` protocol across seeds {0, 1, 2}:
  - Stage 1 (20,000 GPU steps on `undamped.h5` train):
      Batch size 32, curriculum [(1000,4), (4000,8), (10000,16), (20000,32)],
      pinned ConvEncoder(192) + Projector(2048->32) + Joint SIGReg(0.25) + 32D OPRPredictor.
  - Stage 2 (Zero physical/damping labels):
      Self-supervised Deadzone DenoisingManifoldProjector + 1,500-step latent harmonization
      + optional 2-scalar affine port calibration on `seen.h5` train.
  - Evaluates `OPR_20k_Conservative`, `OPR_20k_ZeroShot`, `OPR_20k_Calibrated` across
    `Test-A (128)`, `Test-Single (128)`, `Test-Multi (768)`, and `Val-Long (384)` (320 steps = 32s).
  - Resumable every `checkpoint_every` steps with atomic checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from long_opr_backbone import (
    HISTORY,
    SEEN_H5,
    SINGLE_H5,
    TARGET_TAIL,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    encode_split_pixels,
    evaluate_four_cohorts,
    fit_deadzone_projector,
    fit_readout_from_sampler,
    lr_factor,
    p_interp_series,
    seed_all,
    sha256_file,
)
from opr_models import centered_velocity_5pt, estimate_riemannian_history_damping


def horizon_for_step(step: int, total_steps: int) -> int:
    if total_steps < 100:
        return 4 if step <= total_steps // 2 else 8
    if step <= 1000:
        return 4
    if step <= 4000:
        return 8
    if step <= 10000:
        return 16
    return 32


def run_one_seed(
    seed: int,
    steps: int,
    dae_steps: int,
    harm_steps: int,
    cal_steps: int,
    ckpt_every: int,
    und_tr: InMemoryEpisodeSampler,
    seen_tr: InMemoryEpisodeSampler | None,
    cohorts: dict[str, InMemoryEpisodeSampler],
    out_dir: Path,
    device: torch.device,
    metric_enabled: bool = True,
    w_jac: float = 0.003,
    stage1_only: bool = False,
) -> dict:
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    summary_path = seed_dir / ("stage1_summary.json" if stage1_only else "summary.json")
    if summary_path.exists():
        print(f"[L1][seed={seed}] already completed ({summary_path}), skipping.", flush=True)
        return json.loads(summary_path.read_text())

    t0 = time.time()
    seed_all(seed)
    model = OfficialConvOPR32D(
        latent_dim=32,
        v_hidden=512,
        m_hidden=256,
        rank=8,
        damping_mode="scalar_exp",
        metric_enabled=metric_enabled,
    ).to(device)

    enc_params = (
        list(model.encoder.parameters())
        + list(model.projector.parameters())
        + list(model.history_initializer.parameters())
    )
    opr_params = [p for p in model.opr.parameters() if p.requires_grad]
    base_lrs = [5e-5, 1.8e-4]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": base_lrs[0]},
            {"params": opr_params, "lr": base_lrs[1]},
        ],
        weight_decay=1e-4,
    )

    ckpt_path = seed_dir / "stage1_latest.pt"
    start_step = 1
    rng = np.random.default_rng(10000 + seed)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng_state"]
        start_step = int(ck["step"]) + 1
        print(f"[L1][seed={seed}] resumed Stage 1 from step {start_step - 1}/{steps}", flush=True)

    model.train()
    model.opr.kappa = 0.0
    model.opr.transverse_jacobian_proj = False
    model.opr.n_fp_iters = 2

    for step in range(start_step, steps + 1):
        H = horizon_for_step(step, steps)
        mult = lr_factor(step, steps, warmup_steps=min(500, max(1, steps // 10)), min_ratio=0.1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        px = und_tr.sample_batch(rng, batch_size=32, total_frames=HISTORY + H + TARGET_TAIL, device=device)
        z_hist = model.encode_pixels(px[:, :HISTORY])
        z_fut = model.encode_pixels(px[:, HISTORY:])
        z = torch.cat([z_hist, z_fut], dim=1)
        p_ref = p_interp_series(z, 1.0)
        q0, p0 = model.initial_qp(z_hist)
        q_pred, p_pred = model.rollout_from_qp(q0, p0, horizon=H)

        pos_loss = F.mse_loss(q_pred, z[:, HISTORY : HISTORY + H])
        mom_loss = F.mse_loss(p_pred, p_ref[:, HISTORY : HISTORY + H])
        phase = torch.cat([z[:, 2:-2], p_ref[:, 2:-2]], dim=-1)
        reg_loss = model.sigreg(phase.transpose(0, 1))
        loss = pos_loss + mom_loss + 0.25 * reg_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"[L1][seed={seed}] Nonfinite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(250, steps)) == 0 or step == steps:
            print(
                f"[L1][seed={seed}] step {step}/{steps} H={H} loss={loss.item():.5f} "
                f"(q={pos_loss.item():.5f} p={mom_loss.item():.5f} sig={reg_loss.item():.4f}) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
        if step % ckpt_every == 0 or step == steps:
            atomic_save_torch(
                {
                    "step": step,
                    "metric_enabled": bool(metric_enabled),
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "rng_state": rng.bit_generator.state,
                },
                ckpt_path,
            )
            atomic_save_json(
                {
                    "seed": seed,
                    "stage": "stage1",
                    "metric_enabled": bool(metric_enabled),
                    "step": step,
                    "total_steps": steps,
                    "loss": float(loss.item()),
                    "pos_loss": float(pos_loss.item()),
                    "mom_loss": float(mom_loss.item()),
                    "sig_loss": float(reg_loss.item()),
                    "elapsed_sec": round(time.time() - t0, 1),
                },
                seed_dir / "progress.json",
            )

    stage1_wall_sec = round(time.time() - t0, 2)
    if stage1_only:
        s1_res = {
            "seed": seed,
            "stage": "stage1_only",
            "metric_enabled": bool(metric_enabled),
            "steps": steps,
            "ckpt": str(ckpt_path),
            "stage1_wall_sec": stage1_wall_sec,
        }
        atomic_save_json(s1_res, summary_path)
        print(f"[L1][seed={seed}] Stage-1 ({steps} steps, metric_enabled={metric_enabled}) completed in {stage1_wall_sec:.1f}s -> {ckpt_path}", flush=True)
        return s1_res

    # Stage 2: Freeze visual frontend, fit Jacobian-projected Transverse Projector, harmonize OPR, calibrate 2-scalar port
    model.eval()
    for p in enc_params:
        p.requires_grad_(False)
    z_und = encode_split_pixels(model, und_tr.pixels, device)  # (384, 81, 32)
    dz_cal = fit_deadzone_projector(model, z_und, device=device, seed=seed, steps=dae_steps, w_jac=w_jac)
    print(f"[L1][seed={seed}] calibrated Projector (w_jac={w_jac:g}): {dz_cal}", flush=True)

    model.opr.kappa = 0.05
    model.opr.transverse_jacobian_proj = True
    model.opr.n_fp_iters = 3
    opt_h = torch.optim.AdamW([p for p in model.opr.parameters() if p.requires_grad], lr=8e-5, weight_decay=1e-4)
    sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=max(1, harm_steps), eta_min=1e-5)
    z_und_dev = z_und.to(device)
    p_und_sg = p_interp_series(z_und_dev, 1.0)
    for _ in range(harm_steps):
        H = 24
        tot = HISTORY + H + TARGET_TAIL
        ep_i = rng.integers(0, len(z_und_dev), size=64)
        s_i = rng.integers(0, z_und_dev.shape[1] - tot + 1, size=64)
        zw = torch.stack([z_und_dev[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        pw = torch.stack([p_und_sg[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        with torch.no_grad():
            q0, p0 = model.initial_qp(zw[:, :HISTORY])
        qp, pp = model.rollout_from_qp(q0, p0, horizon=H)
        lh = F.mse_loss(qp, zw[:, HISTORY : HISTORY + H]) + F.mse_loss(pp, pw[:, HISTORY : HISTORY + H])
        opt_h.zero_grad(set_to_none=True); lh.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.opr.parameters() if p.requires_grad], 0.5)
        opt_h.step(); sch_h.step()

    # Unlabeled 2-scalar affine port calibration on seen.h5 train
    for p in model.parameters():
        p.requires_grad_(False)
    model.opr.gamma_scale.requires_grad_(True)
    model.opr.gamma_bias.requires_grad_(True)
    opt_c = torch.optim.Adam([model.opr.gamma_scale, model.opr.gamma_bias], lr=5e-3)
    z_seen_dev = encode_split_pixels(model, seen_tr.pixels, device).to(device)
    p_seen_sg = p_interp_series(z_seen_dev, 1.0)
    for _ in range(cal_steps):
        H = 20
        tot = HISTORY + H + TARGET_TAIL
        ep_i = rng.integers(0, len(z_seen_dev), size=64)
        s_i = rng.integers(0, z_seen_dev.shape[1] - tot + 1, size=64)
        zw = torch.stack([z_seen_dev[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        pw = torch.stack([p_seen_sg[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        with torch.no_grad():
            q0, p0 = model.initial_qp(zw[:, :HISTORY])
            gam_f = model.estimate_gamma_frame(zw[:, :HISTORY], deriv_order=4)
        qp, pp = model.rollout_from_qp(q0, p0, horizon=H, gam_frame=gam_f, calibrated=True)
        lc = F.mse_loss(qp, zw[:, HISTORY : HISTORY + H]) + F.mse_loss(pp, pw[:, HISTORY : HISTORY + H])
        opt_c.zero_grad(set_to_none=True); lc.backward(); opt_c.step()

    cal_info = {"a": float(model.opr.gamma_scale.item()), "c0_sec": float(model.opr.gamma_bias.item() / 0.1)}
    atomic_save_torch({"model": model.state_dict(), "deadzone": dz_cal, "port_2scalar": cal_info}, seed_dir / "final_model.pt")

    # Fit matched K0 Readout on undamped.h5 train (strictly conservative Stage-A readout) & evaluate!
    omega_scale = float(np.std(und_tr.states[..., 1]))
    readout_a = fit_readout_from_sampler(model, und_tr, device)
    arms = {
        "OPR_20k_Conservative": evaluate_four_cohorts(model, readout_a, omega_scale, cohorts, device, use_damping=False, calibrated=False),
        "OPR_20k_ZeroShot": evaluate_four_cohorts(model, readout_a, omega_scale, cohorts, device, use_damping=True, calibrated=False),
        "OPR_20k_Calibrated": evaluate_four_cohorts(model, readout_a, omega_scale, cohorts, device, use_damping=True, calibrated=True),
    }
    for aname, ares in arms.items():
        hk = sorted(ares["test_a_128"]["horizons"].keys(), key=int)[-1]
        a_m = ares["test_a_128"]["horizons"][hk]["all"]
        s_m = ares["test_single_128"]["horizons"][hk]["all"]
        m_m = ares["test_multi_768"]["horizons"][hk]["all"]
        print(
            f"[L1][seed={seed}][H={hk}] {aname:22s} | A={a_m['angle_mae_rad']:.4f}({a_m['stopped_trajectory_count']}/128) "
            f"| Single={s_m['angle_mae_rad']:.4f}({s_m['stopped_trajectory_count']}/128) "
            f"| Multi={m_m['angle_mae_rad']:.4f}({m_m['stopped_trajectory_count']}/768)",
            flush=True,
        )

    res = {
        "seed": seed,
        "steps": steps,
        "deadzone": dz_cal,
        "port_2scalar": cal_info,
        "wall_sec": round(time.time() - t0, 2),
        "arms": arms,
    }
    atomic_save_json(res, summary_path)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--harm-steps", type=int, default=1500)
    p.add_argument("--cal-steps", type=int, default=600)
    p.add_argument("--w-jac", type=float, default=0.003)
    p.add_argument("--no-metric", action="store_true", help="Disable Riemannian metric G(q) (constant diagonal log_s_diag + separable symplectic step).")
    p.add_argument("--stage1-only", action="store_true", help="Run Stage 1 (encoder + conservative core) only, without Stage 2 or Test-* evaluation.")
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--max-eval-frames", type=int, default=341)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    metric_enabled = not bool(args.no_metric)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[L1] Starting on device={device}, seeds={args.seeds}, steps={args.steps}, "
        f"metric_enabled={metric_enabled}, stage1_only={args.stage1_only}",
        flush=True,
    )
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    if args.stage1_only:
        seen_tr = None
        cohorts = {}
    else:
        seen_tr = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81)
        cohorts = {
            "test_a_128": InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=args.max_eval_frames),
            "test_single_128": InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=args.max_eval_frames),
            "test_multi_768": InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=args.max_eval_frames),
            "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=args.max_eval_frames),
        }

    per_seed = {}
    for s in args.seeds:
        per_seed[f"seed_{s}"] = run_one_seed(
            seed=s,
            steps=args.steps,
            dae_steps=args.dae_steps,
            harm_steps=args.harm_steps,
            cal_steps=args.cal_steps,
            ckpt_every=args.checkpoint_every,
            und_tr=und_tr,
            seen_tr=seen_tr,
            cohorts=cohorts,
            out_dir=args.out,
            device=device,
            metric_enabled=metric_enabled,
            w_jac=args.w_jac,
            stage1_only=args.stage1_only,
        )

    atomic_save_json(
        {
            "suite": "L1_dpbench_staged_20k_32d",
            "metric_enabled": metric_enabled,
            "stage1_only": bool(args.stage1_only),
            "dataset_sha256": {
                "undamped": sha256_file(UNDAMPED_H5),
                "val_long": sha256_file(VAL_LONG_H5),
            }
            if args.stage1_only
            else {
                "undamped": sha256_file(UNDAMPED_H5),
                "single": sha256_file(SINGLE_H5),
                "seen": sha256_file(SEEN_H5),
                "val_long": sha256_file(VAL_LONG_H5),
            },
            "seeds": args.seeds,
            "steps": args.steps,
            "per_seed": per_seed,
        },
        args.out / ("stage1_master_summary.json" if args.stage1_only else "master_summary.json"),
    )
    print(f"[L1] Completed all seeds -> {args.out / 'master_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

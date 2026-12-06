"""Long-Training GPU Suite L2: 20,000-Step End-to-End Tier-2 Parity-Decoupled 32D OPR-WM.

Resolves the 1,800-step encoder convergence variance observed in S-D2 by training
full-capacity 32D OfficialConvOPR32D (`ConvEncoder(192) + Projector(2048->32) + Joint SIGReg`)
for 20,000 GPU steps WITHOUT any conservative pretraining across 3 seeds {0, 1, 2} on:
  1. `puredamped_only`: 100% b > 0 training (`b in {0.05, 0.1, 0.2, 0.5, 1.0}`, ZERO `b=0` videos!),
     testing zero-shot generalization to unseen conservative `Test-A (b=0)` and `Test-Multi (768)`.
  2. `unstaged_all6`: Direct single-stage 6-regime mixed training on `seen.h5`.
Also includes a matched 20,000-step `FreeMLP_32D` baseline on `puredamped_only` (`seed=0`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from long_opr_backbone import (
    HISTORY,
    SEEN_H5,
    SINGLE_H5,
    TARGET_TAIL,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    MatchedK0Readout,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    build_comparison_model,
    encode_split_pixels,
    evaluate_four_cohorts,
    fit_deadzone_projector,
    fit_readout_from_sampler,
    lr_factor,
    p_interp_series,
    seed_all,
    sha256_file,
)
from opr_models import estimate_riemannian_history_damping
from server_dpbench_suite import physical_and_motion_metrics


def parity_horizon(step: int, total_steps: int) -> int:
    if total_steps < 100:
        return 4 if step <= total_steps // 2 else 8
    if step <= 1500:
        return 4
    if step <= 5000:
        return 8
    if step <= 12000:
        return 12
    return 16


class OfficialConvFreeMLP32D(nn.Module):
    """Matched 20,000-step 32D FreeMLP baseline sharing the exact visual frontend & SIGReg."""

    def __init__(self, latent_dim: int = 32, embed_dim: int = 192, proj_hidden: int = 2048):
        super().__init__()
        base_lehami = build_comparison_model({"kind": "lehami"}, device="cpu")
        self.latent_dim = latent_dim
        self.encoder = base_lehami.model.encoder
        self.projector = base_lehami.model.projector
        self.sigreg = base_lehami.sigreg
        self.history_initializer = base_lehami.history_initializer
        self.ctx_net = nn.Sequential(nn.Linear(HISTORY * latent_dim, 256), nn.SiLU(), nn.Linear(256, 32))
        self.step_mlp = nn.Sequential(
            nn.Linear(2 * latent_dim + 32, 512), nn.SiLU(),
            nn.Linear(512, 512), nn.SiLU(),
            nn.Linear(512, 2 * latent_dim),
        )

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        B, T = pixels.shape[:2]
        normed = pixels.float().mul(2.0).sub(1.0)
        if self.training:
            return torch.stack([self.projector(self.encoder(normed[:, i])) for i in range(T)], dim=1)
        return self.projector(self.encoder(normed.reshape(B * T, 3, 64, 64))).reshape(B, T, self.latent_dim)

    def initial_qp(self, z_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from lehami.derivative import p_causal_last
        B = z_history.shape[0]
        acts = z_history.new_zeros((B, HISTORY - 1, 1))
        corr = self.history_initializer(torch.cat([z_history.flatten(1), acts.flatten(1)], dim=-1))
        return z_history[:, -1], p_causal_last(z_history[:, -4:], 1.0) + corr

    def rollout_from_hist(self, z_history: torch.Tensor, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
        q, p = self.initial_qp(z_history)
        ctx = self.ctx_net(z_history.flatten(1))
        qs, ps = [], []
        for _ in range(horizon):
            delta = self.step_mlp(torch.cat([q, p, ctx], dim=-1))
            q = q + delta[:, : self.latent_dim]
            p = p + delta[:, self.latent_dim :]
            qs.append(q); ps.append(p)
        return torch.stack(qs, 1), torch.stack(ps, 1)


def train_parity_opr_run(
    route: str,
    seed: int,
    steps: int,
    dae_steps: int,
    cal_steps: int,
    ckpt_every: int,
    train_sampler: InMemoryEpisodeSampler,
    cohorts: dict[str, InMemoryEpisodeSampler],
    omega_scale: float,
    out_dir: Path,
    device: torch.device,
) -> dict:
    run_dir = out_dir / f"{route}_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"[L2][{route}][seed={seed}] already completed, skipping.", flush=True)
        return json.loads(summary_path.read_text())

    t0 = time.time()
    seed_all(seed)
    model = OfficialConvOPR32D(
        latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp"
    ).to(device)

    enc_params = (
        list(model.encoder.parameters())
        + list(model.projector.parameters())
        + list(model.history_initializer.parameters())
    )
    opr_params = [p for p in model.opr.parameters() if p.requires_grad]
    base_lrs = [5e-5, 1.8e-4]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": base_lrs[0]}, {"params": opr_params, "lr": base_lrs[1]}],
        weight_decay=1e-4,
    )

    ckpt_path = run_dir / "parity_latest.pt"
    start_step = 1
    rng = np.random.default_rng(20000 + seed + (100 if route == "unstaged_all6" else 0))
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng_state"]
        start_step = int(ck["step"]) + 1
        print(f"[L2][{route}][seed={seed}] resumed from step {start_step - 1}/{steps}", flush=True)

    model.train()
    model.opr.kappa = 0.0
    model.opr.beta_perp = 0.0
    model.opr.n_fp_iters = 2
    s_coord = model.coord_scale

    for step in range(start_step, steps + 1):
        H = parity_horizon(step, steps)
        H_bwd = min(H, 14)  # anchor at frame 20 => backward targets 19..6 lie strictly inside SG valid [2, 20+H]!
        mult = lr_factor(step, steps, warmup_steps=min(500, max(1, steps // 10)), min_ratio=0.1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        px = train_sampler.sample_batch(rng, batch_size=32, total_frames=HISTORY + H + TARGET_TAIL, device=device)
        z_hist = model.encode_pixels(px[:, :HISTORY])
        z_fut = model.encode_pixels(px[:, HISTORY:])
        z = torch.cat([z_hist, z_fut], dim=1)
        p_ref = p_interp_series(z, 1.0)

        # Estimate history damping rate gamma_frame >= 0 (detach during initial warmup for stability)
        if step <= min(1000, steps // 4):
            with torch.no_grad():
                gam_frame = model.estimate_gamma_frame(z_hist.detach(), deriv_order=4).clamp(0.0, 0.25)
        else:
            gam_frame = model.estimate_gamma_frame(z_hist, deriv_order=4).clamp(0.0, 0.25)

        # 1. Forward damped trajectory from anchor t = HISTORY - 1 (frame 20)
        q0, p0 = model.initial_qp(z_hist)
        q_fwd, p_fwd = model.rollout_from_qp(q0, p0, horizon=H, gam_frame=gam_frame, calibrated=False)
        loss_fwd = (
            F.mse_loss(q_fwd, z[:, HISTORY : HISTORY + H])
            + F.mse_loss(p_fwd, p_ref[:, HISTORY : HISTORY + H])
        )

        # 2. Time-reversed anti-damped parity trajectory from anchor t = HISTORY - 1 (frame 20 -> 20 - H_bwd)
        # Under t -> -t: q_rev(k) = q(20 - k), v_rev(k) = -v(20 - k), and energy GROWS at +gamma_frame!
        qc_b, vc_b = z[:, HISTORY - 1] / s_coord, -p_ref[:, HISTORY - 1] / s_coord
        anti_decay = torch.exp(+0.5 * gam_frame)  # +1/2 * h * gamma_frame anti-damping half-step
        qb_list, pb_list = [], []
        for _ in range(H_bwd):
            w = model.opr.v_to_w(qc_b, vc_b) * anti_decay
            pb_in = model.opr.w_to_p(qc_b, w)
            qc_b, pb_out, st1 = model.opr.step_conservative_qp(
                qc_b, pb_in, qc_b.new_zeros((len(qc_b), 1)), qc_b.new_ones((len(qc_b), 1))
            )
            w1 = (model.opr.metric.lt_mul_cached(st1, pb_out) if st1 is not None else model.opr.p_to_w(qc_b, pb_out)) * anti_decay
            vc_b = model.opr.metric.l_mul_cached(st1, w1) if st1 is not None else model.opr.w_to_v(qc_b, w1)
            qb_list.append(qc_b * s_coord)
            pb_list.append(-vc_b * s_coord)

        idx_bwd = [HISTORY - 1 - k for k in range(1, H_bwd + 1)]
        loss_bwd = (
            F.mse_loss(torch.stack(qb_list, dim=1), z[:, idx_bwd])
            + F.mse_loss(torch.stack(pb_list, dim=1), p_ref[:, idx_bwd])
        )

        phase = torch.cat([z[:, 2:-2], p_ref[:, 2:-2]], dim=-1)
        reg_loss = model.sigreg(phase.transpose(0, 1))
        loss = loss_fwd + 0.5 * loss_bwd + 0.25 * reg_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"[L2][{route}][seed={seed}] Nonfinite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(250, steps)) == 0 or step == steps:
            print(
                f"[L2][{route}][seed={seed}] step {step}/{steps} H={H} loss={loss.item():.5f} "
                f"(fwd={loss_fwd.item():.5f} bwd={loss_bwd.item():.5f} gam_mean={gam_frame.mean().item()*10:.3f}) "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
        if step % ckpt_every == 0 or step == steps:
            atomic_save_torch(
                {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "rng_state": rng.bit_generator.state},
                ckpt_path,
            )
            atomic_save_json(
                {"route": route, "seed": seed, "step": step, "total_steps": steps, "loss": float(loss.item()), "elapsed_sec": round(time.time() - t0, 1)},
                run_dir / "progress.json",
            )

    # Fit Deadzone Projector & 2-scalar affine port calibration strictly on train_sampler!
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    z_tr = encode_split_pixels(model, train_sampler.pixels, device)
    dz_cal = fit_deadzone_projector(model, z_tr, device=device, seed=seed, steps=dae_steps)
    model.opr.kappa = 0.05
    model.opr.beta_perp = 0.18
    model.opr.n_fp_iters = 3

    model.opr.gamma_scale.requires_grad_(True)
    model.opr.gamma_bias.requires_grad_(True)
    opt_c = torch.optim.Adam([model.opr.gamma_scale, model.opr.gamma_bias], lr=5e-3)
    z_tr_dev = z_tr.to(device)
    p_tr_sg = p_interp_series(z_tr_dev, 1.0)
    for _ in range(cal_steps):
        H = 18
        tot = HISTORY + H + TARGET_TAIL
        ep_i = rng.integers(0, len(z_tr_dev), size=64)
        s_i = rng.integers(0, z_tr_dev.shape[1] - tot + 1, size=64)
        zw = torch.stack([z_tr_dev[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        pw = torch.stack([p_tr_sg[i, s : s + tot] for i, s in zip(ep_i, s_i)], dim=0)
        with torch.no_grad():
            q0, p0 = model.initial_qp(zw[:, :HISTORY])
            gam_f = model.estimate_gamma_frame(zw[:, :HISTORY], deriv_order=4)
        qp, pp = model.rollout_from_qp(q0, p0, horizon=H, gam_frame=gam_f, calibrated=True)
        lc = F.mse_loss(qp, zw[:, HISTORY : HISTORY + H]) + F.mse_loss(pp, pw[:, HISTORY : HISTORY + H])
        opt_c.zero_grad(set_to_none=True); lc.backward(); opt_c.step()

    cal_info = {"a": float(model.opr.gamma_scale.item()), "c0_sec": float(model.opr.gamma_bias.item() / 0.1)}
    atomic_save_torch({"model": model.state_dict(), "deadzone": dz_cal, "port_2scalar": cal_info}, run_dir / "final_model.pt")

    readout = fit_readout_from_sampler(model, train_sampler, device)
    arms = {
        "OPR_Parity_20k_ZeroShot": evaluate_four_cohorts(model, readout, omega_scale, cohorts, device, use_damping=True, calibrated=False),
        "OPR_Parity_20k_Calibrated": evaluate_four_cohorts(model, readout, omega_scale, cohorts, device, use_damping=True, calibrated=True),
    }
    for aname, ares in arms.items():
        hk = sorted(ares["test_a_128"]["horizons"].keys(), key=int)[-1]
        a_m = ares["test_a_128"]["horizons"][hk]["all"]
        m_m = ares["test_multi_768"]["horizons"][hk]["all"]
        print(
            f"[L2][{route}][seed={seed}][H={hk}] {aname:26s} | Unseen/Test-A={a_m['angle_mae_rad']:.4f}({a_m['stopped_trajectory_count']}/128) "
            f"| Multi={m_m['angle_mae_rad']:.4f}({m_m['stopped_trajectory_count']}/768)",
            flush=True,
        )

    res = {
        "route": route,
        "seed": seed,
        "steps": steps,
        "deadzone": dz_cal,
        "port_2scalar": cal_info,
        "wall_sec": round(time.time() - t0, 2),
        "arms": arms,
    }
    atomic_save_json(res, summary_path)
    return res


def train_freemlp_puredamped_control(
    seed: int,
    steps: int,
    ckpt_every: int,
    train_sampler: InMemoryEpisodeSampler,
    cohorts: dict[str, InMemoryEpisodeSampler],
    omega_scale: float,
    out_dir: Path,
    device: torch.device,
) -> dict:
    run_dir = out_dir / f"puredamped_freemlp_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())

    t0 = time.time()
    seed_all(seed + 500)
    model = OfficialConvFreeMLP32D(latent_dim=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=1e-4)
    ckpt_path = run_dir / "freemlp_latest.pt"
    start_step = 1
    rng = np.random.default_rng(25000 + seed)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng_state"]; start_step = int(ck["step"]) + 1

    model.train()
    for step in range(start_step, steps + 1):
        H = parity_horizon(step, steps)
        mult = lr_factor(step, steps, warmup_steps=min(500, max(1, steps // 10)), min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = 8e-5 * mult
        px = train_sampler.sample_batch(rng, batch_size=32, total_frames=HISTORY + H + TARGET_TAIL, device=device)
        z_hist = model.encode_pixels(px[:, :HISTORY])
        z_fut = model.encode_pixels(px[:, HISTORY:])
        z = torch.cat([z_hist, z_fut], dim=1)
        p_ref = p_interp_series(z, 1.0)
        qf, pf = model.rollout_from_hist(z_hist, H)
        phase = torch.cat([z[:, 2:-2], p_ref[:, 2:-2]], dim=-1)
        loss = F.mse_loss(qf, z[:, HISTORY : HISTORY + H]) + F.mse_loss(pf, p_ref[:, HISTORY : HISTORY + H]) + 0.25 * model.sigreg(phase.transpose(0, 1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % ckpt_every == 0 or step == steps:
            atomic_save_torch({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "rng_state": rng.bit_generator.state}, ckpt_path)

    model.eval()
    with torch.no_grad():
        z_tr = encode_split_pixels(model, train_sampler.pixels, device)
        feats, sts = [], []
        for a in (20, 35, 50, 65, 80):
            if a >= z_tr.shape[1]:
                continue
            q0, p0 = model.initial_qp(z_tr[:, a - HISTORY + 1 : a + 1].to(device))
            feats.append(torch.cat([q0, p0], -1).cpu().numpy())
            sts.append(train_sampler.states[:, a])
        readout = MatchedK0Readout(np.stack(feats, 1), np.stack(sts, 1))
        eval_out = {}
        for cname, samp in cohorts.items():
            zf = encode_split_pixels(model, samp.pixels, device)
            zh = zf[:, :HISTORY].to(device)
            H_max = min(320, samp.states.shape[1] - HISTORY)
            q0, p0 = model.initial_qp(zh)
            qs, ps = model.rollout_from_hist(zh, H_max)
            fn = torch.cat([torch.cat([q0, p0], -1).unsqueeze(1), torch.cat([qs, ps], -1)], 1).cpu().numpy()
            pred_phys, nn_d = readout.predict(fn)
            truth = samp.states[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
            eval_out[cname] = {
                "horizons": {
                    str(h): {"all": physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)}
                    for h in (32, 80, 160, 320) if h <= H_max
                },
                "knn_nn_dist_end_median": float(np.median(nn_d[:, -1])),
            }
    res = {"route": "puredamped_freemlp", "seed": seed, "steps": steps, "wall_sec": round(time.time() - t0, 2), "arms": {"FreeMLP_32D_20k": eval_out}}
    atomic_save_json(res, summary_path)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--cal-steps", type=int, default=600)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--max-eval-frames", type=int, default=341)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    del und_tr

    seen_all6 = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81, only_positive_damping=False)
    seen_pos = InMemoryEpisodeSampler(SEEN_H5, "train", max_frames=81, only_positive_damping=True)
    cohorts = {
        "test_a_128": InMemoryEpisodeSampler(UNDAMPED_H5, "test", max_frames=args.max_eval_frames),
        "test_single_128": InMemoryEpisodeSampler(SINGLE_H5, "test", max_frames=args.max_eval_frames),
        "test_multi_768": InMemoryEpisodeSampler(SEEN_H5, "test", max_frames=args.max_eval_frames),
        "val_long_384": InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=args.max_eval_frames),
    }

    results = {"puredamped_only": {}, "unstaged_all6": {}, "freemlp_control": {}}
    for s in args.seeds:
        results["puredamped_only"][f"seed_{s}"] = train_parity_opr_run(
            "puredamped_only", s, args.steps, args.dae_steps, args.cal_steps, args.checkpoint_every,
            seen_pos, cohorts, omega_scale, args.out, device,
        )
        results["unstaged_all6"][f"seed_{s}"] = train_parity_opr_run(
            "unstaged_all6", s, args.steps, args.dae_steps, args.cal_steps, args.checkpoint_every,
            seen_all6, cohorts, omega_scale, args.out, device,
        )
    results["freemlp_control"]["seed_0"] = train_freemlp_puredamped_control(
        0, args.steps, args.checkpoint_every, seen_pos, cohorts, omega_scale, args.out, device
    )

    atomic_save_json(
        {
            "suite": "L2_parity_tier2_20k_32d",
            "dataset_sha256": {
                "undamped": sha256_file(UNDAMPED_H5),
                "single": sha256_file(SINGLE_H5),
                "seen": sha256_file(SEEN_H5),
                "val_long": sha256_file(VAL_LONG_H5),
            },
            "seeds": args.seeds,
            "steps": args.steps,
            "results": results,
        },
        args.out / "master_summary.json",
    )
    print(f"[L2] Completed all Tier-2 20k runs -> {args.out / 'master_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

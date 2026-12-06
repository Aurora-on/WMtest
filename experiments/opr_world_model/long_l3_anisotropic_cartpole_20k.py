"""Long-Training GPU Suite L3: Full-Scale Tier-3 Anisotropic Partial-DOF Cart-Pole (3 Seeds).

Upgrades S-D3 to full 15,000-step GPU pixel training across seeds {0, 1, 2}:
  - Paired 64x64 RGB dataset: 160 train groups (640 trajectories) + 48 test groups (192 trajectories)
    across b_theta in {0.0, 0.05, 0.15, 0.35} with exact RK4 p_x conservation (< 1e-8)
  - 24D High-Capacity Visual Encoder + SIGReg, 15,000 GPU pixel steps + 6,000 conservative refinement
    + 4,000 port steps
  - Compares 5 arms:
      1. SepH_Conservative
      2. OPR_Conservative
      3. OPR_ScalarPort (global isotropic damping)
      4. OPR_CayleyRank1 (rank-1 Cayley port matching 1D pivot friction)
      5. OPR_CayleyRank2 (rank-2 Cayley port testing rank sensitivity)
  - Atomic checkpointing & per-seed resumable outputs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from long_opr_backbone import atomic_save_json, atomic_save_torch, lr_factor, seed_all
from opr_models import OPRPredictor, centered_velocity_5pt
from server_anisotropic_cartpole import (
    B_REGIMES,
    DT,
    HISTORY,
    HistoryContextNet,
    build_dataset,
    load_sigreg,
    trailing_vel,
)


class HighCapEncoder64(nn.Module):
    def __init__(self, q_dim: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 48, 3, 2, 1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv2d(48, 96, 3, 2, 1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, 144, 3, 2, 1), nn.GroupNorm(12, 144), nn.GELU(),
            nn.Conv2d(144, 192, 3, 2, 1), nn.GroupNorm(16, 192), nn.GELU(),
            nn.Flatten(),
            nn.Linear(192 * 16, 512), nn.GELU(),
            nn.Linear(512, q_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 2.0 - 1.0)


@torch.no_grad()
def encode_pixels_all(encoder: HighCapEncoder64, px_np: np.ndarray, device: torch.device) -> torch.Tensor:
    encoder.eval()
    N, T = px_np.shape[:2]
    flat = px_np.reshape(N * T, 64, 64, 3)
    outs = []
    for s in range(0, len(flat), 512):
        b = torch.from_numpy(flat[s : s + 512]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        outs.append(encoder(b).cpu())
    return torch.cat(outs, 0).reshape(N, T, -1)


def load_or_build_dataset(cache_path: Path, n_tr: int, n_te: int) -> dict:
    if cache_path.exists():
        z = np.load(cache_path)
        return {
            "train": {"pixels": z["tr_px"], "canon": z["tr_canon"], "kin": z["tr_kin"], "b_theta": z["tr_b"]},
            "test": {"pixels": z["te_px"], "canon": z["te_canon"], "kin": z["te_kin"], "b_theta": z["te_b"]},
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    d = build_dataset(seed=2026, n_groups_train=n_tr, n_groups_test=n_te, n_frames=96)
    tmp = cache_path.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        tr_px=d["train"]["pixels"], tr_canon=d["train"]["canon"], tr_kin=d["train"]["kin"], tr_b=d["train"]["b_theta"],
        te_px=d["test"]["pixels"], te_canon=d["test"]["canon"], te_kin=d["test"]["kin"], te_b=d["test"]["b_theta"],
    )
    os.replace(tmp, cache_path)
    return d


def run_seed(
    seed: int,
    pix_steps: int,
    cons_steps: int,
    dae_steps: int,
    port_steps: int,
    ckpt_every: int,
    data: dict,
    out_dir: Path,
    device: torch.device,
) -> dict:
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    summary_path = seed_dir / "summary.json"
    if summary_path.exists():
        print(f"[L3][seed={seed}] already completed, skipping.", flush=True)
        return json.loads(summary_path.read_text())

    t0 = time.time()
    seed_all(seed)
    q_dim = 24
    train_px = data["train"]["pixels"]
    b_train = data["train"]["b_theta"]
    undamped_mask = b_train == 0.0
    px_undamped = train_px[undamped_mask]

    encoder = HighCapEncoder64(q_dim=q_dim).to(device)
    opr_r1 = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=DT, p_scale=1.0, n_fp_iters=3, metric_enabled=True, transverse_enabled=True,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=12, damping_mode="cayley_lowrank",
        context_dim=6, cayley_rank=1,
    ).to(device)
    opr_r1.metric.max_beta = 0.30
    sigreg = load_sigreg().to(device)

    base_lrs = [1.5e-4, 4e-4]
    opt1 = torch.optim.AdamW(
        [{"params": encoder.parameters(), "lr": base_lrs[0]}, {"params": opr_r1.parameters(), "lr": base_lrs[1]}],
        weight_decay=1e-4,
    )

    ckpt_path = seed_dir / "stage1_latest.pt"
    start_step = 1
    rng = np.random.default_rng(30000 + seed)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["enc"]); opr_r1.load_state_dict(ck["opr"])
        opt1.load_state_dict(ck["opt"]); rng.bit_generator.state = ck["rng"]
        start_step = int(ck["step"]) + 1
        print(f"[L3][seed={seed}] resumed Stage 1 from step {start_step - 1}/{pix_steps}", flush=True)

    encoder.train(); opr_r1.train()
    tau_ref = DT
    for step in range(start_step, pix_steps + 1):
        if pix_steps < 100:
            horizon = 6
        else:
            horizon = 6 if step <= 2000 else (10 if step <= 6000 else (16 if step <= 11000 else 22))
        mult = lr_factor(step, pix_steps, warmup_steps=min(400, max(1, pix_steps // 10)), min_ratio=0.1)
        for pg, blr in zip(opt1.param_groups, base_lrs):
            pg["lr"] = blr * mult

        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, len(px_undamped), size=32)
        s_i = rng.integers(0, px_undamped.shape[1] - tot + 1, size=32)
        batch_px = np.stack([px_undamped[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        px_t = torch.from_numpy(batch_px).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        q_all = encoder(px_t.reshape(32 * tot, 3, 64, 64)).reshape(32, tot, q_dim)
        dt_t = q_all.new_full((32, tot - 1, 1), DT)

        q0, v0 = trailing_vel(q_all[:, :HISTORY], DT)
        v_cent = centered_velocity_5pt(q_all, dt_t, order=2)
        q_cent = q_all[:, 2:-2]
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = q_all[:, HISTORY : HISTORY + horizon]

        q_c, v_c = q0, v0
        ctx_z = q0.new_zeros((32, 6))
        qs, vs = [], []
        for _ in range(horizon):
            q_c, v_c, _ = opr_r1.step_qv(q_c, v_c, dt=DT, context=ctx_z)
            qs.append(q_c); vs.append(v_c)
        loss = (
            (torch.stack(qs, 1) - q_targ).pow(2).mean()
            + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            + 0.25 * sigreg(torch.cat([q_cent, tau_ref * v_cent], -1).transpose(0, 1))
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"[L3][seed={seed}] Nonfinite loss at step {step}")
        opt1.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(opr_r1.parameters()), 1.0)
        opt1.step()

        if step % max(1, min(500, pix_steps)) == 0 or step == pix_steps:
            print(f"[L3][seed={seed}] pix step {step}/{pix_steps} H={horizon} loss={loss.item():.5f} t={time.time()-t0:.1f}s", flush=True)
        if step % ckpt_every == 0 or step == pix_steps:
            atomic_save_torch({"step": step, "enc": encoder.state_dict(), "opr": opr_r1.state_dict(), "opt": opt1.state_dict(), "rng": rng.bit_generator.state}, ckpt_path)
            atomic_save_json({"seed": seed, "step": step, "total_steps": pix_steps, "loss": float(loss.item()), "elapsed_sec": round(time.time() - t0, 1)}, seed_dir / "progress.json")

    q_train_all = encode_pixels_all(encoder, train_px, device).to(device)
    q_test_all = encode_pixels_all(encoder, data["test"]["pixels"], device).to(device)
    q_train_und = q_train_all[torch.from_numpy(undamped_mask).to(device)]

    # Stage 2: Refine conservative OPR vs SepH on frozen 15k encodings
    sep_cons = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=DT, p_scale=1.0, metric_enabled=False, transverse_enabled=False, damping_mode="none",
    ).to(device)
    for mod in (opr_r1, sep_cons):
        opt_c = torch.optim.AdamW(mod.parameters(), lr=5e-4, weight_decay=1e-4)
        sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(1, cons_steps), eta_min=2e-5)
        for step in range(1, cons_steps + 1):
            horizon = 16 if step <= cons_steps // 2 else 26
            tot = HISTORY + horizon + 2
            ep_i = rng.integers(0, q_train_und.shape[0], size=64)
            s_i = rng.integers(0, q_train_und.shape[1] - tot + 1, size=64)
            qw = torch.stack([q_train_und[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
            dtw = qw.new_full((64, tot - 1, 1), DT)
            q0, v0 = trailing_vel(qw[:, :HISTORY], DT)
            v_targ = centered_velocity_5pt(qw, dtw, order=2)[:, HISTORY - 2 :]
            q_targ = qw[:, HISTORY : HISTORY + horizon]
            qc, vc = q0, v0
            ctx_z = q0.new_zeros((64, 6)) if mod.damping_mode == "cayley_lowrank" else None
            qs, vs = [], []
            for _ in range(horizon):
                qc, vc, _ = mod.step_qv(qc, vc, dt=DT, context=ctx_z)
                qs.append(qc); vs.append(vc)
            lc = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            opt_c.zero_grad(set_to_none=True); lc.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 0.8)
            opt_c.step(); sch_c.step()

    # Fit Deadzone Projector on q_train_all
    dtw_all = q_train_all.new_full((q_train_all.shape[0], q_train_all.shape[1] - 1, 1), DT)
    v_mid_all = centered_velocity_5pt(q_train_all, dtw_all, order=4).reshape(-1, q_dim).detach()
    q_mid_all = q_train_all[:, 2:-2].reshape(-1, q_dim).detach()
    q_std = q_mid_all.std(0, keepdim=True).clamp_min(1e-4)
    opt_dae = torch.optim.AdamW(opr_r1.projector.parameters(), lr=1.5e-3, weight_decay=1e-5)
    for _ in range(dae_steps):
        idx = rng.integers(0, len(q_mid_all), size=256)
        qb, vb = q_mid_all[idx], v_mid_all[idx]
        sig = torch.empty((256, 1), device=device).uniform_(0.02, 0.25) * q_std
        _, vp, _ = opr_r1.projector.jr_jvp_and_vjp(qb, vb)
        ld = (opr_r1.projector(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean() + 0.5 * (opr_r1.projector(qb) - qb).pow(2).mean() + 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
        opt_dae.zero_grad(set_to_none=True); ld.backward(); opt_dae.step()
    dz_cal = opr_r1.projector.calibrate_deadzone(q_mid_all[:16000], v_mid_all[:16000], r_quantile=0.985, v_quantile=0.985, safety_mult=1.3)
    opr_r1.kappa = 0.25
    opr_r1.beta_perp = 0.25

    # Clone backbone into ScalarPort and CayleyRank2
    def clone_opr_backbone(mode: str, crank: int = 1) -> OPRPredictor:
        m = OPRPredictor(
            latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
            dt=DT, p_scale=1.0, n_fp_iters=3, metric_enabled=True, transverse_enabled=True,
            kappa=0.25, beta_perp=0.25, bottleneck_dim=12, damping_mode=mode,
            context_dim=6 if mode == "cayley_lowrank" else 1, cayley_rank=crank,
        ).to(device)
        m.metric.max_beta = 0.30
        m.V_net.load_state_dict(opr_r1.V_net.state_dict())
        m.metric.load_state_dict(opr_r1.metric.state_dict())
        m.act_emb.load_state_dict(opr_r1.act_emb.state_dict())
        m.projector.load_state_dict(opr_r1.projector.state_dict())
        for p in m.parameters():
            p.requires_grad_(False)
        if m.cayley_port is not None:
            for p in m.cayley_port.parameters():
                p.requires_grad_(True)
        return m

    opr_scalar = clone_opr_backbone("scalar_exp")
    opr_r2 = clone_opr_backbone("cayley_lowrank", crank=2)
    for p in opr_r1.parameters():
        p.requires_grad_(False)
    for p in opr_r1.cayley_port.parameters():
        p.requires_grad_(True)

    ctx_sc = HistoryContextNet(q_dim, ctx_dim=1).to(device)
    ctx_r1 = HistoryContextNet(q_dim, ctx_dim=6).to(device)
    ctx_r2 = HistoryContextNet(q_dim, ctx_dim=6).to(device)

    opt_sc = torch.optim.AdamW(ctx_sc.parameters(), lr=1.2e-3, weight_decay=1e-4)
    opt_r1 = torch.optim.AdamW(list(opr_r1.cayley_port.parameters()) + list(ctx_r1.parameters()), lr=1.2e-3, weight_decay=1e-4)
    opt_r2 = torch.optim.AdamW(list(opr_r2.cayley_port.parameters()) + list(ctx_r2.parameters()), lr=1.2e-3, weight_decay=1e-4)

    for step in range(1, port_steps + 1):
        horizon = 18 if step <= port_steps // 3 else 30
        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, q_train_all.shape[0], size=64)
        s_i = rng.integers(0, q_train_all.shape[1] - tot + 1, size=64)
        qw = torch.stack([q_train_all[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        dtw = qw.new_full((64, tot - 1, 1), DT)
        q0, v0 = trailing_vel(qw[:, :HISTORY], DT)
        v_targ = centered_velocity_5pt(qw, dtw, order=2)[:, HISTORY - 2 :]
        q_targ = qw[:, HISTORY : HISTORY + horizon]

        for mod_p, ctx_n, opt_p in [(opr_scalar, ctx_sc, opt_sc), (opr_r1, ctx_r1, opt_r1), (opr_r2, ctx_r2, opt_r2)]:
            ct = ctx_n(qw[:, :HISTORY])
            qc, vc = q0, v0
            qs, vs = [], []
            for _ in range(horizon):
                qc, vc, _ = mod_p.step_qv(qc, vc, dt=DT, context=ct)
                qs.append(qc); vs.append(vc)
            lp = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            opt_p.zero_grad(set_to_none=True); lp.backward(); opt_p.step()

    # Fit diagnostic kNN probe on train causal states -> (x, phi, p_x, p_theta)
    fit_feats, fit_targets = [], []
    anchors = list(range(HISTORY - 1, q_train_all.shape[1], 2))
    for i in range(q_train_all.shape[0]):
        qh = torch.stack([q_train_all[i, t - HISTORY + 1 : t + 1] for t in anchors], 0)
        q0, v0 = trailing_vel(qh, DT)
        fit_feats.append(torch.cat([q0, v0], -1).cpu().numpy())
        fit_targets.append(data["train"]["canon"][i, anchors])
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

    H_eval = 75
    truth_test = data["test"]["canon"][:, HISTORY - 1 : HISTORY - 1 + H_eval + 1]
    b_test = data["test"]["b_theta"]
    qh_test = q_test_all[:, :HISTORY]
    q0_te, v0_te = trailing_vel(qh_test, DT)

    arms = [
        ("SepH_Conservative", sep_cons, None),
        ("OPR_Conservative", opr_scalar, torch.zeros((len(q0_te), 1), device=device)),
        ("OPR_ScalarPort", opr_scalar, ctx_sc(qh_test).detach()),
        ("OPR_CayleyRank1", opr_r1, ctx_r1(qh_test).detach()),
        ("OPR_CayleyRank2", opr_r2, ctx_r2(qh_test).detach()),
    ]
    res_arms = {}
    with torch.no_grad():
        for name, mod, ctx_te in arms:
            qc, vc = q0_te, v0_te
            r_f = [torch.cat([qc, vc], -1)]
            for _ in range(H_eval):
                qc, vc, _ = mod.step_qv(qc, vc, dt=DT, context=ctx_te)
                r_f.append(torch.cat([qc, vc], -1))
            pred_c = decode_canon(torch.stack(r_f, 1).cpu().numpy())
            damped_m = b_test >= 0.15
            und_m = b_test == 0.0
            res_arms[name] = {
                "all_x_mae": float(np.mean(np.abs(pred_c[:, 1:, 0] - truth_test[:, 1:, 0]))),
                "all_phi_mae": float(np.mean(np.abs(pred_c[:, 1:, 1] - truth_test[:, 1:, 1]))),
                "all_px_conserved_mae": float(np.mean(np.abs(pred_c[:, 1:, 2] - truth_test[:, 1:, 2]))),
                "all_ptheta_mae": float(np.mean(np.abs(pred_c[:, 1:, 3] - truth_test[:, 1:, 3]))),
                "damped_cart_px_retention_ratio": float(np.sqrt(np.mean(pred_c[damped_m, -25:, 2] ** 2) / np.mean(truth_test[damped_m, -25:, 2] ** 2))),
                "damped_late_phi_mae": float(np.mean(np.abs(pred_c[damped_m, -25:, 1] - truth_test[damped_m, -25:, 1]))),
                "undamped_phi_mae": float(np.mean(np.abs(pred_c[und_m, 1:, 1] - truth_test[und_m, 1:, 1]))),
                "by_b_theta": {
                    f"{bv:g}": {
                        "x_mae": float(np.mean(np.abs(pred_c[b_test == bv, 1:, 0] - truth_test[b_test == bv, 1:, 0]))),
                        "phi_mae": float(np.mean(np.abs(pred_c[b_test == bv, 1:, 1] - truth_test[b_test == bv, 1:, 1]))),
                        "px_mae": float(np.mean(np.abs(pred_c[b_test == bv, 1:, 2] - truth_test[b_test == bv, 1:, 2]))),
                    }
                    for bv in B_REGIMES
                },
            }
            print(
                f"[L3][seed={seed}] {name:18s} | x={res_arms[name]['all_x_mae']:.4f} "
                f"| px={res_arms[name]['all_px_conserved_mae']:.4f} "
                f"| damped_late_phi={res_arms[name]['damped_late_phi_mae']:.4f}",
                flush=True,
            )

    out_s = {"seed": seed, "deadzone": dz_cal, "wall_sec": round(time.time() - t0, 2), "arms": res_arms}
    atomic_save_json(out_s, summary_path)
    return out_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--pix-steps", type=int, default=15000)
    p.add_argument("--cons-steps", type=int, default=6000)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--port-steps", type=int, default=4000)
    p.add_argument("--n-train-groups", type=int, default=160)
    p.add_argument("--n-test-groups", type=int, default=48)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_or_build_dataset(args.out / "cartpole_dataset_cache.npz", args.n_train_groups, args.n_test_groups)

    per_seed = {}
    for s in args.seeds:
        per_seed[f"seed_{s}"] = run_seed(
            s, args.pix_steps, args.cons_steps, args.dae_steps, args.port_steps, args.checkpoint_every, data, args.out, device
        )

    arms = list(next(iter(per_seed.values()))["arms"].keys())
    metrics = ["all_x_mae", "all_phi_mae", "all_px_conserved_mae", "all_ptheta_mae", "damped_cart_px_retention_ratio", "damped_late_phi_mae", "undamped_phi_mae"]
    agg = {
        a: {
            m: {
                "mean": float(np.mean([per_seed[f"seed_{s}"]["arms"][a][m] for s in args.seeds])),
                "std": float(np.std([per_seed[f"seed_{s}"]["arms"][a][m] for s in args.seeds])),
            }
            for m in metrics
        }
        for a in arms
    }
    atomic_save_json({"suite": "L3_anisotropic_cartpole_15k", "seeds": args.seeds, "aggregate": agg, "per_seed": per_seed}, args.out / "master_summary.json")
    print(f"[L3] Completed all seeds -> {args.out / 'master_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

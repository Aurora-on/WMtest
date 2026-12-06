"""Long-Training GPU Suite L4: Full 100-Epoch (15,000-Step) End-to-End 64x64 Five-Environment Suite.

Trains `E2E_LeHami` (separable conservative) vs `E2E_OPR` (Riemannian + Deadzone Transverse)
end-to-end from 64x64 pixels across ALL 5 official upstream LeHami environments and 3 seeds {0, 1, 2}:
  1. `mass_spring`       (K=66, X1=266)
  2. `pendulum_multi_v2` (variable ep_len 40..160, episode dt_ratio scaling, K=30, X1=120)
  3. `cart_pole`         (configuration-dependent M(x, theta), K=40, X1=150)
  4. `pendulum_swingup`  (actuated u_t, K=30, X1=120)
  5. `two_body_dm_dt02`  (2D orbital, K=66, X1=266)
Atomic checkpointing & per-(env, seed) resumable summaries.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from opr_models import DenoisingManifoldProjector, OPRPredictor


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save_torch(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def lr_factor(step: int, total_steps: int, warmup_steps: int = 400, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    prog = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
from server_lehami_five_env import (
    CT_ROOT,
    FIVE_ROOT,
    LEHAMI_SRC,
    ConvEncoder64LeHami,
    FastKNNProbe,
    causal_start_from_q,
    fit_dae_on_split0,
    pos_error,
    sg7_vel,
)

SSD = Path("/home/weizhixin/ssd")

ENV_SPECS = [
    {"name": "mass_spring", "pos_slice": slice(0, 1), "angle_cols": [], "has_action": False, "H_te": 66, "H_x1": 266},
    {"name": "pendulum_multi_v2", "pos_slice": slice(0, 1), "angle_cols": [0], "has_action": False, "H_te": 30, "H_x1": 120},
    {"name": "cart_pole", "pos_slice": slice(0, 2), "angle_cols": [1], "has_action": False, "H_te": 40, "H_x1": 150},
    {"name": "pendulum_swingup", "pos_slice": slice(0, 1), "angle_cols": [0], "has_action": True, "H_te": 30, "H_x1": 120},
    {"name": "two_body_dm_dt02", "pos_slice": slice(0, 2), "angle_cols": [], "has_action": False, "H_te": 66, "H_x1": 266},
]


def load_env_episodes(spec: dict) -> dict:
    env_name = spec["name"]
    pos_slice = spec["pos_slice"]
    p0_h5 = FIVE_ROOT / "P0" / f"{env_name}.h5"
    x1_h5 = FIVE_ROOT / "X1" / f"{env_name}.h5"
    manifest_p = next((LEHAMI_SRC / "lehami/data").glob(f"split_{env_name}_episode_srnn_K80_val.15*seed42.json"))
    manifest = json.loads(manifest_p.read_text())

    with h5py.File(p0_h5, "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_off = f["ep_offset"][:].astype(np.int64)
        px_all = f["pixels"][:]
        st_all = f["state"][:]
        act_all = f["action"][:].astype(np.float32) if "action" in f else None
        dts_p0 = f["dt"][:].astype(np.float64) if "dt" in f else np.ones(len(ep_len), dtype=np.float64)

    tr_ids = manifest["train_episode_indices"]
    te_ids = manifest["test_episode_indices"]
    ref_dt = float(np.median(dts_p0[tr_ids]))

    def pack_eps(ids, px_src, st_src, act_src, len_src, off_src, dt_src, cap_80: bool):
        eps = []
        for e in ids:
            L = min(80, int(len_src[e])) if cap_80 else int(len_src[e])
            s = int(off_src[e])
            u = act_src[s : s + L] if act_src is not None else np.zeros((L, 1), dtype=np.float32)
            eps.append({
                "px": px_src[s : s + L],
                "pos": st_src[s : s + L, pos_slice].astype(np.float64),
                "u": u,
                "dt_ratio": float(dt_src[e] / ref_dt),
            })
        return eps

    tr_eps = pack_eps(tr_ids, px_all, st_all, act_all, ep_len, ep_off, dts_p0, cap_80=True)
    te_eps = pack_eps(te_ids, px_all, st_all, act_all, ep_len, ep_off, dts_p0, cap_80=True)

    if x1_h5.exists():
        with h5py.File(x1_h5, "r") as fx:
            x1_len = fx["ep_len"][:].astype(np.int64)
            x1_off = fx["ep_offset"][:].astype(np.int64)
            x1_px = fx["pixels"][:]
            x1_st = fx["state"][:]
            x1_act = fx["action"][:].astype(np.float32) if "action" in fx else None
            x1_dt = fx["dt"][:].astype(np.float64) if "dt" in fx else np.full(len(x1_len), ref_dt)
        x1_eps = pack_eps(range(len(x1_len)), x1_px, x1_st, x1_act, x1_len, x1_off, x1_dt, cap_80=False)
    else:
        # cart_pole stores 160-frame extended test episodes directly in P0
        x1_eps = pack_eps(te_ids, px_all, st_all, act_all, ep_len, ep_off, dts_p0, cap_80=False)

    return {"train": tr_eps, "test": te_eps, "x1": x1_eps}


def train_and_eval_env_seed(
    spec: dict,
    episodes: dict,
    seed: int,
    pix_steps: int,
    harm_steps: int,
    dae_steps: int,
    ckpt_every: int,
    out_dir: Path,
    device: torch.device,
) -> dict:
    env_name = spec["name"]
    run_dir = out_dir / f"{env_name}_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        print(f"[L4][{env_name}][seed={seed}] already completed, skipping.", flush=True)
        return json.loads(summary_path.read_text())

    t0 = time.time()
    sr_spec = importlib.util.spec_from_file_location("_sr_l4", SSD / "normal_dof_20261119T065908Z/v2/third_party/le-wm/module.py")
    sr_mod = importlib.util.module_from_spec(sr_spec); sr_spec.loader.exec_module(sr_mod)
    sigreg = sr_mod.SIGReg(knots=17, num_proj=512).to(device)

    fd_dt = 0.25
    h_base = 0.25
    tr_eps = episodes["train"]
    results = {}

    for kind in ("E2E100ep_LeHami", "E2E100ep_OPR"):
        is_opr = kind == "E2E100ep_OPR"
        seed_all(seed + (100 if is_opr else 0))
        enc = ConvEncoder64LeHami(32).to(device)
        pred = OPRPredictor(
            latent_dim=32, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
            dt=h_base, p_scale=1.0, n_fp_iters=3,
            metric_enabled=is_opr, transverse_enabled=is_opr,
            kappa=0.0, beta_perp=0.0, bottleneck_dim=16, damping_mode="none",
        ).to(device)
        if pred.metric is not None:
            pred.metric.max_beta = 0.28

        base_lrs = [1.5e-4, 5e-4]
        opt = torch.optim.AdamW(
            [{"params": enc.parameters(), "lr": base_lrs[0]}, {"params": pred.parameters(), "lr": base_lrs[1]}],
            weight_decay=1e-4,
        )

        ckpt_path = run_dir / f"{kind}_latest.pt"
        start_step = 1
        rng = np.random.default_rng(40000 + seed * 13 + (7 if is_opr else 0))
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"])
            opt.load_state_dict(ck["opt"]); rng.bit_generator.state = ck["rng"]
            start_step = int(ck["step"]) + 1
            print(f"[L4][{env_name}][seed={seed}][{kind}] resumed from {start_step - 1}/{pix_steps}", flush=True)

        enc.train(); pred.train()
        for step in range(start_step, pix_steps + 1):
            if pix_steps < 100:
                H = 6
            else:
                H = 6 if step <= 2500 else (10 if step <= 7500 else 16)
            win = H + 7  # 3 frames each side for 7-pt SG
            valid_idx = [i for i, e in enumerate(tr_eps) if len(e["px"]) >= win]
            chosen = rng.choice(valid_idx, size=32, replace=True)

            b_px, b_u, b_dt = [], [], []
            for idx in chosen:
                ep = tr_eps[int(idx)]
                s = int(rng.integers(0, len(ep["px"]) - win + 1))
                b_px.append(ep["px"][s : s + win])
                b_u.append(ep["u"][s + 3 : s + 3 + H])
                b_dt.append(ep["dt_ratio"])

            px_t = torch.from_numpy(np.stack(b_px, 0)).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
            u_t = torch.from_numpy(np.stack(b_u, 0)).to(device, non_blocking=True)
            dtr_t = torch.tensor(b_dt, dtype=torch.float32, device=device).unsqueeze(-1)  # (32, 1)

            mult = lr_factor(step, pix_steps, warmup_steps=min(400, max(1, pix_steps // 10)), min_ratio=0.1)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult

            q_seq = enc(px_t.reshape(32 * win, 3, 64, 64)).reshape(32, win, 32)
            v_int = sg7_vel(q_seq, fd_dt) / dtr_t.unsqueeze(1)  # physical-clock scaled velocity!
            q_int = q_seq[:, 3:-3]

            qc, vc = q_int[:, 0], v_int[:, 0]
            h_col = h_base * dtr_t
            qs, vs = [], []
            for k in range(H):
                qc, vc, _ = pred.step_qv(qc, vc, u=u_t[:, k], dt=h_col)
                qs.append(qc); vs.append(vc)

            loss = (
                (torch.stack(qs, 1) - q_int[:, 1:]).pow(2).mean()
                + 0.25 * ((torch.stack(vs, 1) - v_int[:, 1:]) * dtr_t.unsqueeze(1)).pow(2).mean()
                + 0.25 * sigreg(torch.cat([q_int, 0.25 * v_int * dtr_t.unsqueeze(1)], -1).transpose(0, 1))
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"[L4][{env_name}][{kind}] Nonfinite loss at step {step}")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(pred.parameters()), 1.0)
            opt.step()

            if step % max(1, min(1000, pix_steps)) == 0 or step == pix_steps:
                print(f"[L4][{env_name}][s={seed}][{kind}] step {step}/{pix_steps} H={H} loss={loss.item():.5f} t={time.time()-t0:.1f}s", flush=True)
            if step % ckpt_every == 0 or step == pix_steps:
                atomic_save_torch({"step": step, "enc": enc.state_dict(), "pred": pred.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state}, ckpt_path)

        # Encode all episodes with frozen encoder
        enc.eval()
        @torch.no_grad()
        def encode_ep_list(ep_list):
            encoded = []
            for ep in ep_list:
                t_px = torch.from_numpy(ep["px"]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
                q = enc(t_px).cpu()
                encoded.append({**ep, "q": q})
            return encoded

        tr_enc = encode_ep_list(tr_eps)
        te_enc = encode_ep_list(episodes["test"])
        x1_enc = encode_ep_list(episodes["x1"])

        q_flat_list, v_flat_list, pos_flat_list = [], [], []
        for ep in tr_enc:
            qi = ep["q"][None].to(device)
            vi = (sg7_vel(qi, fd_dt) / ep["dt_ratio"]).squeeze(0).cpu()
            q_flat_list.append(ep["q"][3:-3])
            v_flat_list.append(vi)
            pos_flat_list.append(ep["pos"][3:-3])

        q_cat = torch.cat(q_flat_list, 0)
        v_cat = torch.cat(v_flat_list, 0)

        if is_opr:
            proj = fit_dae_on_split0(q_cat, v_cat, device=device, seed=seed)
            pred.projector.load_state_dict(proj.state_dict())
            for p in pred.projector.parameters():
                p.requires_grad_(False)
            pred.kappa = 0.20
            pred.beta_perp = 0.22

        # Stage 2 latent harmonization
        opt2 = torch.optim.AdamW([p for p in pred.parameters() if p.requires_grad], lr=4e-4, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, harm_steps), eta_min=2e-5)
        for _ in range(harm_steps):
            H = 16
            valid_e = [e for e in tr_enc if len(e["q"]) >= H + 7]
            ch = rng.choice(len(valid_e), size=64, replace=True)
            q0_b, v0_b, qt_b, vt_b, u_b, dtr_b = [], [], [], [], [], []
            for idx in ch:
                ep = valid_e[int(idx)]
                qi = ep["q"][None].to(device)
                vi = (sg7_vel(qi, fd_dt) / ep["dt_ratio"]).squeeze(0)
                q_in = qi.squeeze(0)[3:-3]
                s = int(rng.integers(0, len(q_in) - H))
                q0_b.append(q_in[s]); v0_b.append(vi[s])
                qt_b.append(q_in[s + 1 : s + 1 + H]); vt_b.append(vi[s + 1 : s + 1 + H])
                u_b.append(torch.from_numpy(ep["u"][s + 3 : s + 3 + H]).to(device))
                dtr_b.append(ep["dt_ratio"])
            qc = torch.stack(q0_b, 0); vc = torch.stack(v0_b, 0)
            qt = torch.stack(qt_b, 0); vt = torch.stack(vt_b, 0)
            ut = torch.stack(u_b, 0)
            dtr = torch.tensor(dtr_b, dtype=torch.float32, device=device).unsqueeze(-1)
            h_col = h_base * dtr
            qs, vs = [], []
            for k in range(H):
                qc, vc, _ = pred.step_qv(qc, vc, u=ut[:, k], dt=h_col)
                qs.append(qc); vs.append(vc)
            l2 = (torch.stack(qs, 1) - qt).pow(2).mean() + 0.25 * ((torch.stack(vs, 1) - vt) * dtr.unsqueeze(1)).pow(2).mean()
            opt2.zero_grad(set_to_none=True); l2.backward()
            torch.nn.utils.clip_grad_norm_([p for p in pred.parameters() if p.requires_grad], 0.8)
            opt2.step(); sch2.step()

        q_tr_np = q_cat.numpy()
        pos_tr_np = np.concatenate(pos_flat_list, 0)
        probe = FastKNNProbe(q_tr_np, pos_tr_np, is_angle_col=spec["angle_cols"], k=25)
        q_tree = cKDTree(q_tr_np)
        d2, _ = q_tree.query(q_tr_np[: min(4000, len(q_tr_np))], k=2, workers=4)
        nn_floor = float(np.median(d2[:, 1]))

        @torch.no_grad()
        def eval_arm(use_dz: bool) -> dict:
            pred64 = copy.deepcopy(pred).double().eval()
            if not use_dz and pred64.projector is not None:
                pred64.projector.tau_r.fill_(0.0)
                pred64.projector.tau_v.fill_(0.0)
            out_m = {}
            for sp_name, ep_set, H in [("test_K", te_enc, spec["H_te"]), ("x1_4K", x1_enc, spec["H_x1"])]:
                usable = [e for e in ep_set if len(e["q"]) >= 4 + H]
                if not usable:
                    continue
                z0_list, u_list, pos_list, dtr_list = [], [], [], []
                for e in usable:
                    z0 = causal_start_from_q(e["q"].numpy(), fd_dt * e["dt_ratio"])
                    z0_list.append(z0)
                    u_list.append(e["u"][3 : 3 + H])
                    pos_list.append(e["pos"][3 : 3 + H + 1])
                    dtr_list.append(e["dt_ratio"])
                zc = torch.from_numpy(np.stack(z0_list, 0)).to(device=device, dtype=torch.float64)
                ut = torch.from_numpy(np.stack(u_list, 0)).to(device=device, dtype=torch.float64)
                dtr = torch.tensor(dtr_list, dtype=torch.float64, device=device).unsqueeze(-1)
                h_col = h_base * dtr
                qc, vc = zc[:, :32], zc[:, 32:]
                qs = [qc.cpu().numpy().astype(np.float32)]
                diverged_mask = torch.zeros(len(usable), dtype=torch.bool, device=device)
                for k in range(H):
                    qn, vn, _ = pred64.step_qv(qc, vc, u=ut[:, k], dt=h_col)
                    bad = (~torch.isfinite(qn).all(-1)) | (~torch.isfinite(vn).all(-1)) | (qn.norm(dim=-1) > 1e5)
                    if bad.any():
                        qs_sub, vs_sub = qc[bad], vc[bad]
                        h_sub = h_col[bad] * 0.25
                        u_sub = ut[bad, k]
                        for _ in range(4):
                            qs_sub, vs_sub, _ = pred64.step_qv(qs_sub, vs_sub, u=u_sub, dt=h_sub)
                        still_bad = (~torch.isfinite(qs_sub).all(-1)) | (~torch.isfinite(vs_sub).all(-1)) | (qs_sub.norm(dim=-1) > 1e12)
                        if still_bad.any():
                            diverged_mask[bad.nonzero(as_tuple=False).squeeze(-1)[still_bad]] = True
                            qs_sub = torch.where(still_bad.unsqueeze(-1), qc[bad], qs_sub)
                            vs_sub = torch.where(still_bad.unsqueeze(-1), torch.zeros_like(vc[bad]), vs_sub)
                        qn = qn.clone(); vn = vn.clone()
                        qn[bad] = qs_sub; vn[bad] = vs_sub
                    qc, vc = qn, vn
                    qs.append(np.nan_to_num(qc.cpu().numpy(), nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32))
                q_roll = np.stack(qs, 1)
                pos_true = np.stack(pos_list, 0)
                x_pr = probe.predict(q_roll)
                err = pos_error(x_pr[:, 1:], pos_true[:, 1:], spec["angle_cols"])
                d_end, _ = q_tree.query(q_roll[:, -1], k=1, workers=4)
                tail = min(40 if H > 100 else 15, H)
                ref_q_tail = np.stack([e["q"].numpy()[3 + H + 1 - tail : 3 + H + 1] for e in usable], 0)
                amp_ratio = float(np.std(q_roll[:, -tail:]) / max(np.std(ref_q_tail), 1e-6))
                out_m[sp_name] = {
                    "horizon": H,
                    "n_episodes": len(usable),
                    "n_diverged": int(diverged_mask.sum().item()),
                    "mean_mae": float(err.mean()),
                    "end_mae": float(err[:, -1].mean()),
                    "off_manifold_x": float(np.mean(d_end) / max(nn_floor, 1e-6)),
                    "late_amp_ratio": amp_ratio,
                }
            return out_m

        if not is_opr:
            results["E2E100ep_LeHami"] = eval_arm(False)
        else:
            results["E2E100ep_OPR_NoDeadzone"] = eval_arm(False)
            results["E2E100ep_OPR_Deadzone"] = eval_arm(True)

    res = {"env": env_name, "seed": seed, "pix_steps": pix_steps, "wall_sec": round(time.time() - t0, 2), "arms": results}
    atomic_save_json(res, summary_path)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=[s["name"] for s in ENV_SPECS])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--pix-steps", type=int, default=15000)
    p.add_argument("--harm-steps", type=int, default=3500)
    p.add_argument("--dae-steps", type=int, default=3000)
    p.add_argument("--checkpoint-every", type=int, default=1500)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    spec_map = {s["name"]: s for s in ENV_SPECS}

    master = {}
    for env_name in args.envs:
        spec = spec_map[env_name]
        episodes = load_env_episodes(spec)
        master[env_name] = {}
        for s in args.seeds:
            master[env_name][f"seed_{s}"] = train_and_eval_env_seed(
                spec, episodes, s, args.pix_steps, args.harm_steps, args.dae_steps, args.checkpoint_every, args.out, device
            )
        atomic_save_json({"suite": "L4_five_env_100ep_e2e", "envs": args.envs, "seeds": args.seeds, "results": master}, args.out / "master_summary.json")

    print(f"[L4] Completed all environments & seeds -> {args.out / 'master_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

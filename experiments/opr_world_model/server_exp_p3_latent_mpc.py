"""Priority-3 Flagship Experiment: Unknown-Friction Zero-Shot Identification + Closed-Loop Latent MPC (3 Seeds).

Built directly on the official `pendulum_swingup` physics & pixel renderer (`G=9.81, dt=0.1s, RK4 substep=0.0125s,
64x64 RGB frames with rod length proportional to L and bob radius proportional to m^(1/3), |u| <= 4.0, hold=3`).

All learned visual world models are trained STRICTLY on undamped (`b = 0.0`) 64x64 videos from `pendulum_swingup.h5`
(15,000 pixel steps per seed across 3 independent seeds {0, 1, 2}, ZERO damped actuated training videos, ZERO physical
state/mass/length/friction supervision):
  1. `E2E_LeWM_MPC`         : Matched 15,000-step 32D JEPA + 3-frame AR predictor + SIGReg (position-only latent goal).
  2. `E2E_LeHami_MPC`       : Matched 15,000-step 32D Separable Conservative Hamiltonian (M = I, b_hat = 0) + fd4 Stage-2.
  3. `OPR_Conservative_MPC` : Matched 15,000-step 32D OPR-WM (G(q) + M2 fd4 flatness + M3 anchor + M4 ConserveE, b_hat = 0).
  4. `OPR_OnlineM1_MPC`     : Full OPR-WM — estimates unknown pivot friction `b_hat` zero-shot from the initial 1.7s
                              (18-frame) passive swing via M1 3-parameter Riemannian energy ledger + SE(2.0) gate,
                              then plans receding-horizon CEM torques in latent space with dissipative rollouts.
  5. `OPR_OracleB_MPC`      : OPR-WM given ground-truth `b_true` (isolating M1 estimation gap vs latent dynamics ceiling).
  6. `TruePhysics_Oracle`   : Vectorized true-equation RK4 CEM planner (physical solvability upper bound) & `ZeroTorque_Floor`.

Evaluated across 4 unknown pivot friction tiers `b in {0.0, 0.2, 0.4, 0.6} s^-1` x 24 multi-inertia test episodes
(`6` (L, m) cells spanning all 3 lengths {0.7, 1.0, 1.4} and all 3 masses {0.5, 1.0, 2.0} x `4` release angles).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from long_l4_five_env_100ep import (
    ENV_SPECS,
    SSD,
    atomic_save_json,
    atomic_save_torch,
    load_env_episodes,
    lr_factor,
    seed_all,
)
from opr_models import (
    DenoisingManifoldProjector,
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)
from server_lehami_five_env import ConvEncoder64LeHami
from server_verify_l1_layer23_fix import mean_std

L4_DIR = SSD / "opr_wm_20261202/long_runs/l4_five_env_100ep"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_p3_latent_mpc"

# ── Exact Official `pendulum_swingup.py` Physics & 64x64 Renderer Constants ──
G = 9.81
DT_PHYS = 0.10
SUBSTEP = 0.0125
SUB_PER_FRAME = int(round(DT_PHYS / SUBSTEP))  # 8
FD_DT_CLK = 0.25                               # L4 clock step per 0.10s frame (b_sec = 2.5 * gamma_clk)
CLK_TO_B_SEC = FD_DT_CLK / DT_PHYS             # 2.5

IMG_SIZE = 64
PIVOT = (IMG_SIZE // 2, IMG_SIZE // 2)
BOB_R_REF = 4.0
MAX_BOB_R = 6.0
MAX_ROD_PX = IMG_SIZE // 2 - MAX_BOB_R - 1     # 25.0 px
L_MAX = 1.4
U_MAX = 4.0

# 6 reachable multi-inertia (L, m) cells spanning all 3 lengths {0.7, 1.0, 1.4} & all 3 masses {0.5, 1.0, 2.0}
TEST_CELLS: list[tuple[float, float]] = [
    (0.7, 0.5),
    (0.7, 1.0),
    (0.7, 2.0),
    (1.0, 0.5),
    (1.0, 1.0),
    (1.4, 0.5),
]
RELEASE_ANGLES: list[float] = [-1.55, -1.15, 1.15, 1.55]
B_TIERS: list[float] = [0.0, 0.2, 0.4, 0.6]

PASSIVE_FRAMES = 18   # frames 0..17 (1.7 s passive swing, u = 0 -> M = 14 interior fd4 points for M1!)
CONTROL_STEPS = 60    # 60 active control steps (6.0 s)
REPLAN_EVERY = 3      # replan every 0.3 s (action_block = 3)
ACTION_BLOCK = 3
PLAN_HORIZON = 24     # 2.4 s lookahead (8 action blocks)
CEM_SAMPLES = 256
CEM_ITERS = 12
CEM_TOPK = 25


def wrap_pi(a: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def bob_radius(m: float) -> float:
    return float(min(MAX_BOB_R, BOB_R_REF * (m ** (1.0 / 3.0))))


def rod_pixels(L: float) -> float:
    return float(MAX_ROD_PX * L / L_MAX)


def render_frame_64(theta: float, rod_px: float, bob_px: float) -> np.ndarray:
    """Bit-exact replica of `lehami/data/pendulum_swingup.py:render_frame`."""
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    bob_x = PIVOT[0] + rod_px * np.sin(theta)
    bob_y = PIVOT[1] + rod_px * np.cos(theta)
    draw.line([PIVOT, (bob_x, bob_y)], fill=(50, 50, 50), width=2)
    draw.ellipse([bob_x - bob_px, bob_y - bob_px, bob_x + bob_px, bob_y + bob_px], fill=(200, 50, 50))
    draw.ellipse([PIVOT[0] - 2, PIVOT[1] - 2, PIVOT[0] + 2, PIVOT[1] + 2], fill=(50, 50, 200))
    return np.array(img, dtype=np.uint8)


def plant_step_damped(theta: float, omega: float, L: float, m: float, u: float, b: float) -> tuple[float, float]:
    """One 0.1s frame integrated with 8 RK4 substeps of theta'' = -(g/L)sin(theta) + u/(m L^2) - b*theta'."""
    inv_I = 1.0 / (m * L * L)
    g_over_L = G / L
    u_val = float(np.clip(u, -U_MAX, U_MAX))
    th, om = float(theta), float(omega)
    h = SUBSTEP
    for _ in range(SUB_PER_FRAME):
        k1_th, k1_om = om, -g_over_L * np.sin(th) + u_val * inv_I - b * om
        th2, om2 = th + 0.5 * h * k1_th, om + 0.5 * h * k1_om
        k2_th, k2_om = om2, -g_over_L * np.sin(th2) + u_val * inv_I - b * om2
        th3, om3 = th + 0.5 * h * k2_th, om + 0.5 * h * k2_om
        k3_th, k3_om = om3, -g_over_L * np.sin(th3) + u_val * inv_I - b * om3
        th4, om4 = th + h * k3_th, om + h * k3_om
        k4_th, k4_om = om4, -g_over_L * np.sin(th4) + u_val * inv_I - b * om4
        th += (h / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
        om += (h / 6.0) * (k1_om + 2.0 * k2_om + 2.0 * k3_om + k4_om)
    return th, om


def batched_true_rk4_rollout_multi(
    th0_vec: torch.Tensor,
    om0_vec: torch.Tensor,
    inv_I_vec: torch.Tensor,
    g_over_L_vec: torch.Tensor,
    b: float,
    u_seq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU RK4 rollout across B_tot = E * CEM_SAMPLES trajectories simultaneously."""
    _, H = u_seq.shape
    th = th0_vec.clone()
    om = om0_vec.clone()
    h = SUBSTEP
    ths, oms = [], []
    for k in range(H):
        uk = u_seq[:, k]
        for _ in range(SUB_PER_FRAME):
            k1_th, k1_om = om, -g_over_L_vec * torch.sin(th) + uk * inv_I_vec - b * om
            th2, om2 = th + 0.5 * h * k1_th, om + 0.5 * h * k1_om
            k2_th, k2_om = om2, -g_over_L_vec * torch.sin(th2) + uk * inv_I_vec - b * om2
            th3, om3 = th + 0.5 * h * k2_th, om + 0.5 * h * k2_om
            k3_th, k3_om = om3, -g_over_L_vec * torch.sin(th3) + uk * inv_I_vec - b * om3
            th4, om4 = th + h * k3_th, om + h * k3_om
            k4_th, k4_om = om4, -g_over_L_vec * torch.sin(th4) + uk * inv_I_vec - b * om4
            th = th + (h / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
            om = om + (h / 6.0) * (k1_om + 2.0 * k2_om + 2.0 * k3_om + k4_om)
        ths.append(th)
        oms.append(om)
    return torch.stack(ths, dim=1), torch.stack(oms, dim=1)


# ── Matched 15,000-Step LeWM AR World Model (`ConvEncoder64LeHami(32)` + 3-Frame AR + SIGReg) ──

class LeWMARPredictor32D(nn.Module):
    """3-frame latent autoregressive residual predictor conditioned on action u_t."""

    def __init__(self, latent_dim: int = 32, hist_len: int = 3, action_dim: int = 1, hidden_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        self.hist_len = hist_len
        self.act_emb = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        in_dim = hist_len * latent_dim + 64
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def step(self, z_ctx: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        """z_ctx: (B, 3, d), u_t: (B, 1) -> z_next: (B, d)."""
        ae = self.act_emb(u_t)
        delta = self.net(torch.cat([z_ctx.reshape(z_ctx.shape[0], -1), ae], dim=-1))
        return z_ctx[:, -1] + delta


def train_or_load_lewm_15k(
    seed: int,
    tr_eps: list[dict[str, Any]],
    device: torch.device,
    pix_steps: int = 15000,
) -> tuple[ConvEncoder64LeHami, LeWMARPredictor32D]:
    ckpt_p = OUT_DIR / f"seed_{seed}_lewm_15k.pt"
    enc = ConvEncoder64LeHami(32).to(device)
    pred = LeWMARPredictor32D(latent_dim=32, hist_len=3, action_dim=1, hidden_dim=512).to(device)
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        enc.load_state_dict(ck["enc"], strict=True)
        pred.load_state_dict(ck["pred"], strict=True)
        enc.eval(); pred.eval()
        print(f"[MPC][LeWM][s={seed}] Loaded cached 15k LeWM from {ckpt_p}", flush=True)
        return enc, pred

    t0 = time.time()
    seed_all(seed + 300)
    sr_spec = importlib.util.spec_from_file_location(
        "_sr_mpc", SSD / "normal_dof_20261119T065908Z/v2/third_party/le-wm/module.py"
    )
    sr_mod = importlib.util.module_from_spec(sr_spec)
    sr_spec.loader.exec_module(sr_mod)
    sigreg = sr_mod.SIGReg(knots=17, num_proj=512).to(device)

    base_lrs = [1.5e-4, 5e-4]
    opt = torch.optim.AdamW(
        [{"params": enc.parameters(), "lr": base_lrs[0]}, {"params": pred.parameters(), "lr": base_lrs[1]}],
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(45000 + seed * 17)
    enc.train(); pred.train()

    for step in range(1, pix_steps + 1):
        H = 6 if step <= 2500 else (10 if step <= 7500 else 16)
        win = 3 + H
        valid_idx = [i for i, e in enumerate(tr_eps) if len(e["px"]) >= win]
        chosen = rng.choice(valid_idx, size=32, replace=True)

        b_px, b_u = [], []
        for idx in chosen:
            ep = tr_eps[int(idx)]
            s = int(rng.integers(0, len(ep["px"]) - win + 1))
            b_px.append(ep["px"][s : s + win])
            b_u.append(ep["u"][s + 2 : s + 2 + H])

        px_t = torch.from_numpy(np.stack(b_px, 0)).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        u_t = torch.from_numpy(np.stack(b_u, 0)).to(device, non_blocking=True)

        mult = lr_factor(step, pix_steps, warmup_steps=400, min_ratio=0.1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        z_seq = enc(px_t.reshape(32 * win, 3, 64, 64)).reshape(32, win, 32)
        z_ctx = z_seq[:, :3]
        zs = []
        for k in range(H):
            z_next = pred.step(z_ctx, u_t[:, k])
            zs.append(z_next)
            z_ctx = torch.cat([z_ctx[:, 1:], z_next.unsqueeze(1)], dim=1)

        loss = (torch.stack(zs, 1) - z_seq[:, 3:]).pow(2).mean() + 0.25 * sigreg(z_seq.transpose(0, 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(pred.parameters()), 1.0)
        opt.step()

        if step % 3000 == 0 or step == pix_steps:
            print(f"[MPC][LeWM][s={seed}] step {step}/{pix_steps} H={H} loss={loss.item():.5f} t={time.time()-t0:.1f}s", flush=True)

    enc.eval(); pred.eval()
    atomic_save_torch({"enc": enc.state_dict(), "pred": pred.state_dict(), "steps": pix_steps}, ckpt_p)
    return enc, pred


@torch.no_grad()
def encode_ep_list(enc: ConvEncoder64LeHami, tr_eps: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    enc.eval()
    out = []
    for ep in tr_eps:
        t_px = torch.from_numpy(ep["px"]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        q = enc(t_px).cpu()
        out.append({**ep, "q": q})
    return out


def prepare_lehami_and_opr_m1234(
    seed: int,
    tr_eps: list[dict[str, Any]],
    device: torch.device,
    harm_steps: int = 900,
) -> tuple[tuple[ConvEncoder64LeHami, OPRPredictor], tuple[ConvEncoder64LeHami, OPRPredictor, dict[str, float]]]:
    """Load L4 15k-step LeHami & OPR checkpoints and apply matched M2 (fd4 + flatness) + M4 (ConserveE)."""
    run_dir = L4_DIR / f"pendulum_swingup_seed_{seed}"

    # ── 1. LeHami (Separable M=I, conservative) + matched fd4_5pt Stage-2 ──
    lh_cache = OUT_DIR / f"seed_{seed}_lehami_m2.pt"
    ck_lh = torch.load(run_dir / "E2E100ep_LeHami_latest.pt", map_location="cpu", weights_only=False)
    enc_lh = ConvEncoder64LeHami(32).to(device)
    enc_lh.load_state_dict(ck_lh["enc"], strict=True)
    enc_lh.eval()
    for p in enc_lh.parameters():
        p.requires_grad_(False)

    pred_lh = OPRPredictor(
        latent_dim=32, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=FD_DT_CLK, p_scale=1.0, n_fp_iters=3,
        metric_enabled=False, transverse_enabled=False,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=16, damping_mode="none",
    ).to(device)

    if lh_cache.exists():
        pred_lh.load_state_dict(torch.load(lh_cache, map_location=device, weights_only=False)["pred"], strict=True)
        pred_lh.eval()
        print(f"[MPC][LeHami][s={seed}] Loaded cached fd4-harmonized LeHami from {lh_cache}", flush=True)
    else:
        pred_lh.load_state_dict(ck_lh["pred"], strict=True)
        tr_lh = encode_ep_list(enc_lh, tr_eps, device)
        opt_lh = torch.optim.AdamW(pred_lh.parameters(), lr=3e-4, weight_decay=1e-4)
        sch_lh = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lh, T_max=harm_steps, eta_min=2e-5)
        rng = np.random.default_rng(61000 + seed)
        for step in range(1, harm_steps + 1):
            H = 14 if step <= 400 else 22
            valid_e = [e for e in tr_lh if len(e["q"]) >= H + 5]
            ch = rng.choice(len(valid_e), size=64, replace=True)
            q0_b, v0_b, qt_b, vt_b, u_b = [], [], [], [], []
            for idx in ch:
                ep = valid_e[int(idx)]
                qi = ep["q"][None].to(device)
                dtw = qi.new_full((1, qi.shape[1] - 1, 1), FD_DT_CLK)
                vi = centered_velocity_5pt(qi, dtw, order=4).squeeze(0)  # aligned with qi[:, 2:-2]
                q_in = qi.squeeze(0)[2:-2]
                s = int(rng.integers(0, len(q_in) - H))
                q0_b.append(q_in[s]); v0_b.append(vi[s])
                qt_b.append(q_in[s + 1 : s + 1 + H]); vt_b.append(vi[s + 1 : s + 1 + H])
                u_b.append(torch.from_numpy(ep["u"][s + 2 : s + 2 + H]).to(device))
            qc, vc = torch.stack(q0_b, 0), torch.stack(v0_b, 0)
            qt, vt, ut = torch.stack(qt_b, 0), torch.stack(vt_b, 0), torch.stack(u_b, 0)
            qs, vs = [], []
            for k in range(H):
                qc, vc, _ = pred_lh.step_qv(qc, vc, u=ut[:, k], dt=FD_DT_CLK)
                qs.append(qc); vs.append(vc)
            loss = (torch.stack(qs, 1) - qt).pow(2).mean() + (FD_DT_CLK ** 2) * (torch.stack(vs, 1) - vt).pow(2).mean()
            opt_lh.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(pred_lh.parameters(), 0.8)
            opt_lh.step(); sch_lh.step()
        pred_lh.eval()
        atomic_save_torch({"pred": pred_lh.state_dict()}, lh_cache)
        print(f"[MPC][LeHami][s={seed}] Finished fd4 harmonization (loss={loss.item():.5f})", flush=True)

    # ── 2. OPR-WM (G(q) + M1 scalar_exp + M2 fd4 controlled-flatness + M4 ConserveE) ──
    opr_cache = OUT_DIR / f"seed_{seed}_opr_m1234.pt"
    ck_opr = torch.load(run_dir / "E2E100ep_OPR_latest.pt", map_location="cpu", weights_only=False)
    enc_opr = ConvEncoder64LeHami(32).to(device)
    enc_opr.load_state_dict(ck_opr["enc"], strict=True)
    enc_opr.eval()
    for p in enc_opr.parameters():
        p.requires_grad_(False)

    pred_opr = OPRPredictor(
        latent_dim=32, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=FD_DT_CLK, p_scale=1.0, n_fp_iters=4,
        metric_enabled=True, transverse_enabled=True,
        kappa=0.20, beta_perp=0.22, bottleneck_dim=16,
        damping_mode="scalar_exp", transverse_conserve_energy=True,
    ).to(device)
    pred_opr.metric.max_beta = 0.28

    if opr_cache.exists():
        ock = torch.load(opr_cache, map_location=device, weights_only=False)
        pred_opr.load_state_dict(ock["pred"], strict=True)
        pred_opr.kappa = 0.20
        pred_opr.beta_perp = 0.22
        pred_opr.transverse_conserve_energy = True
        pred_opr.eval()
        dz_cal = ock["deadzone"]
        print(f"[MPC][OPR][s={seed}] Loaded cached M1-M4 OPR from {opr_cache}", flush=True)
    else:
        # Load Stage-1 conservative weights (missing onlyprojector/gamma_scale/gamma_bias)
        s1_sd = {k: v for k, v in ck_opr["pred"].items() if not k.startswith("projector.")}
        pred_opr.load_state_dict(s1_sd, strict=False)

        tr_opr = encode_ep_list(enc_opr, tr_eps, device)
        q_list, v_list = [], []
        for ep in tr_opr:
            qi = ep["q"][None].to(device)
            dtw = qi.new_full((1, qi.shape[1] - 1, 1), FD_DT_CLK)
            vi = centered_velocity_5pt(qi, dtw, order=4).squeeze(0).cpu()
            q_list.append(ep["q"][2:-2])
            v_list.append(vi)
        q_cat = torch.cat(q_list, 0).to(device)
        v_cat = torch.cat(v_list, 0).to(device)

        # Fit self-supervised DAE + absolute-v_perp deadzone on fd4 velocities
        proj = DenoisingManifoldProjector(latent_dim=32, hidden_dim=192, bottleneck_dim=16).to(device)
        q_std = q_cat.std(0, keepdim=True).clamp_min(1e-4)
        opt_p = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=1e-5)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=3000, eta_min=1e-4)
        rng = np.random.default_rng(62000 + seed)
        for _ in range(3000):
            idx = rng.integers(0, len(q_cat), size=256)
            qb, vb = q_cat[idx], v_cat[idx]
            sig = torch.empty((256, 1), device=device).uniform_(0.02, 0.25) * q_std
            _, vp, _ = proj.jr_jvp_and_vjp(qb, vb)
            lp = (
                (proj(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
                + 0.5 * (proj(qb) - qb).pow(2).mean()
                + 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
            )
            opt_p.zero_grad(set_to_none=True); lp.backward(); opt_p.step(); sch_p.step()
        proj.eval()
        sub = rng.choice(len(q_cat), size=min(12000, len(q_cat)), replace=False)
        dz_cal = proj.calibrate_deadzone(q_cat[sub], v_cat[sub], r_quantile=0.985, v_quantile=0.985, safety_mult=1.30)
        pred_opr.projector.load_state_dict(proj.state_dict())
        for p in pred_opr.projector.parameters():
            p.requires_grad_(False)
        pred_opr.gamma_scale.requires_grad_(False)
        pred_opr.gamma_bias.requires_grad_(False)

        # M2 + M4 Stage-2 Harmonization: fd4_5pt + 2 substeps + within-step controlled Hamiltonian flatness!
        trainable = [p for p in pred_opr.parameters() if p.requires_grad]
        opt_o = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
        sch_o = torch.optim.lr_scheduler.CosineAnnealingLR(opt_o, T_max=harm_steps, eta_min=2e-5)
        dt_sub = 0.5 * FD_DT_CLK

        for step in range(1, harm_steps + 1):
            H = 14 if step <= 400 else 22
            valid_e = [e for e in tr_opr if len(e["q"]) >= H + 5]
            ch = rng.choice(len(valid_e), size=48, replace=True)
            qw_b, vw_b, u_b = [], [], []
            for idx in ch:
                ep = valid_e[int(idx)]
                qi = ep["q"][None].to(device)
                dtw = qi.new_full((1, qi.shape[1] - 1, 1), FD_DT_CLK)
                vi = centered_velocity_5pt(qi, dtw, order=4).squeeze(0)
                q_in = qi.squeeze(0)[2:-2]
                s = int(rng.integers(0, len(q_in) - H))
                qw_b.append(q_in[s : s + H + 1])
                vw_b.append(vi[s : s + H + 1])
                u_b.append(torch.from_numpy(ep["u"][s + 2 : s + 2 + H]).to(device))
            qw_seq = torch.stack(qw_b, 0)  # (B, H+1, 32)
            vw_seq = torch.stack(vw_b, 0)  # (B, H+1, 32)
            ut = torch.stack(u_b, 0)       # (B, H, 1)

            qc, vc = qw_seq[:, 0], vw_seq[:, 0]
            ctx_z = qc.new_zeros((len(qc), 1))
            qs, vs = [], []
            for k in range(H):
                for _ in range(2):
                    qc, vc, _ = pred_opr.step_qv(qc, vc, u=ut[:, k], dt=dt_sub, context=ctx_z)
                qs.append(qc); vs.append(vc)
            loss_roll = (torch.stack(qs, 1) - qw_seq[:, 1:]).pow(2).mean() + (FD_DT_CLK ** 2) * (torch.stack(vs, 1) - vw_seq[:, 1:]).pow(2).mean()

            # Within-step controlled Hamiltonian conservation: delta_k H(u_k) = [K_{k+1} + V(q_{k+1}, u_k)] - [K_k + V(q_k, u_k)]
            B_sz = qw_seq.shape[0]
            wf_all = pred_opr.v_to_w(qw_seq.reshape(-1, 32), vw_seq.reshape(-1, 32))
            K_all = 0.5 * wf_all.pow(2).sum(-1).reshape(B_sz, H + 1)
            ae_k = pred_opr.act_emb(ut.reshape(B_sz * H, 1))
            V_start = pred_opr.V_net(torch.cat([qw_seq[:, :-1].reshape(B_sz * H, 32), ae_k], -1)).reshape(B_sz, H)
            V_end = pred_opr.V_net(torch.cat([qw_seq[:, 1:].reshape(B_sz * H, 32), ae_k], -1)).reshape(B_sz, H)
            dH_step = (K_all[:, 1:] + V_end) - (K_all[:, :-1] + V_start)
            E_cum = torch.cat([dH_step.new_zeros(B_sz, 1), dH_step.cumsum(dim=1)], dim=1)
            loss_flat = (E_cum.var(dim=1, unbiased=False) / K_all.mean(dim=1).clamp_min(1e-4).pow(2)).mean()

            loss = loss_roll + 1.5 * loss_flat
            opt_o.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.8)
            opt_o.step(); sch_o.step()

        pred_opr.eval()
        atomic_save_torch({"pred": pred_opr.state_dict(), "deadzone": dz_cal}, opr_cache)
        print(
            f"[MPC][OPR][s={seed}] Finished M2+M4 Stage-2 (roll={loss_roll.item():.5f} flat={loss_flat.item():.5f}, dz={dz_cal})",
            flush=True,
        )

    return (enc_lh, pred_lh), (enc_opr, pred_opr, dz_cal)


# ── Closed-Loop Anchor, Zero-Shot Friction Identification & 24-Episode-Batched GPU CEM ──

@torch.no_grad()
def m3_controlled_anchor_batch(
    pred: OPRPredictor,
    q_recent5: torch.Tensor,
    u_last2: torch.Tensor,
    gamma_clk_vec: torch.Tensor,
    n_substeps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """M3 causal anchor across E parallel episodes from observed q_{t-4..t} and applied u_{t-2}, u_{t-1}."""
    E = q_recent5.shape[0]
    dt5 = q_recent5.new_full((E, 4, 1), FD_DT_CLK)
    vc = centered_velocity_5pt(q_recent5, dt5, order=4)[:, 0]  # (E, 32), exact fd4 at t-2
    qc = q_recent5[:, 2]
    ctx = gamma_clk_vec.view(E, 1)
    dt_sub = FD_DT_CLK / float(n_substeps)
    for j in range(2):
        u_t = u_last2[:, j : j + 1]
        for _ in range(n_substeps):
            qc, vc, _ = pred.step_qv(qc, vc, u=u_t, dt=dt_sub, context=ctx)
    return q_recent5[:, -1], vc


@torch.no_grad()
def plan_cem_opr_or_lehami_batch(
    pred: OPRPredictor,
    q0: torch.Tensor,
    v0: torch.Tensor,
    q_goal: torch.Tensor,
    d_scale_vec: torch.Tensor,
    gamma_clk_vec: torch.Tensor,
    n_substeps: int,
    prev_mean_blocks: np.ndarray | None,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Episode-batched GPU CEM planning with scale-invariant goal-gated velocity braking."""
    t0 = time.perf_counter()
    E = q0.shape[0]
    N = CEM_SAMPLES
    n_blocks = PLAN_HORIZON // ACTION_BLOCK
    if prev_mean_blocks is not None:
        shift = max(1, REPLAN_EVERY // ACTION_BLOCK)
        mean = np.concatenate([prev_mean_blocks[:, shift:], np.zeros((E, shift), dtype=np.float32)], axis=1)
        init_std = 0.9
    else:
        mean = np.zeros((E, n_blocks), dtype=np.float32)
        init_std = 2.4
    std = np.full((E, n_blocks), init_std, dtype=np.float32)

    dt_sub = FD_DT_CLK / float(n_substeps)
    q0_rep = q0[:, None, :].expand(E, N, 32).reshape(E * N, 32)
    v0_rep = v0[:, None, :].expand(E, N, 32).reshape(E * N, 32)
    qg_rep = q_goal[:, None, :].expand(E, N, 32).reshape(E * N, 32)
    ds_rep = d_scale_vec[:, None].expand(E, N).reshape(E * N).clamp_min(1e-4)
    ctx_rep = gamma_clk_vec.view(E, 1, 1).expand(E, N, 1).reshape(E * N, 1)
    weights = (0.96 ** torch.arange(PLAN_HORIZON - 1, -1, -1, device=device, dtype=torch.float32))
    weights[-4:] = weights[-4:] + 2.5
    ep_arange = np.arange(E)[:, None]

    for _ in range(CEM_ITERS):
        cand_blk = np.clip(
            rng.normal(loc=mean[:, None, :], scale=std[:, None, :], size=(E, N, n_blocks)),
            -U_MAX,
            U_MAX,
        ).astype(np.float32)
        cand_blk[:, 0, :] = mean
        u_seq = torch.from_numpy(np.repeat(cand_blk, ACTION_BLOCK, axis=2)[:, :, :PLAN_HORIZON]).to(device).reshape(E * N, PLAN_HORIZON)

        qc = q0_rep
        vc = v0_rep
        cost = torch.zeros(E * N, device=device, dtype=torch.float32)
        for k in range(PLAN_HORIZON):
            uk = u_seq[:, k : k + 1]
            for _ in range(n_substeps):
                qc, vc, _ = pred.step_qv(qc, vc, u=uk, dt=dt_sub, context=ctx_rep)
            d_pos = (qc - qg_rep).pow(2).sum(dim=-1)
            near_goal = torch.exp(-d_pos / (0.18 * ds_rep))
            step_c = d_pos + (1.8 * near_goal * (FD_DT_CLK ** 2)) * vc.pow(2).sum(dim=-1)
            cost = cost + weights[k] * step_c + 1e-3 * uk.squeeze(-1).pow(2)

        c_np = cost.view(E, N).cpu().numpy()
        finite = np.isfinite(c_np)
        if not finite.all():
            c_np = np.where(finite, c_np, 1e18)
        top_idx = np.argsort(c_np, axis=1)[:, :CEM_TOPK]
        elites = cand_blk[ep_arange, top_idx]
        mean = elites.mean(axis=1)
        std = elites.std(axis=1) + 0.05

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms_per_ep = ((time.perf_counter() - t0) * 1000.0) / float(E)
    return mean, ms_per_ep


@torch.no_grad()
def plan_cem_lewm_batch(
    pred: LeWMARPredictor32D,
    z_ctx3: torch.Tensor,
    z_goal: torch.Tensor,
    prev_mean_blocks: np.ndarray | None,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    E = z_ctx3.shape[0]
    N = CEM_SAMPLES
    n_blocks = PLAN_HORIZON // ACTION_BLOCK
    if prev_mean_blocks is not None:
        shift = max(1, REPLAN_EVERY // ACTION_BLOCK)
        mean = np.concatenate([prev_mean_blocks[:, shift:], np.zeros((E, shift), dtype=np.float32)], axis=1)
        init_std = 0.9
    else:
        mean = np.zeros((E, n_blocks), dtype=np.float32)
        init_std = 2.4
    std = np.full((E, n_blocks), init_std, dtype=np.float32)

    zc0_rep = z_ctx3[:, None, :, :].expand(E, N, 3, 32).reshape(E * N, 3, 32)
    zg_rep = z_goal[:, None, :].expand(E, N, 32).reshape(E * N, 32)
    weights = (0.96 ** torch.arange(PLAN_HORIZON - 1, -1, -1, device=device, dtype=torch.float32))
    weights[-4:] = weights[-4:] + 2.5
    ep_arange = np.arange(E)[:, None]

    for _ in range(CEM_ITERS):
        cand_blk = np.clip(
            rng.normal(loc=mean[:, None, :], scale=std[:, None, :], size=(E, N, n_blocks)),
            -U_MAX,
            U_MAX,
        ).astype(np.float32)
        cand_blk[:, 0, :] = mean
        u_seq = torch.from_numpy(np.repeat(cand_blk, ACTION_BLOCK, axis=2)[:, :, :PLAN_HORIZON]).to(device).reshape(E * N, PLAN_HORIZON)

        zc = zc0_rep
        cost = torch.zeros(E * N, device=device, dtype=torch.float32)
        for k in range(PLAN_HORIZON):
            uk = u_seq[:, k : k + 1]
            zn = pred.step(zc, uk)
            zc = torch.cat([zc[:, 1:], zn.unsqueeze(1)], dim=1)
            step_c = (zn - zg_rep).pow(2).sum(dim=-1)
            cost = cost + weights[k] * step_c + 1e-3 * uk.squeeze(-1).pow(2)

        c_np = cost.view(E, N).cpu().numpy()
        top_idx = np.argsort(c_np, axis=1)[:, :CEM_TOPK]
        elites = cand_blk[ep_arange, top_idx]
        mean = elites.mean(axis=1)
        std = elites.std(axis=1) + 0.05

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms_per_ep = ((time.perf_counter() - t0) * 1000.0) / float(E)
    return mean, ms_per_ep


@torch.no_grad()
def plan_cem_true_physics_batch(
    th_vec: np.ndarray,
    om_vec: np.ndarray,
    L_vec: np.ndarray,
    m_vec: np.ndarray,
    b_assumed: float,
    prev_mean_blocks: np.ndarray | None,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    E = len(th_vec)
    N = CEM_SAMPLES
    n_blocks = PLAN_HORIZON // ACTION_BLOCK
    if prev_mean_blocks is not None:
        shift = max(1, REPLAN_EVERY // ACTION_BLOCK)
        mean = np.concatenate([prev_mean_blocks[:, shift:], np.zeros((E, shift), dtype=np.float32)], axis=1)
        init_std = 0.9
    else:
        mean = np.zeros((E, n_blocks), dtype=np.float32)
        init_std = 2.4
    std = np.full((E, n_blocks), init_std, dtype=np.float32)
    weights = (0.96 ** torch.arange(PLAN_HORIZON - 1, -1, -1, device=device, dtype=torch.float32))
    weights[-4:] = weights[-4:] + 2.5

    th0_rep = torch.from_numpy(np.repeat(th_vec.astype(np.float32), N)).to(device)
    om0_rep = torch.from_numpy(np.repeat(om_vec.astype(np.float32), N)).to(device)
    inv_I_rep = torch.from_numpy(np.repeat((1.0 / (m_vec * L_vec * L_vec)).astype(np.float32), N)).to(device)
    gL_rep = torch.from_numpy(np.repeat((G / L_vec).astype(np.float32), N)).to(device)
    ep_arange = np.arange(E)[:, None]

    for _ in range(CEM_ITERS):
        cand_blk = np.clip(
            rng.normal(loc=mean[:, None, :], scale=std[:, None, :], size=(E, N, n_blocks)),
            -U_MAX,
            U_MAX,
        ).astype(np.float32)
        cand_blk[:, 0, :] = mean
        u_seq = torch.from_numpy(np.repeat(cand_blk, ACTION_BLOCK, axis=2)[:, :, :PLAN_HORIZON]).to(device).reshape(E * N, PLAN_HORIZON)
        ths, oms = batched_true_rk4_rollout_multi(th0_rep, om0_rep, inv_I_rep, gL_rep, b_assumed, u_seq)
        d_up = 1.0 + torch.cos(ths)
        near_goal = torch.exp(-d_up / 0.25)
        step_c = d_up + (0.20 * near_goal) * oms.pow(2) + 1e-3 * u_seq.pow(2)
        cost = (step_c * weights.unsqueeze(0)).sum(dim=1).view(E, N).cpu().numpy()
        top_idx = np.argsort(cost, axis=1)[:, :CEM_TOPK]
        elites = cand_blk[ep_arange, top_idx]
        mean = elites.mean(axis=1)
        std = elites.std(axis=1) + 0.05

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return mean, ((time.perf_counter() - t0) * 1000.0) / float(E)


def score_closed_loop_trajectory(thetas: list[float], omegas: list[float], b_hat: float | None, b_true: float, ms_list: list[float]) -> dict[str, Any]:
    th_arr = np.asarray(thetas, dtype=np.float64)
    om_arr = np.asarray(omegas, dtype=np.float64)
    err_pi = np.abs(wrap_pi(th_arr - np.pi))

    ctrl_err = err_pi[PASSIVE_FRAMES:]
    ctrl_om = np.abs(om_arr[PASSIVE_FRAMES:])

    tail_hold = bool(np.all((err_pi[-10:] < 0.25) & (np.abs(om_arr[-10:]) < 1.0)))

    in_basin = (ctrl_err < 0.20) & (ctrl_om < 1.0)
    max_streak, cur = 0, 0
    for ok in in_basin:
        cur = cur + 1 if ok else 0
        if cur > max_streak:
            max_streak = cur
    reached_5f = bool(max_streak >= 5)

    return {
        "sustained_final_1s_hold": float(tail_hold),
        "reached_0p5s_official_tol": float(reached_5f),
        "final_1s_angle_err_rad": float(np.mean(err_pi[-10:])),
        "final_1s_omega_abs": float(np.mean(np.abs(om_arr[-10:]))),
        "min_angle_err_rad": float(np.min(ctrl_err)),
        "b_hat": None if b_hat is None else float(b_hat),
        "b_true": float(b_true),
        "replan_ms_mean": float(np.mean(ms_list)) if ms_list else 0.0,
    }


@torch.no_grad()
def run_closed_loop_suite_for_arm(
    arm_kind: str,
    model_pack: Any,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    rng = np.random.default_rng(80000 + seed * 101)
    by_b: dict[str, Any] = {}

    ep_specs = [(L, m, th0) for (L, m) in TEST_CELLS for th0 in RELEASE_ANGLES]
    E = len(ep_specs)
    L_vec = np.array([s[0] for s in ep_specs], dtype=np.float64)
    m_vec = np.array([s[1] for s in ep_specs], dtype=np.float64)
    rod_vec = [rod_pixels(L) for L, _, _ in ep_specs]
    bob_vec = [bob_radius(m) for _, m, _ in ep_specs]

    goal_u8 = np.stack([render_frame_64(np.pi, rod_vec[e], bob_vec[e]) for e in range(E)], axis=0)
    goal_t = torch.from_numpy(goal_u8).to(device).permute(0, 3, 1, 2).float().div_(255.0)

    if arm_kind == "E2E_LeWM_MPC":
        enc_w, pred_w = model_pack
        z_goal = enc_w(goal_t)  # (E, 32)
    elif arm_kind == "E2E_LeHami_MPC":
        enc_h, pred_h = model_pack
        q_goal = enc_h(goal_t)
    elif arm_kind in ("OPR_Conservative_MPC", "OPR_OnlineM1_MPC", "OPR_OracleB_MPC"):
        enc_o, pred_o, _ = model_pack
        q_goal = enc_o(goal_t)

    for b_true in B_TIERS:
        th_cur = np.array([s[2] for s in ep_specs], dtype=np.float64)
        om_cur = np.zeros(E, dtype=np.float64)
        thetas_ep = [[float(th_cur[e])] for e in range(E)]
        omegas_ep = [[0.0] for e in range(E)]
        applied_u_hist: list[np.ndarray] = []
        frames_hist: list[torch.Tensor] = []  # each element: (E, 3, 64, 64)

        def observe_all(th_arr: np.ndarray) -> None:
            px_b = np.stack([render_frame_64(float(th_arr[e]), rod_vec[e], bob_vec[e]) for e in range(E)], axis=0)
            frames_hist.append(torch.from_numpy(px_b).to(device).permute(0, 3, 1, 2).float().div_(255.0))

        observe_all(th_cur)

        # Phase 1: Initial 1.7s Passive Observation Window (PASSIVE_FRAMES - 1 = 17 transitions, u = 0)
        for _ in range(PASSIVE_FRAMES - 1):
            for e in range(E):
                th_cur[e], om_cur[e] = plant_step_damped(th_cur[e], om_cur[e], L_vec[e], m_vec[e], 0.0, b_true)
                thetas_ep[e].append(float(th_cur[e]))
                omegas_ep[e].append(float(om_cur[e]))
            applied_u_hist.append(np.zeros(E, dtype=np.float32))
            observe_all(th_cur)

        # Online Zero-Shot Friction Identification & Observation-Only Latent Distance Scale at frame 17
        b_hat_arr: list[float | None] = [None] * E
        gamma_clk_vec = torch.zeros(E, device=device, dtype=torch.float32)
        d_scale_vec = torch.ones(E, device=device, dtype=torch.float32)
        if arm_kind in ("E2E_LeHami_MPC", "OPR_Conservative_MPC", "OPR_OnlineM1_MPC", "OPR_OracleB_MPC"):
            pass_t = torch.stack(frames_hist, dim=1)  # (E, 18, 3, 64, 64)
            enc_cur = enc_h if arm_kind == "E2E_LeHami_MPC" else enc_o
            q_pass = enc_cur(pass_t.reshape(E * PASSIVE_FRAMES, 3, 64, 64)).reshape(E, PASSIVE_FRAMES, 32)
            d_scale_vec = (q_pass - q_goal.unsqueeze(1)).pow(2).sum(dim=-1).amax(dim=1).clamp_min(1e-4)

        if arm_kind == "OPR_OnlineM1_MPC":
            dt_pass = q_pass.new_full((E, PASSIVE_FRAMES - 1, 1), FD_DT_CLK)
            gam_raw, _, se_t = estimate_riemannian_history_damping(
                pred_o, q_pass, dt_pass, deriv_order=4, cond_max=30.0
            )
            gam_gated = gate_damping_by_se(gam_raw, se_t, z_thresh=2.0).squeeze(-1)  # (E,)
            gamma_clk_vec = gam_gated.float()
            b_hat_arr = [float(v) for v in (gamma_clk_vec * CLK_TO_B_SEC).cpu().numpy()]
        elif arm_kind == "OPR_OracleB_MPC":
            b_hat_arr = [float(b_true)] * E
            gamma_clk_vec = torch.full((E,), float(b_true / CLK_TO_B_SEC), device=device, dtype=torch.float32)
        elif arm_kind in ("OPR_Conservative_MPC", "E2E_LeHami_MPC"):
            b_hat_arr = [0.0] * E

        # Phase 2: Closed-Loop Receding-Horizon CEM Control across all E=24 episodes simultaneously
        prev_mean_blk: np.ndarray | None = None
        ms_list: list[float] = []
        cur_block_u = np.zeros((E, REPLAN_EVERY), dtype=np.float32)

        for c_step in range(CONTROL_STEPS):
            if c_step % REPLAN_EVERY == 0:
                if arm_kind == "ZeroTorque_Floor":
                    cur_block_u = np.zeros((E, REPLAN_EVERY), dtype=np.float32)
                elif arm_kind == "TruePhysics_Oracle":
                    prev_mean_blk, ms = plan_cem_true_physics_batch(
                        th_cur, om_cur, L_vec, m_vec, b_true, prev_mean_blk, rng, device
                    )
                    ms_list.append(ms)
                    cur_block_u = np.repeat(prev_mean_blk, ACTION_BLOCK, axis=1)[:, :REPLAN_EVERY]
                elif arm_kind == "E2E_LeWM_MPC":
                    f3 = torch.stack(frames_hist[-3:], dim=1)  # (E, 3, 3, 64, 64)
                    z3 = enc_w(f3.reshape(E * 3, 3, 64, 64)).reshape(E, 3, 32)
                    prev_mean_blk, ms = plan_cem_lewm_batch(pred_w, z3, z_goal, prev_mean_blk, rng, device)
                    ms_list.append(ms)
                    cur_block_u = np.repeat(prev_mean_blk, ACTION_BLOCK, axis=1)[:, :REPLAN_EVERY]
                elif arm_kind == "E2E_LeHami_MPC":
                    f5 = torch.stack(frames_hist[-5:], dim=1)
                    q5 = enc_h(f5.reshape(E * 5, 3, 64, 64)).reshape(E, 5, 32)
                    u_last2 = torch.from_numpy(np.stack(applied_u_hist[-2:], axis=1)).to(device)
                    q_cur, v_cur = m3_controlled_anchor_batch(pred_h, q5, u_last2, gamma_clk_vec, n_substeps=1)
                    prev_mean_blk, ms = plan_cem_opr_or_lehami_batch(
                        pred_h, q_cur, v_cur, q_goal, d_scale_vec, gamma_clk_vec, 1, prev_mean_blk, rng, device
                    )
                    ms_list.append(ms)
                    cur_block_u = np.repeat(prev_mean_blk, ACTION_BLOCK, axis=1)[:, :REPLAN_EVERY]
                else:
                    f5 = torch.stack(frames_hist[-5:], dim=1)
                    q5 = enc_o(f5.reshape(E * 5, 3, 64, 64)).reshape(E, 5, 32)
                    u_last2 = torch.from_numpy(np.stack(applied_u_hist[-2:], axis=1)).to(device)
                    q_cur, v_cur = m3_controlled_anchor_batch(pred_o, q5, u_last2, gamma_clk_vec, n_substeps=2)
                    prev_mean_blk, ms = plan_cem_opr_or_lehami_batch(
                        pred_o, q_cur, v_cur, q_goal, d_scale_vec, gamma_clk_vec, 2, prev_mean_blk, rng, device
                    )
                    ms_list.append(ms)
                    cur_block_u = np.repeat(prev_mean_blk, ACTION_BLOCK, axis=1)[:, :REPLAN_EVERY]

            u_col = cur_block_u[:, c_step % REPLAN_EVERY]
            for e in range(E):
                th_cur[e], om_cur[e] = plant_step_damped(th_cur[e], om_cur[e], L_vec[e], m_vec[e], float(u_col[e]), b_true)
                thetas_ep[e].append(float(th_cur[e]))
                omegas_ep[e].append(float(om_cur[e]))
            applied_u_hist.append(u_col.copy())
            observe_all(th_cur)

        ep_metrics = [
            score_closed_loop_trajectory(thetas_ep[e], omegas_ep[e], b_hat_arr[e], b_true, ms_list)
            for e in range(E)
        ]
        b_hats = [m["b_hat"] for m in ep_metrics if m["b_hat"] is not None]
        by_b[f"{b_true:g}"] = {
            "n_episodes": len(ep_metrics),
            "sustained_final_1s_hold_rate": float(np.mean([m["sustained_final_1s_hold"] for m in ep_metrics])),
            "reached_0p5s_official_tol_rate": float(np.mean([m["reached_0p5s_official_tol"] for m in ep_metrics])),
            "final_1s_angle_err_rad": float(np.mean([m["final_1s_angle_err_rad"] for m in ep_metrics])),
            "final_1s_omega_abs": float(np.mean([m["final_1s_omega_abs"] for m in ep_metrics])),
            "replan_ms_mean": float(np.mean([m["replan_ms_mean"] for m in ep_metrics])),
            "b_hat_median": float(np.median(b_hats)) if b_hats else None,
            "b_hat_rmse": float(np.sqrt(np.mean([(bh - b_true) ** 2 for bh in b_hats]))) if b_hats else None,
        }

    all_hold = float(np.mean([by_b[f"{b:g}"]["sustained_final_1s_hold_rate"] for b in B_TIERS]))
    damped_hold = float(np.mean([by_b[f"{b:g}"]["sustained_final_1s_hold_rate"] for b in B_TIERS if b > 0]))
    all_ang = float(np.mean([by_b[f"{b:g}"]["final_1s_angle_err_rad"] for b in B_TIERS]))
    return {
        "overall_sustained_hold_rate": all_hold,
        "damped_only_sustained_hold_rate": damped_hold,
        "overall_final_1s_angle_err_rad": all_ang,
        "by_b": by_b,
    }


def main() -> None:
    global CONTROL_STEPS, ACTION_BLOCK, REPLAN_EVERY, PLAN_HORIZON, CEM_SAMPLES, CEM_ITERS, CEM_TOPK
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lewm-steps", type=int, default=15000)
    p.add_argument("--harm-steps", type=int, default=900)
    p.add_argument("--control-steps", type=int, default=56)
    p.add_argument("--action-block", type=int, default=1)
    p.add_argument("--replan-every", type=int, default=2)
    p.add_argument("--plan-horizon", type=int, default=26)
    p.add_argument("--cem-samples", type=int, default=300)
    p.add_argument("--cem-iters", type=int, default=14)
    p.add_argument("--cem-topk", type=int, default=30)
    p.add_argument("--skip-oracle", action="store_true")
    p.add_argument("--out-tag", type=str, default="goalgated")
    args = p.parse_args()

    CONTROL_STEPS = int(args.control_steps)
    ACTION_BLOCK = int(args.action_block)
    REPLAN_EVERY = int(args.replan_every)
    PLAN_HORIZON = int(args.plan_horizon)
    CEM_SAMPLES = int(args.cem_samples)
    CEM_ITERS = int(args.cem_iters)
    CEM_TOPK = int(args.cem_topk)

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[P3-MPC] Starting Unknown-Friction Online ID + Closed-Loop Latent MPC on {device} "
        f"(seeds={args.seeds}, ctrl={CONTROL_STEPS}, block={ACTION_BLOCK}, replan={REPLAN_EVERY}, H={PLAN_HORIZON}, CEM={CEM_SAMPLES}x{CEM_ITERS})",
        flush=True,
    )

    swing_spec = next(s for s in ENV_SPECS if s["name"] == "pendulum_swingup")
    episodes = load_env_episodes(swing_spec)
    tr_eps = episodes["train"]

    # 0. Reference Floor & True-Physics Oracle Ceiling
    if args.skip_oracle:
        ref_floor, ref_oracle = {}, {}
    else:
        print("\n[P3-MPC] Evaluating ZeroTorque_Floor & TruePhysics_Oracle ceiling...", flush=True)
        ref_floor = run_closed_loop_suite_for_arm("ZeroTorque_Floor", None, seed=0, device=device)
        ref_oracle = run_closed_loop_suite_for_arm("TruePhysics_Oracle", None, seed=0, device=device)
        print(
            f"  ZeroTorque_Floor  : hold={ref_floor['overall_sustained_hold_rate']:.1%} | "
            f"TruePhysics_Oracle: hold={ref_oracle['overall_sustained_hold_rate']:.1%} "
            + " ".join(f"b={b:g}:{ref_oracle['by_b'][f'{b:g}']['sustained_final_1s_hold_rate']:.1%}({ref_oracle['by_b'][f'{b:g}']['reached_0p5s_official_tol_rate']:.1%})" for b in B_TIERS),
            flush=True,
        )

    per_seed: dict[str, Any] = {}
    learned_arm_names = [
        "E2E_LeWM_MPC",
        "E2E_LeHami_MPC",
        "OPR_Conservative_MPC",
        "OPR_OnlineM1_MPC",
        "OPR_OracleB_MPC",
    ]

    for seed in args.seeds:
        ts = time.time()
        print(f"\n==================== [P3-MPC] SEED {seed} ====================", flush=True)
        lewm_pack = train_or_load_lewm_15k(seed, tr_eps, device=device, pix_steps=args.lewm_steps)
        lh_pack, opr_pack = prepare_lehami_and_opr_m1234(seed, tr_eps, device=device, harm_steps=args.harm_steps)

        seed_arms = {
            "E2E_LeWM_MPC": run_closed_loop_suite_for_arm("E2E_LeWM_MPC", lewm_pack, seed, device),
            "E2E_LeHami_MPC": run_closed_loop_suite_for_arm("E2E_LeHami_MPC", lh_pack, seed, device),
            "OPR_Conservative_MPC": run_closed_loop_suite_for_arm("OPR_Conservative_MPC", opr_pack, seed, device),
            "OPR_OnlineM1_MPC": run_closed_loop_suite_for_arm("OPR_OnlineM1_MPC", opr_pack, seed, device),
            "OPR_OracleB_MPC": run_closed_loop_suite_for_arm("OPR_OracleB_MPC", opr_pack, seed, device),
        }

        for aname, ares in seed_arms.items():
            b_str = " ".join(
                f"b={b:g}:{ares['by_b'][f'{b:g}']['sustained_final_1s_hold_rate']:.1%}({ares['by_b'][f'{b:g}']['final_1s_angle_err_rad']:.2f}r)"
                for b in B_TIERS
            )
            print(
                f"  [s={seed}] {aname:22s} | AllHold={ares['overall_sustained_hold_rate']:.1%} "
                f"DampedHold={ares['damped_only_sustained_hold_rate']:.1%} | {b_str}",
                flush=True,
            )

        b_id_str = " ".join(
            f"b={b:g}->hat={seed_arms['OPR_OnlineM1_MPC']['by_b'][f'{b:g}']['b_hat_median']:.3f}(rmse={seed_arms['OPR_OnlineM1_MPC']['by_b'][f'{b:g}']['b_hat_rmse']:.3f})"
            for b in B_TIERS
        )
        print(f"  [s={seed}] Online M1 Zero-Shot b_hat: {b_id_str}", flush=True)

        per_seed[f"seed_{seed}"] = {
            "seed": seed,
            "wall_sec": round(time.time() - ts, 2),
            "arms": seed_arms,
        }
        # Save incremental checkpoint summary after each seed
        suffix = f"_{args.out_tag}" if args.out_tag else ""
        atomic_save_json(
            {"partial_seeds_completed": list(per_seed.keys()), "ref_floor": ref_floor, "ref_oracle": ref_oracle, "per_seed": per_seed},
            OUT_DIR / f"summary_p3_latent_mpc{suffix}_partial.json",
        )

    agg: dict[str, Any] = {}
    for aname in learned_arm_names:
        agg[aname] = {
            "overall_sustained_hold_rate": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["overall_sustained_hold_rate"] for s in args.seeds]),
            "damped_only_sustained_hold_rate": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["damped_only_sustained_hold_rate"] for s in args.seeds]),
            "overall_final_1s_angle_err_rad": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["overall_final_1s_angle_err_rad"] for s in args.seeds]),
            "by_b": {
                f"{b:g}": {
                    "sustained_final_1s_hold_rate": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["sustained_final_1s_hold_rate"] for s in args.seeds]),
                    "reached_0p5s_official_tol_rate": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["reached_0p5s_official_tol_rate"] for s in args.seeds]),
                    "final_1s_angle_err_rad": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["final_1s_angle_err_rad"] for s in args.seeds]),
                    "final_1s_omega_abs": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["final_1s_omega_abs"] for s in args.seeds]),
                    "replan_ms_mean": mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["replan_ms_mean"] for s in args.seeds]),
                    "b_hat_median": (
                        mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["b_hat_median"] for s in args.seeds])
                        if per_seed[f"seed_{args.seeds[0]}"]["arms"][aname]["by_b"][f"{b:g}"]["b_hat_median"] is not None
                        else None
                    ),
                    "b_hat_rmse": (
                        mean_std([per_seed[f"seed_{s}"]["arms"][aname]["by_b"][f"{b:g}"]["b_hat_rmse"] for s in args.seeds])
                        if per_seed[f"seed_{args.seeds[0]}"]["arms"][aname]["by_b"][f"{b:g}"]["b_hat_rmse"] is not None
                        else None
                    ),
                }
                for b in B_TIERS
            },
        }

    suffix = f"_{args.out_tag}" if args.out_tag else ""
    out_path = OUT_DIR / f"summary_p3_latent_mpc{suffix}_3seed.json"
    atomic_save_json(
        {
            "suite": "P3_UnknownFriction_OnlineM1_ClosedLoop_LatentMPC_3Seeds",
            "planner_config": {
                "action_block": ACTION_BLOCK,
                "replan_every": REPLAN_EVERY,
                "plan_horizon": PLAN_HORIZON,
                "cem_samples": CEM_SAMPLES,
                "cem_iters": CEM_ITERS,
                "cem_topk": CEM_TOPK,
            },
            "seeds": args.seeds,
            "b_tiers": B_TIERS,
            "test_cells_L_m": TEST_CELLS,
            "release_angles": RELEASE_ANGLES,
            "wall_sec": round(time.time() - t0, 2),
            "reference_zero_torque_floor": ref_floor,
            "reference_true_physics_oracle": ref_oracle,
            "aggregate_3seed": agg,
            "per_seed": per_seed,
        },
        out_path,
    )
    print(f"\n[P3-MPC] COMPLETED all seeds in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

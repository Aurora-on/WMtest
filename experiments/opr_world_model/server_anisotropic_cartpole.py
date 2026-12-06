"""Tier-3 Server Benchmark: Anisotropic Partial-DOF Pivot-Damped Cart-Pole (64x64 RGB).

Physics (upstream Gymnasium / Florian 2007 Cart-Pole with frictionless rail F_x = 0
and multi-regime pivot friction tau_theta = -b_theta * thetadot):
  - Configuration-dependent mass matrix M(theta) in (x, theta)
  - Cyclic coordinate x => horizontal canonical momentum
        p_x = (M + m) * xdot + m * l * cos(theta) * thetadot
    is EXACTLY CONSERVED (dp_x/dt = 0) even when b_theta > 0!
  - Pole swing energy decays at dE/dt = -b_theta * thetadot^2 <= 0.

Compares in 16-dimensional visual latent space (from 64x64 RGB videos, zero physical labels):
  1. SepH_Conservative (LeHami separable baseline: misses M(theta) & pivot damping)
  2. OPR_ScalarPort (Isotropic scalar gamma: damps pole, BUT falsely brakes p_x -> 0!)
  3. OPR_CayleyRank1 (Riemannian G(q) + Deadzone Transverse + LowRankCayleyPort(rank=1):
     learns the 1D pivot dissipation subspace B(q, c), damping pole oscillation while
     preserving horizontal cart momentum p_x in the frictionless nullspace ker(B^T)!)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from opr_models import (
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)

SSD = Path("/home/weizhixin/ssd")
SIGREG_FILE = SSD / "normal_dof_20261119T065908Z/v2/third_party/le-wm/module.py"

# Upstream cart_pole.py physical constants & renderer parameters
M_CART = 1.0
M_POLE = 0.25   # 0.25 gives crisp inertial coupling & identifiable energy balance
G = 9.8
HALF_LEN = 0.5
DT = 0.04       # 96 frames = 3.84s (~3.2 pole swings while cart glides across canvas)
SUBSTEPS = 40
CANVAS = 1.6
IMG_SIZE = 64
CART_W, CART_H = 0.5, 0.3
POLE_W = 0.12
AXLE_R = 0.06
BACKGROUND = np.array([1.0, 1.0, 1.0])
TRACK_RGB = np.array([0.0, 0.0, 0.0])
CART_RGB = np.array([0.0, 0.0, 0.0])
POLE_RGB = np.array([202, 152, 101]) / 255.0
AXLE_RGB = np.array([129, 132, 203]) / 255.0

HISTORY = 21
B_REGIMES = (0.0, 0.05, 0.15, 0.35)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_sigreg() -> nn.Module:
    spec = importlib.util.spec_from_file_location("_pinned_sigreg_cp", SIGREG_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SIGReg(knots=17, num_proj=256)


# ── Exact Pivot-Damped Cart-Pole Mechanics & 64x64 Renderer ─────────────────

def pivot_damped_accel(theta: float, thetadot: float, b_theta: float) -> tuple[float, float]:
    """Exact Euler-Lagrange acceleration for F_x = 0, tau_theta = -b_theta * thetadot.
    Equations:
      (M + m) x'' + m l cos(th) th'' - m l sin(th) th'^2 = 0      (=> dp_x/dt == 0!)
      m l cos(th) x'' + (4/3) m l^2 th'' - m g l sin(th) = -b_theta * th'
    """
    total = M_CART + M_POLE
    ml = M_POLE * HALF_LEN
    c, s = math.cos(theta), math.sin(theta)
    # Substitute x'' = (ml * s * th'^2 - ml * c * th'') / total into 2nd eq:
    denom = (4.0 / 3.0) * M_POLE * (HALF_LEN ** 2) - (ml * c) ** 2 / total
    rhs = M_POLE * G * HALF_LEN * s - b_theta * thetadot - (ml * c / total) * (ml * s * (thetadot ** 2))
    thetaacc = rhs / denom
    xacc = (ml * s * (thetadot ** 2) - ml * c * thetaacc) / total
    return xacc, thetaacc


def simulate_episode(y0: np.ndarray, b_theta: float, n_frames: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Return traj (T, 4) [x, phi, xdot, phidot] with phi = theta - pi, and canonical (x, phi, p_x, p_theta)."""
    h = DT / SUBSTEPS
    y = y0.astype(np.float64).copy()  # [x, theta, xdot, thetadot]

    def deriv(st):
        xa, tha = pivot_damped_accel(float(st[1]), float(st[3]), b_theta)
        return np.array([st[2], st[3], xa, tha], dtype=np.float64)

    raw = np.empty((n_frames, 4), dtype=np.float64)
    for t in range(n_frames):
        raw[t] = y
        for _ in range(SUBSTEPS):
            k1 = deriv(y)
            k2 = deriv(y + 0.5 * h * k1)
            k3 = deriv(y + 0.5 * h * k2)
            k4 = deriv(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    x = raw[:, 0]
    th = raw[:, 1]
    phi = th - math.pi
    xd = raw[:, 2]
    thd = raw[:, 3]
    px = (M_CART + M_POLE) * xd + M_POLE * HALF_LEN * np.cos(th) * thd
    pth = M_POLE * HALF_LEN * np.cos(th) * xd + (4.0 / 3.0) * M_POLE * (HALF_LEN ** 2) * thd
    state_canon = np.stack([x, phi, px, pth], axis=-1)
    state_kin = np.stack([x, phi, xd, thd], axis=-1)
    return state_kin, state_canon


def render_cartpole_64(y_theta_form: np.ndarray) -> np.ndarray:
    """Byte-identical 64x64 soft-edge renderer from upstream lehami/data/cart_pole.py."""
    span = 2.0 * CANVAS
    g = np.linspace(-CANVAS, CANVAS, IMG_SIZE)
    gx, gy = np.meshgrid(g, -g)
    img = np.broadcast_to(BACKGROUND, (len(y_theta_form), IMG_SIZE, IMG_SIZE, 3)).copy()
    soft = 0.5 * span / IMG_SIZE

    def paint(sd, rgb):
        nonlocal img
        mask = 1.0 / (1.0 + np.exp(np.clip(sd / soft, -50.0, 50.0)))
        img = mask[..., None] * rgb + (1.0 - mask[..., None]) * img

    cy = 0.0
    track = np.abs(gy - cy) - 0.02
    paint(np.broadcast_to(track, (len(y_theta_form),) + track.shape), TRACK_RGB)
    cx = y_theta_form[:, 0, None, None]
    paint(np.maximum(np.abs(gx[None] - cx) - CART_W / 2.0, np.abs(gy[None] - cy) - CART_H / 2.0), CART_RGB)
    px, py = cx, cy + CART_H / 2.0
    th = y_theta_form[:, 1, None, None]
    ux, uy = np.sin(th), np.cos(th)
    rx, ry = gx[None] - px, gy[None] - py
    t = np.clip(rx * ux + ry * uy, 0.0, 2.0 * HALF_LEN)
    paint(np.hypot(rx - t * ux, ry - t * uy) - POLE_W / 2.0, POLE_RGB)
    paint(np.hypot(rx, ry) - AXLE_R, AXLE_RGB)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def build_dataset(seed: int, n_groups_train: int = 96, n_groups_test: int = 32, n_frames: int = 96) -> dict:
    """Generate paired initial conditions across 4 pivot-damping regimes b_theta in {0, 0.05, 0.15, 0.35}."""
    rng = np.random.default_rng(seed)
    total_groups = n_groups_train + n_groups_test
    inits = []
    while len(inits) < total_groups:
        phi0 = rng.uniform(-1.55, 1.55)
        if abs(phi0) < 0.45:
            continue
        phid0 = rng.uniform(-2.2, 2.2)
        th0 = phi0 + math.pi
        # Nonzero center-of-mass drift speed so cart glides across canvas while staying inside [-1.35, 1.35]!
        v_cm = rng.choice([-1.0, 1.0]) * rng.uniform(0.14, 0.26)
        x_cm0 = -v_cm * (n_frames * DT * 0.5) + rng.uniform(-0.12, 0.12)
        xd0 = v_cm - M_POLE * HALF_LEN * math.cos(th0) * phid0 / (M_CART + M_POLE)
        x0 = x_cm0 - M_POLE * HALF_LEN * math.sin(th0) / (M_CART + M_POLE)
        # Verify conservative trajectory stays inside canvas
        kin0, _ = simulate_episode(np.array([x0, th0, xd0, phid0]), 0.0, n_frames)
        if np.max(np.abs(kin0[:, 0])) + CART_W / 2.0 <= CANVAS - 0.05:
            inits.append(np.array([x0, th0, xd0, phid0], dtype=np.float64))

    splits = {"train": {}, "test": {}}
    for sp_name, grp_slice in [("train", inits[:n_groups_train]), ("test", inits[n_groups_train:])]:
        px_list, canon_list, kin_list, b_list = [], [], [], []
        for y0 in grp_slice:
            for b_th in B_REGIMES:
                kin, canon = simulate_episode(y0, b_th, n_frames)
                # Verify exact p_x conservation in ground truth (RK4 h=0.001 truncation < 1e-8)
                assert np.max(np.abs(canon[:, 2] - canon[0, 2])) < 1e-8
                y_render = kin.copy()
                y_render[:, 1] = kin[:, 1] + math.pi
                px_list.append(render_cartpole_64(y_render))
                canon_list.append(canon)
                kin_list.append(kin)
                b_list.append(b_th)
        splits[sp_name] = {
            "pixels": np.stack(px_list, 0),       # (N, 96, 64, 64, 3) uint8
            "canon": np.stack(canon_list, 0),     # (N, 96, 4) [x, phi, p_x, p_theta]
            "kin": np.stack(kin_list, 0),         # (N, 96, 4) [x, phi, xdot, phidot]
            "b_theta": np.array(b_list, dtype=np.float64),
        }
    return splits


class FrameEncoder64(nn.Module):
    def __init__(self, q_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, 128, 3, 2, 1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Flatten(), nn.Linear(128 * 16, 128), nn.GELU(), nn.Linear(128, q_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 2.0 - 1.0)


class HistoryContextNet(nn.Module):
    """Infers non-negative damping strength + context vector from 21-frame causal latent history."""

    def __init__(self, q_dim: int, ctx_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HISTORY * q_dim, 96),
            nn.GELU(),
            nn.Linear(96, ctx_dim),
        )
        with torch.no_grad():
            self.net[-1].bias[0] = -1.0

    def forward(self, q_hist: torch.Tensor) -> torch.Tensor:
        centered = (q_hist - q_hist[:, -1:]).flatten(1)
        raw = self.net(centered)
        # First channel is strictly >= 0 (gates B=0 at zero damping!), remaining channels are tanh features
        c0 = F.softplus(raw[:, :1]) - F.softplus(torch.tensor(-4.0, device=raw.device))
        c0 = c0.clamp_min(0.0)
        return torch.cat([c0, torch.tanh(raw[:, 1:])], dim=-1)


def trailing_vel(q_hist: torch.Tensor, dt: float = DT) -> tuple[torch.Tensor, torch.Tensor]:
    # 5-frame causal quadratic velocity at frame -1
    lq = q_hist[:, -5:]
    tau = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0], device=q_hist.device, dtype=q_hist.dtype) * dt
    design = torch.stack([torch.ones_like(tau), tau, tau.pow(2)], dim=-1).unsqueeze(0).expand(q_hist.shape[0], -1, -1)
    vals = lq - lq[:, -1:]
    coeffs = torch.linalg.solve(design.transpose(1, 2) @ design, design.transpose(1, 2) @ vals)
    return q_hist[:, -1], coeffs[:, 1, :]


@torch.no_grad()
def encode_split(encoder: FrameEncoder64, px_np: np.ndarray, device: torch.device) -> torch.Tensor:
    encoder.eval()
    N, T = px_np.shape[:2]
    flat = px_np.reshape(N * T, 64, 64, 3)
    outs = []
    for s in range(0, len(flat), 512):
        b = torch.from_numpy(flat[s : s + 512]).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        outs.append(encoder(b).cpu())
    return torch.cat(outs, 0).reshape(N, T, -1)


def run_seed(seed: int, data: dict, device: torch.device) -> dict:
    seed_everything(seed)
    pix_threads = torch.get_num_threads()
    q_dim = 16
    train_px = data["train"]["pixels"]
    b_train = data["train"]["b_theta"]
    undamped_mask = b_train == 0.0
    px_undamped = train_px[undamped_mask]  # Stage 1 conservative pixels (96 episodes)

    # 1. Stage 1: Train shared 64x64 FrameEncoder + conservative OPR (Riemannian) vs SepH (M=I)
    encoder = FrameEncoder64(q_dim=q_dim).to(device)
    opr_base = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=192, m_hidden=128, rank=4,
        dt=DT, p_scale=1.0, n_fp_iters=2, metric_enabled=True, transverse_enabled=True,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=8, damping_mode="cayley_lowrank",
        context_dim=4, cayley_rank=1,
    ).to(device)
    sigreg = load_sigreg().to(device)

    opt1 = torch.optim.AdamW(
        [{"params": encoder.parameters(), "lr": 3e-4}, {"params": opr_base.parameters(), "lr": 1e-3}],
        weight_decay=1e-4,
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=1400, eta_min=5e-5)
    rng = np.random.default_rng(seed + 11)
    tau_ref = DT

    for step in range(1, 1401):
        horizon = 6 if step <= 500 else 10
        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, len(px_undamped), size=32)
        s_i = rng.integers(0, px_undamped.shape[1] - tot + 1, size=32)
        batch_px = np.stack([px_undamped[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        px_t = torch.from_numpy(batch_px).to(device).permute(0, 1, 4, 2, 3).float().div_(255.0)
        q_all = encoder(px_t.reshape(32 * tot, 3, 64, 64)).reshape(32, tot, q_dim)
        dt_t = q_all.new_full((32, tot - 1, 1), DT)

        q0, v0 = trailing_vel(q_all[:, :HISTORY], DT)
        v_cent = centered_velocity_5pt(q_all, dt_t, order=2)
        q_cent = q_all[:, 2:-2]
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = q_all[:, HISTORY : HISTORY + horizon]

        q_c, v_c = q0, v0
        ctx_z = q0.new_zeros((32, 4))
        qs, vs = [], []
        for _ in range(horizon):
            q_c, v_c, _ = opr_base.step_qv(q_c, v_c, dt=DT, context=ctx_z)
            qs.append(q_c); vs.append(v_c)
        loss = (
            (torch.stack(qs, 1) - q_targ).pow(2).mean()
            + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            + 0.25 * sigreg(torch.cat([q_cent, tau_ref * v_cent], -1).transpose(0, 1))
        )
        opt1.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(opr_base.parameters()), 1.0)
        opt1.step(); sched1.step()

    # Pre-encode all train (384 ep) & test (128 ep) trajectories with frozen encoder
    q_train_all = encode_split(encoder, train_px, device).to(device)
    q_test_all = encode_split(encoder, data["test"]["pixels"], device).to(device)
    q_train_und = q_train_all[torch.from_numpy(undamped_mask).to(device)]
    if device.type == "cpu":
        torch.set_num_threads(2)

    # Refine conservative dynamics (OPR Riemannian vs SepH M=I) on q_train_und for 2500 steps (H=14->22)
    sep_cons = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=192, m_hidden=128, rank=4,
        dt=DT, p_scale=1.0, metric_enabled=False, transverse_enabled=False, damping_mode="none",
    ).to(device)
    for mod in (opr_base, sep_cons):
        opt_c = torch.optim.AdamW(mod.parameters(), lr=8e-4, weight_decay=1e-4)
        sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=2500, eta_min=5e-5)
        for step in range(1, 2501):
            horizon = 14 if step <= 1000 else 22
            tot = HISTORY + horizon + 2
            ep_i = rng.integers(0, q_train_und.shape[0], size=64)
            s_i = rng.integers(0, q_train_und.shape[1] - tot + 1, size=64)
            qw = torch.stack([q_train_und[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
            dtw = qw.new_full((64, tot - 1, 1), DT)
            q0, v0 = trailing_vel(qw[:, :HISTORY], DT)
            v_targ = centered_velocity_5pt(qw, dtw, order=2)[:, HISTORY - 2 :]
            q_targ = qw[:, HISTORY : HISTORY + horizon]
            q_c, v_c = q0, v0
            ctx_z = q0.new_zeros((64, 4)) if mod.damping_mode == "cayley_lowrank" else None
            qs, vs = [], []
            for _ in range(horizon):
                q_c, v_c, _ = mod.step_qv(q_c, v_c, dt=DT, context=ctx_z)
                qs.append(q_c); vs.append(v_c)
            loss_c = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step(); sch_c.step()

    # Fit tangent-consistent DAE & deadzone on q_train_all (zero labels)
    dtw_all = q_train_all.new_full((q_train_all.shape[0], q_train_all.shape[1] - 1, 1), DT)
    v_mid_all = centered_velocity_5pt(q_train_all, dtw_all, order=4).reshape(-1, q_dim).detach()
    q_mid_all = q_train_all[:, 2:-2].reshape(-1, q_dim).detach()
    q_std = q_mid_all.std(0, keepdim=True).clamp_min(1e-4)
    opt_dae = torch.optim.AdamW(opr_base.projector.parameters(), lr=1.5e-3)
    for _ in range(2000):
        idx = rng.integers(0, len(q_mid_all), size=256)
        qb, vb = q_mid_all[idx], v_mid_all[idx]
        sig = torch.empty((256, 1), device=device).uniform_(0.02, 0.25) * q_std
        _, vp, _ = opr_base.projector.jr_jvp_and_vjp(qb, vb)
        l_d = (opr_base.projector(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
        l_i = (opr_base.projector(qb) - qb).pow(2).mean()
        l_t = (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
        opt_dae.zero_grad(); (l_d + 0.5 * l_i + 0.25 * l_t).backward(); opt_dae.step()
    opr_base.projector.calibrate_deadzone(q_mid_all[:10000], v_mid_all[:10000], r_quantile=0.985, v_quantile=0.985, safety_mult=1.3)
    opr_base.kappa = 0.25
    opr_base.beta_perp = 0.25

    # 2. Stage 2: Compare Scalar Port vs Rank-1 Anisotropic Cayley Port on multi-damping Cart-Pole
    # Clone conservative Riemannian backbone for ScalarPort vs CayleyRank1
    opr_scalar = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=192, m_hidden=128, rank=4,
        dt=DT, p_scale=1.0, n_fp_iters=2, metric_enabled=True, transverse_enabled=True,
        kappa=0.25, beta_perp=0.25, bottleneck_dim=8, damping_mode="scalar_exp",
    ).to(device)
    opr_scalar.V_net.load_state_dict(opr_base.V_net.state_dict())
    opr_scalar.metric.load_state_dict(opr_base.metric.state_dict())
    opr_scalar.act_emb.load_state_dict(opr_base.act_emb.state_dict())
    opr_scalar.projector.load_state_dict(opr_base.projector.state_dict())

    ctx_scalar_net = HistoryContextNet(q_dim, ctx_dim=1).to(device)
    ctx_cayley_net = HistoryContextNet(q_dim, ctx_dim=4).to(device)

    # Freeze conservative backbone (V_net, metric, projector) and train ONLY the dissipation ports on q_train_all!
    for p in opr_scalar.parameters():
        p.requires_grad_(False)
    for p in opr_base.parameters():
        p.requires_grad_(False)
    for p in opr_base.cayley_port.parameters():
        p.requires_grad_(True)

    opt_sc = torch.optim.AdamW(ctx_scalar_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_cy = torch.optim.AdamW(list(opr_base.cayley_port.parameters()) + list(ctx_cayley_net.parameters()), lr=1.5e-3, weight_decay=1e-4)

    for step in range(1, 2001):
        horizon = 18 if step <= 800 else 28
        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, q_train_all.shape[0], size=64)
        s_i = rng.integers(0, q_train_all.shape[1] - tot + 1, size=64)
        qw = torch.stack([q_train_all[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        dtw = qw.new_full((64, tot - 1, 1), DT)
        q0, v0 = trailing_vel(qw[:, :HISTORY], DT)
        v_targ = centered_velocity_5pt(qw, dtw, order=2)[:, HISTORY - 2 :]
        q_targ = qw[:, HISTORY : HISTORY + horizon]

        # Scalar port update
        cs = ctx_scalar_net(qw[:, :HISTORY])
        qc, vc = q0, v0
        qs, vs = [], []
        for _ in range(horizon):
            qc, vc, _ = opr_scalar.step_qv(qc, vc, dt=DT, context=cs)
            qs.append(qc); vs.append(vc)
        l_sc = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
        opt_sc.zero_grad(); l_sc.backward(); opt_sc.step()

        # Rank-1 Cayley port update
        cc = ctx_cayley_net(qw[:, :HISTORY])
        qc, vc = q0, v0
        qs, vs = [], []
        for _ in range(horizon):
            qc, vc, _ = opr_base.step_qv(qc, vc, dt=DT, context=cc)
            qs.append(qc); vs.append(vc)
        l_cy = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
        opt_cy.zero_grad(); l_cy.backward(); opt_cy.step()

    # 3. Fit diagnostic kNN probe on train causal states -> (x, phi, p_x, p_theta)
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
        pred = (Y_tr[ids] * w[..., None]).sum(1)
        return pred.reshape(*feats_np.shape[:-1], 4)

    # 4. Evaluate 75-step (3.0s) autonomous rollouts on held-out 128 test episodes!
    H_eval = 75
    truth_test = data["test"]["canon"][:, HISTORY - 1 : HISTORY - 1 + H_eval + 1]  # (128, 76, 4) [x, phi, p_x, p_theta]
    b_test = data["test"]["b_theta"]
    qh_test = q_test_all[:, :HISTORY]
    q0_te, v0_te = trailing_vel(qh_test, DT)

    arms = [
        ("SepH_Conservative", sep_cons, None),
        ("OPR_Conservative", opr_scalar, torch.zeros((len(q0_te), 1), device=device)),
        ("OPR_ScalarPort", opr_scalar, ctx_scalar_net(qh_test).detach()),
        ("OPR_CayleyRank1", opr_base, ctx_cayley_net(qh_test).detach()),
    ]
    res = {}
    for name, mod, ctx_te in arms:
        qc, vc = q0_te, v0_te
        r_f = [torch.cat([qc, vc], -1)]
        for _ in range(H_eval):
            qc, vc, _ = mod.step_qv(qc, vc, dt=DT, context=ctx_te)
            r_f.append(torch.cat([qc, vc], -1))
        pred_c = decode_canon(torch.stack(r_f, 1).detach().cpu().numpy())  # (128, 76, 4)

        # Metrics: cart x MAE, pole phi MAE, conserved horizontal momentum |p_x(t) - p_x_true| MAE,
        # and damped regimes (b_theta >= 0.15) late pole amplitude ratio vs cart speed preservation ratio!
        x_mae = float(np.mean(np.abs(pred_c[:, 1:, 0] - truth_test[:, 1:, 0])))
        phi_mae = float(np.mean(np.abs(pred_c[:, 1:, 1] - truth_test[:, 1:, 1])))
        px_mae = float(np.mean(np.abs(pred_c[:, 1:, 2] - truth_test[:, 1:, 2])))
        pth_mae = float(np.mean(np.abs(pred_c[:, 1:, 3] - truth_test[:, 1:, 3])))

        damped_m = b_test >= 0.15
        und_m = b_test == 0.0
        # Late window (last 25 steps): pole momentum RMS ratio (should match damped truth < 1) vs cart p_x ratio (should be ~1.0!)
        px_late_ratio_damped = float(
            np.sqrt(np.mean(pred_c[damped_m, -25:, 2] ** 2) / np.mean(truth_test[damped_m, -25:, 2] ** 2))
        )
        pole_late_err_damped = float(np.mean(np.abs(pred_c[damped_m, -25:, 1] - truth_test[damped_m, -25:, 1])))
        pole_mae_undamped = float(np.mean(np.abs(pred_c[und_m, 1:, 1] - truth_test[und_m, 1:, 1])))

        res[name] = {
            "all_x_mae": x_mae,
            "all_phi_mae": phi_mae,
            "all_px_conserved_mae": px_mae,
            "all_ptheta_mae": pth_mae,
            "damped_cart_px_retention_ratio": px_late_ratio_damped,
            "damped_late_phi_mae": pole_late_err_damped,
            "undamped_phi_mae": pole_mae_undamped,
            "by_b_theta": {
                f"{bv:g}": {
                    "x_mae": float(np.mean(np.abs(pred_c[b_test == bv, 1:, 0] - truth_test[b_test == bv, 1:, 0]))),
                    "phi_mae": float(np.mean(np.abs(pred_c[b_test == bv, 1:, 1] - truth_test[b_test == bv, 1:, 1]))),
                    "px_mae": float(np.mean(np.abs(pred_c[b_test == bv, 1:, 2] - truth_test[b_test == bv, 1:, 2]))),
                }
                for bv in B_REGIMES
            },
        }
    if device.type == "cpu":
        torch.set_num_threads(pix_threads)
    print(f"[cartpole] finished seed={seed}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = build_dataset(seed=2026)
    per_seed = {}
    for s in args.seeds:
        per_seed[f"seed_{s}"] = run_seed(s, data, device)

    # Aggregate mean +/- std across seeds
    arms = list(next(iter(per_seed.values())).keys())
    metrics = ["all_x_mae", "all_phi_mae", "all_px_conserved_mae", "all_ptheta_mae", "damped_cart_px_retention_ratio", "damped_late_phi_mae", "undamped_phi_mae"]
    agg = {}
    for a in arms:
        agg[a] = {}
        for m in metrics:
            vals = [per_seed[f"seed_{s}"][a][m] for s in args.seeds]
            agg[a][m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    out_obj = {
        "wall_sec": round(time.time() - t0, 2),
        "seeds": args.seeds,
        "b_theta_regimes": list(B_REGIMES),
        "aggregate": agg,
        "per_seed": per_seed,
    }
    out_file = args.out / "summary.json"
    out_file.write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()

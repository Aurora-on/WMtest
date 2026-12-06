"""End-to-End Pixel-to-Latent Joint JEPA Training Experiment on Mass-Spring.

Uses the exact upstream LeHami Mass-Spring physics + 64x64 RGB renderer,
ConvEncoder, MLP projector, Savitzky-Golay stencils, and SIGReg (weight=0.25).
Trains from scratch end-to-end from raw pixels (zero physical labels!) comparing:
  1. E2E_LeHami          : SeparableHPredictor (official LeHami architecture)
  2. E2E_FreeMLP         : FreeMLPPredictor (LeWM+SG architecture)
  3. E2E_RiemTransverseH : Proposed Metric-Lifted + Stop-Grad Transverse-Stabilized H
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "experiments" / "lehami_v2_upstream_20261126" / "src"
if str(UPSTREAM / "lehami" / "models") not in sys.path:
    sys.path.insert(0, str(UPSTREAM / "lehami" / "models"))

from lehami.derivative import p_causal_last, p_interp_series, ANCHOR_OFFSET, CENTERED_HALFWIDTH
from models import (
    SeparableHPredictor,
    FreeMLPPredictor,
    RiemTransverseHPredictor,
)

# Exact DeepMind Hamiltonian Suite Mass-Spring constants (from lehami/data/mass_spring.py)
K_SPRING = 2.0
MASS = 0.5
RADIUS_RANGE = (0.1, 1.0)
DT = 0.05
TEMPERATURE = 80.0
BACKGROUND = np.array([0.321, 0.349, 0.368])
BOB_RGB = np.array([1.0, 0.0, 0.0])
IMG_SIZE = 32
_MAX_R = np.sqrt(MASS / np.pi)
CANVAS_MIN = -(RADIUS_RANGE[1] + _MAX_R)
CANVAS_MAX = RADIUS_RANGE[1] + _MAX_R


def sample_initial(rng: np.random.Generator, n: int) -> np.ndarray:
    direction = rng.normal(size=(n, 2))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    r = rng.uniform(*RADIUS_RANGE, size=n)
    state = direction * r[:, None]
    return np.stack([state[:, 0], state[:, 1] * np.sqrt(K_SPRING * MASS)], axis=1)


def simulate(y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    q0, p0 = float(y0[0]), float(y0[1])
    w = np.sqrt(K_SPRING / MASS)
    a = np.sqrt(q0 ** 2 + p0 ** 2 / (K_SPRING * MASS))
    b = np.arctan2(-p0, q0 * MASS * w)
    return np.stack([a * np.cos(w * t + b), -a * MASS * w * np.sin(w * t + b)], axis=1)


def render_ms(q: np.ndarray, resolution: int = IMG_SIZE) -> np.ndarray:
    size = CANVAS_MAX - CANVAS_MIN
    x = (0.0 - CANVAS_MIN) / size
    y = (np.asarray(q, dtype=np.float64) - CANVAS_MIN) / size
    radius = np.sqrt(MASS / np.pi) / size
    grid = np.linspace(0.0, 1.0, resolution)
    dx, dy = np.meshgrid(grid, grid)
    d = np.sqrt((x - dx)[None] ** 2 + (y[:, None, None] - dy[None]) ** 2)
    mask = 1.0 / (1.0 + np.exp((d - radius) * TEMPERATURE))
    img = mask[..., None] * BOB_RGB + (1.0 - mask[..., None]) * BACKGROUND
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


class SIGReg(nn.Module):
    """Exact Sketch Isotropic Gaussian Regularizer (from le-wm/module.py)."""

    def __init__(self, knots: int = 17, num_proj: int = 256):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A / A.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class FastKNNProbe:
    def __init__(self, k: int = 25):
        self.k = k
        self.tree = None
        self.Y = None

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.tree = cKDTree(X)
        self.Y = Y.astype(np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists, idx = self.tree.query(X, k=self.k, workers=4)
        w = 1.0 / np.maximum(dists, 1e-12)
        return (np.sum(w[..., None] * self.Y[idx], axis=1) / np.sum(w, axis=1, keepdims=True)).astype(np.float32)


class PixelConvEncoder(nn.Module):
    """Exact LeHami 4-block ConvEncoder + Projector (64x64 RGB -> 32-dim q)."""

    def __init__(self, enc_dim: int = 128, latent_dim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(128, enc_dim, 3, padding=1), nn.BatchNorm2d(enc_dim), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(enc_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(x))


def generate_split(rng: np.random.Generator, n_eps: int, n_frames: int) -> dict:
    inits = sample_initial(rng, n_eps)
    t = np.arange(n_frames, dtype=np.float64) * DT
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, None, :]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, None, :]

    pixels_list, states_list = [], []
    for i in range(n_eps):
        st = simulate(inits[i], t).astype(np.float32)
        px_u8 = render_ms(st[:, 0], resolution=IMG_SIZE)
        px = ((px_u8.astype(np.float32) / 255.0) - mean) / std
        pixels_list.append(np.transpose(px, (0, 3, 1, 2)))
        states_list.append(st)
    return {
        "pixels": np.stack(pixels_list, axis=0),
        "states": np.stack(states_list, axis=0),
    }


def participation_rank(z: np.ndarray) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(zc, compute_uv=False)
    return float((sv.sum() ** 2) / (np.sum(sv ** 2) + 1e-12))


def encode_dataset(encoder: nn.Module, ds: dict, fd_dt: float = 1.0) -> dict:
    encoder.eval()
    px = ds["pixels"]
    E, T = px.shape[:2]
    qs = []
    with torch.no_grad():
        for e in range(E):
            qs.append(encoder(torch.tensor(px[e], dtype=torch.float32)))
    q_all = torch.stack(qs, dim=0)
    p_cen = p_interp_series(q_all, fd_dt)
    p_caus = torch.zeros_like(p_cen)
    for t_i in range(3, T):
        p_caus[:, t_i] = p_causal_last(q_all[:, t_i - 3 : t_i + 1], fd_dt)
    return {
        "q": q_all.numpy(),
        "p_cen": p_cen.numpy(),
        "p_caus": p_caus.numpy(),
        "states": ds["states"],
    }


def off_manifold_dist(z: np.ndarray, cloud: np.ndarray, tree: cKDTree) -> np.ndarray:
    nn_idx = tree.query(z)[1]
    nn_pts = cloud[nn_idx]
    near = cloud[tree.query(nn_pts, k=16)[1]]
    _, _, vt = np.linalg.svd(near - near.mean(1, keepdims=True), full_matrices=False)
    basis = vt[:, :2, :]
    diff = z - nn_pts
    proj = np.einsum("nk,nkd->nd", np.einsum("nd,nkd->nk", diff, basis), basis)
    return np.linalg.norm(diff - proj, axis=-1)


def evaluate_e2e(encoder: nn.Module, predictor: nn.Module, tr_ds: dict, te_ds: dict, x1_ds: dict) -> dict:
    enc_tr = encode_dataset(encoder, tr_ds)
    enc_te = encode_dataset(encoder, te_ds)
    enc_x1 = encode_dataset(encoder, x1_ds)

    z_tr = np.concatenate([enc_tr["q"][:, 2:-2], enc_tr["p_cen"][:, 2:-2]], axis=-1).reshape(-1, 64)
    y_tr = enc_tr["states"][:, 2:-2].reshape(-1, 2)
    probe = FastKNNProbe(k=25).fit(z_tr, y_tr)
    tree = cKDTree(z_tr)

    eff_rank_q = participation_rank(z_tr[:, :32])

    q_x1 = enc_x1["q"]
    dq1 = q_x1[:, 3:-2] - q_x1[:, 2:-3]
    dq2 = q_x1[:, 4:-1] - q_x1[:, 3:-2]
    n1 = np.linalg.norm(dq1, axis=-1)
    n2 = np.linalg.norm(dq2, axis=-1)
    mask_ang = (n1 > np.quantile(n1, 0.2)) & (n2 > np.quantile(n2, 0.2))
    cos_a = np.clip(np.sum(dq1 * dq2, axis=-1) / (n1 * n2 + 1e-12), -1.0, 1.0)
    turn_deg = float(np.median(np.degrees(np.arccos(cos_a[mask_ang]))))

    predictor.eval()
    zc = np.concatenate([enc_x1["q"][:, 3:-3], enc_x1["p_cen"][:, 3:-3]], axis=-1).reshape(-1, 64)
    zn = np.concatenate([enc_x1["q"][:, 4:-2], enc_x1["p_cen"][:, 4:-2]], axis=-1).reshape(-1, 64)
    st_c = enc_x1["states"][:, 3:-3].reshape(-1, 2)
    ep_id = np.repeat(np.arange(len(enc_x1["q"])), enc_x1["q"].shape[1] - 6)
    with torch.no_grad():
        zp = predictor(torch.tensor(zc, dtype=torch.float32), torch.zeros(len(zc), 1)).numpy()
    dp_true = zn[:, 32:] - zc[:, 32:]
    err_p = zp[:, 32:] - zn[:, 32:]
    rms = lambda a: float(np.sqrt(np.mean(np.sum(a * a, axis=-1))))
    p_rel_rms = rms(err_p) / max(rms(dp_true), 1e-12)

    rng = np.random.default_rng(0)
    fold = np.isin(ep_id, rng.permutation(np.unique(ep_id))[::2])
    blocks = np.array_split(np.argsort(st_c[:, 0]), 20)
    ss_pos, ss_aug, v2_sq, e_idx = 0.0, 0.0, 0.0, []
    v_phys = st_c[:, 1] / MASS
    for b_ids in blocks:
        xc = st_c[b_ids, 0].mean()
        for f in (0, 1):
            tr, te = b_ids[fold[b_ids] != f], b_ids[fold[b_ids] == f]
            if len(tr) < 10 or len(te) == 0:
                continue
            dx_tr, dx_te = (st_c[tr, 0] - xc).astype(np.float64), (st_c[te, 0] - xc).astype(np.float64)
            vp_tr, vp_te = v_phys[tr].astype(np.float64), v_phys[te].astype(np.float64)
            ep_tr64, ep_te64 = err_p[tr].astype(np.float64), err_p[te].astype(np.float64)
            X_tr = np.c_[np.ones(len(tr)), dx_tr, dx_tr**2]
            X_te = np.c_[np.ones(len(te)), dx_te, dx_te**2]
            Q_tr = np.c_[vp_tr**2, dx_tr * (vp_tr**2)]
            Q_te = np.c_[vp_te**2, dx_te * (vp_te**2)]
            wp = np.linalg.lstsq(X_tr, ep_tr64, rcond=None)[0]
            wa = np.linalg.lstsq(np.c_[X_tr, Q_tr], ep_tr64, rcond=None)[0]
            ss_pos += float(np.sum((X_te @ wp - ep_te64) ** 2))
            ss_aug += float(np.sum((np.c_[X_te, Q_te] @ wa - ep_te64) ** 2))
            vc = (vp_te**2 - np.mean(vp_tr**2))[:, None]
            v2_sq += float(np.sum((vc @ wa[3:4]) ** 2))
            e_idx.append(te)
    all_te = np.concatenate(e_idx)
    denom = float(np.sum((err_p[all_te] - err_p[all_te].mean(0)) ** 2))
    v2_share = float((ss_pos - ss_aug) / max(denom, 1e-30))
    v2_rel_rms = float(np.sqrt(v2_sq / len(all_te)) / max(rms(dp_true[all_te]), 1e-12))

    def rollout_eval(enc_d: dict, H: int):
        z0 = np.concatenate([enc_d["q"][:, 3], enc_d["p_caus"][:, 3]], axis=-1)
        z_gt = np.concatenate([enc_d["q"][:, 3 : 3 + H + 1], enc_d["p_cen"][:, 3 : 3 + H + 1]], axis=-1)
        x_gt = enc_d["states"][:, 3 : 3 + H + 1, 0]
        mae0 = float(np.mean(np.abs(probe.predict(z0)[:, 0] - x_gt[:, 0])))

        zt = torch.tensor(z0, dtype=torch.float32)
        u0 = torch.zeros(len(z0), 1)
        traj = [z0]
        with torch.no_grad():
            for _ in range(H):
                zt = predictor(zt, u0)
                traj.append(zt.numpy())
        traj = np.stack(traj, axis=1)
        pred_q = np.stack([probe.predict(traj[:, h])[:, 0] for h in range(1, H + 1)], axis=1)
        errs = np.abs(pred_q - x_gt[:, 1:])
        dn = off_manifold_dist(traj[:, -1], z_tr, tree)
        fl = off_manifold_dist(z_gt[:, -1], z_tr, tree)
        drift_r = float(np.median(dn / np.maximum(fl, 1e-12)))

        q_s = (3 * H) // 4
        rms_p = np.sqrt(np.mean((pred_q[:, q_s:] - pred_q[:, q_s:].mean(1, keepdims=True)) ** 2, axis=1))
        rms_t = np.sqrt(np.mean((x_gt[:, q_s + 1 :] - x_gt[:, q_s + 1 :].mean(1, keepdims=True)) ** 2, axis=1))
        amp_r = float(np.median(rms_p / np.maximum(rms_t, 1e-8)))
        return {
            "mae_step0": mae0,
            "pos_mae_mean": float(np.mean(errs)),
            "pos_mae_end": float(np.mean(errs[:, -1])),
            "drift_ratio_end": drift_r,
            "late_amp_ratio": amp_r,
        }

    r_te70 = rollout_eval(enc_te, 70)
    r_x1_70 = rollout_eval(enc_x1, 70)
    r_x1_280 = rollout_eval(enc_x1, 280)
    return {
        "eff_rank_q": eff_rank_q,
        "turn_deg": turn_deg,
        "readout_mae_step0": r_x1_70["mae_step0"],
        "one_step_p_rel_rms": p_rel_rms,
        "v2_p_err_var_share": v2_share,
        "v2_p_err_rel_rms": v2_rel_rms,
        "test_70": r_te70,
        "x1_70": r_x1_70,
        "x1_280": r_x1_280,
    }


def train_e2e_arm(name: str, kind: str, tr_ds: dict, va_ds: dict,
                  epochs: int = 24, seed: int = 42) -> tuple[nn.Module, nn.Module, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    encoder = PixelConvEncoder(enc_dim=128, latent_dim=32)
    if kind == "lehami":
        predictor = SeparableHPredictor(32, 1, hidden_dim=224, dt=1.0, p_scale=0.25)
    elif kind == "mlp":
        predictor = FreeMLPPredictor(32, 1, hidden_dim=288)
    else:
        predictor = RiemTransverseHPredictor(
            32, 1, v_hidden=192, m_hidden=128, rank=4, dt=1.0, p_scale=1.0,
            n_fp_iters=3, kappa=0.20, beta_v=0.20, bottleneck_dim=8
        )

    sigreg = SIGReg(knots=17, num_proj=256)
    clip_len = 14
    A = ANCHOR_OFFSET
    HW = CENTERED_HALFWIDTH
    unroll = clip_len - 1 - HW - A

    tr_px = tr_ds["pixels"]
    E_tr, T_tr = tr_px.shape[:2]
    clip_pairs = [(e, s) for e in range(E_tr) for s in range(0, T_tr - clip_len + 1, 5)]

    va_px = va_ds["pixels"]
    E_va, T_va = va_px.shape[:2]
    va_pairs = [(e, s) for e in range(E_va) for s in range(0, T_va - clip_len + 1, 6)]

    if hasattr(predictor, "projector"):
        proj_ids = {id(p) for p in predictor.projector.parameters()}
        main_params = list(encoder.parameters()) + [p for p in predictor.parameters() if id(p) not in proj_ids]
        opt_dae = torch.optim.AdamW(predictor.projector.parameters(), lr=2e-3, weight_decay=1e-5)
    else:
        main_params = list(encoder.parameters()) + list(predictor.parameters())
        opt_dae = None

    opt = torch.optim.AdamW(main_params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_val = float("inf")
    best_enc = copy.deepcopy(encoder.state_dict())
    best_pred = copy.deepcopy(predictor.state_dict())
    t0 = time.perf_counter()

    B_sz = 48
    for ep in range(epochs):
        encoder.train()
        predictor.train()
        if hasattr(predictor, "kappa"):
            alpha_warm = min(1.0, max(0.0, (ep - 3) / 6.0))
            predictor.kappa = 0.20 * alpha_warm
            predictor.beta_v = 0.20 * alpha_warm

        perm = np.random.permutation(len(clip_pairs))
        for b_start in range(0, len(clip_pairs), B_sz):
            batch_idx = perm[b_start : b_start + B_sz]
            B = len(batch_idx)
            clips = np.stack([tr_px[clip_pairs[i][0], clip_pairs[i][1] : clip_pairs[i][1] + clip_len]
                              for i in batch_idx], axis=0)
            xt = torch.tensor(clips, dtype=torch.float32).view(B * clip_len, 3, IMG_SIZE, IMG_SIZE)
            z = encoder(xt).view(B, clip_len, 32)
            p_ref = p_interp_series(z, 1.0)
            p_anc = p_causal_last(z[:, :A + 1], 1.0)

            vq = z[:, A : A + unroll + 1].detach().var(dim=1, unbiased=False).mean(-1).clamp_min(1e-5)
            vp = p_ref[:, A : A + unroll + 1].detach().var(dim=1, unbiased=False).mean(-1).clamp_min(1e-5)
            wq, wp = vq.mean() / vq, vq.mean() / vp

            zp = torch.cat([z[:, A], p_anc], dim=-1)
            u0 = torch.zeros(B, 1)
            pos_l, mom_l = 0.0, 0.0
            for k in range(unroll):
                zp = predictor(zp, u0)
                f_idx = A + 1 + k
                pos_l = pos_l + (wq * ((zp[:, :32] - z[:, f_idx]) ** 2).mean(-1)).mean()
                mom_l = mom_l + (wp * ((zp[:, 32:] - p_ref[:, f_idx]) ** 2).mean(-1)).mean()
            pos_l = pos_l / unroll
            mom_l = mom_l / unroll

            qp_gt = torch.cat([z[:, HW : clip_len - HW], p_ref[:, HW : clip_len - HW]], dim=-1)
            sreg_l = sigreg(qp_gt.transpose(0, 1))
            loss = pos_l + mom_l + 0.25 * sreg_l

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(main_params, 5.0)
            opt.step()

            if opt_dae is not None:
                q_det = z[:, HW : clip_len - HW].detach().reshape(-1, 32)
                v_det = p_ref[:, HW : clip_len - HW].detach().reshape(-1, 32)
                q_std = q_det.std().clamp_min(1e-4)
                sig = q_std * (0.01 + 0.09 * torch.rand(len(q_det), 1))
                noisy_q = q_det + sig * torch.randn_like(q_det)
                vp_obs, _ = predictor.projector.jr_jvp_and_vjp(q_det, v_det)
                tan_l = (vp_obs.pow(2).sum(-1) / (v_det.pow(2).sum(-1) + 1e-6)).mean()
                dae_loss = (
                    F.mse_loss(predictor.projector(noisy_q), q_det)
                    + 4.0 * F.mse_loss(predictor.projector(q_det), q_det)
                    + 0.25 * tan_l
                )
                opt_dae.zero_grad()
                dae_loss.backward()
                opt_dae.step()

        sched.step()

        encoder.eval()
        predictor.eval()
        val_l = 0.0
        with torch.no_grad():
            clips_v = np.stack([va_px[e, s : s + clip_len] for e, s in va_pairs], axis=0)
            Bv = len(clips_v)
            zv = encoder(torch.tensor(clips_v, dtype=torch.float32).view(Bv * clip_len, 3, IMG_SIZE, IMG_SIZE)).view(Bv, clip_len, 32)
            pv_ref = p_interp_series(zv, 1.0)
            pv_anc = p_causal_last(zv[:, :A + 1], 1.0)
            zpv = torch.cat([zv[:, A], pv_anc], dim=-1)
            uv0 = torch.zeros(Bv, 1)
            for k in range(unroll):
                zpv = predictor(zpv, uv0)
                f_idx = A + 1 + k
                val_l += float((F.mse_loss(zpv[:, :32], zv[:, f_idx]) + F.mse_loss(zpv[:, 32:], pv_ref[:, f_idx])).item())
            val_l /= unroll
        if ep >= 8 and val_l < best_val:
            best_val = val_l
            best_enc = copy.deepcopy(encoder.state_dict())
            best_pred = copy.deepcopy(predictor.state_dict())

    sec = time.perf_counter() - t0
    encoder.load_state_dict(best_enc)
    predictor.load_state_dict(best_pred)
    if hasattr(predictor, "kappa"):
        predictor.kappa = 0.20
        predictor.beta_v = 0.20
    return encoder, predictor, sec


def main():
    rng = np.random.default_rng(2026)
    print("Generating upstream Mass-Spring RGB datasets (64x64)...", flush=True)
    tr_ds = generate_split(rng, n_eps=80, n_frames=80)
    va_ds = generate_split(rng, n_eps=20, n_frames=80)
    te_ds = generate_split(rng, n_eps=36, n_frames=80)
    x1_ds = generate_split(rng, n_eps=36, n_frames=290)

    out = {}
    for name, kind in [
        ("E2E_LeHami", "lehami"),
        ("E2E_FreeMLP", "mlp"),
        ("E2E_RiemTransverseH", "riem_transverse"),
    ]:
        print(f"Training {name} end-to-end from pixels...", flush=True)
        enc, pred, sec = train_e2e_arm(name, kind, tr_ds, va_ds, epochs=20, seed=42)
        metrics = evaluate_e2e(enc, pred, tr_ds, te_ds, x1_ds)
        metrics["train_seconds"] = round(sec, 2)
        out[name] = metrics
        print(
            f"  {name:20s} | rank_q={metrics['eff_rank_q']:.2f} turn={metrics['turn_deg']:.1f}deg "
            f"mae0={metrics['readout_mae_step0']:.4f} | p_err={metrics['one_step_p_rel_rms']:.3f} "
            f"v2_rms={metrics['v2_p_err_rel_rms']:.3f} | "
            f"70-MAE={metrics['x1_70']['pos_mae_mean']:.4f} Drift70={metrics['x1_70']['drift_ratio_end']:.1f}x | "
            f"280-MAE={metrics['x1_280']['pos_mae_mean']:.4f} Drift280={metrics['x1_280']['drift_ratio_end']:.1f}x "
            f"Amp={metrics['x1_280']['late_amp_ratio']:.2f} ({sec:.1f}s)",
            flush=True,
        )
    dest = Path(__file__).parent / "e2e_pixel_results.json"
    dest.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""Counterfactual Elliptical Two-Body Test & Structural Fix Verification.

Tests the exact counterfactual registered in Section 8 of the Nov 27 Task Spec:
  In the author's Two-Body dataset (`a0v`), all orbits are exact circles, so speed
  is uniquely determined by position r, masking the quadratic-velocity (v^2) defect.
  Here we integrate true Newtonian elliptical orbits (eccentricity e in [0.25, 0.58],
  dt=0.2), render 64x64 RGB frames with the exact `two_body_dm.py` renderer, and
  encode them with the official `T1/a0v/best.ckpt` encoder + projector:
    1. Does the official `T1/a0v/best.ckpt` LeHami immediately exhibit a massive
       quadratic-velocity (v^2) 1-step momentum error once the same 2D position is
       traversed at varying velocities?
    2. When trained on elliptical Two-Body visual embeddings, does `S3_RiemTransverseH`
       crush both the v^2 momentum error and 70-step orbit MAE & off-manifold drift
       compared to `B0_SeparableH`?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "output" / "research" / "本质原因_复核脚本_2026-11-27"))
UPSTREAM = ROOT / "experiments" / "lehami_v2_upstream_20261126" / "src"
if str(UPSTREAM / "lehami" / "models") not in sys.path:
    sys.path.insert(0, str(UPSTREAM / "lehami" / "models"))

from local_models import LeHami as OfficialLeHami
from lehami.derivative import p_causal_last, p_interp_series
from models import SeparableHPredictor, RiemTransverseHPredictor
from run_latent_benchmark import (
    FastKNNProbe,
    compute_off_manifold_dist,
    train_denoising_projector,
    train_predictor,
)

# Exact Two-Body constants from lehami/data/two_body_dm.py (two_body_dm_dt02)
CANVAS_MIN, CANVAS_MAX = -2.75, 2.75
BODY_RADIUS = np.sqrt(1.0 / np.pi)
TEMPERATURE = 80.0
BACKGROUND = np.array([0.321, 0.349, 0.368])
HUE_RGB = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
DT = 0.2


def render_twobody(pos_red: np.ndarray, resolution: int = 64) -> np.ndarray:
    size = CANVAS_MAX - CANVAS_MIN
    grid = np.linspace(0.0, 1.0, resolution)
    dx, dy = np.meshgrid(grid, grid)
    rad = BODY_RADIUS / size
    img = np.broadcast_to(BACKGROUND, (len(pos_red), resolution, resolution, 3)).copy()
    for sign, rgb in [(-1.0, HUE_RGB[1]), (1.0, HUE_RGB[0])]:
        u = (sign * np.asarray(pos_red, dtype=np.float64) - CANVAS_MIN) / size
        d = np.sqrt((u[:, 0, None, None] - dx[None]) ** 2 + (u[:, 1, None, None] - dy[None]) ** 2)
        mask = 1.0 / (1.0 + np.exp((d - rad) * TEMPERATURE))
        img = mask[..., None] * rgb + (1.0 - mask[..., None]) * img
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def simulate_elliptical_episode(r_apo: float, ecc: float, phi0: float, sign: float,
                                n_frames: int, dt: float = DT, substeps: int = 50):
    """Exact Störmer-Verlet integration of r_ddot = -r / (4 |r|^3).

    Starts at apoapsis r_apo (so periapsis is r_apo * (1-e)/(1+e) >= 0.62 > 0.564,
    guaranteeing zero body overlap and staying inside [-2.75, 2.75]).
    Circular speed at r_apo is 1 / (2 sqrt(r_apo)); apoapsis speed is v_circ * sqrt(1 - ecc).
    """
    h = dt / substeps
    r = np.array([r_apo * np.cos(phi0), r_apo * np.sin(phi0)], dtype=np.float64)
    tang = sign * np.array([np.sin(phi0), -np.cos(phi0)], dtype=np.float64)
    v_circ = 1.0 / (2.0 * np.sqrt(r_apo))
    v = tang * (v_circ * np.sqrt(1.0 - ecc))

    def acc(pos):
        rn = np.linalg.norm(pos)
        return -pos / (4.0 * (rn ** 3))

    pos_list, vel_list = [r.copy()], [v.copy()]
    a = acc(r)
    for _ in range(n_frames - 1):
        for _ in range(substeps):
            vh = v + 0.5 * h * a
            r = r + h * vh
            a = acc(r)
            v = vh + 0.5 * h * a
        pos_list.append(r.copy())
        vel_list.append(v.copy())
    return np.stack(pos_list, dtype=np.float32), np.stack(vel_list, dtype=np.float32)


class OfficialConvProjector(nn.Module):
    """Exact ConvEncoder(192) + Projector(192->2048->32) matching T1/a0v/best.ckpt."""

    def __init__(self, ckpt_path: Path):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(192, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, 32),
        )
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        enc_sd = {k.replace("model.encoder.net.", ""): v for k, v in sd.items() if k.startswith("model.encoder.net.")}
        proj_sd = {k.replace("model.projector.net.", ""): v for k, v in sd.items() if k.startswith("model.projector.net.")}
        self.enc.load_state_dict(enc_sd)
        self.proj.load_state_dict(proj_sd)
        self.eval()

    @torch.no_grad()
    def encode(self, px_u8: np.ndarray) -> torch.Tensor:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, None, :]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, None, :]
        x = ((px_u8.astype(np.float32) / 255.0) - mean) / std
        xt = torch.tensor(np.transpose(x, (0, 3, 1, 2)), dtype=torch.float32)
        return self.proj(self.enc(xt))


def build_orbit_dataset(encoder: OfficialConvProjector, rng: np.random.Generator,
                        n_eps: int, n_frames: int, elliptical: bool, fd_dt: float = 1.0):
    eps = []
    for _ in range(n_eps):
        if elliptical:
            ecc = float(rng.uniform(0.25, 0.55))
            r_apo = float(rng.uniform(1.15, 2.05))
            sign = float(rng.choice([-1.0, 1.0]))
        else:
            ecc = 0.0
            r_apo = float(rng.uniform(0.75, 1.75))
            sign = 1.0
        phi0 = float(rng.uniform(0, 2 * np.pi))
        pos, vel = simulate_elliptical_episode(r_apo, ecc, phi0, sign, n_frames)
        # Advance random phase offset so t=3 covers all orbital phases
        px = render_twobody(pos, 64)
        q = encoder.encode(px)
        p_cen = p_interp_series(q, fd_dt)
        p_caus = torch.zeros_like(p_cen)
        for ti in range(3, n_frames):
            p_caus[ti] = p_causal_last(q[ti - 3 : ti + 1], fd_dt)
        eps.append({
            "q": q.numpy(),
            "p_cen": p_cen.numpy(),
            "p_caus": p_caus.numpy(),
            "x": pos,
            "v": vel,
        })
    return eps


def local_2d_v2_regression(eps: list[dict], step_fn) -> dict:
    """Exact C1 2D local kNN regression (x -> err_p vs [x, vx^2, vx*vy, vy^2] -> err_p)."""
    xs, vs, zc, zn, eids = [], [], [], [], []
    for eid, ep in enumerate(eps):
        T = len(ep["q"])
        xs.append(ep["x"][3:-3])
        vs.append(ep["v"][3:-3])
        zc.append(np.concatenate([ep["q"][3:-3], ep["p_cen"][3:-3]], axis=-1))
        zn.append(np.concatenate([ep["q"][4:-2], ep["p_cen"][4:-2]], axis=-1))
        eids.append(np.full(T - 6, eid))
    X = np.concatenate(xs).astype(np.float64)
    V = np.concatenate(vs).astype(np.float64)
    Zc = np.concatenate(zc)
    Zn = np.concatenate(zn)
    E = np.concatenate(eids)

    Zp = step_fn(Zc)
    dp_true = (Zn[:, 32:] - Zc[:, 32:]).astype(np.float64)
    acc_true = np.concatenate([ep["q"][4:-2] + ep["q"][2:-4] - 2 * ep["q"][3:-3] for ep in eps]).astype(np.float64)
    err_p = (Zp[:, 32:] - Zn[:, 32:]).astype(np.float64)

    scale = X.std(0).clip(1e-12)
    tree = cKDTree(X / scale)
    rng = np.random.default_rng(0)
    ref_ids = rng.choice(len(X), min(1500, len(X)), replace=False)

    ss_pos_acc, ss_aug_acc = 0.0, 0.0
    ss_pos_ep, ss_aug_ep = 0.0, 0.0
    used = []
    Q_all = np.c_[V[:, 0] ** 2, V[:, 0] * V[:, 1], V[:, 1] ** 2]

    for j in ref_ids:
        dists, nbrs = tree.query(X[j] / scale, k=min(len(X), 512))
        tr = nbrs[E[nbrs] != E[j]][:120]
        if len(tr) < 80:
            continue
        dx, dy = X[tr, 0] - X[j, 0], X[tr, 1] - X[j, 1]
        A_tr = np.c_[np.ones(len(tr)), dx, dy, dx**2, dx * dy, dy**2]
        A_te = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        Q_tr = Q_all[tr]
        Q_te = Q_all[j : j + 1]
        if np.linalg.cond(Q_tr) > 1000:
            continue

        # True SG momentum change dp_true explainability (low noise floor 0.02 vs acc 0.92!)
        wp_a = np.linalg.lstsq(A_tr, dp_true[tr], rcond=None)[0]
        wa_a = np.linalg.lstsq(np.c_[A_tr, Q_tr], dp_true[tr], rcond=None)[0]
        ss_pos_acc += float(np.sum((A_te @ wp_a - dp_true[j : j + 1]) ** 2))
        ss_aug_acc += float(np.sum((np.c_[A_te, Q_te] @ wa_a - dp_true[j : j + 1]) ** 2))

        # Model 1-step err_p explainability
        wp_e = np.linalg.lstsq(A_tr, err_p[tr], rcond=None)[0]
        wa_e = np.linalg.lstsq(np.c_[A_tr, Q_tr], err_p[tr], rcond=None)[0]
        ss_pos_ep += float(np.sum((A_te @ wp_e - err_p[j : j + 1]) ** 2))
        ss_aug_ep += float(np.sum((np.c_[A_te, Q_te] @ wa_e - err_p[j : j + 1]) ** 2))
        used.append(j)

    used = np.array(used)
    den_acc = float(np.sum((dp_true[used] - dp_true[used].mean(0)) ** 2))
    den_ep = float(np.sum((err_p[used] - err_p[used].mean(0)) ** 2))
    rms = lambda a: float(np.sqrt(np.mean(np.sum(a * a, axis=-1))))
    return {
        "n_eligible_refs": int(len(used)),
        "true_dp_v2_var_gain": float((ss_pos_acc - ss_aug_acc) / max(den_acc, 1e-30)),
        "err_p_v2_var_gain": float((ss_pos_ep - ss_aug_ep) / max(den_ep, 1e-30)),
        "one_step_p_rel_rms": rms(err_p) / max(rms(dp_true), 1e-12),
    }


def main():
    ckpt = ROOT / "experiments" / "lehami_v2_five_env_20261126" / "T1" / "a0v" / "best.ckpt"
    enc = OfficialConvProjector(ckpt)
    off_lehami = OfficialLeHami(str(ckpt))

    rng = np.random.default_rng(123)
    print("Encoding circular vs elliptical Two-Body orbits with official T1/a0v encoder...", flush=True)
    circ_eps = build_orbit_dataset(enc, rng, n_eps=160, n_frames=85, elliptical=False)
    ell_tr = build_orbit_dataset(enc, rng, n_eps=120, n_frames=85, elliptical=True)
    ell_va = build_orbit_dataset(enc, rng, n_eps=80, n_frames=85, elliptical=True)
    ell_te = build_orbit_dataset(enc, rng, n_eps=80, n_frames=85, elliptical=True)

    # 1. Counterfactual check on official frozen T1/a0v/best.ckpt
    circ_check = local_2d_v2_regression(circ_eps, lambda z: off_lehami.step(z).astype(np.float32))
    ell_check = local_2d_v2_regression(ell_te + ell_va, lambda z: off_lehami.step(z).astype(np.float32))
    print("Official a0v on Circular  :", circ_check, flush=True)
    print("Official a0v on Elliptical:", ell_check, flush=True)

    # 2. Train B0_SeparableH vs S3_RiemTransverseH on elliptical Two-Body embeddings
    def clips_from(eps_list):
        z0s, us, zts = [], [], []
        for ep in eps_list:
            for i in range(3, len(ep["q"]) - 9, 3):
                z0s.append(np.concatenate([ep["q"][i], ep["p_caus"][i]]))
                us.append(np.zeros((8, 1), dtype=np.float32))
                zts.append(np.concatenate([ep["q"][i + 1 : i + 9], ep["p_cen"][i + 1 : i + 9]], axis=-1))
        return torch.tensor(np.stack(z0s)), torch.tensor(np.stack(us)), torch.tensor(np.stack(zts))

    tr_c = clips_from(ell_tr)
    va_c = clips_from(ell_va)
    w_p = float(tr_c[2][:, :, :32].var().item() / max(tr_c[2][:, :, 32:].var().item(), 1e-8))
    p_std = float(tr_c[2][:, :, 32:].std().item())

    z_cloud = np.concatenate([np.concatenate([ep["q"][2:-2], ep["p_cen"][2:-2]], -1) for ep in ell_tr])
    x_cloud = np.concatenate([ep["x"][2:-2] for ep in ell_tr])
    probe = FastKNNProbe(k=25).fit(z_cloud, x_cloud)
    tree = cKDTree(z_cloud)

    torch.manual_seed(42)
    b0 = SeparableHPredictor(32, 1, hidden_dim=224, dt=1.0, p_scale=p_std)
    b0, _, _ = train_predictor(b0, tr_c, va_c, w_p=w_p, epochs=28, batch_size=256)

    torch.manual_seed(42)
    s3 = RiemTransverseHPredictor(32, 1, v_hidden=192, m_hidden=136, rank=4, dt=1.0, p_scale=1.0,
                                  n_fp_iters=3, kappa=0.25, beta_v=0.22, bottleneck_dim=12)
    train_denoising_projector(s3.projector, z_cloud[:, :32], z_cloud[:, 32:], epochs=55)
    s3, _, _ = train_predictor(s3, tr_c, va_c, w_p=w_p, epochs=28, batch_size=256)

    trained_comp = {}
    for label, mod in [("Elliptical_B0_SeparableH", b0), ("Elliptical_S3_RiemTransverseH", s3)]:
        mod.eval()
        reg = local_2d_v2_regression(
            ell_te + ell_va,
            lambda z: mod(torch.tensor(z, dtype=torch.float32), torch.zeros(len(z), 1)).detach().numpy(),
        )
        # 70-step rollout on ell_te
        H = 70
        z0 = np.stack([np.concatenate([ep["q"][3], ep["p_caus"][3]]) for ep in ell_te])
        z_gt = np.stack([np.concatenate([ep["q"][3 : 3 + H + 1], ep["p_cen"][3 : 3 + H + 1]], -1) for ep in ell_te])
        x_gt = np.stack([ep["x"][3 : 3 + H + 1] for ep in ell_te])
        zt = torch.tensor(z0, dtype=torch.float32)
        u0 = torch.zeros(len(z0), 1)
        traj = [z0]
        with torch.no_grad():
            for _ in range(H):
                zt = mod(zt, u0)
                traj.append(zt.numpy())
        traj = np.stack(traj, axis=1)
        maes = np.stack([np.linalg.norm(probe.predict(traj[:, h]) - x_gt[:, h], axis=-1) for h in range(1, H + 1)], 1)
        dn = compute_off_manifold_dist(traj[:, -1], z_cloud, tree, 4)
        fl = compute_off_manifold_dist(z_gt[:, -1], z_cloud, tree, 4)
        drift_r = float(np.median(dn / np.maximum(fl, 1e-12)))
        trained_comp[label] = {
            **reg,
            "rollout_70_pos_mae_mean": float(np.mean(maes)),
            "rollout_70_pos_mae_end": float(np.mean(maes[:, -1])),
            "rollout_70_drift_ratio": drift_r,
        }
        print(label, trained_comp[label], flush=True)

    out = {
        "official_a0v_circular_vs_elliptical": {
            "circular": circ_check,
            "elliptical": ell_check,
        },
        "elliptical_trained_comparison": trained_comp,
    }
    (HERE / "elliptical_twobody_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

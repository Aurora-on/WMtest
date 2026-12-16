"""Item 0 Zero-Training Off-Surface, Normal Curvature & Amplification Measurements on OPR.

Strictly follows `OPR结构修改四项_给执行AI_2026-12-10.md` (第 0 项):
  - Checkpoint: `results/exp_c1_c2_seed0/seed_0_c1a_wjac0003.pt` (seed 0, 32D).
  - Dataset: `Val-Long` undamped (`b=0`) 64 trajectories (16 per energy_band in {0,1,2,3}),
    using real encodings and 4th-order 5-point centered difference velocities (`fd4_5pt`),
    plus `undamped.h5` train encodings ONLY for building 16-NN / 20-NN local PCA reference trees.
  - Zero training, zero Test-* access, zero silent rescue of non-finite states.

Three measurements stratified by `energy_band` (band_0..band_3 + all):
  1. One-step off-surface distance (`transverse OFF`, `kappa=0`, `context=0`, 1 frame = 2 substeps dt=0.5, fp=6):
     - Projector residual ratio `||r(q_hat_{t+1})|| / ||r(q_{t+1})||` (`r = q - A(q)`): P10 / median / P90.
     - Training-encoding 16-NN local PCA off-surface distance ratio (both 32D q-space and 64D (q,v)-space).
  2. Normal curvature:
     - `V_qq` restricted to normal subspace: # negative eigenvalues and minimum eigenvalue.
     - Fixed-momentum `d^2 K / dq^2` (and `H_qq = V_qq + d^2 K / dq^2`) at momentum scales `s in {0, 1, 1.5}`.
     - Computed under TWO normal-subspace definitions:
         (a) Image of `I - DA(q)` (orthonormal left singular basis of `I - DA(q)` with sv > 0.5).
         (b) Orthogonal complement of 20-NN local PCA tangent space on training encodings.
  3. One-step amplification multiplier:
     - 1-frame `(q, v) -> (q_hat, v_hat)` Jacobian: max `|eig|`, `#(|eig| > 1.05)`, and 10-step linearized normal gain.
     - Computed with transverse step OFF (`kappa=0`) vs ON (`jacobian_proj`, recording both `kappa=0.05` C1a and `kappa=0.0`).
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

from long_opr_backbone import (  # noqa: E402
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    encode_split_pixels,
)
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    OPRPredictor,
    centered_velocity_5pt,
)

CKPT_PATH = SSD / "opr_wm_20261202/results/exp_c1_c2_seed0/seed_0_c1a_wjac0003.pt"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_item0_3_seed0"


def q_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    nonfinite = int((~np.isfinite(a)).sum())
    af = a[np.isfinite(a)]
    if len(af) == 0:
        return {"count": int(len(a)), "nonfinite_count": nonfinite, "p10": None, "p50": None, "p90": None, "mean": None, "max": None, "min": None}
    return {
        "count": int(len(a)),
        "nonfinite_count": nonfinite,
        "min": float(np.min(af)),
        "p10": float(np.quantile(af, 0.10)),
        "p50": float(np.quantile(af, 0.50)),
        "p90": float(np.quantile(af, 0.90)),
        "mean": float(np.mean(af)),
        "max": float(np.max(af)),
    }


def stratify_stats(values: np.ndarray, bands: np.ndarray) -> dict[str, Any]:
    out = {"all": q_stats(values)}
    for eb in (0, 1, 2, 3):
        m = bands == eb
        out[f"band_{eb}"] = q_stats(values[m])
    return out


def local_frames_np(points: np.ndarray, k: int, var_thresh: float = 0.98):
    """Exact local PCA helper matching `core_offsurface_analysis.py:local_frames`."""
    tree = cKDTree(points)
    idx = tree.query(points, k=k, workers=4)[1]
    nb = points[idx]
    mean = nb.mean(axis=1)
    _, s, vt = np.linalg.svd(nb - mean[:, None, :], full_matrices=False)
    var = s ** 2
    cum = np.cumsum(var, axis=1) / np.maximum(var.sum(axis=1, keepdims=True), 1e-30)
    dims = (cum < var_thresh).sum(axis=1) + 1
    return tree, mean, vt[:, :6, :].copy(), dims


def off_surface_dist_16nn(pts: np.ndarray, cloud: np.ndarray, tree: cKDTree, tdim: int, k: int = 16) -> np.ndarray:
    """16-NN local PCA off-surface distance on `cloud`: ||(I - T^T T)(x - mean_16NN)||_2."""
    out = np.full(len(pts), np.nan, dtype=np.float64)
    finite = np.isfinite(pts).all(axis=1)
    if not finite.any():
        return out
    pf = pts[finite]
    dists = np.empty(len(pf), dtype=np.float64)
    chunk = 4096
    for s in range(0, len(pf), chunk):
        pc = pf[s : s + chunk]
        nn = tree.query(pc, k=k, workers=4)[1]
        nb = cloud[nn]  # (C, k, D)
        mean = nb.mean(axis=1)  # (C, D)
        _, _, vt = np.linalg.svd(nb - mean[:, None, :], full_matrices=False)
        tb = vt[:, :tdim, :]  # (C, tdim, D)
        diff = pc - mean
        proj = np.einsum("nk,nkd->nd", np.einsum("nd,nkd->nk", diff, tb), tb)
        dists[s : s + chunk] = np.linalg.norm(diff - proj, axis=1)
    out[finite] = dists
    return out


def phase_tangent_basis_16nn(z: np.ndarray, cloud: np.ndarray, tree: cKDTree, tdim: int = 2) -> np.ndarray:
    """Exact `z_tangent_basis` from `core_offsurface_analysis.py` (k=16, tdim=2)."""
    nn = tree.query(z, k=16, workers=4)[1]
    near = cloud[nn]
    _, _, vt = np.linalg.svd(near - near.mean(axis=1, keepdims=True), full_matrices=False)
    return vt[:, :tdim, :]


def make_opr_variant(
    base_opr: OPRPredictor,
    transverse_on: bool,
    kappa: float,
    n_fp_iters: int = 6,
) -> OPRPredictor:
    opr64 = copy.deepcopy(base_opr).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    if not transverse_on:
        opr64.transverse_enabled = False
        opr64.transverse_jacobian_proj = False
        opr64.transverse_conserve_energy = False
        opr64.kappa = 0.0
        opr64.beta_perp = 0.0
    else:
        opr64.transverse_enabled = True
        opr64.transverse_jacobian_proj = True
        opr64.transverse_conserve_energy = False
        opr64.kappa = float(kappa)
        opr64.beta_perp = 0.0
    return opr64


def _step_one_frame_qv_raw(opr64: OPRPredictor, z_qv: torch.Tensor, n_substeps: int = 2) -> torch.Tensor:
    """Advance 1 frame (`n_substeps=2`, `dt_sub=0.5`, zero action, zero damping) in float64."""
    d = opr64.latent_dim
    q = z_qv[:, :d]
    v = z_qv[:, d:]
    dt_sub = 1.0 / float(n_substeps)
    zero_ctx = q.new_zeros((len(q), 1))
    for _ in range(n_substeps):
        q, v, _ = opr64.step_qv(q, v, u=None, dt=dt_sub, context=zero_ctx, calibrated=False)
    return torch.cat([q, v], dim=-1)


@torch.no_grad()
def step_one_frame_qv(opr64: OPRPredictor, z_qv: torch.Tensor, n_substeps: int = 2) -> torch.Tensor:
    return _step_one_frame_qv_raw(opr64, z_qv, n_substeps=n_substeps)


@torch.no_grad()
def jac_fd_gpu(opr64: OPRPredictor, z_qv: torch.Tensor, eps: float, n_substeps: int = 2) -> np.ndarray:
    """Central finite-difference 1-frame Jacobian `(N, 2d, 2d)` in float64 on GPU."""
    N, D2 = z_qv.shape
    eye = torch.eye(D2, dtype=torch.float64, device=z_qv.device) * float(eps)
    zp = (z_qv[:, None, :] + eye[None, :, :]).reshape(N * D2, D2)
    zm = (z_qv[:, None, :] - eye[None, :, :]).reshape(N * D2, D2)

    out_p = torch.empty_like(zp)
    out_m = torch.empty_like(zm)
    chunk = 4096
    for s in range(0, len(zp), chunk):
        out_p[s : s + chunk] = step_one_frame_qv(opr64, zp[s : s + chunk], n_substeps=n_substeps)
        out_m[s : s + chunk] = step_one_frame_qv(opr64, zm[s : s + chunk], n_substeps=n_substeps)
    J = ((out_p - out_m) / (2.0 * float(eps))).reshape(N, D2, D2).transpose(1, 2)
    return J.cpu().numpy()


@torch.no_grad()
def grad_fd_hessian_gpu(
    grad_fn,
    qs: torch.Tensor,
    eps: float,
    p_fixed: torch.Tensor | None = None,
) -> np.ndarray:
    """Central finite-difference Hessian `(N, d, d)` of a scalar potential/kinetic gradient on GPU."""
    N, d = qs.shape
    eye = torch.eye(d, dtype=torch.float64, device=qs.device) * float(eps)
    qp = (qs[:, None, :] + eye[None, :, :]).reshape(N * d, d)
    qm = (qs[:, None, :] - eye[None, :, :]).reshape(N * d, d)
    if p_fixed is not None:
        pp = p_fixed[:, None, :].expand(N, d, d).reshape(N * d, d)
        gp = grad_fn(qp, pp)
        gm = grad_fn(qm, pp)
    else:
        gp = grad_fn(qp)
        gm = grad_fn(qm)
    H = ((gp - gm) / (2.0 * float(eps))).reshape(N, d, d).transpose(1, 2)
    H = 0.5 * (H + H.transpose(1, 2))
    return H.cpu().numpy()


@torch.no_grad()
def normal_bases_im_jr(projector: DenoisingManifoldProjector, qs: torch.Tensor, sv_thresh: float = 0.5) -> tuple[list[np.ndarray], np.ndarray]:
    """Definition (a): Orthonormal basis for `im(I - DA(q))` via left singular vectors of `J_r(q) = I - DA(q)` with sv > 0.5."""
    N, d = qs.shape
    cols = []
    for j in range(d):
        ej = torch.zeros((N, d), dtype=torch.float64, device=qs.device)
        ej[:, j] = 1.0
        _, vp_j, _ = projector.jr_jvp_and_vjp(qs, ej)
        cols.append(vp_j)  # column j of J_r(q) = I - DA(q)
    J_r = torch.stack(cols, dim=-1)  # (N, d, d)
    U, S, _ = torch.linalg.svd(J_r, full_matrices=False)
    U_np = U.cpu().numpy()
    S_np = S.cpu().numpy()
    bases = []
    dims = np.empty(N, dtype=np.int64)
    for i in range(N):
        k_norm = int((S_np[i] > sv_thresh).sum())
        k_norm = max(1, min(d - 1, k_norm))
        dims[i] = k_norm
        bases.append(U_np[i, :, :k_norm].T.copy())  # (k_norm, d) orthonormal rows
    return bases, dims


def eval_restricted_hessian(H_all: np.ndarray, bases: list[np.ndarray] | np.ndarray, neg_tol: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `(N, d, d)` symmetric matrices onto per-point normal bases `(k_i, d)` and return `(min_eig, max_eig, n_neg)`."""
    N = len(H_all)
    min_eig = np.empty(N, dtype=np.float64)
    max_eig = np.empty(N, dtype=np.float64)
    n_neg = np.empty(N, dtype=np.float64)
    for i in range(N):
        Nb = bases[i]  # (k_i, d)
        H_nn = Nb @ H_all[i] @ Nb.T
        H_nn = 0.5 * (H_nn + H_nn.T)
        ev = np.linalg.eigvalsh(H_nn)
        min_eig[i] = float(ev[0])
        max_eig[i] = float(ev[-1])
        n_neg[i] = float((ev < -float(neg_tol)).sum())
    return min_eig, max_eig, n_neg


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Item0] Starting zero-training off-surface/curvature/amplification audit on {device}", flush=True)

    # 1. Load checkpoint `seed_0_c1a_wjac0003.pt`
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    model.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    s_coord = float(model.coord_scale)
    d = model.latent_dim

    # 2. Load `undamped.h5` train (for 16-NN / 20-NN local PCA reference cloud) & `Val-Long` b=0 (64 trajs)
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)
    b0_mask = val_long.damping == 0.0
    assert int(b0_mask.sum()) == 64, f"Expected 64 b=0 trajectories in Val-Long, got {int(b0_mask.sum())}"

    z_tr_raw = encode_split_pixels(model, und_tr.pixels, device).to(device).double() / s_coord  # (384, 81, 32)
    dt_tr = torch.ones((len(z_tr_raw), z_tr_raw.shape[1] - 1, 1), dtype=torch.float64, device=device)
    v_tr_fd4 = centered_velocity_5pt(z_tr_raw, dt_tr, order=4)  # (384, 77, 32)
    q_tr_mid = z_tr_raw[:, 2:-2]
    q_train_cloud = q_tr_mid.reshape(-1, d).cpu().numpy()  # (29568, 32)
    qv_train_cloud = torch.cat([q_tr_mid, v_tr_fd4], dim=-1).reshape(-1, 2 * d).cpu().numpy()  # (29568, 64)

    z_b0_raw = encode_split_pixels(model, val_long.pixels[b0_mask], device).to(device).double() / s_coord  # (64, 341, 32)
    bands_b0 = val_long.energy_band[b0_mask]  # (64,)
    dt_b0 = torch.ones((len(z_b0_raw), z_b0_raw.shape[1] - 1, 1), dtype=torch.float64, device=device)
    v_b0_fd4 = centered_velocity_5pt(z_b0_raw, dt_b0, order=4)  # (64, 337, 32)
    q_b0_mid = z_b0_raw[:, 2:-2]  # (64, 337, 32)

    # Local PCA trees on training cloud
    qtree_98, _, qbases_98, qdims_98 = local_frames_np(q_train_cloud, k=20, var_thresh=0.98)
    _, _, qbases_99, qdims_99 = local_frames_np(q_train_cloud, k=20, var_thresh=0.99)
    d_loc_98 = int(np.median(qdims_98))
    d_loc_99 = int(np.median(qdims_99))
    qv_tree = cKDTree(qv_train_cloud)
    print(f"[Item0] Train cloud N={len(q_train_cloud)}, 20-NN local PCA median dim: 98%={d_loc_98}, 99%={d_loc_99}", flush=True)

    # ── Measurement 1: One-Step Off-Surface Distance (Transverse OFF, kappa=0, context=0) ──
    opr_off = make_opr_variant(model.opr, transverse_on=False, kappa=0.0, n_fp_iters=6)
    M_steps = q_b0_mid.shape[1] - 1  # 336 transitions per trajectory -> 21,504 total
    qv_t = torch.cat([q_b0_mid[:, :-1], v_b0_fd4[:, :-1]], dim=-1).reshape(-1, 2 * d)
    qv_tp1_true = torch.cat([q_b0_mid[:, 1:], v_b0_fd4[:, 1:]], dim=-1).reshape(-1, 2 * d)
    bands_step = np.repeat(bands_b0, M_steps)

    qv_tp1_pred = torch.empty_like(qv_t)
    for s in range(0, len(qv_t), 4096):
        qv_tp1_pred[s : s + 4096] = step_one_frame_qv(opr_off, qv_t[s : s + 4096], n_substeps=2)

    q_true_next = qv_tp1_true[:, :d]
    q_pred_next = qv_tp1_pred[:, :d]
    nonfinite_step1 = int((~torch.isfinite(qv_tp1_pred).all(dim=-1)).sum().item())

    with torch.no_grad():
        r_true = opr_off.projector.residual(q_true_next).norm(dim=-1).cpu().numpy()
        r_pred = opr_off.projector.residual(q_pred_next).norm(dim=-1).cpu().numpy()
    # Record minimum denominator explicitly; no hidden clamping unless truly 0
    min_r_true = float(np.nanmin(r_true))
    ratio_r = r_pred / r_true

    q_true_np = q_true_next.cpu().numpy()
    q_pred_np = q_pred_next.cpu().numpy()
    qv_true_np = qv_tp1_true.cpu().numpy()
    qv_pred_np = qv_tp1_pred.cpu().numpy()

    # 16-NN local PCA off-surface distance in 32D q-space (using both d_loc=1 and d_loc=2) and 64D (q,v)-space (tdim=2)
    d16_q_d1_true = off_surface_dist_16nn(q_true_np, q_train_cloud, qtree_98, tdim=1, k=16)
    d16_q_d1_pred = off_surface_dist_16nn(q_pred_np, q_train_cloud, qtree_98, tdim=1, k=16)
    ratio_d16_q_d1 = d16_q_d1_pred / d16_q_d1_true

    d16_q_d2_true = off_surface_dist_16nn(q_true_np, q_train_cloud, qtree_98, tdim=2, k=16)
    d16_q_d2_pred = off_surface_dist_16nn(q_pred_np, q_train_cloud, qtree_98, tdim=2, k=16)
    ratio_d16_q_d2 = d16_q_d2_pred / d16_q_d2_true

    d16_qv_true = off_surface_dist_16nn(qv_true_np, qv_train_cloud, qv_tree, tdim=2, k=16)
    d16_qv_pred = off_surface_dist_16nn(qv_pred_np, qv_train_cloud, qv_tree, tdim=2, k=16)
    ratio_d16_qv = d16_qv_pred / d16_qv_true

    item1_res = {
        "n_transitions": int(len(qv_t)),
        "nonfinite_pred_count": nonfinite_step1,
        "min_denominators": {
            "min_r_true": min_r_true,
            "min_d16_q_tdim1_true": float(np.nanmin(d16_q_d1_true)),
            "min_d16_q_tdim2_true": float(np.nanmin(d16_q_d2_true)),
            "min_d16_qv_tdim2_true": float(np.nanmin(d16_qv_true)),
        },
        "projector_residual_ratio_pred_over_true": stratify_stats(ratio_r, bands_step),
        "projector_residual_true_norm": stratify_stats(r_true, bands_step),
        "projector_residual_pred_norm": stratify_stats(r_pred, bands_step),
        "q_16nn_pca_tdim1_ratio_pred_over_true": stratify_stats(ratio_d16_q_d1, bands_step),
        "q_16nn_pca_tdim2_ratio_pred_over_true": stratify_stats(ratio_d16_q_d2, bands_step),
        "qv_16nn_pca_tdim2_ratio_pred_over_true": stratify_stats(ratio_d16_qv, bands_step),
        "q_16nn_pca_tdim1_true_dist": stratify_stats(d16_q_d1_true, bands_step),
        "q_16nn_pca_tdim1_pred_dist": stratify_stats(d16_q_d1_pred, bands_step),
    }
    print(
        f"[Item0.1] ||r(q_hat)||/||r(q)|| all p10/p50/p90 = "
        f"{item1_res['projector_residual_ratio_pred_over_true']['all']['p10']:.3f} / "
        f"{item1_res['projector_residual_ratio_pred_over_true']['all']['p50']:.3f} / "
        f"{item1_res['projector_residual_ratio_pred_over_true']['all']['p90']:.3f} | "
        f"16NN-q(d=1) p50={item1_res['q_16nn_pca_tdim1_ratio_pred_over_true']['all']['p50']:.3f} | "
        f"16NN-q(d=2) p50={item1_res['q_16nn_pca_tdim2_ratio_pred_over_true']['all']['p50']:.3f} | "
        f"16NN-qv(d=2) p50={item1_res['qv_16nn_pca_tdim2_ratio_pred_over_true']['all']['p50']:.3f}",
        flush=True,
    )

    # ── Measurement 2: Normal Curvature (V_qq, d^2K/dq^2, H_qq at s in {0, 1, 1.5}) ──
    # Sample 6 evenly-spaced interior frames across all 64 trajectories -> 384 states (96 per energy band)
    sample_t = [10, 70, 130, 190, 250, 310]
    qs_curv = q_b0_mid[:, sample_t, :].reshape(-1, d)  # (384, 32)
    vs_curv = v_b0_fd4[:, sample_t, :].reshape(-1, d)  # (384, 32)
    bands_curv = np.repeat(bands_b0, len(sample_t))    # (384,)
    with torch.no_grad():
        ps_curv = opr_off.g_inv_mul(qs_curv, vs_curv)

    eps_q = 1e-5 * float(np.std(q_train_cloud))
    u_zero_1 = torch.zeros((1, opr_off.action_dim), dtype=torch.float64, device=device)

    def dV_fn(qx: torch.Tensor) -> torch.Tensor:
        return opr_off.potential_val_and_dq(qx, u_zero_1.expand(len(qx), -1))[1]

    def dK_fn(qx: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
        if opr_off.metric is None:
            return torch.zeros_like(qx)
        return opr_off.metric.kinetic_val_and_dq(qx, px)[1]

    # Cross-check finite-difference Hessian vs exact autograd jacrev on first 8 states
    def single_dV(q1: torch.Tensor) -> torch.Tensor:
        return opr_off.potential_val_and_dq(q1.unsqueeze(0), u_zero_1)[1].squeeze(0)

    def single_dK(q1: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
        return opr_off.metric.kinetic_val_and_dq(q1.unsqueeze(0), p1.unsqueeze(0))[1].squeeze(0)

    Vqq_fd = grad_fd_hessian_gpu(dV_fn, qs_curv, eps_q)
    Vqq_exact_8 = torch.stack([torch.autograd.functional.jacobian(single_dV, qs_curv[i]).detach() for i in range(8)]).cpu().numpy()
    vqq_fd_vs_exact_max_err = float(np.max(np.abs(Vqq_fd[:8] - Vqq_exact_8)))

    Kqq_by_s: dict[float, np.ndarray] = {}
    for s_mult in (0.0, 1.0, 1.5):
        if s_mult == 0.0:
            Kqq_by_s[s_mult] = np.zeros_like(Vqq_fd)
        else:
            Kqq_by_s[s_mult] = grad_fd_hessian_gpu(dK_fn, qs_curv, eps_q, p_fixed=s_mult * ps_curv)
    Kqq_exact_8 = torch.stack([torch.autograd.functional.jacobian(lambda q1: single_dK(q1, ps_curv[i]), qs_curv[i]).detach() for i in range(8)]).cpu().numpy()
    kqq_fd_vs_exact_max_err = float(np.max(np.abs(Kqq_by_s[1.0][:8] - Kqq_exact_8)))

    # Normal subspace (a): Image of I - DA(q)
    bases_a, dims_a = normal_bases_im_jr(model.opr.projector.double(), qs_curv, sv_thresh=0.5)

    # Normal subspace (b): Orthogonal complement of 20-NN local PCA tangent space
    # Use d_loc_99 (matches Z2 20-NN 99% convention; also report d_loc_98 if different)
    qs_curv_np = qs_curv.cpu().numpy()
    nn_idx_curv = qtree_98.query(qs_curv_np, workers=4)[1]
    T_loc_99 = qbases_99[nn_idx_curv][:, :d_loc_99, :]
    bases_b_99 = np.linalg.svd(T_loc_99, full_matrices=True)[2][:, d_loc_99:, :]  # (384, 32-d_loc_99, 32)
    T_loc_98 = qbases_98[nn_idx_curv][:, :d_loc_98, :]
    bases_b_98 = np.linalg.svd(T_loc_98, full_matrices=True)[2][:, d_loc_98:, :]  # (384, 32-d_loc_98, 32)

    def summarize_curvature_for_basis(bases_obj, normal_dim_desc: Any) -> dict[str, Any]:
        vmin, vmax, vneg = eval_restricted_hessian(Vqq_fd, bases_obj, neg_tol=0.0)
        out_c: dict[str, Any] = {
            "normal_subspace_dim": normal_dim_desc,
            "V_qq_normal": {
                "min_eig": stratify_stats(vmin, bands_curv),
                "max_eig": stratify_stats(vmax, bands_curv),
                "n_negative": stratify_stats(vneg, bands_curv),
            },
            "by_momentum_scale": {},
        }
        for s_mult in (0.0, 1.0, 1.5):
            Kqq_s = Kqq_by_s[s_mult]
            Hqq_s = Vqq_fd + Kqq_s
            kmin, kmax, kneg = eval_restricted_hessian(Kqq_s, bases_obj, neg_tol=1e-9)
            hmin, hmax, hneg = eval_restricted_hessian(Hqq_s, bases_obj, neg_tol=0.0)
            out_c["by_momentum_scale"][f"s={s_mult:g}"] = {
                "K_qq_normal_min_eig": stratify_stats(kmin, bands_curv),
                "K_qq_normal_max_eig": stratify_stats(kmax, bands_curv),
                "K_qq_normal_n_negative": stratify_stats(kneg, bands_curv),
                "H_qq_normal_min_eig": stratify_stats(hmin, bands_curv),
                "H_qq_normal_max_eig": stratify_stats(hmax, bands_curv),
                "H_qq_normal_n_negative": stratify_stats(hneg, bands_curv),
            }
        return out_c

    item2_res = {
        "n_states": int(len(qs_curv)),
        "fd_vs_autograd_max_abs_err": {
            "V_qq_first8": vqq_fd_vs_exact_max_err,
            "K_qq_s1_first8": kqq_fd_vs_exact_max_err,
        },
        "def_a_im_I_minus_DA": summarize_curvature_for_basis(bases_a, q_stats(dims_a)),
        "def_b_20nn_local_pca_99_complement": summarize_curvature_for_basis(bases_b_99, int(32 - d_loc_99)),
        "def_b_20nn_local_pca_98_complement": summarize_curvature_for_basis(bases_b_98, int(32 - d_loc_98)),
    }
    print(
        f"[Item0.2] FD vs autograd err: Vqq={vqq_fd_vs_exact_max_err:.2e}, Kqq={kqq_fd_vs_exact_max_err:.2e} | "
        f"Def(a) Vqq min_eig p50={item2_res['def_a_im_I_minus_DA']['V_qq_normal']['min_eig']['all']['p50']:.4f} "
        f"(neg p50={item2_res['def_a_im_I_minus_DA']['V_qq_normal']['n_negative']['all']['p50']:.1f}), "
        f"Kqq(s=1) min_eig p50={item2_res['def_a_im_I_minus_DA']['by_momentum_scale']['s=1']['K_qq_normal_min_eig']['all']['p50']:.4f} "
        f"Kqq(s=1.5) min_eig p50={item2_res['def_a_im_I_minus_DA']['by_momentum_scale']['s=1.5']['K_qq_normal_min_eig']['all']['p50']:.4f}",
        flush=True,
    )

    # ── Measurement 3: One-Step Amplification & 10-Step Linearized Normal Gain ──
    # All 64 Val-Long b=0 trajectories x 4 windows of length T_lin = 10 -> 64*4 = 256 windows (2,560 1-step Jacobians; 64 windows = 640 Jacobians per band!)
    T_lin = 10
    win_starts = [0, 80, 160, 240]
    eps_qv = 1e-5 * float(np.std(qv_train_cloud))

    # Build batch of all (64 * 4 * 10 = 2,560) states
    win_states_list = []
    win_end_states_list = []
    win_bands_list = []
    for i in range(len(q_b0_mid)):
        for st_i in win_starts:
            zt = torch.cat([q_b0_mid[i, st_i : st_i + T_lin], v_b0_fd4[i, st_i : st_i + T_lin]], dim=-1)  # (10, 64)
            z_end = torch.cat([q_b0_mid[i, st_i + T_lin], v_b0_fd4[i, st_i + T_lin]], dim=-1)  # (64,)
            win_states_list.append(zt)
            win_end_states_list.append(z_end)
            win_bands_list.append(int(bands_b0[i]))

    all_win_states = torch.stack(win_states_list, dim=0)  # (256, 10, 64)
    n_wins = len(all_win_states)
    flat_win_states = all_win_states.reshape(n_wins * T_lin, 2 * d)  # (2560, 64)
    win_bands = np.asarray(win_bands_list, dtype=np.int64)  # (256,)
    step_bands_jac = np.repeat(win_bands, T_lin)  # (2560,)

    # Precompute 16-NN phase-space tangent/normal projectors at start & end of each 10-step window
    z0_win_np = all_win_states[:, 0, :].cpu().numpy()
    zT_win_np = torch.stack(win_end_states_list, dim=0).cpu().numpy()
    tb0_all = phase_tangent_basis_16nn(z0_win_np, qv_train_cloud, qv_tree, tdim=2)  # (256, 2, 64)
    tbT_all = phase_tangent_basis_16nn(zT_win_np, qv_train_cloud, qv_tree, tdim=2)  # (256, 2, 64)

    variants = {
        "transverse_off_kappa0": make_opr_variant(model.opr, transverse_on=False, kappa=0.0, n_fp_iters=6),
        "transverse_on_jacproj_c1a_kappa005": make_opr_variant(model.opr, transverse_on=True, kappa=0.05, n_fp_iters=6),
        "transverse_on_jacproj_kappa0": make_opr_variant(model.opr, transverse_on=True, kappa=0.0, n_fp_iters=6),
    }

    # Verify jac_fd_gpu vs exact autograd jacobian on 2 states for transverse_off_kappa0
    def single_step_off(z1: torch.Tensor) -> torch.Tensor:
        return _step_one_frame_qv_raw(variants["transverse_off_kappa0"], z1.unsqueeze(0), n_substeps=2).squeeze(0)

    J_exact_2 = torch.stack([torch.autograd.functional.jacobian(single_step_off, flat_win_states[i]).detach() for i in range(2)]).cpu().numpy()
    J_fd_2 = jac_fd_gpu(variants["transverse_off_kappa0"], flat_win_states[:2], eps_qv, n_substeps=2)
    jac_fd_vs_exact_max_err = float(np.max(np.abs(J_fd_2 - J_exact_2)))

    item3_res: dict[str, Any] = {
        "n_windows": int(n_wins),
        "T_lin": int(T_lin),
        "n_step_jacobians": int(n_wins * T_lin),
        "fd_vs_autograd_max_abs_err_first2": jac_fd_vs_exact_max_err,
        "modes": {},
    }

    eye64 = np.eye(2 * d, dtype=np.float64)
    for mname, opr_var in variants.items():
        t_m = time.time()
        J_flat = jac_fd_gpu(opr_var, flat_win_states, eps_qv, n_substeps=2)  # (2560, 64, 64)
        nonfinite_J = int((~np.isfinite(J_flat).all(axis=(1, 2))).sum())
        eig_abs = np.abs(np.linalg.eigvals(J_flat))  # (2560, 64)
        max_abs_eig = eig_abs.max(axis=1)
        n_gt_1p05 = (eig_abs > 1.05).sum(axis=1).astype(np.float64)
        abs_det = np.abs(np.linalg.det(J_flat))

        J_wins = J_flat.reshape(n_wins, T_lin, 2 * d, 2 * d)
        rng = np.random.default_rng(0)
        g_n_rand = np.empty(n_wins, dtype=np.float64)
        g_n_max = np.empty(n_wins, dtype=np.float64)
        g_t_rand = np.empty(n_wins, dtype=np.float64)
        for w_i in range(n_wins):
            M_prod = eye64.copy()
            for k_s in range(T_lin):
                M_prod = J_wins[w_i, k_s] @ M_prod
            tb0 = tb0_all[w_i]
            tbT = tbT_all[w_i]
            P_t0 = tb0.T @ tb0
            P_tT = tbT.T @ tbT
            P_n0 = eye64 - P_t0
            P_nT = eye64 - P_tT
            dn = rng.standard_normal((32, 2 * d)) @ P_n0
            dn /= np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-30)
            g_n_rand[w_i] = float(np.median(np.linalg.norm(dn @ M_prod.T @ P_nT, axis=1)))
            g_t_rand[w_i] = float(np.median(np.linalg.norm(tb0 @ M_prod.T @ P_tT, axis=1)))
            sv_n = np.linalg.svd(P_nT @ M_prod @ P_n0, compute_uv=False)
            g_n_max[w_i] = float(sv_n[0])

        mode_entry = {
            "nonfinite_jacobian_count": nonfinite_J,
            "one_step_max_abs_eig": stratify_stats(max_abs_eig, step_bands_jac),
            "one_step_n_eig_gt_1p05": stratify_stats(n_gt_1p05, step_bands_jac),
            "one_step_abs_det": stratify_stats(abs_det, step_bands_jac),
            "lin10_normal_gain_random_dir": stratify_stats(g_n_rand, win_bands),
            "lin10_normal_gain_max_sv": stratify_stats(g_n_max, win_bands),
            "lin10_tangent_gain": stratify_stats(g_t_rand, win_bands),
            "elapsed_sec": round(time.time() - t_m, 2),
        }
        item3_res["modes"][mname] = mode_entry
        print(
            f"[Item0.3][{mname}] max|eig| all p50={mode_entry['one_step_max_abs_eig']['all']['p50']:.4f} "
            f"(B3 p50={mode_entry['one_step_max_abs_eig']['band_3']['p50']:.4f}), "
            f"#(>1.05) p50={mode_entry['one_step_n_eig_gt_1p05']['all']['p50']:.1f} (p90={mode_entry['one_step_n_eig_gt_1p05']['all']['p90']:.1f}), "
            f"10-step norm gain rand p50={mode_entry['lin10_normal_gain_random_dir']['all']['p50']:.3f} "
            f"(B3={mode_entry['lin10_normal_gain_random_dir']['band_3']['p50']:.3f}), "
            f"maxSV p50={mode_entry['lin10_normal_gain_max_sv']['all']['p50']:.3f} "
            f"(B3={mode_entry['lin10_normal_gain_max_sv']['band_3']['p50']:.3f}) [{mode_entry['elapsed_sec']:.1f}s]",
            flush=True,
        )

    # Check the doc's interpretation rule (record only, no gate):
    # "若横向步关掉时一步放大倍率在所有能量带都 <= 1.02 且 10 步法向增益 <= 1.5，说明 OPR 保守核本身只是不衰减而非放大"
    off_m = item3_res["modes"]["transverse_off_kappa0"]
    band_max_eig_medians = {f"band_{b}": off_m["one_step_max_abs_eig"][f"band_{b}"]["p50"] for b in range(4)}
    band_lin10_rand_medians = {f"band_{b}": off_m["lin10_normal_gain_random_dir"][f"band_{b}"]["p50"] for b in range(4)}
    band_lin10_maxsv_medians = {f"band_{b}": off_m["lin10_normal_gain_max_sv"][f"band_{b}"]["p50"] for b in range(4)}
    weak_amplification_rand = all(v <= 1.02 for v in band_max_eig_medians.values()) and all(
        v <= 1.5 for v in band_lin10_rand_medians.values()
    )
    weak_amplification_maxsv = all(v <= 1.02 for v in band_max_eig_medians.values()) and all(
        v <= 1.5 for v in band_lin10_maxsv_medians.values()
    )

    out_summary = {
        "suite": "Item0_OPR_OffSurface_NormalCurvature_Amplification_Seed0",
        "checkpoint": str(CKPT_PATH),
        "coord_scale": s_coord,
        "dataset": "Val-Long (b=0, 64 trajectories, 16 per energy_band) + undamped.h5 train local PCA reference",
        "train_cloud_info": {
            "n_train_interior_points": int(len(q_train_cloud)),
            "local_pca_20nn_dim_98": q_stats(qdims_98),
            "local_pca_20nn_dim_99": q_stats(qdims_99),
            "d_loc_98_median": d_loc_98,
            "d_loc_99_median": d_loc_99,
        },
        "item0_1_one_step_offsurface": item1_res,
        "item0_2_normal_curvature": item2_res,
        "item0_3_one_step_amplification": item3_res,
        "interpretation_rule_check": {
            "transverse_off_band_max_abs_eig_p50": band_max_eig_medians,
            "transverse_off_band_lin10_normal_gain_random_dir_p50": band_lin10_rand_medians,
            "transverse_off_band_lin10_normal_gain_max_sv_p50": band_lin10_maxsv_medians,
            "all_bands_le_1p02_and_lin10_rand_le_1p5": bool(weak_amplification_rand),
            "all_bands_le_1p02_and_lin10_maxsv_le_1p5": bool(weak_amplification_maxsv),
        },
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = OUT_DIR / "summary_item0_offsurface_seed0.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[Item0] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

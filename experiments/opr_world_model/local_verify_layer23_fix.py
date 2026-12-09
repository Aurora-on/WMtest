"""Controlled 3-Seed Local Empirical Verification of Layer-2 Universal Fix + Layer-3 Symplectic/Multi-Period Fix.

Evaluates on the official 100,000-step LeHami 32D visual encodings (`C1/a0k/samples.npz`, `mass_spring`,
conservative undamped 1-DoF oscillator with ~20 zero-velocity turning points per 266-step rollout),
matching the exact `server_lehami_five_env.py` zero-leakage protocol (`split=0` train, `split=2` `test_K` [H=66],
`split=3` `x1_4K` [H=266] across intermediate horizons H in {33, 66, 133, 266}):

  - Reference `Official_LeHami_100k` (from `summary_ckpts.json` on identical `C1/a0k/samples.npz`):
      `test_K (H=66)` mean_mae = 0.03365 | `x1_4K (H=266)` mean_mae = 0.25115 (off_manifold_x = 14,382.6x)
  - Arm 1 `OPR_OldL2_OldL3` (Pre-fix protocol):
      Old singular relative deadzone `eta_v = ||v_perp|| / (||v|| + 1e-8)` + `n_substeps=1 (dt=1.0), n_fp_iters=2`,
      short forward-only training `H=8->12`.
  - Arm 2 `OPR_NewL2_OldL3` (Layer-2 Universal Fix ONLY):
      Exact same trained weights & integrator as Arm 1, switching ONLY the deadzone gate to the fixed
      singularity-free absolute normal speed `||v_perp|| <= tau_v` in `opr_models.py`.
  - Arm 3 `OPR_NewL2_Substep6FP_Only` (Layer-2 Fix + Test-Time Layer-3 Integrator ONLY):
      Exact same weights as Arm 1/2 + Layer-2 gate, evaluated with `n_substeps=2 (dt=0.5), n_fp_iters=6`.
  - Arm 4 `OPR_NewL2_NewL3_Harmonized` (Layer-2 Fix + Full Layer-3 Fix):
      Shared Stage-1 base + Layer-2 gate + Stage-2 multi-period (`H=24->40`, spanning multiple oscillation
      periods) forward rollout + time-reversed (`H_bwd=18`) backward rollout with `n_substeps=2 (dt=0.5)`
      and `n_fp_iters=4 (train) / 6 (eval)`.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

OPR_ROOT = Path("/Users/weizhixin/Desktop/WM/experiments/opr_wm_20261202")
NPZ_PATH = Path("/Users/weizhixin/Desktop/WM/experiments/lehami_curvature_term_20261127/C1/a0k/samples.npz")
REF_CKPTS_JSON = OPR_ROOT / "server_received/results/lehami_five_env/summary_ckpts.json"
OUT_JSON = OPR_ROOT / "local_layer23_verification_summary.json"

if str(OPR_ROOT) not in sys.path:
    sys.path.insert(0, str(OPR_ROOT))

from opr_models import DenoisingManifoldProjector, OPRPredictor  # noqa: E402


class FastKNNProbe:
    """Identical distance-weighted 25-NN physical probe fitted strictly on split=0 training encodings."""

    def __init__(self, X_tr: np.ndarray, Y_tr: np.ndarray, k: int = 25):
        self.mean = X_tr.mean(0)
        self.std = np.maximum(X_tr.std(0), 1e-6)
        self.tree = cKDTree((X_tr - self.mean) / self.std)
        self.k = min(k, len(X_tr))
        self.Y_tr = Y_tr.astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        flat = X.reshape(-1, X.shape[-1])
        dist, idx = self.tree.query((flat - self.mean) / self.std, k=self.k, workers=2)
        w = 1.0 / (dist + 1e-6)
        w = w / w.sum(1, keepdims=True)
        out = (self.Y_tr[idx] * w[..., None]).sum(1)
        return out.reshape(*X.shape[:-1], self.Y_tr.shape[-1])


def load_grouped_episodes(npz_path: Path) -> dict[int, list[dict[str, Any]]]:
    d = np.load(npz_path)
    src = d["source"][:]
    ep = d["episode"][:]
    fr = d["frame"][:]
    sp = d["split"][:]
    z = d["z"][:].astype(np.float32)
    u = d["u"][:].astype(np.float32)
    x = d["x"][:].astype(np.float32)
    v = d["v"][:].astype(np.float32)

    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i in range(len(fr)):
        buckets[(int(sp[i]), int(src[i]), int(ep[i]))].append(i)

    by_split: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for (s_id, src_id, e_id), idxs in sorted(buckets.items()):
        idxs_sorted = sorted(idxs, key=lambda k: int(fr[k]))
        frames = fr[idxs_sorted]
        if not np.all(np.diff(frames) == 1):
            continue
        by_split[s_id].append({
            "source": src_id,
            "episode": e_id,
            "z": z[idxs_sorted],  # (L, 64) [q(32), p_SG(32)], fd_dt=1.0
            "u": u[idxs_sorted],
            "x": x[idxs_sorted],
            "v": v[idxs_sorted],
        })
    return by_split


def causal_start_from_q(q_ep: np.ndarray, fd_dt: float = 1.0) -> np.ndarray:
    q4 = q_ep[:4]
    tau = np.array([-3.0, -2.0, -1.0, 0.0], dtype=np.float64) * fd_dt
    A = np.stack([np.ones_like(tau), tau, tau ** 2], axis=-1)
    coeffs, _, _, _ = np.linalg.lstsq(A, q4 - q4[-1:], rcond=None)
    p_causal = coeffs[1].astype(np.float32)
    return np.concatenate([q_ep[3], p_causal], axis=-1)


def calibrate_legacy_relative_deadzone(proj: DenoisingManifoldProjector, q_clean: torch.Tensor, v_clean: torch.Tensor) -> dict[str, float]:
    """Reproduces the OLD pre-fix singular relative-velocity calibration (`||v|| > 0.1*median` filter)."""
    with torch.no_grad():
        r_norm, v_perp, _ = proj.jr_jvp_and_vjp(q_clean, v_clean)
        v_norm = v_clean.norm(dim=-1)
        active = v_norm > 0.1 * v_norm.median()
        eta = v_perp[active].norm(dim=-1) / (v_norm[active] + 1e-8) if active.any() else v_perp.norm(dim=-1)
        tr = float(torch.quantile(r_norm.squeeze(-1), 0.985).item()) * 1.30
        tv_rel = float(torch.quantile(eta, 0.985).item()) * 1.30
    return {"tau_r": tr, "tau_v_legacy_rel": tv_rel}


def step_opr_legacy_l2(
    opr64: OPRPredictor,
    q0: torch.Tensor,
    v0: torch.Tensor,
    u: torch.Tensor,
    dt: float,
    tau_r_old: float,
    tau_v_rel_old: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Single step reproducing the OLD pre-fix `eta_v = ||v_perp|| / (||v|| + 1e-8)` turning-point singularity."""
    h_col = q0.new_full((q0.shape[0], 1), float(dt))
    st0 = opr64.metric.cached_state(q0)
    w = opr64.metric.l_inv_mul_cached(st0, v0)

    def legacy_transverse(q: torch.Tensor, w_in: torch.Tensor, m_st: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if opr64.beta_perp <= 0.0 or opr64.projector is None:
            return w_in, w_in.new_zeros(w_in.shape[0])
        v = opr64.metric.l_mul_cached(m_st, w_in)
        r_norm, v_perp, g_v = opr64.projector.jr_jvp_and_vjp(q, v)
        g_w = opr64.metric.lt_mul_cached(m_st, g_v)
        eta_v = v_perp.norm(dim=-1, keepdim=True) / (v.norm(dim=-1, keepdim=True) + 1e-8)
        ex_r = F.relu(r_norm - tau_r_old) / (tau_r_old + 1e-8)
        ex_v = F.relu(eta_v - tau_v_rel_old) / (tau_v_rel_old + 1e-8)
        s = ex_r.pow(2) + ex_v.pow(2)
        gate = s / (1.0 + s)
        vp2 = v_perp.pow(2).sum(dim=-1, keepdim=True)
        gw2 = g_w.pow(2).sum(dim=-1, keepdim=True)
        scale = torch.clamp(vp2 / (gw2 + 1e-12), max=1.0)
        k0 = 0.5 * w_in.pow(2).sum(dim=-1)
        w_out = w_in - (opr64.beta_perp * gate * scale) * g_w
        k1 = 0.5 * w_out.pow(2).sum(dim=-1)
        return w_out, (k0 - k1)

    w, diss_perp1 = legacy_transverse(q0, w, st0)
    p0 = opr64.metric.lt_inv_mul_cached(st0, w)
    q1, p1, st1 = opr64.step_conservative_qp(q0, p0, u, h_col, st0=st0)
    w1 = opr64.metric.lt_mul_cached(st1, p1)
    w1, diss_perp2 = legacy_transverse(q1, w1, st1)
    v1 = opr64.metric.l_mul_cached(st1, w1)
    return q1, v1, {"diss_perp": (diss_perp1 + diss_perp2).detach()}


@torch.no_grad()
def eval_opr_arm(
    opr_model: OPRPredictor,
    splits: dict[int, list[dict[str, Any]]],
    probe: FastKNNProbe,
    v_probe: FastKNNProbe,
    q_tree: cKDTree,
    nn_floor: float,
    n_substeps: int = 1,
    n_fp_iters: int = 2,
    legacy_l2_cal: dict[str, float] | None = None,
    conservative_only: bool = False,
) -> dict[str, Any]:
    opr64 = copy.deepcopy(opr_model).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    if conservative_only:
        opr64.kappa = 0.0
        opr64.beta_perp = 0.0

    dt_sub = 1.0 / float(n_substeps)
    res: dict[str, Any] = {}

    for sp_id, sp_name, H in [(2, "test_K_66", 66), (3, "x1_4K_266", 266)]:
        eps = [e for e in splits[sp_id] if len(e["z"]) >= 4 + H + 1]
        z0 = np.stack([causal_start_from_q(e["z"][:, :32], 1.0) for e in eps], 0)
        u_seq = np.stack([e["u"][3 : 3 + H] for e in eps], 0)
        x_true = np.stack([e["x"][3 : 3 + H + 1] for e in eps], 0)
        v_true = np.stack([e["v"][3 : 3 + H + 1] for e in eps], 0)

        qc = torch.from_numpy(z0[:, :32]).double()
        vc = torch.from_numpy(z0[:, 32:]).double()
        ut = torch.from_numpy(u_seq).double()

        diss_perp_total = torch.zeros(len(eps), dtype=torch.float64)
        step_touch_count = torch.zeros(len(eps), dtype=torch.float64)
        qs = [z0[:, :32]]
        vs = [z0[:, 32:]]

        for k in range(H):
            qn, vn = qc, vc
            dp_step = torch.zeros(len(eps), dtype=torch.float64)
            for _ in range(n_substeps):
                if legacy_l2_cal is not None:
                    qn, vn, diag = step_opr_legacy_l2(
                        opr64, qn, vn, ut[:, k], dt_sub,
                        legacy_l2_cal["tau_r"], legacy_l2_cal["tau_v_legacy_rel"],
                    )
                else:
                    qn, vn, diag = opr64.step_qv(qn, vn, u=ut[:, k], dt=dt_sub)
                dp_step = dp_step + diag["diss_perp"]
            diss_perp_total += dp_step
            step_touch_count += (dp_step > 1e-10).double()
            qc, vc = qn, vn
            qs.append(qc.float().numpy())
            vs.append(vc.float().numpy())

        q_traj = np.stack(qs, 1)  # (N, H+1, 32)
        v_traj = np.stack(vs, 1)  # (N, H+1, 32)
        qv_traj = np.concatenate([q_traj, v_traj], axis=-1)
        x_pred = probe.predict(q_traj)
        v_pred = v_probe.predict(qv_traj)
        err = np.abs(x_pred[:, 1:] - x_true[:, 1:]).mean(-1)  # (N, H)

        d_end, _ = q_tree.query(q_traj[:, -1], k=1, workers=2)
        drift_x = float(np.mean(d_end) / max(nn_floor, 1e-6))

        tail = max(8, H // 5)
        amp_pred = float(np.std(q_traj[:, -tail:]))
        q_gt_tail = np.stack([e["z"][3 + H + 1 - tail : 3 + H + 1, :32] for e in eps], 0)
        amp_true = float(np.std(q_gt_tail))

        sp_dict: dict[str, Any] = {
            "horizon": H,
            "n_episodes": len(eps),
            "mean_mae": float(err.mean()),
            "end_mae": float(err[:, -1].mean()),
            "off_manifold_x": drift_x,
            "late_amp_ratio": amp_pred / max(amp_true, 1e-6),
            "frac_trajs_touched_tube": float((diss_perp_total > 1e-10).float().mean().item()),
            "frac_steps_touched_tube": float((step_touch_count / H).mean().item()),
            "mean_cum_diss_perp": float(diss_perp_total.mean().item()),
        }

        if sp_name == "x1_4K_266":
            sp_dict["sub_horizons"] = {
                str(sh): float(err[:, :sh].mean()) for sh in (33, 66, 133, 266)
            }
            # Physical energy retention E = 0.5*x^2 + 0.5*v^2 & phase-aligned late error
            E_pr = 0.5 * (x_pred[:, 1:, 0] ** 2) + 0.5 * (v_pred[:, 1:, 0] ** 2)
            E_tr = 0.5 * (x_true[:, 1:, 0] ** 2) + 0.5 * (v_true[:, 1:, 0] ** 2)
            late_e_rat = float(np.median((E_pr[:, -40:].mean(1) + 1e-8) / (E_tr[:, -40:].mean(1) + 1e-8)))

            raw_late, ali_late = [], []
            for i in range(len(eps)):
                xp = x_pred[i, 1:, 0]
                xt = x_true[i, 1:, 0]
                raw_late.append(float(np.mean(np.abs(xp[-66:] - xt[-66:]))))
                best = raw_late[-1]
                for lag in range(-10, 11):
                    idx = np.clip(np.arange(H - 66, H) + lag, 0, H - 1)
                    ml = float(np.mean(np.abs(xp[idx] - xt[H - 66 : H])))
                    if ml < best:
                        best = ml
                ali_late.append(best)
            sp_dict["phase_amp_split"] = {
                "late_40step_phys_energy_ratio_median": late_e_rat,
                "late_66step_raw_mae": float(np.mean(raw_late)),
                "late_66step_phase_aligned_mae": float(np.mean(ali_late)),
                "phase_drift_share": float(1.0 - np.mean(ali_late) / max(np.mean(raw_late), 1e-8)),
            }
        res[sp_name] = sp_dict
    return res


def rollout_train_substeps(opr: OPRPredictor, q0: torch.Tensor, v0: torch.Tensor, u_seq: torch.Tensor, n_substeps: int) -> tuple[torch.Tensor, torch.Tensor]:
    qc, vc = q0, v0
    dt_sub = 1.0 / float(n_substeps)
    qs, vs = [], []
    for k in range(u_seq.shape[1]):
        uk = u_seq[:, k]
        for _ in range(n_substeps):
            qc, vc, _ = opr.step_qv(qc, vc, u=uk, dt=dt_sub)
        qs.append(qc)
        vs.append(vc)
    return torch.stack(qs, dim=1), torch.stack(vs, dim=1)


def run_seed(
    seed: int,
    splits: dict[int, list[dict[str, Any]]],
    probe: FastKNNProbe,
    v_probe: FastKNNProbe,
    q_tree: cKDTree,
    nn_floor: float,
    q_tr_t: torch.Tensor,
    p_tr_t: torch.Tensor,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed + 100)
    np.random.seed(seed + 100)
    rng_dae = np.random.default_rng(seed + 901)

    # 1. Fit Self-Supervised Deadzone Projector on split=0 (calibrated with BOTH New Layer-2 and Old Layer-2)
    proj = DenoisingManifoldProjector(latent_dim=32, hidden_dim=192, bottleneck_dim=16)
    q_std = q_tr_t.std(0, keepdim=True).clamp_min(1e-4)
    opt_p = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=1500, eta_min=1e-4)
    N_tr = len(q_tr_t)
    for _ in range(1500):
        idx = rng_dae.integers(0, N_tr, size=256)
        qb, vb = q_tr_t[idx], p_tr_t[idx]
        sig = torch.empty((256, 1)).uniform_(0.02, 0.25) * q_std
        _, vp, _ = proj.jr_jvp_and_vjp(qb, vb)
        lp = (
            (proj(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
            + 0.5 * (proj(qb) - qb).pow(2).mean()
            + 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
        )
        opt_p.zero_grad(); lp.backward(); opt_p.step(); sch_p.step()
    proj.eval()
    sub = rng_dae.choice(N_tr, size=min(12000, N_tr), replace=False)
    new_l2_cal = proj.calibrate_deadzone(q_tr_t[sub], p_tr_t[sub], r_quantile=0.985, v_quantile=0.985, safety_mult=1.30)
    old_l2_cal = calibrate_legacy_relative_deadzone(proj, q_tr_t[sub], p_tr_t[sub])
    print(f"[LocalL23][s={seed}] DAE calibrated ({time.time()-t0:.1f}s): NewL2={new_l2_cal} | OldL2={old_l2_cal}", flush=True)

    act_dim = splits[0][0]["u"].shape[-1]
    tr_eps = [e for e in splits[0] if len(e["z"]) >= 45]

    # 2. Shared Stage-1 Base Training (700 steps, H=8, conservative Riemannian core)
    opr_base = OPRPredictor(
        latent_dim=32, action_dim=act_dim, v_hidden=208, m_hidden=144, rank=6,
        dt=1.0, p_scale=1.0, n_fp_iters=2, metric_enabled=True, transverse_enabled=True,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=16, damping_mode="none",
    )
    opr_base.projector.load_state_dict(proj.state_dict())
    for p in opr_base.projector.parameters():
        p.requires_grad_(False)

    opt_b = torch.optim.AdamW([p for p in opr_base.parameters() if p.requires_grad], lr=1.1e-3, weight_decay=1e-4)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=700, eta_min=2e-4)
    rng_s1 = np.random.default_rng(seed + 42)
    for _ in range(700):
        H_tr = 8
        ep_idx = rng_s1.integers(0, len(tr_eps), size=48)
        z_win, u_win = [], []
        for ei in ep_idx:
            e = tr_eps[ei]
            s = rng_s1.integers(0, len(e["z"]) - H_tr)
            z_win.append(e["z"][s : s + H_tr + 1])
            u_win.append(e["u"][s : s + H_tr])
        zw = torch.from_numpy(np.stack(z_win, 0))
        uw = torch.from_numpy(np.stack(u_win, 0))
        qs, vs = rollout_train_substeps(opr_base, zw[:, 0, :32], zw[:, 0, 32:], uw, n_substeps=1)
        loss = (qs - zw[:, 1:, :32]).pow(2).mean() + 0.25 * (vs - zw[:, 1:, 32:]).pow(2).mean()
        opt_b.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in opr_base.parameters() if p.requires_grad], 1.0)
        opt_b.step(); sch_b.step()
    print(f"[LocalL23][s={seed}] Shared Stage-1 done ({time.time()-t0:.1f}s), loss={loss.item():.6f}", flush=True)

    # 3A. Branch A — Old Layer-3 Stage-2 (exact `server_lehami_five_env.py` protocol: H=12 forward-only,
    #     n_substeps=1 [dt=1.0], n_fp_iters=2, 260 steps)
    opr_old_l3 = copy.deepcopy(opr_base)
    opr_old_l3.kappa = 0.20
    opr_old_l3.beta_perp = 0.22
    opr_old_l3.n_fp_iters = 2
    opt_old = torch.optim.AdamW([p for p in opr_old_l3.parameters() if p.requires_grad], lr=3.5e-4, weight_decay=1e-4)
    sch_old = torch.optim.lr_scheduler.CosineAnnealingLR(opt_old, T_max=260, eta_min=3e-5)
    rng_a = np.random.default_rng(seed + 5000)
    for _ in range(260):
        H_tr = 12
        ep_idx = rng_a.integers(0, len(tr_eps), size=48)
        z_win, u_win = [], []
        for ei in ep_idx:
            e = tr_eps[ei]
            s = rng_a.integers(0, len(e["z"]) - H_tr)
            z_win.append(e["z"][s : s + H_tr + 1])
            u_win.append(e["u"][s : s + H_tr])
        zw = torch.from_numpy(np.stack(z_win, 0))
        uw = torch.from_numpy(np.stack(u_win, 0))
        qs, vs = rollout_train_substeps(opr_old_l3, zw[:, 0, :32], zw[:, 0, 32:], uw, n_substeps=1)
        la = (qs - zw[:, 1:, :32]).pow(2).mean() + 0.25 * (vs - zw[:, 1:, 32:]).pow(2).mean()
        opt_old.zero_grad(); la.backward()
        torch.nn.utils.clip_grad_norm_([p for p in opr_old_l3.parameters() if p.requires_grad], 1.0)
        opt_old.step(); sch_old.step()
    print(f"[LocalL23][s={seed}] Old-L3 Stage-2 done ({time.time()-t0:.1f}s), loss={la.item():.6f}", flush=True)

    # 3B. Branch B — New Layer-3 Stage-2 (n_substeps=2 [dt=0.5], n_fp_iters=3->6,
    #     multi-period H=20->28 [~2.2 full periods of mass_spring] forward + H_bwd=14 time-reversed backward,
    #     matched 260 steps!)
    opr_new_l3 = copy.deepcopy(opr_base)
    opr_new_l3.kappa = 0.20
    opr_new_l3.beta_perp = 0.22
    opr_new_l3.n_fp_iters = 3
    opt_new = torch.optim.AdamW([p for p in opr_new_l3.parameters() if p.requires_grad], lr=3.5e-4, weight_decay=1e-4)
    sch_new = torch.optim.lr_scheduler.CosineAnnealingLR(opt_new, T_max=260, eta_min=2e-5)
    rng_b = np.random.default_rng(seed + 5000)
    for step in range(1, 261):
        H_tr = 20 if step <= 110 else 28
        ep_idx = rng_b.integers(0, len(tr_eps), size=24)
        z_win, u_win = [], []
        for ei in ep_idx:
            e = tr_eps[ei]
            s = rng_b.integers(0, len(e["z"]) - H_tr)
            z_win.append(e["z"][s : s + H_tr + 1])
            u_win.append(e["u"][s : s + H_tr])
        zw = torch.from_numpy(np.stack(z_win, 0))
        uw = torch.from_numpy(np.stack(u_win, 0))
        qs, vs = rollout_train_substeps(opr_new_l3, zw[:, 0, :32], zw[:, 0, 32:], uw, n_substeps=2)
        loss_fwd = (qs - zw[:, 1:, :32]).pow(2).mean() + 0.25 * (vs - zw[:, 1:, 32:]).pow(2).mean()

        # Time-reversed backward conservative rollout (H_bwd=14) enforcing reversible period symmetry
        H_bwd = 14
        q_end = zw[:, H_tr, :32]
        v_end_neg = -zw[:, H_tr, 32:]
        u_bwd = torch.flip(uw[:, H_tr - H_bwd : H_tr], dims=[1])
        qb_p, vb_neg_p = rollout_train_substeps(opr_new_l3, q_end, v_end_neg, u_bwd, n_substeps=2)
        idx_bwd = [H_tr - k for k in range(1, H_bwd + 1)]
        loss_bwd = (qb_p - zw[:, idx_bwd, :32]).pow(2).mean() + 0.25 * (vb_neg_p - (-zw[:, idx_bwd, 32:])).pow(2).mean()

        lb = loss_fwd + 0.35 * loss_bwd
        opt_new.zero_grad(); lb.backward()
        torch.nn.utils.clip_grad_norm_([p for p in opr_new_l3.parameters() if p.requires_grad], 1.0)
        opt_new.step(); sch_new.step()
        if step == 130:
            print(f"[LocalL23][s={seed}] New-L3 step 130/260 ({time.time()-t0:.1f}s), loss={lb.item():.6f}", flush=True)
    print(f"[LocalL23][s={seed}] New-L3 Stage-2 done ({time.time()-t0:.1f}s), loss={lb.item():.6f}", flush=True)

    arms = {
        "OPR_OldL2_OldL3": eval_opr_arm(
            opr_old_l3, splits, probe, v_probe, q_tree, nn_floor,
            n_substeps=1, n_fp_iters=2, legacy_l2_cal=old_l2_cal,
        ),
        "OPR_NewL2_OldL3": eval_opr_arm(
            opr_old_l3, splits, probe, v_probe, q_tree, nn_floor,
            n_substeps=1, n_fp_iters=2, legacy_l2_cal=None,
        ),
        "OPR_NewL2_Substep6FP_Only": eval_opr_arm(
            opr_old_l3, splits, probe, v_probe, q_tree, nn_floor,
            n_substeps=2, n_fp_iters=6, legacy_l2_cal=None,
        ),
        "OPR_NewL2_NewL3_Harmonized": eval_opr_arm(
            opr_new_l3, splits, probe, v_probe, q_tree, nn_floor,
            n_substeps=2, n_fp_iters=6, legacy_l2_cal=None,
        ),
        "OPR_OldL3_Conservative": eval_opr_arm(
            opr_old_l3, splits, probe, v_probe, q_tree, nn_floor,
            n_substeps=1, n_fp_iters=2, legacy_l2_cal=None, conservative_only=True,
        ),
        "OPR_NewL3_Conservative": eval_opr_arm(
            opr_new_l3, splits, probe, v_probe, q_tree, nn_floor,
            n_substeps=2, n_fp_iters=6, legacy_l2_cal=None, conservative_only=True,
        ),
    }

    for aname, ares in arms.items():
        m66 = ares["test_K_66"]["mean_mae"]
        m266 = ares["x1_4K_266"]["mean_mae"]
        tt66 = ares["test_K_66"]["frac_trajs_touched_tube"] * 100.0
        st66 = ares["test_K_66"]["frac_steps_touched_tube"] * 100.0
        er = ares["x1_4K_266"]["phase_amp_split"]["late_40step_phys_energy_ratio_median"]
        print(
            f"  [{aname:27s}] test_K(66)={m66:.5f} (traj_touch={tt66:5.1f}%, step_touch={st66:5.1f}%) "
            f"| x1_4K(266)={m266:.5f} | E_rat={er:.3f}",
            flush=True,
        )

    return {
        "seed": seed,
        "new_l2_calibration": new_l2_cal,
        "old_l2_calibration": old_l2_cal,
        "wall_sec": round(time.time() - t0, 2),
        "arms": arms,
    }


def mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    splits = load_grouped_episodes(NPZ_PATH)
    q_tr_np = np.concatenate([e["z"][:, :32] for e in splits[0]], 0)
    p_tr_np = np.concatenate([e["z"][:, 32:] for e in splits[0]], 0)
    qv_tr_np = np.concatenate([q_tr_np, p_tr_np], axis=-1)
    x_tr_np = np.concatenate([e["x"] for e in splits[0]], 0)
    v_tr_np = np.concatenate([e["v"] for e in splits[0]], 0)

    probe = FastKNNProbe(q_tr_np, x_tr_np, k=25)
    v_probe = FastKNNProbe(qv_tr_np, v_tr_np, k=25)
    q_tree = cKDTree(q_tr_np)
    d2, _ = q_tree.query(q_tr_np[:4000], k=2, workers=2)
    nn_floor = float(np.median(d2[:, 1]))

    ref_lehami = None
    if REF_CKPTS_JSON.exists():
        ref_data = json.loads(REF_CKPTS_JSON.read_text())["results"]
        ref_lehami = {
            "test_K_66_mean_mae": mean_std([ref_data[f"a0k_s{s}"]["arms"]["Official_LeHami"]["test_K"]["mean_mae"] for s in (0, 1, 2) if f"a0k_s{s}" in ref_data]),
            "x1_4K_266_mean_mae": mean_std([ref_data[f"a0k_s{s}"]["arms"]["Official_LeHami"]["x1_4K"]["mean_mae"] for s in (0, 1, 2) if f"a0k_s{s}" in ref_data]),
            "seed0_exact": ref_data["a0k_s0"]["arms"]["Official_LeHami"],
        }
        print(f"[LocalL23] Reference Official_LeHami (a0k_s0): test_K(66)={ref_data['a0k_s0']['arms']['Official_LeHami']['test_K']['mean_mae']:.5f} | x1_4K(266)={ref_data['a0k_s0']['arms']['Official_LeHami']['x1_4K']['mean_mae']:.5f}", flush=True)

    q_tr_t = torch.from_numpy(q_tr_np)
    p_tr_t = torch.from_numpy(p_tr_np)

    per_seed = {}
    for seed in (0, 1, 2):
        per_seed[f"seed_{seed}"] = run_seed(seed, splits, probe, v_probe, q_tree, nn_floor, q_tr_t, p_tr_t)

    arm_names = list(per_seed["seed_0"]["arms"].keys())
    agg: dict[str, Any] = {}
    for aname in arm_names:
        agg[aname] = {}
        for sp_name in ("test_K_66", "x1_4K_266"):
            d_sp: dict[str, Any] = {
                k: mean_std([per_seed[f"seed_{s}"]["arms"][aname][sp_name][k] for s in (0, 1, 2)])
                for k in (
                    "mean_mae",
                    "end_mae",
                    "off_manifold_x",
                    "late_amp_ratio",
                    "frac_trajs_touched_tube",
                    "frac_steps_touched_tube",
                    "mean_cum_diss_perp",
                )
            }
            if sp_name == "x1_4K_266":
                d_sp["sub_horizons"] = {
                    sh: mean_std([per_seed[f"seed_{s}"]["arms"][aname][sp_name]["sub_horizons"][sh] for s in (0, 1, 2)])
                    for sh in ("33", "66", "133", "266")
                }
                d_sp["phase_amp_split"] = {
                    pk: mean_std([per_seed[f"seed_{s}"]["arms"][aname][sp_name]["phase_amp_split"][pk] for s in (0, 1, 2)])
                    for pk in (
                        "late_40step_phys_energy_ratio_median",
                        "late_66step_raw_mae",
                        "late_66step_phase_aligned_mae",
                        "phase_drift_share",
                    )
                }
            agg[aname][sp_name] = d_sp

    summary = {
        "protocol": "Controlled 3-seed local verification on official 100k-step LeHami 32D visual encodings (C1/a0k/samples.npz, mass_spring conservative 1-DoF oscillator, H=66 test_K & H=266 x1_4K)",
        "total_wall_sec": round(time.time() - t0, 2),
        "reference_official_lehami": ref_lehami,
        "aggregate_3seed": agg,
        "per_seed": per_seed,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[LocalL23] SAVED {OUT_JSON} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

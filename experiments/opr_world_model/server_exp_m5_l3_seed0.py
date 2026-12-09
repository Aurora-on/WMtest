"""M5 Experiment v2 (L3 Anisotropic Cart-Pole, Seed 0): M2-Flat Backbone + Tangent-Projected Unit Cayley Port.

Strictly follows `OPR方法构造问题与改进_给执行AI_2026-12-08.md` (Section 三, M5):
  - Loads existing frozen Stage-1 visual encoder + OPR from
    `long_runs/l3_anisotropic_cartpole_15k/seed_0/stage1_latest.pt` (zero pixel retraining).
  - Applies M2 (unified `fd4_5pt` + strong energy flatness `w_flat=2.0`) and M4 (`conserve_e=True`)
    during the conservative backbone refinement so `b_theta=0` has crisp energy conservation
    and near-zero false positives in the M1 ledger.
  - Removes `HistoryContextNet` completely.
  - Projects the context-free unit direction field `B_hat(q)` onto the self-supervised
    tangent plane `DA_psi(q)` of the frozen `DenoisingManifoldProjector` (eliminating the
    22D normal-space degeneracy while using zero labels), then normalizes `||B_hat(q)||_2 = 1`.
  - Sets `B(q) = sqrt(max(gamma_hat, 0)) * B_hat(q)` with `gamma_hat` from the M1 3-parameter
    projected-work ledger `W_B(t) = int ||B_hat(q)^T w||^2 dt` + SE gate.
  - Evaluates on 32 held-out VAL groups (`val_32grp`), and evaluates 48 TEST groups ONLY when
    `--include-test` is passed for the final one-shot test run.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

SSD = Path("/home/weizhixin/ssd")
L3_DIR = SSD / "opr_wm_20261202/long_runs/l3_anisotropic_cartpole_15k"
OUT_DIR = SSD / "opr_wm_20261202/results/exp_m5_l3_seed0"

from long_l3_anisotropic_cartpole_20k import HighCapEncoder64, encode_pixels_all, load_or_build_dataset  # noqa: E402
from long_opr_backbone import atomic_save_json, atomic_save_torch, seed_all  # noqa: E402
from opr_models import (  # noqa: E402
    LowRankCayleyPort,
    OPRPredictor,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
)
from server_anisotropic_cartpole import (  # noqa: E402
    B_REGIMES,
    DT,
    HISTORY,
    render_cartpole_64,
    trailing_vel,
)


class TangentProjectedCayleyPort(LowRankCayleyPort):
    """Context-free unit-direction Cayley port projected onto the self-supervised manifold tangent plane T_w(q).

    Eliminates normal-space leakage in high-D latent space (22 normal dims in R^24) using ONLY
    the frozen self-supervised DenoisingManifoldProjector DA_psi(q) and metric L(q) (zero labels).
    """

    def __init__(self, latent_dim: int, rank: int = 1, hidden_dim: int = 96):
        super().__init__(latent_dim=latent_dim, context_dim=1, rank=rank, hidden_dim=hidden_dim, unit_direction_only=True)
        # Non-module weak reference holder to parent OPRPredictor (avoid circular nn.Module registration)
        self._owner_ref: list[OPRPredictor] = []

    def bind_owner(self, owner: OPRPredictor):
        self._owner_ref = [owner]

    def direction_B_hat(self, q: torch.Tensor) -> torch.Tensor:
        B_raw = self.net(q).view(q.shape[0], self.latent_dim, self.rank)  # (N, d, r)
        if self._owner_ref and self._owner_ref[0].projector is not None:
            owner = self._owner_ref[0]
            cols = []
            for j in range(self.rank):
                bj = B_raw[:, :, j]
                v_b = owner.w_to_v(q, bj)
                _, v_perp, _ = owner.projector.jr_jvp_and_vjp(q, v_b)
                b_tan = owner.v_to_w(q, v_b - v_perp)
                cols.append(b_tan)
            B_proj = torch.stack(cols, dim=-1)
        else:
            B_proj = B_raw
        col_norm = (B_proj.pow(2).sum(dim=1, keepdim=True) + 1e-16).sqrt()
        return B_proj / col_norm


@torch.no_grad()
def compute_bhat_tangent_angles(
    encoder: HighCapEncoder64,
    opr: OPRPredictor,
    kin_states: np.ndarray,
    device: torch.device,
    n_samples: int = 256,
    eps: float = 1e-2,
) -> dict[str, Any]:
    """Measure unsigned acute angles (degrees in [0, 90]) between learned B_hat(q) and physical tangents."""
    assert opr.cayley_port is not None and opr.cayley_port.unit_direction_only
    flat = kin_states.reshape(-1, 4)
    rng = np.random.default_rng(20261208)
    idx = rng.choice(len(flat), size=min(n_samples, len(flat)), replace=False)
    sel = flat[idx]
    y_base = sel.copy()
    y_base[:, 1] = sel[:, 1] + math.pi

    def enc_y(y_arr: np.ndarray) -> torch.Tensor:
        px = render_cartpole_64(y_arr)
        t = torch.from_numpy(px).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        return encoder(t)

    y_th_p = y_base.copy(); y_th_p[:, 1] += eps
    y_th_m = y_base.copy(); y_th_m[:, 1] -= eps
    y_x_p = y_base.copy(); y_x_p[:, 0] += eps
    y_x_m = y_base.copy(); y_x_m[:, 0] -= eps

    q0 = enc_y(y_base)
    dq_dth = (enc_y(y_th_p) - enc_y(y_th_m)) / (2.0 * eps)
    dq_dx = (enc_y(y_x_p) - enc_y(y_x_m)) / (2.0 * eps)

    e_th = opr.v_to_w(q0, dq_dth)
    e_x = opr.v_to_w(q0, dq_dx)
    proj_coeff = (e_th * e_x).sum(dim=-1, keepdim=True) / (e_x.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
    e_th_perp = e_th - proj_coeff * e_x

    b_hat = opr.cayley_port.direction_B_hat(q0).squeeze(-1)
    v_b = opr.w_to_v(q0, b_hat)

    # Also compute angle of B_hat to the 2D physical tangent plane span(e_x, e_th)
    u1 = e_x / e_x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u2 = e_th_perp / e_th_perp.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    in_plane = ((b_hat * u1).sum(-1).pow(2) + (b_hat * u2).sum(-1).pow(2)).clamp(0.0, 1.0).sqrt()
    plane_ang = torch.rad2deg(torch.acos(in_plane)).cpu().numpy()

    def acute_deg(u: torch.Tensor, v: torch.Tensor) -> dict[str, float]:
        cos_abs = ((u * v).sum(dim=-1).abs() / (u.norm(dim=-1).clamp_min(1e-12) * v.norm(dim=-1).clamp_min(1e-12))).clamp(0.0, 1.0)
        ang = torch.rad2deg(torch.acos(cos_abs)).cpu().numpy()
        return {
            "median_deg": float(np.median(ang)),
            "mean_deg": float(np.mean(ang)),
            "p10_deg": float(np.quantile(ang, 0.10)),
            "p90_deg": float(np.quantile(ang, 0.90)),
        }

    return {
        "n_samples": int(len(sel)),
        "angle_Bhat_vs_e_theta_whitened": acute_deg(b_hat, e_th),
        "angle_Bhat_vs_e_theta_perp_dual": acute_deg(b_hat, e_th_perp),
        "angle_Bhat_vs_e_x_whitened": acute_deg(b_hat, e_x),
        "angle_LBhat_vs_dq_dtheta_latent": acute_deg(v_b, dq_dth),
        "angle_Bhat_to_2D_tangent_plane": {
            "median_deg": float(np.median(plane_ang)),
            "mean_deg": float(np.mean(plane_ang)),
        },
        "angle_e_theta_vs_e_x_whitened": acute_deg(e_th, e_x),
    }


def evaluate_l3_split(
    name: str,
    opr: OPRPredictor,
    q_split: torch.Tensor,
    canon_split: np.ndarray,
    b_split: np.ndarray,
    decode_canon,
    device: torch.device,
    damping_mode_eval: str = "proj_ols3_se",  # {"none", "scalar_ols3_se", "proj_ols3", "proj_ols3_se"}
    z_thresh: float = 2.0,
    centered_start: bool = True,
) -> dict[str, Any]:
    H_eval = 75
    truth = canon_split[:, HISTORY - 1 : HISTORY - 1 + H_eval + 1]
    qh = q_split[:, :HISTORY]
    dtw = qh.new_full((len(qh), HISTORY - 1, 1), DT)

    with torch.no_grad():
        if damping_mode_eval == "none":
            gam_raw = torch.zeros((len(qh), 1), device=device)
            gam_port = torch.zeros((len(qh), 1), device=device)
            lam_t = torch.ones((len(qh), 1), device=device)
        elif damping_mode_eval == "scalar_ols3_se":
            gam_raw, lam_t, se_t = estimate_riemannian_history_damping(opr, qh, dtw, deriv_order=4, cond_max=30.0)
            gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
        elif damping_mode_eval in ("proj_ols3", "proj_ols3_se"):
            gam_raw, lam_t, se_t = estimate_riemannian_history_damping(
                opr, qh, dtw, deriv_order=4, cond_max=30.0, projected_port=opr.cayley_port
            )
            if damping_mode_eval == "proj_ols3_se":
                gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)
            else:
                gam_port = gam_raw.clamp_min(0.0)
        else:
            raise ValueError(damping_mode_eval)

        if centered_start:
            # M3 centered start at frame 18 + roll 2 frames to frame 20
            v_mid = centered_velocity_5pt(qh, dtw, order=4)
            qc, vc = qh[:, -3].clone(), v_mid[:, -1].clone()
            for _ in range(2):
                qc, vc, _ = opr.step_qv(qc, vc, dt=DT, context=gam_port)
        else:
            qc, vc = trailing_vel(qh, DT)

        r_f = [torch.cat([qc, vc], -1)]
        for _ in range(H_eval):
            qc, vc, _ = opr.step_qv(qc, vc, dt=DT, context=gam_port)
            r_f.append(torch.cat([qc, vc], -1))
        pred_c = decode_canon(torch.stack(r_f, 1).cpu().numpy())

    damped_m = b_split >= 0.15
    und_m = b_split == 0.0
    gam_raw_np = gam_raw.squeeze(-1).cpu().numpy()
    gam_port_np = gam_port.squeeze(-1).cpu().numpy()

    return {
        "arm": name,
        "all_x_mae": float(np.mean(np.abs(pred_c[:, 1:, 0] - truth[:, 1:, 0]))),
        "all_phi_mae": float(np.mean(np.abs(pred_c[:, 1:, 1] - truth[:, 1:, 1]))),
        "all_px_conserved_mae": float(np.mean(np.abs(pred_c[:, 1:, 2] - truth[:, 1:, 2]))),
        "all_ptheta_mae": float(np.mean(np.abs(pred_c[:, 1:, 3] - truth[:, 1:, 3]))),
        "damped_cart_px_retention_ratio": float(
            np.sqrt(np.mean(pred_c[damped_m, -25:, 2] ** 2) / np.mean(truth[damped_m, -25:, 2] ** 2))
        ),
        "damped_late_phi_mae": float(np.mean(np.abs(pred_c[damped_m, -25:, 1] - truth[damped_m, -25:, 1]))),
        "undamped_phi_mae": float(np.mean(np.abs(pred_c[und_m, 1:, 1] - truth[und_m, 1:, 1]))),
        "b0_gamma_port_nonzero_frac": float(np.mean(gam_port_np[und_m] > 0.0)),
        "b0_gamma_raw_p90": float(np.quantile(gam_raw_np[und_m], 0.90)),
        "gamma_port_median_by_b": {f"{bv:g}": float(np.median(gam_port_np[b_split == bv])) for bv in B_REGIMES},
        "lam_median": float(np.median(lam_t.squeeze(-1).cpu().numpy())),
        "by_b_theta": {
            f"{bv:g}": {
                "x_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 0] - truth[b_split == bv, 1:, 0]))),
                "phi_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 1] - truth[b_split == bv, 1:, 1]))),
                "px_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 2] - truth[b_split == bv, 1:, 2]))),
            }
            for bv in B_REGIMES
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cons-steps", type=int, default=1600)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--port-steps", type=int, default=2000)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--z-thresh", type=float, default=2.0)
    p.add_argument("--eval-only", action="store_true", help="Skip training and load existing v2 model for one-shot test pass.")
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed)
    print(
        f"[M5-L3-v2] Starting seed={args.seed} w_flat={args.w_flat} eval_only={args.eval_only} include_test={args.include_test} on {device}",
        flush=True,
    )

    data = load_or_build_dataset(L3_DIR / "cartpole_dataset_cache.npz", n_tr=160, n_te=48)
    ck = torch.load(L3_DIR / f"seed_{args.seed}/stage1_latest.pt", map_location="cpu", weights_only=False)

    q_dim = 24
    encoder = HighCapEncoder64(q_dim=q_dim).to(device)
    encoder.load_state_dict(ck["enc"], strict=True)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    n_reg = len(B_REGIMES)
    n_tr_sub = 128 * n_reg
    tr_px_all = data["train"]["pixels"]
    b_tr_all = data["train"]["b_theta"]
    canon_tr_all = data["train"]["canon"]
    kin_tr_all = data["train"]["kin"]

    q_tr_all = encode_pixels_all(encoder, tr_px_all, device).to(device)
    q_tr = q_tr_all[:n_tr_sub]
    b_tr = b_tr_all[:n_tr_sub]
    q_val = q_tr_all[n_tr_sub:]
    b_val = b_tr_all[n_tr_sub:]
    canon_val = canon_tr_all[n_tr_sub:]
    kin_val = kin_tr_all[n_tr_sub:]

    def make_m5_opr() -> OPRPredictor:
        m = OPRPredictor(
            latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
            dt=DT, p_scale=1.0, n_fp_iters=4, metric_enabled=True, transverse_enabled=True,
            kappa=0.0, beta_perp=0.0, bottleneck_dim=12, damping_mode="cayley_lowrank",
            context_dim=1, cayley_rank=1, transverse_conserve_energy=True, cayley_unit_direction=True,
        ).to(device)
        m.metric.max_beta = 0.30
        m.cayley_port = TangentProjectedCayleyPort(latent_dim=q_dim, rank=1, hidden_dim=96).to(device)
        m.cayley_port.bind_owner(m)
        return m

    backbone_ckpt = args.out / f"seed_{args.seed}_cons_backbone_v2.pt"
    model_ckpt = args.out / f"seed_{args.seed}_m5_v2_model.pt"

    if args.eval_only and model_ckpt.exists():
        mck = torch.load(model_ckpt, map_location=device, weights_only=False)
        opr_m5 = make_m5_opr()
        opr_m5.load_state_dict(mck["opr"], strict=True)
        opr_m5.kappa = 0.25
        opr_m5.beta_perp = 0.25
        opr_m5.transverse_conserve_energy = True
        opr_m5.cayley_port.bind_owner(opr_m5)
        opr_m5.eval()
        dz_cal = mck["deadzone"]
        print(f"[M5-L3-v2] Loaded saved M5 v2 model from {model_ckpt}", flush=True)
    else:
        opr_base = make_m5_opr()
        if backbone_ckpt.exists():
            bck = torch.load(backbone_ckpt, map_location=device, weights_only=False)
            opr_base.load_state_dict(bck["opr"], strict=True)
            opr_base.kappa = 0.25
            opr_base.beta_perp = 0.25
            opr_base.transverse_conserve_energy = True
            dz_cal = bck["deadzone"]
            print(f"[M5-L3-v2] Loaded cached M2-flat backbone from {backbone_ckpt}", flush=True)
        else:
            s1_sd = {k: v for k, v in ck["opr"].items() if not k.startswith("cayley_port.")}
            opr_base.load_state_dict(s1_sd, strict=False)

            q_tr_und = q_tr[torch.from_numpy(b_tr == 0.0).to(device)]
            dtw_und = q_tr_und.new_full((q_tr_und.shape[0], q_tr_und.shape[1] - 1, 1), DT)
            v_und_fd4 = centered_velocity_5pt(q_tr_und, dtw_und, order=4)  # aligned with q[:, 2:-2]
            N_u, T_u, _ = q_tr_und.shape
            M_win = HISTORY - 4
            rng = np.random.default_rng(72000 + args.seed)
            tau_ref = DT

            opt_c = torch.optim.AdamW(
                [p for n, p in opr_base.named_parameters() if not n.startswith("cayley_port.") and not n.startswith("projector.")],
                lr=4e-4, weight_decay=1e-4,
            )
            sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(1, args.cons_steps), eta_min=2e-5)

            for step in range(1, args.cons_steps + 1):
                H = 16 if step <= args.cons_steps // 2 else 26
                ep_i = rng.integers(0, N_u, size=64)
                t0_i = rng.integers(2, T_u - 2 - H, size=64)
                q0 = torch.stack([q_tr_und[i, t] for i, t in zip(ep_i, t0_i)], 0)
                v0 = torch.stack([v_und_fd4[i, t - 2] for i, t in zip(ep_i, t0_i)], 0)
                q_targ = torch.stack([q_tr_und[i, t + 1 : t + 1 + H] for i, t in zip(ep_i, t0_i)], 0)
                v_targ = torch.stack([v_und_fd4[i, t - 1 : t - 1 + H] for i, t in zip(ep_i, t0_i)], 0)
                qc, vc = q0, v0
                ctx_z = q0.new_zeros((64, 1))
                qs, vs = [], []
                for _ in range(H):
                    qc, vc, _ = opr_base.step_qv(qc, vc, dt=DT, context=ctx_z)
                    qs.append(qc); vs.append(vc)

                # Strong M2 energy flatness loss on 21-frame undamped windows
                ep_w = rng.integers(0, N_u, size=64)
                s_w = rng.integers(0, v_und_fd4.shape[1] - M_win + 1, size=64)
                q_mw = torch.stack([q_tr_und[i, s + 2 : s + 2 + M_win] for i, s in zip(ep_w, s_w)], 0)
                v_mw = torch.stack([v_und_fd4[i, s : s + M_win] for i, s in zip(ep_w, s_w)], 0)
                wf_w = opr_base.v_to_w(q_mw.reshape(-1, q_dim), v_mw.reshape(-1, q_dim))
                K_w = 0.5 * wf_w.pow(2).sum(-1).reshape(64, M_win)
                u_z = q_mw.new_zeros((64 * M_win, 1))
                V_w = opr_base.V_net(torch.cat([q_mw.reshape(-1, q_dim), opr_base.act_emb(u_z)], -1)).reshape(64, M_win)
                H_w = K_w + V_w
                ratio_w = H_w.var(dim=1, unbiased=False) / K_w.mean(dim=1).clamp_min(1e-5).pow(2)
                l_flat = ratio_w.mean()
                med_std = float(ratio_w.detach().clamp_min(0.0).sqrt().median().item())

                lc = (
                    (torch.stack(qs, 1) - q_targ).pow(2).mean()
                    + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
                    + float(args.w_flat) * l_flat
                )
                opt_c.zero_grad(set_to_none=True); lc.backward()
                torch.nn.utils.clip_grad_norm_(opr_base.parameters(), 0.8)
                opt_c.step(); sch_c.step()

                if step % 400 == 0 or step == args.cons_steps:
                    print(f"[M5-L3-v2] cons step {step}/{args.cons_steps} H={H} loss={lc.item():.5f} flat={l_flat.item():.5f} stdH/K={med_std:.4f}", flush=True)

            # Fit tangent-consistent DenoisingManifoldProjector on 128 train groups
            dtw_tr = q_tr.new_full((q_tr.shape[0], q_tr.shape[1] - 1, 1), DT)
            v_mid_tr = centered_velocity_5pt(q_tr, dtw_tr, order=4).reshape(-1, q_dim).detach()
            q_mid_tr = q_tr[:, 2:-2].reshape(-1, q_dim).detach()
            q_std = q_mid_tr.std(0, keepdim=True).clamp_min(1e-4)
            opt_dae = torch.optim.AdamW(opr_base.projector.parameters(), lr=1.5e-3, weight_decay=1e-5)
            for _ in range(args.dae_steps):
                idx = rng.integers(0, len(q_mid_tr), size=256)
                qb, vb = q_mid_tr[idx], v_mid_tr[idx]
                sig = torch.empty((256, 1), device=device).uniform_(0.02, 0.25) * q_std
                _, vp, _ = opr_base.projector.jr_jvp_and_vjp(qb, vb)
                ld = (
                    (opr_base.projector(qb + sig * torch.randn_like(qb)) - qb).pow(2).mean()
                    + 0.5 * (opr_base.projector(qb) - qb).pow(2).mean()
                    + 0.25 * (vp.pow(2).sum(-1) / (vb.pow(2).sum(-1) + 1e-6)).mean()
                )
                opt_dae.zero_grad(set_to_none=True); ld.backward(); opt_dae.step()
            dz_cal = opr_base.projector.calibrate_deadzone(q_mid_tr[:16000], v_mid_tr[:16000], r_quantile=0.985, v_quantile=0.985, safety_mult=1.3)
            opr_base.kappa = 0.25
            opr_base.beta_perp = 0.25
            opr_base.transverse_conserve_energy = True
            atomic_save_torch({"opr": opr_base.state_dict(), "deadzone": dz_cal}, backbone_ckpt)
            print(f"[M5-L3-v2] Saved M2-flat backbone + deadzone {dz_cal} -> {backbone_ckpt}", flush=True)

        # 2. Freeze backbone & projector; train ONLY tangent-projected unit direction field B_hat(q)!
        opr_m5 = make_m5_opr()
        opr_m5.load_state_dict(opr_base.state_dict(), strict=True)
        opr_m5.kappa = 0.25
        opr_m5.beta_perp = 0.25
        opr_m5.transverse_conserve_energy = True
        opr_m5.cayley_port.bind_owner(opr_m5)
        for param in opr_m5.parameters():
            param.requires_grad_(False)
        for param in opr_m5.cayley_port.parameters():
            param.requires_grad_(True)

        dtw_tr_all = q_tr.new_full((q_tr.shape[0], q_tr.shape[1] - 1, 1), DT)
        v_tr_fd4 = centered_velocity_5pt(q_tr, dtw_tr_all, order=4)  # aligned with q_tr[:, 2:-2]

        opt_p = torch.optim.AdamW(opr_m5.cayley_port.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(1, args.port_steps), eta_min=5e-5)
        rng = np.random.default_rng(73000 + args.seed)
        tau_ref = DT

        for step in range(1, args.port_steps + 1):
            H = 18 if step <= args.port_steps // 3 else 30
            tot = HISTORY + H + 2
            ep_i = rng.integers(0, q_tr.shape[0], size=64)
            s_i = rng.integers(0, q_tr.shape[1] - tot + 1, size=64)
            qw = torch.stack([q_tr[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
            qh = qw[:, :HISTORY]
            dtw_h = qh.new_full((64, HISTORY - 1, 1), DT)

            # Estimate gamma_hat from M1 3-param projected-work ledger using current tangent-projected B_hat(q)
            with torch.no_grad():
                gam_raw, _, se_t = estimate_riemannian_history_damping(
                    opr_m5, qh, dtw_h, deriv_order=4, cond_max=30.0, projected_port=opr_m5.cayley_port
                )
                gam_ctx = gate_damping_by_se(gam_raw, se_t, z_thresh=1.5).clamp(0.0, 12.0)

            # Start from exact centered frame-18 state (consistent with M2/M3!) and roll H+2 steps (comparing frames 20..20+H)
            q0 = torch.stack([q_tr[i, s + HISTORY - 3] for i, s in zip(ep_i, s_i)], 0)
            v0 = torch.stack([v_tr_fd4[i, s + HISTORY - 5] for i, s in zip(ep_i, s_i)], 0)
            q_targ = torch.stack([q_tr[i, s + HISTORY - 2 : s + HISTORY - 2 + H + 2] for i, s in zip(ep_i, s_i)], 0)
            v_targ = torch.stack([v_tr_fd4[i, s + HISTORY - 4 : s + HISTORY - 4 + H + 2] for i, s in zip(ep_i, s_i)], 0)

            qc, vc = q0, v0
            qs, vs = [], []
            for _ in range(H + 2):
                qc, vc, _ = opr_m5.step_qv(qc, vc, dt=DT, context=gam_ctx)
                qs.append(qc); vs.append(vc)
            lp = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            opt_p.zero_grad(set_to_none=True); lp.backward()
            torch.nn.utils.clip_grad_norm_(opr_m5.cayley_port.parameters(), 1.0)
            opt_p.step(); sch_p.step()

            if step % 500 == 0 or step == args.port_steps:
                nz = float((gam_ctx > 0).float().mean().item())
                g_pos = float(gam_ctx[gam_ctx > 0].median().item()) if (gam_ctx > 0).any() else 0.0
                print(f"[M5-L3-v2] port step {step}/{args.port_steps} H={H} loss={lp.item():.5f} nz={nz:.1%} pos_gam_med={g_pos:.3f}", flush=True)

        opr_m5.eval()
        atomic_save_torch({"opr": opr_m5.state_dict(), "deadzone": dz_cal}, model_ckpt)

    # 3. Fit diagnostic kNN canonical probe strictly on 128 train groups using matched fd4_5pt velocities
    dtw_tr_all = q_tr.new_full((q_tr.shape[0], q_tr.shape[1] - 1, 1), DT)
    v_tr_fd4 = centered_velocity_5pt(q_tr, dtw_tr_all, order=4)
    anchors = list(range(HISTORY - 1, q_tr.shape[1] - 2, 2))
    fit_feats, fit_targets = [], []
    for i in range(q_tr.shape[0]):
        q_a = q_tr[i, anchors]
        v_a = v_tr_fd4[i, [a - 2 for a in anchors]]
        fit_feats.append(torch.cat([q_a, v_a], -1).cpu().numpy())
        fit_targets.append(canon_tr_all[i, anchors])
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

    opr_scalar = copy.deepcopy(opr_m5).to(device)
    opr_scalar.damping_mode = "scalar_exp"
    opr_scalar.eval()

    splits_to_eval = [("val_32grp", q_val, canon_val, b_val, kin_val)]
    if args.include_test:
        q_te = encode_pixels_all(encoder, data["test"]["pixels"], device).to(device)
        splits_to_eval.append(("test_48grp", q_te, data["test"]["canon"], data["test"]["b_theta"], data["test"]["kin"]))

    all_results: dict[str, Any] = {}
    for sp_name, q_sp, c_sp, b_sp, k_sp in splits_to_eval:
        sp_arms = {
            "OPR_Conservative": evaluate_l3_split("OPR_Conservative", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "none"),
            "OPR_Scalar_M1_SE": evaluate_l3_split("OPR_Scalar_M1_SE", opr_scalar, q_sp, c_sp, b_sp, decode_canon, device, "scalar_ols3_se", args.z_thresh),
            "OPR_M5_CayleyR1_OLS3": evaluate_l3_split("OPR_M5_CayleyR1_OLS3", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3"),
            "OPR_M5_CayleyR1_SE15": evaluate_l3_split("OPR_M5_CayleyR1_SE15", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se", 1.5),
            "OPR_M5_CayleyR1_SE20": evaluate_l3_split("OPR_M5_CayleyR1_SE20", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se", 2.0),
            "OPR_M5_CayleyR1_SE25": evaluate_l3_split("OPR_M5_CayleyR1_SE25", opr_m5, q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se", 2.5),
        }
        angles = compute_bhat_tangent_angles(encoder, opr_m5, k_sp, device, n_samples=256)
        all_results[sp_name] = {"arms": sp_arms, "bhat_tangent_angles": angles}

        print(f"\n================ [M5-L3-v2 {sp_name} SUMMARY (seed {args.seed})] ================", flush=True)
        for aname, ad in sp_arms.items():
            print(
                f"  {aname:24s} | b0_phi={ad['undamped_phi_mae']:.4f} (nz={ad['b0_gamma_port_nonzero_frac']:.1%}) "
                f"| damped_late_phi={ad['damped_late_phi_mae']:.4f} | all_phi={ad['all_phi_mae']:.4f} "
                f"| x={ad['all_x_mae']:.4f} | px_ret={ad['damped_cart_px_retention_ratio']:.3f} | "
                f"by_b=[0.05:{ad['by_b_theta']['0.05']['phi_mae']:.4f} 0.15:{ad['by_b_theta']['0.15']['phi_mae']:.4f} 0.35:{ad['by_b_theta']['0.35']['phi_mae']:.4f}]",
                flush=True,
            )
        print(
            f"  B_hat angles: vs e_theta={angles['angle_Bhat_vs_e_theta_whitened']['median_deg']:.1f}deg | "
            f"vs e_theta_perp(dual)={angles['angle_Bhat_vs_e_theta_perp_dual']['median_deg']:.1f}deg | "
            f"vs e_x={angles['angle_Bhat_vs_e_x_whitened']['median_deg']:.1f}deg | "
            f"to 2D plane={angles['angle_Bhat_to_2D_tangent_plane']['median_deg']:.1f}deg | "
            f"L*B_hat vs dq/dtheta={angles['angle_LBhat_vs_dq_dtheta_latent']['median_deg']:.1f}deg",
            flush=True,
        )

    out_summary = {
        "suite": "M5_L3_v2_M2Flat_TangentProjected_UnitCayley_Seed0",
        "seed": args.seed,
        "include_test": bool(args.include_test),
        "deadzone": dz_cal,
        "wall_sec": round(time.time() - t0, 2),
        "splits": all_results,
    }
    out_path = args.out / (f"summary_m5_v2_seed{args.seed}_with_test.json" if args.include_test else f"summary_m5_v2_val_seed{args.seed}.json")
    atomic_save_json(out_summary, out_path)
    print(f"\n[M5-L3-v2] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

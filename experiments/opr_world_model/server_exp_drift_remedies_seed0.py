"""Verification Suite for Constant-Free Transverse Steering & Off-Surface Parallel-Drift Remedies.

Strictly follows experimental integrity rules (Seed 0, 32D, Val-Long 384 ONLY, ZERO Test-*, ZERO silent non-finite rescue):
  1. Zero-Training Arm (`--mode zerotrain_sweep`):
     Evaluates on `seed_0_c2_jacproj_wjac0_h24_44_76.pt` (and `seed_0_c1a_wjac0003.pt` if requested):
       - `Base_JacProj_kap005` & `Base_JacProj_kap0`: pure Jacobian tangent velocity projection
       - `ZeroTrain_WienerSNR_kap0`: parameter-free Wiener SNR shrinkage `max(0, 1 - sigma0^2 / rho^2)`
       - `ZeroTrain_Baumgarte_Filtered_*` (`alpha_arc in {0.5, 1.0, 2.0, 4.0}`): velocity-level Baumgarte
         inward tilt using pure normal residual `r_perp(q) = (I - DA(q))(q - A(q))`
       - `ZeroTrain_Baumgarte_Raw_*` (`alpha_arc in {1.0, 2.0}`): control using unfiltered `r(q) = q - A(q)`
         to test directly whether filtering out the ~30% tangential component of `r(q)` prevents phase corruption.

  2. Stage-2 800-Step Long-Horizon (`H = [24, 44, 76]`, `w_jac = 0.0`, `kappa = 0.0`, NO deadzone) Training Arms:
     All start from the same frozen Stage-1 checkpoint (`l1_dpbench_staged_20k/seed_0/stage1_latest.pt`) and
     identical `w_jac = 0.0` projector, comparing 1-to-1 against `conserve_e (0.1713, 2 stops)` and `jacobian_proj (0.1923, 0 stops)`:
       - `s2_learn_lambda`: 1 learnable continuous-time relaxation rate `beta(h) = 1 - exp(-0.5 * h * softplus(theta_lam))` (no deadzone, no 0.18)
       - `s2_wiener_snr`: 0-parameter Wiener SNR adaptive shrinkage (no deadzone, no 0.18)
       - `s2_baumgarte_jacproj`: `jacobian_proj` + 1 learnable Baumgarte arc-length inward rate `alpha_arc = softplus(theta_bg)` on `r_perp`
       - `s2_tube_jacproj`: `jacobian_proj` trained with normal-perturbed off-surface starts `q0 + (I - DA(q0)) * sigma * eps` (`sigma ~ U[0, 0.06]`)
       - `s2_combined_lambda_bg_tube`: learnable `lambda_perp` + learnable `alpha_arc` Baumgarte + off-surface perturbed start training

Every arm reports:
  - All 5 reference rollout metrics on `Val-Long` (`CentKFit_SE20`, `CentF18_SE20`, `CentF18_Cons`), nonfinite counts
  - Rollout off-surface distance medians: BOTH projector residual `||r(q)||` (and `||r(q)|| / tau_r`, `||r_perp(q)||`)
    AND independent training-cloud `16`-NN local PCA off-surface distance `d_16nn(q)` across 320-step rollouts!
  - Item-0 1-step conservative amplification (`max|eig|`, 10-step normal gain) when conservative core `(G, V)` is retrained.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

SSD = Path("/home/weizhixin/ssd")
COMP_CODE = SSD / "official_comparison_launch_20261108T092500Z/code"
if str(COMP_CODE) not in sys.path:
    sys.path.insert(0, str(COMP_CODE))

from long_opr_backbone import (  # noqa: E402
    HISTORY,
    UNDAMPED_H5,
    VAL_LONG_H5,
    InMemoryEpisodeSampler,
    OfficialConvOPR32D,
    atomic_save_json,
    atomic_save_torch,
    encode_split_pixels,
    fit_deadzone_projector,
)
from opr_models import DenoisingManifoldProjector, OPRPredictor, centered_velocity_5pt, estimate_riemannian_history_damping, gate_damping_by_se  # noqa: E402
from server_exp_c1a_seed0 import L1_DIR, measure_one_step_and_projector_stats  # noqa: E402
from server_exp_m2_seed0 import energy_flatness_loss, fit_readout_fd4_from_encoded  # noqa: E402
from server_exp_m34_seed0 import evaluate_m34_arm  # noqa: E402
from server_item0_offsurface_seed0 import jac_fd_gpu, make_opr_variant, off_surface_dist_16nn, phase_tangent_basis_16nn  # noqa: E402
from server_verify_l1_layer23_fix import rollout_substep_train  # noqa: E402

OUT_DIR = SSD / "opr_wm_20261202/results/exp_drift_remedies_seed0"
C2_DIR = SSD / "opr_wm_20261202/results/exp_c1_c2_seed0"


def _fmt(v: Any, nd: int = 4) -> str:
    return "None" if v is None else f"{float(v):.{nd}f}"


def inv_softplus(y: float) -> float:
    return math.log(math.expm1(float(y)))


class CustomTransverseOPR(OPRPredictor):
    """Subclass overriding ONLY `transverse_half_step` (and tracking `dt_cur` in `step_qv`) for clean ablation."""

    def __init__(self, base_opr: OPRPredictor, variant: str, sigma0_sq: float = 0.0, alpha_arc_init: float = 1.0, lambda_init: float = 1.0, max_tan_tilt: float = 0.5, learn_params: bool = False):
        super().__init__(
            latent_dim=base_opr.latent_dim,
            action_dim=base_opr.action_dim,
            v_hidden=base_opr.V_net.fc1.out_features,
            m_hidden=base_opr.metric.fc1.out_features if base_opr.metric is not None else 128,
            rank=base_opr.metric.rank if base_opr.metric is not None else 4,
            dt=base_opr.dt,
            p_scale=1.6,
            n_fp_iters=base_opr.n_fp_iters,
            metric_enabled=(base_opr.metric is not None),
            transverse_enabled=True,
            kappa=0.0,
            beta_perp=0.0,
            bottleneck_dim=base_opr.projector.fc2.out_features,
            damping_mode=base_opr.damping_mode,
        )
        if self.metric is not None and base_opr.metric is not None:
            self.metric.max_beta = base_opr.metric.max_beta
        self.projector = copy.deepcopy(base_opr.projector)
        self.load_state_dict(base_opr.state_dict(), strict=True)
        self.kappa = 0.0
        self.variant = variant
        self.max_tan_tilt = float(max_tan_tilt)
        self.register_buffer("sigma0_sq_buf", torch.tensor(float(sigma0_sq), dtype=torch.float32))
        self._cur_h_scalar: float = 0.5

        if learn_params:
            self.theta_lambda = nn.Parameter(torch.tensor(inv_softplus(lambda_init), dtype=torch.float32))
            self.theta_alpha_arc = nn.Parameter(torch.tensor(inv_softplus(alpha_arc_init), dtype=torch.float32))
        else:
            self.register_buffer("theta_lambda", torch.tensor(inv_softplus(lambda_init), dtype=torch.float32))
            self.register_buffer("theta_alpha_arc", torch.tensor(inv_softplus(alpha_arc_init), dtype=torch.float32))

    def current_lambda_perp(self) -> torch.Tensor:
        return F.softplus(self.theta_lambda)

    def current_alpha_arc(self) -> torch.Tensor:
        return F.softplus(self.theta_alpha_arc)

    def pure_normal_residual(self, q: torch.Tensor) -> torch.Tensor:
        """Return filtered pure-normal residual `r_perp(q) = (I - DA(q))(q - A(q))`."""
        r = self.projector.residual(q)  # q - A(q)
        _, r_perp, _ = self.projector.jr_jvp_and_vjp(q, r)
        return r_perp

    def transverse_half_step(
        self,
        q: torch.Tensor,
        w: torch.Tensor,
        m_st: dict[str, torch.Tensor] | None = None,
        return_gate: bool = False,
    ):
        zeros = w.new_zeros(w.shape[0])
        if not self.transverse_enabled or self.projector is None or self.variant == "off":
            return (w, zeros, zeros) if return_gate else (w, zeros)

        v = self.metric.l_mul_cached(m_st, w) if (self.metric is not None and m_st is not None) else self.w_to_v(q, w)
        _, v_perp, g_v = self.projector.jr_jvp_and_vjp(q, v)
        v_tan = v - v_perp
        w_norm = (w.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()

        if self.variant == "jacproj":
            v_target = v_tan
            w_tilde = self.metric.l_inv_mul_cached(m_st, v_target) if (self.metric is not None and m_st is not None) else self.v_to_w(q, v_target)
            gate_out = w.new_ones(w.shape[0])

        elif self.variant in ("baumgarte_filtered", "baumgarte_raw"):
            # Velocity-level arc-length Baumgarte inward tilt:
            # v_target = v_tan - tan_tilt * ||v_tan|| * (r_dir),  tan_tilt = max_tan * tanh(alpha_arc * ||r_eff|| / max_tan)
            r_eff = self.pure_normal_residual(q) if self.variant == "baumgarte_filtered" else self.projector.residual(q)
            r_eff_norm = (r_eff.pow(2).sum(dim=-1, keepdim=True) + 1e-24).sqrt()
            r_dir = r_eff / r_eff_norm.clamp_min(1e-12)
            vtan_norm = (v_tan.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
            alpha_arc = self.current_alpha_arc().to(q.dtype)
            mt = self.max_tan_tilt
            tan_tilt = mt * torch.tanh((alpha_arc * r_eff_norm) / mt)
            v_target = v_tan - (tan_tilt * vtan_norm) * r_dir
            w_tilde = self.metric.l_inv_mul_cached(m_st, v_target) if (self.metric is not None and m_st is not None) else self.v_to_w(q, v_target)
            gate_out = (tan_tilt.squeeze(-1)).detach()

        elif self.variant == "wiener_snr":
            # Parameter-free Wiener SNR shrinkage on normal velocity:
            # v_target = v - beta_wiener * v_perp,  beta_wiener = clamp(1 - sigma0^2 / rho^2, 0, 1)
            vp2 = v_perp.pow(2).sum(dim=-1, keepdim=True)
            v2 = v.pow(2).sum(dim=-1, keepdim=True) + 1e-12
            rho2 = vp2 / v2
            sig0_2 = self.sigma0_sq_buf.to(q.dtype)
            beta_w = (1.0 - sig0_2 / rho2.clamp_min(1e-15)).clamp(0.0, 1.0)
            v_target = v - beta_w * v_perp
            w_tilde = self.metric.l_inv_mul_cached(m_st, v_target) if (self.metric is not None and m_st is not None) else self.v_to_w(q, v_target)
            gate_out = beta_w.squeeze(-1).detach()

        elif self.variant == "learn_lambda":
            # Continuous-time relaxation rate lambda_perp without deadzone:
            # beta(h) = 1 - exp(-0.5 * h * lambda_perp) in whitened Polyak steering
            lam_p = self.current_lambda_perp().to(q.dtype)
            beta_h = 1.0 - torch.exp(-0.5 * float(self._cur_h_scalar) * lam_p)
            g_w = self.metric.lt_mul_cached(m_st, g_v) if (self.metric is not None and m_st is not None) else self.p_to_w(q, g_v)
            vp2 = v_perp.pow(2).sum(dim=-1, keepdim=True)
            gw2 = g_w.pow(2).sum(dim=-1, keepdim=True)
            scale = torch.clamp(vp2 / (gw2 + 1e-12), max=1.0)
            w_tilde = w - (beta_h * scale) * g_w
            gate_out = w.new_full((w.shape[0],), float(beta_h.detach().item()))

        elif self.variant == "combined_lambda_bg":
            # Soft learnable relaxation on normal velocity + arc-length Baumgarte inward tilt on pure normal residual
            lam_p = self.current_lambda_perp().to(q.dtype)
            beta_h = 1.0 - torch.exp(-0.5 * float(self._cur_h_scalar) * lam_p)
            v_soft = v - beta_h * v_perp
            r_eff = self.pure_normal_residual(q)
            r_eff_norm = (r_eff.pow(2).sum(dim=-1, keepdim=True) + 1e-24).sqrt()
            r_dir = r_eff / r_eff_norm.clamp_min(1e-12)
            vtan_norm = (v_tan.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
            alpha_arc = self.current_alpha_arc().to(q.dtype)
            mt = self.max_tan_tilt
            tan_tilt = mt * torch.tanh((alpha_arc * r_eff_norm) / mt)
            v_target = v_soft - (tan_tilt * vtan_norm) * r_dir
            w_tilde = self.metric.l_inv_mul_cached(m_st, v_target) if (self.metric is not None and m_st is not None) else self.v_to_w(q, v_target)
            gate_out = w.new_full((w.shape[0],), float(beta_h.detach().item()))

        else:
            raise ValueError(f"Unknown CustomTransverseOPR variant: {self.variant}")

        wt_norm = (w_tilde.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
        active_norm = wt_norm > 1e-12
        w_next = torch.where(active_norm, w_tilde * (w_norm / wt_norm.clamp_min(1e-12)), w)
        return (w_next, zeros, gate_out) if return_gate else (w_next, zeros)

    def step_qv(self, q0, v0, u=None, dt=None, context=None, calibrated=False):
        if dt is None:
            self._cur_h_scalar = float(self.dt)
        elif isinstance(dt, torch.Tensor):
            self._cur_h_scalar = float(dt.reshape(-1)[0].item())
        else:
            self._cur_h_scalar = float(dt)
        return super().step_qv(q0, v0, u=u, dt=dt, context=context, calibrated=calibrated)


@torch.no_grad()
def compute_clean_sigma0_sq(proj: DenoisingManifoldProjector, q_tr_mid: torch.Tensor, v_tr_mid: torch.Tensor) -> float:
    qf = q_tr_mid.reshape(-1, q_tr_mid.shape[-1])
    vf = v_tr_mid.reshape(-1, v_tr_mid.shape[-1])
    _, vp, _ = proj.jr_jvp_and_vjp(qf, vf)
    rho2 = (vp.pow(2).sum(dim=-1) / (vf.pow(2).sum(dim=-1) + 1e-12)).cpu().numpy()
    return float(np.median(rho2))


@torch.no_grad()
def evaluate_custom_model_full(
    model: OfficialConvOPR32D,
    readout,
    omega_scale: float,
    val_long: InMemoryEpisodeSampler,
    z_val_hist: torch.Tensor,
    q_train_cloud_np: np.ndarray,
    q_tree_16nn: cKDTree,
    tau_r_ref: float,
    device: torch.device,
) -> dict[str, Any]:
    """Run rescue-free 3-arm Val-Long evaluation PLUS independent 16-NN & r_perp off-surface rollout tracking on b=0."""
    cohorts = {"val_long_384": val_long}
    enc_cohorts = {"val_long_384": z_val_hist}

    # Note: evaluate_m34_arm deepcopies model.opr; for CustomTransverseOPR we evaluate directly via a custom-preserving wrapper
    eval_configs = [
        ("CentF18_Cons",  "centered_f18",      "none"),
        ("CentF18_SE20",  "centered_f18",      "ols3_se"),
        ("CentKFit_SE20", "centered_f18_kfit", "ols3_se"),
    ]
    arms: dict[str, Any] = {}
    is_custom = isinstance(model.opr, CustomTransverseOPR)
    for ename, sm, dm in eval_configs:
        if not is_custom:
            tmode = "jacobian_proj" if model.opr.transverse_jacobian_proj else ("conserve_e" if model.opr.transverse_conserve_energy else "off")
            arms[ename] = evaluate_m34_arm(
                model, readout, omega_scale, cohorts, enc_cohorts, device,
                start_mode=sm, damping_mode_eval=dm, z_thresh=2.0,
                n_substeps=2, n_fp_iters=6, transverse_mode=tmode,
                kappa_override=float(model.opr.kappa),
            )
        else:
            # Evaluate CustomTransverseOPR without overwriting its transverse flags inside evaluate_m34_arm
            arms[ename] = _evaluate_custom_opr_arm(
                model, readout, omega_scale, val_long, z_val_hist, device,
                start_mode=sm, damping_mode_eval=dm, z_thresh=2.0, n_substeps=2, n_fp_iters=6,
            )

    # Detailed b=0 320-step rollout off-surface geometry audit (CentKFit_SE20): ||r||, ||r||/tau_r, ||r_perp||, and 16-NN PCA dist!
    opr64 = copy.deepcopy(model.opr).double().eval()
    opr64.n_fp_iters = 6
    s_coord = float(model.coord_scale)
    b0_mask = val_long.damping == 0.0
    qn_h = (z_val_hist[torch.from_numpy(b0_mask)].to(device) / s_coord).double()
    N_b0 = qn_h.shape[0]
    dt_h = qn_h.new_ones((N_b0, HISTORY - 1, 1))
    gam_raw, _, se_t, info = estimate_riemannian_history_damping(opr64, qn_h, dt_h, deriv_order=4, return_info=True)
    gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=2.0)
    K_int_mean = info["K_raw"].mean(dim=1).clamp_min(1e-12)

    v_h = centered_velocity_5pt(qn_h, dt_h, order=4)
    qc, vc = qn_h[:, -3].clone(), v_h[:, -1].clone()
    k_fit_18 = info["K_fit"][:, -1]
    w18 = opr64.v_to_w(qc, vc)
    k_raw_18 = 0.5 * w18.pow(2).sum(dim=-1)
    valid_sc = (k_fit_18 > 1e-8) & (k_raw_18 > 0.05 * K_int_mean)
    ratio_sc = (k_fit_18.clamp_min(1e-12) / k_raw_18.clamp_min(1e-12)).sqrt().clamp(0.5, 1.5)
    vc = opr64.w_to_v(qc, w18 * torch.where(valid_sc, ratio_sc, torch.ones_like(ratio_sc)).unsqueeze(-1))

    for _ in range(4):
        qc, vc, _ = opr64.step_qv(qc, vc, dt=0.5, context=gam_port, calibrated=False)

    qs_b0 = []
    for _ in range(320):
        for _ in range(2):
            qc, vc, _ = opr64.step_qv(qc, vc, dt=0.5, context=gam_port, calibrated=False)
        qs_b0.append(qc)
    q_roll_b0 = torch.stack(qs_b0, dim=1)  # (64, 320, 32) normalized
    q_flat = q_roll_b0.reshape(-1, 32)
    r_vec = opr64.projector.residual(q_flat)
    _, r_perp_vec, _ = opr64.projector.jr_jvp_and_vjp(q_flat, r_vec)
    r_norm_np = r_vec.norm(dim=-1).cpu().numpy()
    rp_norm_np = r_perp_vec.norm(dim=-1).cpu().numpy()
    d16_np = off_surface_dist_16nn(q_flat.cpu().numpy(), q_train_cloud_np, q_tree_16nn, tdim=1, k=16)

    rf = r_norm_np[np.isfinite(r_norm_np)]
    rpf = rp_norm_np[np.isfinite(rp_norm_np)]
    d16f = d16_np[np.isfinite(d16_np)]

    geom = {
        "tau_r_reference": float(tau_r_ref),
        "b0_rollout_r_norm_p50": float(np.median(rf)) if len(rf) else None,
        "b0_rollout_r_norm_p90": float(np.quantile(rf, 0.90)) if len(rf) else None,
        "b0_rollout_r_over_tau_r_p50": float(np.median(rf) / max(tau_r_ref, 1e-12)) if len(rf) else None,
        "b0_rollout_frac_inside_tau_r": float(np.mean(rf <= tau_r_ref)) if len(rf) else None,
        "b0_rollout_r_perp_norm_p50": float(np.median(rpf)) if len(rpf) else None,
        "b0_rollout_r_perp_norm_p90": float(np.quantile(rpf, 0.90)) if len(rpf) else None,
        "b0_rollout_16nn_q_tdim1_dist_p50": float(np.median(d16f)) if len(d16f) else None,
        "b0_rollout_16nn_q_tdim1_dist_p90": float(np.quantile(d16f, 0.90)) if len(d16f) else None,
    }
    return {"arms": arms, "b0_offsurface_geometry": geom}


@torch.no_grad()
def _evaluate_custom_opr_arm(
    model: OfficialConvOPR32D,
    readout,
    omega_scale: float,
    samp: InMemoryEpisodeSampler,
    z_full: torch.Tensor,
    device: torch.device,
    start_mode: str,
    damping_mode_eval: str,
    z_thresh: float = 2.0,
    n_substeps: int = 2,
    n_fp_iters: int = 6,
) -> dict[str, Any]:
    from long_opr_backbone import DT_SEC, HORIZONS, physical_and_motion_metrics
    from server_exp_m34_seed0 import _compute_z3_phase_lag, _compute_z3_phase_lag_tracked, compute_phase_amp_split

    opr64 = copy.deepcopy(model.opr).double().eval()
    opr64.n_fp_iters = int(n_fp_iters)
    s_coord = float(model.coord_scale)
    dt_sub = 1.0 / float(n_substeps)
    N = len(samp.rows)
    H_max = 320
    truth = samp.states[:, HISTORY - 1 : HISTORY - 1 + H_max + 1]
    zh = z_full[:, :HISTORY].to(device)
    qn_hist = (zh / s_coord).double()
    dt_ones = qn_hist.new_ones((N, HISTORY - 1, 1))

    gam_raw, lam_t, se_t, info = estimate_riemannian_history_damping(
        opr64, qn_hist, dt_ones, deriv_order=4, cond_max=30.0, force_2param=False, return_info=True
    )
    if damping_mode_eval == "none":
        gam_port = torch.zeros_like(gam_raw)
    else:
        gam_port = gate_damping_by_se(gam_raw, se_t, z_thresh=z_thresh)

    H_int_mean = (info["K_raw"] + info["V_raw"]).mean(dim=1)
    K_int_mean = info["K_raw"].mean(dim=1).clamp_min(1e-12)

    v_mid = centered_velocity_5pt(qn_hist, dt_ones, order=4)
    qc = qn_hist[:, -3].clone()
    vc = v_mid[:, -1].clone()
    if start_mode == "centered_f18_kfit":
        k_fit_18 = info["K_fit"][:, -1]
        w18 = opr64.v_to_w(qc, vc)
        k_raw_18 = 0.5 * w18.pow(2).sum(dim=-1)
        valid_scale = (k_fit_18 > 1e-8) & (k_raw_18 > 0.05 * K_int_mean)
        ratio = (k_fit_18.clamp_min(1e-12) / k_raw_18.clamp_min(1e-12)).sqrt().clamp(0.5, 1.5)
        vc = opr64.w_to_v(qc, w18 * torch.where(valid_scale, ratio, torch.ones_like(ratio)).unsqueeze(-1))
    for _ in range(2 * n_substeps):
        qc, vc, _ = opr64.step_qv(qc, vc, dt=dt_sub, context=gam_port, calibrated=False)

    H_lat_0 = opr64.H_cons_from_qv(qc, vc)
    init_energy_rel_err_signed = ((H_lat_0 - H_int_mean) / K_int_mean).cpu().numpy()
    init_energy_rel_err = np.abs(init_energy_rel_err_signed)
    q0_out = (qc * s_coord).float()
    p0_out = (vc * s_coord).float()

    qs_list, ps_list, r_norm_list = [], [], []
    for _ in range(H_max):
        for _ in range(n_substeps):
            qc, vc, _ = opr64.step_qv(qc, vc, dt=dt_sub, context=gam_port, calibrated=False)
        r_norm_list.append(opr64.projector.residual(qc).norm(dim=-1).float())
        qs_list.append((qc * s_coord).float())
        ps_list.append((vc * s_coord).float())

    qs = torch.stack(qs_list, dim=1)
    ps = torch.stack(ps_list, dim=1)
    nonfinite_mask = (~torch.isfinite(qs).all(dim=-1)) | (~torch.isfinite(ps).all(dim=-1))
    nonfinite_step_events = int(nonfinite_mask.sum().item())
    nonfinite_trajectory_count = int(nonfinite_mask.any(dim=-1).sum().item())

    r_mat = torch.stack(r_norm_list, dim=1).cpu().numpy()
    b0_mask = samp.damping == 0.0
    rf_b0 = r_mat[b0_mask]
    rf_b0 = rf_b0[np.isfinite(rf_b0)]
    b0_r_med = float(np.median(rf_b0)) if len(rf_b0) else None

    feats_np = torch.cat([torch.cat([q0_out, p0_out], dim=-1).unsqueeze(1), torch.cat([qs, ps], dim=-1)], dim=1).cpu().numpy()
    pred_phys, nn_dist = readout.predict(feats_np)

    d_arr = samp.damping
    b_arr = samp.energy_band
    res: dict[str, Any] = {"horizons": {}}
    for h in HORIZONS:
        all_m = physical_and_motion_metrics(pred_phys[:, 1 : h + 1], truth[:, 1 : h + 1], omega_scale)
        by_b = {f"{bv:g}": physical_and_motion_metrics(pred_phys[d_arr == bv, 1 : h + 1], truth[d_arr == bv, 1 : h + 1], omega_scale) for bv in sorted(set(d_arr.tolist()))}
        res["horizons"][str(h)] = {"all": all_m, "by_damping": by_b}

    gam_port_sec = (gam_port / DT_SEC).squeeze(-1).cpu().numpy()
    nn_end_f = nn_dist[np.isfinite(nn_dist[:, -1]), -1]
    res["diagnostics"] = {
        "start_mode": start_mode,
        "damping_mode_eval": damping_mode_eval,
        "variant": opr64.variant,
        "gamma_port_vs_true_b_rmse": float(np.sqrt(np.mean((gam_port_sec - d_arr) ** 2))),
        "lam_median": float(np.median(lam_t.squeeze(-1).cpu().numpy())),
        "fallback_2p_frac": float(info["fallback_2p"].float().mean().item()),
        "b0_rollout_r_norm_normalized_median": b0_r_med,
        "nonfinite_step_events": nonfinite_step_events,
        "nonfinite_trajectory_count": nonfinite_trajectory_count,
        "knn_nn_dist_end_median": float(np.median(nn_end_f)) if len(nn_end_f) else None,
    }
    b0_nf = int((~np.isfinite(pred_phys[b0_mask, 1 : H_max + 1])).any(axis=(1, 2)).sum())
    if b0_nf == 0:
        ps_b0 = compute_phase_amp_split(pred_phys[b0_mask], truth[b0_mask], H_max)
    else:
        ps_b0 = {"late_40step_phys_energy_ratio_median": None, "late_80step_raw_angle_mae": None, "late_80step_phase_aligned_angle_mae": None, "phase_drift_share": None}
    th_pr_b0 = pred_phys[b0_mask, 1 : H_max + 1, 0]
    th_tr_b0 = truth[b0_mask, 1 : H_max + 1, 0]
    ps_b0["z3_phase_lag_tracked_pm40"] = _compute_z3_phase_lag_tracked(
        th_pr_b0, th_tr_b0, b_arr[b0_mask], init_energy_rel_err_signed[b0_mask], init_energy_rel_err[b0_mask], H_max, max_lag=40
    )
    res["phase_amp_split_b0"] = ps_b0
    return {"val_long_384": res}


@torch.no_grad()
def measure_conservative_core_amplification(
    opr_mod: OPRPredictor,
    q_b0_mid: torch.Tensor,
    v_b0_fd4: torch.Tensor,
    qv_train_cloud: np.ndarray,
    qv_tree: cKDTree,
) -> dict[str, float]:
    """Quick Item-0.3 measurement on conservative core (transverse OFF, kappa=0): 1-step max|eig| & 10-step normal gain."""
    d = opr_mod.latent_dim
    opr_off = make_opr_variant(opr_mod, transverse_on=False, kappa=0.0, n_fp_iters=6)
    T_lin = 10
    win_starts = [20, 140, 260]  # 64 * 3 = 192 windows (1,920 Jacobians)
    eps_qv = 1e-5 * float(np.std(qv_train_cloud))
    wins, ends = [], []
    for i in range(len(q_b0_mid)):
        for st_i in win_starts:
            wins.append(torch.cat([q_b0_mid[i, st_i : st_i + T_lin], v_b0_fd4[i, st_i : st_i + T_lin]], dim=-1))
            ends.append(torch.cat([q_b0_mid[i, st_i + T_lin], v_b0_fd4[i, st_i + T_lin]], dim=-1))
    all_w = torch.stack(wins, dim=0)
    n_w = len(all_w)
    J_flat = jac_fd_gpu(opr_off, all_w.reshape(n_w * T_lin, 2 * d), eps_qv, n_substeps=2)
    eig_abs = np.abs(np.linalg.eigvals(J_flat))
    max_eig = eig_abs.max(axis=1)

    tb0_all = phase_tangent_basis_16nn(all_w[:, 0, :].cpu().numpy(), qv_train_cloud, qv_tree, tdim=2)
    tbT_all = phase_tangent_basis_16nn(torch.stack(ends, dim=0).cpu().numpy(), qv_train_cloud, qv_tree, tdim=2)
    J_wins = J_flat.reshape(n_w, T_lin, 2 * d, 2 * d)
    eye64 = np.eye(2 * d, dtype=np.float64)
    rng = np.random.default_rng(0)
    g_n = np.empty(n_w, dtype=np.float64)
    for w_i in range(n_w):
        M_prod = eye64.copy()
        for k_s in range(T_lin):
            M_prod = J_wins[w_i, k_s] @ M_prod
        P_n0 = eye64 - tb0_all[w_i].T @ tb0_all[w_i]
        P_nT = eye64 - tbT_all[w_i].T @ tbT_all[w_i]
        dn = rng.standard_normal((32, 2 * d)) @ P_n0
        dn /= np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-30)
        g_n[w_i] = float(np.median(np.linalg.norm(dn @ M_prod.T @ P_nT, axis=1)))
    return {
        "core_off_one_step_max_abs_eig_p50": float(np.median(max_eig)),
        "core_off_one_step_max_abs_eig_p90": float(np.quantile(max_eig, 0.90)),
        "core_off_lin10_normal_gain_rand_p50": float(np.median(g_n)),
        "core_off_lin10_normal_gain_rand_p90": float(np.quantile(g_n, 0.90)),
    }


def run_zerotrain_sweep(ckpt_path: Path, tag: str, out_dir: Path, device: torch.device):
    t0 = time.time()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp")
    mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=224, bottleneck_dim=16)
    mod.load_state_dict(ck["model"], strict=True)
    mod.to(device).eval()

    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)

    s_coord = float(mod.coord_scale)
    z_und = encode_split_pixels(mod, und_tr.pixels, device)
    readout = fit_readout_fd4_from_encoded(z_und, und_tr.states)
    z_val_hist = encode_split_pixels(mod, val_long.pixels[:, :HISTORY], device)

    qn_tr = (z_und.to(device) / s_coord)
    dt_tr = torch.ones((len(qn_tr), qn_tr.shape[1] - 1, 1), device=device)
    vn_tr = centered_velocity_5pt(qn_tr, dt_tr, order=4)
    q_train_cloud_np = qn_tr[:, 2:-2].reshape(-1, 32).double().cpu().numpy()
    q_tree_16nn = cKDTree(q_train_cloud_np)
    sigma0_sq = compute_clean_sigma0_sq(mod.opr.projector, qn_tr[:, 2:-2], vn_tr)
    tau_r_ref = float(mod.opr.projector.tau_r.item())
    print(f"[ZeroTrain] ckpt={ckpt_path.name} tau_r={tau_r_ref:.5f} clean_sigma0={math.sqrt(sigma0_sq):.4f}", flush=True)

    configs = [
        ("Base_JacProj_kap0",             "jacproj",            0.0, None),
        ("ZeroTrain_WienerSNR_kap0",      "wiener_snr",         0.0, None),
        ("ZeroTrain_Baumgarte_Filt_a0.5", "baumgarte_filtered", 0.0, 0.5),
        ("ZeroTrain_Baumgarte_Filt_a1.0", "baumgarte_filtered", 0.0, 1.0),
        ("ZeroTrain_Baumgarte_Filt_a2.0", "baumgarte_filtered", 0.0, 2.0),
        ("ZeroTrain_Baumgarte_Filt_a4.0", "baumgarte_filtered", 0.0, 4.0),
        ("ZeroTrain_Baumgarte_Raw_a1.0",  "baumgarte_raw",      0.0, 1.0),
        ("ZeroTrain_Baumgarte_Raw_a2.0",  "baumgarte_raw",      0.0, 2.0),
    ]

    results: dict[str, Any] = {}
    for cname, var, kap, a_bg in configs:
        m_test = copy.deepcopy(mod)
        m_test.opr = CustomTransverseOPR(
            mod.opr, variant=var, sigma0_sq=sigma0_sq,
            alpha_arc_init=(a_bg if a_bg is not None else 1.0),
            learn_params=False,
        ).to(device)
        m_test.opr.kappa = float(kap)
        m_test.eval()
        ev = evaluate_custom_model_full(
            m_test, readout, omega_scale, val_long, z_val_hist, q_train_cloud_np, q_tree_16nn, tau_r_ref, device
        )
        results[cname] = ev
        ck_vl = ev["arms"]["CentKFit_SE20"]["val_long_384"]
        gm = ev["b0_offsurface_geometry"]
        print(
            f"  {cname:30s} | all320={_fmt(ck_vl['horizons']['320']['all']['angle_mae_rad'])}({ck_vl['horizons']['320']['all']['stopped_trajectory_count']}) "
            f"| b0_320={_fmt(ck_vl['horizons']['320']['by_damping']['0']['angle_mae_rad'])} "
            f"lateAl={_fmt(ck_vl['phase_amp_split_b0']['late_80step_phase_aligned_angle_mae'])} "
            f"| r_p50={_fmt(gm['b0_rollout_r_norm_p50'], 5)}({_fmt(gm['b0_rollout_r_over_tau_r_p50'], 2)}x, in_dz={_fmt(gm['b0_rollout_frac_inside_tau_r'], 3)}) "
            f"r_perp={_fmt(gm['b0_rollout_r_perp_norm_p50'], 5)} d16nn={_fmt(gm['b0_rollout_16nn_q_tdim1_dist_p50'], 5)}",
            flush=True,
        )

    out_summary = {
        "suite": f"DriftRemedies_ZeroTrain_{tag}",
        "ckpt": str(ckpt_path),
        "tau_r_reference": tau_r_ref,
        "clean_sigma0": math.sqrt(sigma0_sq),
        "clean_sigma0_sq": sigma0_sq,
        "variants": results,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = out_dir / f"summary_zerotrain_remedies_{tag}.json"
    atomic_save_json(out_summary, out_path)
    print(f"[ZeroTrain] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


def run_stage2_remedy_arm(
    arm_mode: str,
    tag: str,
    horizons: tuple[int, int, int],
    harm_steps: int,
    dae_steps: int,
    w_jac: float,
    w_flat: float,
    lr: float,
    tube_sigma_max: float,
    out_dir: Path,
    device: torch.device,
):
    t0 = time.time()
    und_tr = InMemoryEpisodeSampler(UNDAMPED_H5, "train", max_frames=81)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    val_long = InMemoryEpisodeSampler(VAL_LONG_H5, "val", max_frames=341)

    ck_s1 = torch.load(L1_DIR / "seed_0/stage1_latest.pt", map_location="cpu", weights_only=False)
    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp").to(device)
    mod.load_state_dict(ck_s1["model"], strict=True)
    mod.eval()
    for p in mod.encoder.parameters():
        p.requires_grad_(False)
    for p in mod.projector.parameters():
        p.requires_grad_(False)
    for p in mod.history_initializer.parameters():
        p.requires_grad_(False)

    z_und = encode_split_pixels(mod, und_tr.pixels, device)
    dz_cal = fit_deadzone_projector(mod, z_und, device=device, seed=0, steps=dae_steps, w_jac=w_jac)
    tau_r_ref = float(dz_cal["tau_r"])

    s_coord = float(mod.coord_scale)
    z_und_dev = z_und.to(device)
    N, T_tot, _ = z_und_dev.shape
    dt_ones = torch.ones((N, T_tot - 1, 1), device=device, dtype=z_und_dev.dtype)
    v_und_fd4 = centered_velocity_5pt(z_und_dev, dt_ones, order=4)
    qn_und_mid = z_und_dev[:, 2:-2] / s_coord
    vn_und_mid = v_und_fd4 / s_coord
    sigma0_sq = compute_clean_sigma0_sq(mod.opr.projector, qn_und_mid, vn_und_mid)

    variant_map = {
        "s2_learn_lambda":            ("learn_lambda",       True,  False),
        "s2_wiener_snr":              ("wiener_snr",         False, False),
        "s2_baumgarte_jacproj":       ("baumgarte_filtered", True,  False),
        "s2_tube_jacproj":            ("jacproj",            False, True),
        "s2_combined_lambda_bg_tube": ("combined_lambda_bg", True,  True),
    }
    assert arm_mode in variant_map, f"Unknown arm_mode: {arm_mode}"
    var_name, learn_p, use_tube = variant_map[arm_mode]

    mod.opr = CustomTransverseOPR(
        mod.opr, variant=var_name, sigma0_sq=sigma0_sq,
        alpha_arc_init=1.0, lambda_init=1.0, learn_params=learn_p,
    ).to(device)
    mod.opr.n_fp_iters = 3
    mod.opr.kappa = 0.0

    for p in mod.opr.parameters():
        p.requires_grad_(True)
    for p in mod.opr.projector.parameters():
        p.requires_grad_(False)
    mod.opr.gamma_scale.requires_grad_(False)
    mod.opr.gamma_bias.requires_grad_(False)
    if var_name == "learn_lambda":
        mod.opr.theta_alpha_arc.requires_grad_(False)
    elif var_name == "baumgarte_filtered":
        mod.opr.theta_lambda.requires_grad_(False)

    scalar_params = [p for n, p in mod.opr.named_parameters() if p.requires_grad and n in ("theta_lambda", "theta_alpha_arc")]
    core_params = [p for n, p in mod.opr.named_parameters() if p.requires_grad and n not in ("theta_lambda", "theta_alpha_arc")]
    param_groups = [{"params": core_params, "lr": float(lr)}]
    if scalar_params:
        # Scalar relaxation/Baumgarte rate uses 1e-2 lr so O(1) log-rate can move meaningfully in 800 steps
        param_groups.append({"params": scalar_params, "lr": 1.0e-2, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=harm_steps, eta_min=8e-6)

    M_win = HISTORY - 4
    h1, h2, h3 = horizons
    rng = np.random.default_rng(60000)
    t_h0 = time.time()
    train_log: list[dict[str, float]] = []

    print(
        f"[DriftRemedy][{arm_mode}] Starting 800-step Stage-2: variant={var_name} use_tube={use_tube} "
        f"H={horizons} w_jac={w_jac:g} clean_sigma0={math.sqrt(sigma0_sq):.4f}",
        flush=True,
    )

    for step in range(1, harm_steps + 1):
        frac = step / float(max(harm_steps, 1))
        H = h1 if frac <= 0.40 else (h2 if frac <= 0.80 else h3)
        n_fwd, n_bwd = 48, 16

        max_t0 = T_tot - 3 - H
        ep_f = rng.integers(0, N, size=n_fwd)
        t0_f = rng.integers(2, max_t0 + 1, size=n_fwd)
        q0_f = torch.stack([z_und_dev[i, t] for i, t in zip(ep_f, t0_f)], dim=0)
        v0_f = torch.stack([v_und_fd4[i, t - 2] for i, t in zip(ep_f, t0_f)], dim=0)
        qt_f = torch.stack([z_und_dev[i, t + 1 : t + 1 + H] for i, t in zip(ep_f, t0_f)], dim=0)
        vt_f = torch.stack([v_und_fd4[i, t - 1 : t - 1 + H] for i, t in zip(ep_f, t0_f)], dim=0)

        if use_tube:
            # Perturb second half (24/48) of forward starts in PURE NORMAL space:
            # q0_tilde = q0 + s_coord * (I - DA(qn0)) * (sigma * eps), sigma ~ U[0, tube_sigma_max]
            with torch.no_grad():
                half = n_fwd // 2
                qn_half = q0_f[half:] / s_coord
                eps_n = F.normalize(torch.randn_like(qn_half), dim=-1)
                _, eps_perp, _ = mod.opr.projector.jr_jvp_and_vjp(qn_half, eps_n)
                eps_perp = F.normalize(eps_perp, dim=-1)
                sig_u = torch.empty((len(qn_half), 1), device=device).uniform_(0.0, float(tube_sigma_max))
                q0_f = q0_f.clone()
                q0_f[half:] = q0_f[half:] + s_coord * (sig_u * eps_perp)

        ep_b = rng.integers(0, N, size=n_bwd)
        te_b = rng.integers(2 + H, T_tot - 2, size=n_bwd)
        q0_b = torch.stack([z_und_dev[i, te] for i, te in zip(ep_b, te_b)], dim=0)
        v0_b = -torch.stack([v_und_fd4[i, te - 2] for i, te in zip(ep_b, te_b)], dim=0)
        qt_b = torch.stack([z_und_dev[i, [te - k for k in range(1, H + 1)]] for i, te in zip(ep_b, te_b)], dim=0)
        vt_b = -torch.stack([v_und_fd4[i, [te - 2 - k for k in range(1, H + 1)]] for i, te in zip(ep_b, te_b)], dim=0)

        q0_all = torch.cat([q0_f, q0_b], dim=0)
        v0_all = torch.cat([v0_f, v0_b], dim=0)
        qp_all, vp_all = rollout_substep_train(mod, q0_all, v0_all, horizon=H, n_substeps=2)
        loss_fwd = F.mse_loss(qp_all[:n_fwd], qt_f) + F.mse_loss(vp_all[:n_fwd], vt_f)
        loss_bwd = F.mse_loss(qp_all[n_fwd:], qt_b) + F.mse_loss(vp_all[n_fwd:], vt_b)

        ep_w = rng.integers(0, N, size=64)
        s_w = rng.integers(0, qn_und_mid.shape[1] - M_win + 1, size=64)
        qf_w = torch.stack([qn_und_mid[i, s : s + M_win] for i, s in zip(ep_w, s_w)], dim=0)
        vf_w = torch.stack([vn_und_mid[i, s : s + M_win] for i, s in zip(ep_w, s_w)], dim=0)
        loss_flat, med_flat = energy_flatness_loss(mod, qf_w, vf_w)

        loss = 0.80 * loss_fwd + 0.20 * loss_bwd + float(w_flat) * loss_flat
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core_params + scalar_params, 0.5)
        opt.step()
        sch.step()

        if step % 100 == 0 or step == harm_steps:
            lam_cur = float(mod.opr.current_lambda_perp().item())
            alp_cur = float(mod.opr.current_alpha_arc().item())
            rec = {
                "step": step,
                "H": H,
                "loss": float(loss.item()),
                "loss_fwd": float(loss_fwd.item()),
                "loss_bwd": float(loss_bwd.item()),
                "med_std_H_over_K": med_flat,
                "lambda_perp": lam_cur,
                "beta_at_h05": float(1.0 - math.exp(-0.25 * lam_cur)),
                "alpha_arc": alp_cur,
                "elapsed_sec": round(time.time() - t_h0, 1),
            }
            train_log.append(rec)
            print(
                f"[{arm_mode}] step {step}/{harm_steps} H={H} loss={rec['loss']:.5f} "
                f"stdH/K={med_flat:.4f} lam={lam_cur:.4f}(beta05={rec['beta_at_h05']:.4f}) "
                f"alpha_arc={alp_cur:.4f} t={rec['elapsed_sec']:.1f}s",
                flush=True,
            )

    mod.eval()
    ckpt_out = out_dir / f"seed_0_{tag}.pt"
    atomic_save_torch(
        {
            "model": mod.state_dict(),
            "arm_mode": arm_mode,
            "variant": var_name,
            "deadzone_ref": dz_cal,
            "sigma0_sq": sigma0_sq,
            "learned_lambda_perp": float(mod.opr.current_lambda_perp().item()),
            "learned_alpha_arc": float(mod.opr.current_alpha_arc().item()),
        },
        ckpt_out,
    )

    readout = fit_readout_fd4_from_encoded(z_und, und_tr.states)
    z_val_hist = encode_split_pixels(mod, val_long.pixels[:, :HISTORY], device)
    q_train_cloud_np = qn_und_mid.detach().double().reshape(-1, 32).cpu().numpy()
    qv_train_cloud_np = torch.cat([qn_und_mid.detach(), vn_und_mid.detach()], dim=-1).double().reshape(-1, 64).cpu().numpy()
    q_tree_16nn = cKDTree(q_train_cloud_np)
    qv_tree = cKDTree(qv_train_cloud_np)

    ev = evaluate_custom_model_full(
        mod, readout, omega_scale, val_long, z_val_hist, q_train_cloud_np, q_tree_16nn, tau_r_ref, device
    )

    # Also measure conservative-core (transverse OFF) amplification on Val-Long b=0 to see if tube training calmed (G, V)!
    b0_mask = val_long.damping == 0.0
    z_b0_full = encode_split_pixels(mod, val_long.pixels[b0_mask], device).to(device).double() / s_coord
    dt_b0 = torch.ones((len(z_b0_full), z_b0_full.shape[1] - 1, 1), dtype=torch.float64, device=device)
    v_b0_fd4 = centered_velocity_5pt(z_b0_full, dt_b0, order=4)
    core_amp = measure_conservative_core_amplification(mod.opr, z_b0_full[:, 2:-2], v_b0_fd4, qv_train_cloud_np, qv_tree)
    one_step_stats = measure_one_step_and_projector_stats(
        mod, z_und, val_long.pixels[b0_mask], val_long.energy_band[b0_mask], device, n_substeps=2, n_fp_iters=6
    )

    lam_final = float(mod.opr.current_lambda_perp().item())
    alp_final = float(mod.opr.current_alpha_arc().item())
    ck_vl = ev["arms"]["CentKFit_SE20"]["val_long_384"]
    gm = ev["b0_offsurface_geometry"]
    print(
        f"\n================ [{tag} FINAL SUMMARY] ================\n"
        f"  CentKFit_SE20: all320={_fmt(ck_vl['horizons']['320']['all']['angle_mae_rad'])}({ck_vl['horizons']['320']['all']['stopped_trajectory_count']}) "
        f"| b0_320={_fmt(ck_vl['horizons']['320']['by_damping']['0']['angle_mae_rad'])} "
        f"lateAligned={_fmt(ck_vl['phase_amp_split_b0']['late_80step_phase_aligned_angle_mae'])} "
        f"b_RMSE={ck_vl['diagnostics']['gamma_port_vs_true_b_rmse']:.4f} nonfinite={ck_vl['diagnostics']['nonfinite_trajectory_count']}\n"
        f"  Off-surface b=0: r_p50={_fmt(gm['b0_rollout_r_norm_p50'], 5)}({_fmt(gm['b0_rollout_r_over_tau_r_p50'], 2)}x tau_r, in_dz={_fmt(gm['b0_rollout_frac_inside_tau_r'], 3)}) "
        f"r_perp_p50={_fmt(gm['b0_rollout_r_perp_norm_p50'], 5)} d16nn_p50={_fmt(gm['b0_rollout_16nn_q_tdim1_dist_p50'], 5)}\n"
        f"  Core OFF amp: max|eig|_p50={core_amp['core_off_one_step_max_abs_eig_p50']:.4f} lin10_gain_p50={core_amp['core_off_lin10_normal_gain_rand_p50']:.3f} "
        f"| lam_perp={lam_final:.4f}(beta05={1.0 - math.exp(-0.25 * lam_final):.4f}) alpha_arc={alp_final:.4f}",
        flush=True,
    )

    out_summary = {
        "suite": f"DriftRemedies_Stage2_{tag}",
        "arm_mode": arm_mode,
        "variant": var_name,
        "use_offsurface_tube_training": use_tube,
        "tube_sigma_max": tube_sigma_max if use_tube else 0.0,
        "horizons": list(horizons),
        "w_jac": w_jac,
        "learned_lambda_perp": lam_final,
        "equivalent_beta_at_h05": float(1.0 - math.exp(-0.25 * lam_final)),
        "learned_alpha_arc": alp_final,
        "clean_sigma0": math.sqrt(sigma0_sq),
        "tau_r_reference": tau_r_ref,
        "conservative_core_amplification": core_amp,
        "one_step_stats": one_step_stats,
        "b0_offsurface_geometry": gm,
        "arms": ev["arms"],
        "train_log": train_log,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = out_dir / f"summary_{tag}_seed0.json"
    atomic_save_json(out_summary, out_path)
    print(f"[{tag}] COMPLETED in {out_summary['wall_sec']:.1f}s -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "zerotrain_sweep",
            "s2_learn_lambda",
            "s2_wiener_snr",
            "s2_baumgarte_jacproj",
            "s2_tube_jacproj",
            "s2_combined_lambda_bg_tube",
        ],
    )
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--ckpt", type=Path, default=C2_DIR / "seed_0_c2_jacproj_wjac0_h24_44_76.pt")
    p.add_argument("--horizons", type=int, nargs=3, default=[24, 44, 76])
    p.add_argument("--harm-steps", type=int, default=800)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--w-jac", type=float, default=0.0)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--tube-sigma-max", type=float, default=0.06)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "zerotrain_sweep":
        run_zerotrain_sweep(args.ckpt, args.tag, args.out, device)
    else:
        run_stage2_remedy_arm(
            arm_mode=args.mode,
            tag=args.tag,
            horizons=tuple(args.horizons),
            harm_steps=args.harm_steps,
            dae_steps=args.dae_steps,
            w_jac=args.w_jac,
            w_flat=args.w_flat,
            lr=args.lr,
            tube_sigma_max=args.tube_sigma_max,
            out_dir=args.out,
            device=device,
        )


if __name__ == "__main__":
    main()

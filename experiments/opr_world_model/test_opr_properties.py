"""Float64 machine-precision verification of OPR-WM mathematical theorems."""
from __future__ import annotations

import json
import math
from pathlib import Path
import torch

from opr_models import (
    OPRPredictor,
    LowRankCayleyPort,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
    gate_damping_posterior_mean,
)


def verify_all() -> dict:
    torch.manual_seed(20261202)
    torch.set_default_dtype(torch.float64)
    results = {}

    # 1. Analytical gradient of C^1 deadzone potential vs autograd
    d = 12
    model = OPRPredictor(
        latent_dim=d, action_dim=1, v_hidden=48, m_hidden=48, rank=3,
        dt=0.1, n_fp_iters=14, metric_enabled=True, transverse_enabled=True,
        kappa=0.35, beta_perp=0.3, bottleneck_dim=4, damping_mode="scalar_exp",
    )
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.15)
        model.projector.tau_r.fill_(0.8)
        model.projector.tau_v.fill_(0.25)

    q_in = torch.randn(16, d) * 0.05
    # Force half inside tube, half outside tube
    with torch.no_grad():
        a_in = model.projector(q_in[:8])
        q_inside = a_in  # Wait: r(q_inside) = q_inside - A(q_inside), make small perturbation around fixed point
    # Construct exact zero-residual test via small tau_r > max ||r(q_small)||
    q_small = torch.randn(16, d) * 0.1
    with torch.no_grad():
        v_small = torch.randn(16, d) * 0.2
        cal = model.projector.calibrate_deadzone(q_small, v_small, r_quantile=1.0, v_quantile=1.0, safety_mult=1.05)

    # Check bitwise transparency inside calibrated tube
    v_perp_val, g_perp = model.projector.deadzone_potential_and_grad(q_small, kappa=0.5)
    w_small = model.v_to_w(q_small, v_small)
    w_after, diss_perp_in = model.transverse_half_step(q_small, w_small)
    results["tube_inside_max_V_perp"] = float(v_perp_val.abs().max().item())
    results["tube_inside_max_grad_V_perp"] = float(g_perp.abs().max().item())
    results["tube_inside_max_dw_perp"] = float((w_after - w_small).abs().max().item())
    results["tube_inside_max_diss_perp"] = float(diss_perp_in.abs().max().item())
    assert results["tube_inside_max_V_perp"] == 0.0
    assert results["tube_inside_max_grad_V_perp"] == 0.0
    assert results["tube_inside_max_dw_perp"] == 0.0

    # Check turning-point / near-zero-velocity in-tube transparency (||v|| -> 0 must NEVER trigger gate_v!)
    v_turning = torch.cat([torch.zeros(4, d), 1e-7 * torch.randn(12, d)], dim=0)
    w_turning = model.v_to_w(q_small, v_turning)
    w_turning_after, diss_turning = model.transverse_half_step(q_small, w_turning)
    results["turning_point_in_tube_max_dw_perp"] = float((w_turning_after - w_turning).abs().max().item())
    results["turning_point_in_tube_max_diss_perp"] = float(diss_turning.abs().max().item())
    assert results["turning_point_in_tube_max_dw_perp"] == 0.0
    assert results["turning_point_in_tube_max_diss_perp"] == 0.0

    # Check C^1 deadzone potential analytical gradient vs autograd on mixed inside/outside batch
    q_mix = torch.cat([q_small[:8], torch.randn(8, d) * 3.0], dim=0).detach().requires_grad_(True)
    val_an, grad_an = model.projector.deadzone_potential_and_grad(q_mix, kappa=0.45)
    (grad_auto,) = torch.autograd.grad(val_an.sum(), q_mix)
    dz_grad_err = float((grad_an - grad_auto).abs().max().item())
    results["deadzone_potential_grad_err"] = dz_grad_err
    assert dz_grad_err < 1e-14, f"dz_grad_err={dz_grad_err}"

    # 2. Exact symplecticity & time-reversibility inside tube at gamma_phys = 0
    q0 = q_small[:1].detach().clone()
    v0 = (v_small[:1] * 0.2).detach().clone()
    p0 = model.g_inv_mul(q0, v0)
    u0 = torch.zeros(1, 1)
    ctx_zero = torch.zeros(1, 1)
    h = 0.05

    def step_canon_full(qp_vec: torch.Tensor) -> torch.Tensor:
        qi = qp_vec[:d].unsqueeze(0)
        pi = qp_vec[d:].unsqueeze(0)
        vi = model.g_mul(qi, pi)
        q_next, v_next, _ = model.step_qv(qi, vi, u=u0, dt=h, context=ctx_zero)
        p_next = model.g_inv_mul(q_next, v_next)
        return torch.cat([q_next.squeeze(0), p_next.squeeze(0)], dim=0)

    qp0 = torch.cat([q0.squeeze(0), p0.squeeze(0)], dim=0)
    J_mat = torch.func.jacrev(step_canon_full)(qp0)
    zeros = torch.zeros(d, d)
    eye = torch.eye(d)
    omega = torch.cat([torch.cat([zeros, eye], dim=1), torch.cat([-eye, zeros], dim=1)], dim=0)
    symp_err = float((J_mat.T @ omega @ J_mat - omega).abs().max().item())
    results["in_tube_zero_gamma_symplectic_err"] = symp_err
    assert symp_err < 1e-13, f"symp_err={symp_err}"

    # Time reversibility: step forward, flip v -> -v, step forward, flip v -> -v
    q1, v1, _ = model.step_qv(q0, v0, u=u0, dt=h, context=ctx_zero)
    q_back, v_back_neg, _ = model.step_qv(q1, -v1, u=u0, dt=h, context=ctx_zero)
    rev_err = float(max((q_back - q0).abs().max().item(), (-v_back_neg - v0).abs().max().item()))
    results["in_tube_zero_gamma_reversibility_err"] = rev_err
    assert rev_err < 1e-13, f"rev_err={rev_err}"

    # 3. Wild OOD finite-step transverse dissipation inequality (legacy) + M4 energy-conserving transverse port
    q_ood = torch.randn(256, d) * 10.0
    w_ood = torch.randn(256, d) * 10.0
    p_ood = model.w_to_p(q_ood, w_ood)
    H_before = model.H_tot_from_qp(q_ood, p_ood)
    w_ood_after, diss_ood = model.transverse_half_step(q_ood, w_ood)
    p_ood_after = model.w_to_p(q_ood, w_ood_after)
    H_after = model.H_tot_from_qp(q_ood, p_ood_after)
    max_dH_ood = float((H_after - H_before).max().item())
    rel_scale = (1.0 + H_before.abs()).max().item()
    ledger_ood_rel_err = float(((H_before - H_after) - diss_ood).abs().max().item() / rel_scale)
    results["ood_transverse_max_dH"] = max_dH_ood
    results["ood_transverse_ledger_rel_err"] = ledger_ood_rel_err
    assert max_dH_ood <= 1e-14 and ledger_ood_rel_err < 1e-14, f"max_dH={max_dH_ood}, rel={ledger_ood_rel_err}"

    # M4: Energy-conserving transverse half-step preserves kinetic energy identically (diss_perp == 0)
    model.transverse_conserve_energy = True
    w_m4_after, diss_m4, gate_m4 = model.transverse_half_step(q_ood, w_ood, return_gate=True)
    p_m4_after = model.w_to_p(q_ood, w_m4_after)
    H_m4_after = model.H_tot_from_qp(q_ood, p_m4_after)
    m4_dH_rel_err = float((H_m4_after - H_before).abs().max().item() / rel_scale)
    m4_diss_max = float(diss_m4.abs().max().item())
    # Verify normal velocity ratio strictly shrinks on average when gate > 0
    v_before = model.w_to_v(q_ood, w_ood)
    v_m4_after = model.w_to_v(q_ood, w_m4_after)
    _, vp_b, _ = model.projector.jr_jvp_and_vjp(q_ood, v_before)
    _, vp_a, _ = model.projector.jr_jvp_and_vjp(q_ood, v_m4_after)
    m4_vp_ratio_change = float(((vp_a.norm(dim=-1) / v_m4_after.norm(dim=-1)) - (vp_b.norm(dim=-1) / v_before.norm(dim=-1))).mean().item())
    model.transverse_conserve_energy = False
    results["m4_conserve_energy_dH_rel_err"] = m4_dH_rel_err
    results["m4_conserve_energy_diss_max"] = m4_diss_max
    results["m4_conserve_energy_mean_vp_ratio_delta"] = m4_vp_ratio_change
    assert m4_dH_rel_err < 1e-14 and m4_diss_max == 0.0 and m4_vp_ratio_change < 0.0 and float(gate_m4.mean().item()) > 0.0

    # M5: Context-free unit-direction LowRankCayleyPort exact norm=1 & energy contraction
    port_m5 = LowRankCayleyPort(latent_dim=d, context_dim=1, rank=1, unit_direction_only=True)
    qc_m5 = torch.randn(32, d)
    wc_m5 = torch.randn(32, d) * 2.0
    b_hat = port_m5.direction_B_hat(qc_m5)
    b_hat_norm_err = float((b_hat.norm(dim=1) - 1.0).abs().max().item())
    gam_m5 = torch.rand(32, 1) * 1.5
    w_m5_n, diss_m5 = port_m5.half_step(qc_m5, wc_m5, 0.1, gam_m5)
    drop_m5 = 0.5 * wc_m5.pow(2).sum(-1) - 0.5 * w_m5_n.pow(2).sum(-1)
    m5_id_err = float((drop_m5 - diss_m5).abs().max().item() / (1.0 + 0.5 * wc_m5.pow(2).sum(-1)).max().item())
    results["m5_unit_direction_norm_err"] = b_hat_norm_err
    results["m5_cayley_energy_id_err"] = m5_id_err
    assert b_hat_norm_err < 1e-14 and m5_id_err < 1e-14
    w_m5_z, diss_m5_z = port_m5.half_step(qc_m5, wc_m5, 0.1, torch.zeros_like(gam_m5))
    assert float((w_m5_z - wc_m5).abs().max().item()) == 0.0 and float(diss_m5_z.abs().max().item()) == 0.0

    # 4. LowRankCayleyPort exact algebraic contraction & frictionless nullspace conservation
    for rank in (1, 2):
        port = LowRankCayleyPort(latent_dim=d, context_dim=2, rank=rank)
        with torch.no_grad():
            for p in port.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.5)
        qc = torch.randn(64, d)
        wc = torch.randn(64, d) * 3.0
        ctxc = torch.cat([torch.rand(64, 1) * 2.0 + 0.1, torch.randn(64, 1)], dim=-1)
        hc = 0.17
        w_next, diss_cayley = port.half_step(qc, wc, hc, ctxc)
        actual_drop = 0.5 * wc.pow(2).sum(dim=-1) - 0.5 * w_next.pow(2).sum(dim=-1)
        k_scale = (1.0 + 0.5 * wc.pow(2).sum(dim=-1)).max().item()
        cayley_id_err = float((actual_drop - diss_cayley).abs().max().item() / k_scale)
        results[f"cayley_rank{rank}_energy_identity_rel_err"] = cayley_id_err
        results[f"cayley_rank{rank}_min_drop"] = float(actual_drop.min().item())
        assert cayley_id_err < 1e-14 and actual_drop.min().item() >= -1e-14

        # Project wc onto frictionless nullspace ker(B^T) and verify exact conservation
        B = port.factor_B(qc, ctxc)  # (64, d, r)
        # P_null w = w - B (B^T B)^{-1} B^T w
        gram_b = torch.bmm(B.transpose(1, 2), B)
        w_null = wc - torch.bmm(B, torch.linalg.solve(gram_b, torch.bmm(B.transpose(1, 2), wc.unsqueeze(-1)))).squeeze(-1)
        w_null_next, diss_null = port.half_step(qc, w_null, hc, ctxc)
        null_err = float((w_null_next - w_null).abs().max().item())
        results[f"cayley_rank{rank}_nullspace_err"] = null_err
        assert null_err < 1e-14, f"null_err={null_err}"

        # Zero context => exact zero dissipation
        ctx_z = torch.zeros_like(ctxc)
        w_z, diss_z = port.half_step(qc, wc, hc, ctx_z)
        assert float((w_z - wc).abs().max().item()) == 0.0 and float(diss_z.abs().max().item()) == 0.0

    # 5. Scale- & Curvature-Invariance of Riemannian History Energy-Balance Estimator (Theorem 5)
    # Simulate nonlinear damped pendulum theta'' + b*theta' + 9.81*sin(theta) = 0 over 21 frames (dt=0.05)
    # Embed theta into R^16 via curved non-uniform speed map:
    #   s(theta) = theta + 0.35 * sin(2 * theta)  (|s'(theta)| varies from 0.3 to 1.7 -> 5.6x!)
    #   q(theta) = U_orth @ [cos(s), sin(s), 0.4*cos(2s), 0.4*sin(2s), 0, ..., 0]^T
    d_sim = 16
    U_orth, _ = torch.linalg.qr(torch.randn(d_sim, d_sim))
    dt_sim = 0.05
    T_hist = 21
    sub = 50
    b_regimes = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]

    def embed_curve(theta: torch.Tensor) -> torch.Tensor:
        s = theta + 0.35 * torch.sin(2.0 * theta)
        coords = torch.zeros(*theta.shape, d_sim)
        coords[..., 0] = torch.cos(s)
        coords[..., 1] = torch.sin(s)
        coords[..., 2] = 0.4 * torch.cos(2.0 * s)
        coords[..., 3] = 0.4 * torch.sin(2.0 * s)
        return coords @ U_orth.T

    def speed_sq(theta: torch.Tensor) -> torch.Tensor:
        # ||dq/ds||^2 = sin^2(s)+cos^2(s) + 4*0.16*(sin^2(2s)+cos^2(2s)) = 1 + 0.64 = 1.64
        # ds/dtheta = 1 + 0.7 * cos(2*theta) => ||dq/dtheta||^2 = 1.64 * (1 + 0.7*cos(2*theta))^2
        return 1.64 * (1.0 + 0.7 * torch.cos(2.0 * theta)).pow(2)

    # Invert theta from q on (-pi/2, pi/2) via s = atan2(q_local_1, q_local_0) & Newton for theta
    def decode_theta_exact(q: torch.Tensor) -> torch.Tensor:
        qloc = q @ U_orth
        s = torch.atan2(qloc[..., 1], qloc[..., 0])
        th = s.clone()
        for _ in range(12):
            th = th - (th + 0.35 * torch.sin(2.0 * th) - s) / (1.0 + 0.7 * torch.cos(2.0 * th))
        return th

    q_hist_all, b_true_all = [], []
    g_over_l = 2.0
    for b_val in b_regimes:
        for th0, om0 in [(1.1, 0.0), (0.9, -1.0), (-1.0, 1.1), (1.25, 0.4)]:
            th = torch.tensor(th0)
            om = torch.tensor(om0)
            qs = [embed_curve(th)]
            h_sub = dt_sim / sub
            for _ in range(T_hist - 1):
                for _ in range(sub):
                    # Symmetric Strang: exp(-b h/2) -> Verlet -> exp(-b h/2)
                    om = om * math.exp(-0.5 * h_sub * b_val)
                    om_h = om - 0.5 * h_sub * g_over_l * torch.sin(th)
                    th = th + h_sub * om_h
                    om = om_h - 0.5 * h_sub * g_over_l * torch.sin(th)
                    om = om * math.exp(-0.5 * h_sub * b_val)
                qs.append(embed_curve(th))
            q_hist_all.append(torch.stack(qs, dim=0))
            b_true_all.append(b_val)

    q_hist_t = torch.stack(q_hist_all, dim=0)  # (24, 21, 16)
    dt_hist_t = torch.full((len(b_true_all), T_hist - 1, 1), dt_sim)
    b_true_t = torch.tensor(b_true_all)

    # Compare Euclidean M=I vs Riemannian (with c_E=7.3, c_0=-11.4, and K:V ratio mismatch c_K=1.12*c_V)
    class MockRiemPredictor:
        action_dim = 1
        def __init__(self, use_riem: bool, c_E: float = 1.0, c_0: float = 0.0, c_K_mult: float = 1.0):
            self.use_riem = use_riem
            self.c_E = c_E
            self.c_0 = c_0
            self.c_K_mult = c_K_mult
        def act_emb(self, u):
            return u
        def v_to_w(self, q, v):
            scale = math.sqrt(self.c_E * self.c_K_mult)
            if not self.use_riem:
                return scale * v
            th = decode_theta_exact(q)
            return scale * v / speed_sq(th).sqrt().unsqueeze(-1)
        def V_net(self, qu):
            q = qu[:, :d_sim]
            th = decode_theta_exact(q)
            return self.c_E * g_over_l * (1.0 - torch.cos(th)) + self.c_0

    # Test 2-param vs 3-param (M1) on curved embedding + 12% K:V scale mismatch
    est_euclid_2p, _, _ = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=False), q_hist_t, dt_hist_t, deriv_order=4, force_2param=True
    )
    est_riem_deg2_3p, _, _ = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True), q_hist_t, dt_hist_t, deriv_order=2
    )
    est_riem_1, lam_1, se_1 = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=1.0, c_0=0.0), q_hist_t, dt_hist_t, deriv_order=4
    )
    est_riem_scaled, lam_scaled, se_scaled = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4), q_hist_t, dt_hist_t, deriv_order=4
    )
    est_riem_mismatch_2p, _, _ = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4, c_K_mult=1.12), q_hist_t, dt_hist_t, deriv_order=4, force_2param=True
    )
    est_riem_mismatch_3p, lam_mismatch, se_mismatch = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4, c_K_mult=1.12), q_hist_t, dt_hist_t, deriv_order=4
    )

    scale_invariance_err = float((est_riem_1 - est_riem_scaled).abs().max().item())
    se_scale_invariance_err = float((se_1 - se_scaled).abs().max().item())
    kv_mismatch_invariance_err = float((est_riem_1 - est_riem_mismatch_3p).abs().max().item())
    kv_mismatch_lam_err = float((lam_mismatch - 1.12 * lam_1).abs().max().item())
    euclid_rmse = float((est_euclid_2p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    riem_deg2_rmse = float((est_riem_deg2_3p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    riem_rmse = float((est_riem_scaled.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    mismatch_2p_rmse = float((est_riem_mismatch_2p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    mismatch_3p_rmse = float((est_riem_mismatch_3p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    euclid_b005_mean = float(est_euclid_2p.squeeze(-1)[b_true_t == 0.05].mean().item())
    riem_b005_mean = float(est_riem_scaled.squeeze(-1)[b_true_t == 0.05].mean().item())
    riem_b0_abs_max = float(est_riem_scaled.squeeze(-1)[b_true_t == 0.0].abs().max().item())

    # Test degenerate constant-V fallback to 2-param
    class ConstVPredictor(MockRiemPredictor):
        def V_net(self, qu):
            return torch.full((qu.shape[0],), 5.0, dtype=qu.dtype, device=qu.device)

    _, lam_fb, se_fb, info_fb = estimate_riemannian_history_damping(
        ConstVPredictor(use_riem=True), q_hist_t[:4], dt_hist_t[:4], deriv_order=4, return_info=True
    )
    assert bool(info_fb["fallback_2p"].all().item()), "Expected 2-param fallback on constant V_net"
    assert float((lam_fb - 1.0).abs().max().item()) == 0.0
    assert bool(torch.isfinite(se_fb).all().item())

    # Test SE gate and truncated-normal posterior mean stability across extreme z in [-60, +60]
    gated_mismatch = gate_damping_by_se(est_riem_mismatch_3p, se_mismatch, z_thresh=2.0).squeeze(-1)
    assert float(gated_mismatch[b_true_t == 0.0].abs().max().item()) < 1e-3
    assert bool((gated_mismatch[b_true_t >= 0.05] > 0.04).all().item())
    z_grid = torch.tensor([-60.0, -30.0, -25.0, -10.0, -1.0, 0.0, 1.0, 10.0, 60.0])
    se_grid = torch.full_like(z_grid, 0.02)
    pm_grid = gate_damping_posterior_mean(z_grid * se_grid, se_grid)
    assert bool(torch.isfinite(pm_grid).all().item()) and bool((pm_grid >= 0.0).all().item())
    assert abs(float(pm_grid[5].item()) - 0.02 * math.sqrt(2.0 / math.pi)) < 1e-14
    assert abs(float(pm_grid[0].item()) - 0.02 / 60.0) < 1e-6
    assert abs(float(pm_grid[-1].item()) - 1.2) < 1e-14

    results["history_damping_scale_offset_invariance_err"] = scale_invariance_err
    results["history_damping_se_scale_invariance_err"] = se_scale_invariance_err
    results["history_damping_kv_mismatch_invariance_err"] = kv_mismatch_invariance_err
    results["history_damping_kv_mismatch_lam_err"] = kv_mismatch_lam_err
    results["history_damping_curved_euclid_rmse"] = euclid_rmse
    results["history_damping_curved_riem_deg2_rmse"] = riem_deg2_rmse
    results["history_damping_curved_riem_deg4_rmse"] = riem_rmse
    results["history_damping_kv12pct_2param_rmse"] = mismatch_2p_rmse
    results["history_damping_kv12pct_3param_rmse"] = mismatch_3p_rmse
    results["history_damping_curved_euclid_b005_mean"] = euclid_b005_mean
    results["history_damping_curved_riem_b005_mean"] = riem_b005_mean
    results["history_damping_curved_riem_b0_abs_max"] = riem_b0_abs_max

    assert scale_invariance_err < 1e-13, f"scale_invariance_err={scale_invariance_err}"
    assert se_scale_invariance_err < 1e-13, f"se_scale_invariance_err={se_scale_invariance_err}"
    assert kv_mismatch_invariance_err < 1e-13, f"kv_mismatch_invariance_err={kv_mismatch_invariance_err}"
    assert kv_mismatch_lam_err < 1e-13, f"kv_mismatch_lam_err={kv_mismatch_lam_err}"
    assert riem_rmse < 0.002 and euclid_rmse > 0.30, f"riem_rmse={riem_rmse}, euclid_rmse={euclid_rmse}"
    assert mismatch_3p_rmse < 0.002 and mismatch_2p_rmse > 0.02, f"m3={mismatch_3p_rmse}, m2={mismatch_2p_rmse}"

    out_path = Path(__file__).with_name("opr_theorem_verification.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    verify_all()

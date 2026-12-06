"""Mathematical & numerical verification of structural Hamiltonian models."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

from models import (
    SeparableHPredictor,
    FreeMLPPredictor,
    RiemannianHPredictor,
    TransverseSepHPredictor,
    RiemTransverseHPredictor,
)


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def verify_theorems() -> dict:
    torch.manual_seed(42)
    results = {}

    # 1. Parameter budget comparison (d=32, action_dim=1)
    b0 = SeparableHPredictor(32, 1, hidden_dim=256)
    b1 = FreeMLPPredictor(32, 1, hidden_dim=320)
    s1 = RiemannianHPredictor(32, 1, v_hidden=208, m_hidden=144, rank=6, n_fp_iters=5)
    s2 = TransverseSepHPredictor(32, 1, hidden_dim=232, bottleneck_dim=16)
    s3 = RiemTransverseHPredictor(32, 1, v_hidden=192, m_hidden=136, rank=6, n_fp_iters=5, bottleneck_dim=16)
    results["param_counts"] = {
        "B0_SeparableH": count_params(b0),
        "B1_FreeMLP": count_params(b1),
        "S1_RiemannianH": count_params(s1),
        "S2_TransverseSepH": count_params(s2),
        "S3_RiemTransverseH": count_params(s3),
    }

    # 2. Exact Woodbury invertibility in float64 with non-trivial random weights
    s1_64 = RiemannianHPredictor(16, 1, v_hidden=64, m_hidden=64, rank=4, dt=0.1, n_fp_iters=12).double()
    with torch.no_grad():
        for p in s1_64.parameters():
            p.add_(0.08 * torch.randn_like(p))
    q = torch.randn(8, 16, dtype=torch.float64)
    v = torch.randn(8, 16, dtype=torch.float64)
    w = s1_64.metric.l_inv_mul(q, v)
    v_rec = s1_64.metric.l_mul(q, w)
    p = s1_64.metric.g_inv_mul(q, v)
    v_rec2 = s1_64.metric.g_mul(q, p)
    results["woodbury_max_err_L"] = float((v_rec - v).abs().max().item())
    results["woodbury_max_err_G"] = float((v_rec2 - v).abs().max().item())
    assert results["woodbury_max_err_L"] < 1e-13
    assert results["woodbury_max_err_G"] < 1e-13

    # 2b. Verify analytical gradients match autograd to machine precision!
    q_chk = q.clone().requires_grad_(True)
    K_val, dK_ana = s1_64.metric.kinetic_val_and_dq(q_chk, p)
    dK_auto = torch.autograd.grad(s1_64.metric.kinetic(q_chk, p).sum(), [q_chk])[0]
    results["analytical_dK_dq_err"] = float((dK_ana - dK_auto).abs().max().item())
    assert results["analytical_dK_dq_err"] < 1e-13

    proj_chk = RiemTransverseHPredictor(16, 1, bottleneck_dim=4).double().projector
    vp_ana, gv_ana = proj_chk.jr_jvp_and_vjp(q_chk, v)
    r_auto = q_chk - proj_chk(q_chk)
    gv_auto = torch.autograd.grad((r_auto * vp_ana.detach()).sum(), [q_chk])[0]
    results["analytical_jr_vjp_err"] = float((gv_ana - gv_auto).abs().max().item())
    assert results["analytical_jr_vjp_err"] < 1e-13

    # 3. Symplecticity & Riemannian Liouville measure preservation + Time-Reversibility
    d = 16
    u_emb = s1_64.act_emb(torch.zeros(1, 1, dtype=torch.float64))
    qp0 = torch.randn(2 * d, dtype=torch.float64) * 0.4

    def canonical_step(qp: torch.Tensor) -> torch.Tensor:
        qi, pi = qp[:d].unsqueeze(0), qp[d:].unsqueeze(0)
        qo, po = s1_64.step_canonical(qi, pi, u_emb, 0.1)
        return torch.cat([qo[0], po[0]], dim=0)

    J_can = torch.func.jacrev(canonical_step)(qp0)
    zeros = torch.zeros((d, d), dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64)
    omega = torch.cat([torch.cat([zeros, eye], 1), torch.cat([-eye, zeros], 1)], 0)
    symp_err = float((J_can.T @ omega @ J_can - omega).abs().max().item())
    logdet_can = float(torch.linalg.slogdet(J_can)[1].abs().item())

    # Check time-reversibility: R(Psi(R(Psi(z)))) - z
    z0 = torch.randn(4, 2 * d, dtype=torch.float64) * 0.4
    u0 = torch.zeros(4, 1, dtype=torch.float64)
    z1 = s1_64(z0, u0, dt=0.1)
    z1_flip = torch.cat([z1[:, :d], -z1[:, d:]], dim=-1)
    z0_back_flip = s1_64(z1_flip, u0, dt=0.1)
    z0_back = torch.cat([z0_back_flip[:, :d], -z0_back_flip[:, d:]], dim=-1)
    rev_err = float((z0_back - z0).abs().max().item())

    # Check Riemannian Liouville identity: log|det D Psi_Riem(q0, v0)| == log det M(q0) - log det M(q1)
    def vel_step(zv: torch.Tensor) -> torch.Tensor:
        return s1_64(zv.unsqueeze(0), u0[:1], dt=0.1)[0]

    J_vel = torch.func.jacrev(vel_step)(z0[0])
    logdet_vel = float(torch.linalg.slogdet(J_vel)[1].item())
    q_start = z0[:1, :d]
    q_end = z1[:1, :d]

    def logdet_M(qq: torch.Tensor) -> float:
        return float((-2.0 * s1_64.metric.logdet_L(qq)[0]).item())

    riem_measure_defect = abs(logdet_vel - (logdet_M(q_start) - logdet_M(q_end)))

    results["symplectic_2form_err_fp10"] = symp_err
    results["canonical_logdet_err_fp10"] = logdet_can
    results["time_reversibility_err_fp10"] = rev_err
    results["riemannian_liouville_defect"] = riem_measure_defect
    assert symp_err < 1e-9, f"symp_err={symp_err}"
    assert rev_err < 1e-9, f"rev_err={rev_err}"
    assert riem_measure_defect < 1e-9, f"riem_measure_defect={riem_measure_defect}"

    # 4. Theorem 2 verification: Exact finite-step dH_tot <= 0 even on wild OOD inputs & weights!
    s3_64 = RiemTransverseHPredictor(16, 1, v_hidden=64, m_hidden=64, rank=4,
                                     kappa=2.5, beta_v=0.4, bottleneck_dim=4).double()
    with torch.no_grad():
        for p in s3_64.parameters():
            p.mul_(3.0).add_(0.5 * torch.randn_like(p))  # deliberately large wild weights!
    q_wild = 10.0 * torch.randn(64, 16, dtype=torch.float64)
    w_wild = 10.0 * torch.randn(64, 16, dtype=torch.float64)
    p_before = s3_64.metric.lt_inv_mul(q_wild, w_wild)
    u_wild = s3_64.act_emb(torch.zeros(64, 1, dtype=torch.float64))
    H_before = s3_64.H_tot(q_wild, p_before, u_wild)

    w_after = s3_64.transverse_damp_whitened(q_wild, w_wild)
    p_after = s3_64.metric.lt_inv_mul(q_wild, w_after)
    H_after = s3_64.H_tot(q_wild, p_after, u_wild)
    dH_max = float((H_after - H_before).max().item())
    dH_mean = float((H_after - H_before).mean().item())
    results["theorem2_wild_dH_max"] = dH_max
    results["theorem2_wild_dH_mean"] = dH_mean
    assert dH_max <= 1e-12, f"Theorem 2 violated: dH_max={dH_max}"

    # 5. Synthetic S^1 Variable-Speed Circle Test (Theorem 1 & Topological Holonomy Test!)
    # True manifold: unit circle in R^8: q(t) = [cos(theta), sin(theta), 0...0],
    # theta(t) = theta_0 + omega * t, omega in [-2.5, 2.5], dt = 0.15.
    # Notice: at omega = 0, qddot = 0; at omega != 0, qddot = -omega^2 q!
    # By Theorem 1, Separable H CANNOT fit both rest and fast motion on S^1!
    torch.manual_seed(0)
    d_syn = 8
    dt_syn = 0.15
    n_ep = 256
    T_syn = 12
    theta0 = torch.rand(n_ep, 1) * (2 * np.pi)
    omega0 = (torch.rand(n_ep, 1) * 5.0 - 2.5)
    # Include exact near-rest states too
    omega0[:32] *= 0.02
    ts = torch.arange(T_syn).float().unsqueeze(0) * dt_syn  # (1, T)
    thetas = theta0 + omega0 * ts  # (n_ep, T)
    q_traj = torch.zeros(n_ep, T_syn, d_syn)
    q_traj[:, :, 0] = torch.cos(thetas)
    q_traj[:, :, 1] = torch.sin(thetas)
    v_traj = torch.zeros(n_ep, T_syn, d_syn)
    v_traj[:, :, 0] = -omega0 * torch.sin(thetas)
    v_traj[:, :, 1] = omega0 * torch.cos(thetas)
    z_traj = torch.cat([q_traj, v_traj], dim=-1)  # (n_ep, T, 16)

    torch.manual_seed(42)
    sep_syn = SeparableHPredictor(d_syn, 1, hidden_dim=96, dt=dt_syn, p_scale=1.0)
    torch.manual_seed(42)
    riem_syn = RiemannianHPredictor(d_syn, 1, v_hidden=64, m_hidden=64, rank=4, dt=dt_syn, p_scale=1.0, n_fp_iters=4)
    torch.manual_seed(42)
    rt_syn = RiemTransverseHPredictor(d_syn, 1, v_hidden=64, m_hidden=64, rank=4, dt=dt_syn, p_scale=1.0,
                                      n_fp_iters=4, kappa=0.25, beta_v=0.22, bottleneck_dim=4)

    # Train projector of rt_syn on clean + noisy q_traj (zero labels!)
    opt_dae = torch.optim.Adam(rt_syn.projector.parameters(), lr=3e-3)
    q_flat = q_traj.reshape(-1, d_syn)
    v_flat = v_traj.reshape(-1, d_syn)
    for _ in range(400):
        sig = 0.10 * torch.rand(len(q_flat), 1)
        noisy = q_flat + sig * torch.randn_like(q_flat)
        vp_obs, _ = rt_syn.projector.jr_jvp_and_vjp(q_flat, v_flat)
        tan_loss = (vp_obs.pow(2).sum(-1) / (v_flat.pow(2).sum(-1) + 1e-6)).mean()
        loss_dae = (
            F.mse_loss(rt_syn.projector(noisy), q_flat)
            + 4.0 * F.mse_loss(rt_syn.projector(q_flat), q_flat)
            + 0.25 * tan_loss
        )
        opt_dae.zero_grad()
        loss_dae.backward()
        opt_dae.step()
    for p in rt_syn.projector.parameters():
        p.requires_grad_(False)

    u_zero = torch.zeros(n_ep, 1)
    for name, mod in [("SeparableH", sep_syn), ("RiemannianH", riem_syn), ("RiemTransverseH", rt_syn)]:
        opt = torch.optim.Adam([p for p in mod.parameters() if p.requires_grad], lr=3e-3)
        for ep_i in range(250):
            zp = z_traj[:, 0]
            loss = 0.0
            for k in range(1, 6):
                zp = mod(zp, u_zero, dt=dt_syn)
                loss = loss + F.mse_loss(zp, z_traj[:, k])
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Evaluate 1-step error, clean 100-step rollout, and perturbed (off-manifold noise=0.08) 100-step rollout!
    n_te = 64
    th_te = torch.linspace(0, 2 * np.pi, n_te).unsqueeze(1)
    om_te = torch.linspace(-2.2, 2.2, n_te).unsqueeze(1)
    z_te0 = torch.zeros(n_te, 2 * d_syn)
    z_te0[:, 0] = torch.cos(th_te[:, 0])
    z_te0[:, 1] = torch.sin(th_te[:, 0])
    z_te0[:, d_syn + 0] = -om_te[:, 0] * torch.sin(th_te[:, 0])
    z_te0[:, d_syn + 1] = om_te[:, 0] * torch.cos(th_te[:, 0])
    u_te = torch.zeros(n_te, 1)

    # True 100-step rollout
    th_100 = th_te[:, 0] + om_te[:, 0] * (100 * dt_syn)
    q_true_100 = torch.zeros(n_te, d_syn)
    q_true_100[:, 0] = torch.cos(th_100)
    q_true_100[:, 1] = torch.sin(th_100)

    th_1 = th_te[:, 0] + om_te[:, 0] * dt_syn
    z_true_1 = torch.zeros(n_te, 2 * d_syn)
    z_true_1[:, 0] = torch.cos(th_1)
    z_true_1[:, 1] = torch.sin(th_1)
    z_true_1[:, d_syn + 0] = -om_te[:, 0] * torch.sin(th_1)
    z_true_1[:, d_syn + 1] = om_te[:, 0] * torch.cos(th_1)

    # Perturbed start (inject off-manifold normal noise into dims 2..7 + radial)
    torch.manual_seed(7)
    noise = torch.zeros_like(z_te0)
    noise[:, 2:d_syn] = 0.08 * torch.randn(n_te, d_syn - 2)
    noise[:, d_syn + 2:] = 0.08 * torch.randn(n_te, d_syn - 2)
    z_te_noisy = z_te0 + noise

    s1_circle = {}
    with torch.no_grad():
        for name, mod in [("SeparableH", sep_syn), ("RiemannianH", riem_syn), ("RiemTransverseH", rt_syn)]:
            z1 = mod(z_te0, u_te, dt=dt_syn)
            err_1step = float((z1 - z_true_1).pow(2).sum(-1).sqrt().mean().item())

            zc = z_te0.clone()
            zn = z_te_noisy.clone()
            for _ in range(100):
                zc = mod(zc, u_te, dt=dt_syn)
                zn = mod(zn, u_te, dt=dt_syn)
            err_100_clean = float((zc[:, :d_syn] - q_true_100).pow(2).sum(-1).sqrt().mean().item())
            off_100_noisy = float(zn[:, 2:d_syn].pow(2).sum(-1).sqrt().mean().item())
            rad_err_noisy = float((zn[:, :2].norm(dim=-1) - 1.0).abs().mean().item())
            s1_circle[name] = {
                "one_step_rmse": err_1step,
                "clean_100step_pos_rmse": err_100_clean,
                "noisy_100step_off_subspace_norm": off_100_noisy,
                "noisy_100step_radial_dev": rad_err_noisy,
            }
    results["s1_circle_benchmark"] = s1_circle
    return results


if __name__ == "__main__":
    res = verify_theorems()
    out_path = Path(__file__).parent / "theorem_verification.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

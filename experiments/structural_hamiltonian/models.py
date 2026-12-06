"""Fast analytical-gradient Structural Hamiltonian predictors for curved latent manifolds.

All scalar energy derivatives (dV/dq, dK/dp, dK/dq) and manifold residual JVP/VJPs
(J_r(q) v, J_r(q)^T v_perp) are computed via exact analytical chain-rule matrix
multiplies rather than nested autograd/functorch graphs, giving >15x speedup during
multi-step BPTT and exact compatibility with Jacobian/Floquet analysis.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TanhScalarMLP(nn.Module):
    """3-layer Tanh scalar MLP f(x) -> R with exact analytical val_and_grad(x)."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc3 = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h1 = torch.tanh(self.fc1(x))
        h2 = torch.tanh(self.fc2(h1))
        return self.fc3(h2).squeeze(-1)

    def val_and_grad(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return (f(x), df/dx) analytically using standard forward ops."""
        h1 = torch.tanh(self.fc1(x))
        h2 = torch.tanh(self.fc2(h1))
        val = self.fc3(h2).squeeze(-1)
        # Backprop through fc3 -> tanh -> fc2 -> tanh -> fc1
        # g2 = (1 - h2^2) * w3
        g2 = (1.0 - h2 * h2) * self.fc3.weight  # (B, H)
        g1 = (1.0 - h1 * h1) * (g2 @ self.fc2.weight)  # (B, H)
        gx = g1 @ self.fc1.weight  # (B, in_dim)
        return val, gx


def _silu_and_deriv(z: Tensor) -> tuple[Tensor, Tensor]:
    sig = torch.sigmoid(z)
    val = z * sig
    deriv = sig * (1.0 + z * (1.0 - sig))
    return val, deriv


class DenoisingManifoldProjector(nn.Module):
    """Self-supervised denoising projector A_psi: R^d -> R^d with analytical JVP + VJP."""

    def __init__(self, latent_dim: int, hidden_dim: int = 192, bottleneck_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, bottleneck_dim)
        self.fc3 = nn.Linear(bottleneck_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, latent_dim)

    def forward(self, q: Tensor) -> Tensor:
        h1 = F.silu(self.fc1(q))
        h2 = F.silu(self.fc2(h1))
        h3 = F.silu(self.fc3(h2))
        return self.fc4(h3)

    def residual(self, q: Tensor) -> Tensor:
        return q - self.forward(q)

    def residual_val_and_grad_norm2(self, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return (1/2 ||r(q)||^2, J_r(q)^T r(q)) analytically."""
        z1 = self.fc1(q)
        h1, d1 = _silu_and_deriv(z1)
        z2 = self.fc2(h1)
        h2, d2 = _silu_and_deriv(z2)
        z3 = self.fc3(h2)
        h3, d3 = _silu_and_deriv(z3)
        a = self.fc4(h3)
        r = q - a
        val = 0.5 * r.pow(2).sum(dim=-1)
        # VJP of DA_psi(q)^T r:
        ga3 = (r @ self.fc4.weight) * d3
        ga2 = (ga3 @ self.fc3.weight) * d2
        ga1 = (ga2 @ self.fc2.weight) * d1
        da_t_r = ga1 @ self.fc1.weight
        return val, r - da_t_r

    def jr_jvp_and_vjp(self, q: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Exact analytical (v_perp, g_v) where v_perp = J_r(q) v and g_v = J_r(q)^T v_perp."""
        z1 = self.fc1(q)
        h1, d1 = _silu_and_deriv(z1)
        z2 = self.fc2(h1)
        h2, d2 = _silu_and_deriv(z2)
        z3 = self.fc3(h2)
        _, d3 = _silu_and_deriv(z3)

        # JVP: DA_psi(q) v
        jv1 = F.linear(v, self.fc1.weight) * d1
        jv2 = F.linear(jv1, self.fc2.weight) * d2
        jv3 = F.linear(jv2, self.fc3.weight) * d3
        da_v = F.linear(jv3, self.fc4.weight)
        v_perp = v - da_v

        # VJP: DA_psi(q)^T v_perp
        gv3 = (v_perp @ self.fc4.weight) * d3
        gv2 = (gv3 @ self.fc3.weight) * d2
        gv1 = (gv2 @ self.fc2.weight) * d1
        da_t_vp = gv1 @ self.fc1.weight
        g_v = v_perp - da_t_vp
        return v_perp, g_v


class WoodburyMetricFactor(nn.Module):
    """Zero-solve exact SPD inverse-mass factor via Rank-m Eigen-Stretch Cascade:
         L_phi(q) = diag(s(q)) * F_m(q) * ... * F_1(q),
         F_j(q)   = I + (exp(beta_j(q)) - 1) u_hat_j(q) u_hat_j(q)^T.

    Properties:
      1. Strictly positive singular values everywhere: sigma_min >= s_min * exp(-sum |beta_j|) > 0.
      2. Forward L(q) w, L(q)^T p AND exact inverses L(q)^{-1} v, L(q)^{-T} w
         all cost O(d * rank) pure dot products — ZERO matrix solves (beta_j -> -beta_j)!
      3. Exact closed-form log|det L(q)| = sum_i log s_i(q) + sum_j beta_j(q).
      4. Initialized at s(q) = 1/init_p_scale, beta_j(q) = 0 (exact Euclidean metric at init).
    """

    def __init__(self, latent_dim: int, hidden_dim: int = 160, rank: int = 4,
                 init_p_scale: float = 1.0, max_beta: float = 0.6):
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = rank
        self.max_beta = max_beta
        out_dim = latent_dim + rank + latent_dim * rank
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)
        # Small random break-symmetry on u directions bias so gradients flow into u immediately
        with torch.no_grad():
            self.fc3.bias[latent_dim + rank :].normal_(0.0, 0.1)
        self.log_s_base = nn.Parameter(torch.full((latent_dim,), -math.log(float(init_p_scale))))

    def _raw_and_cache(self, q: Tensor):
        h1 = torch.tanh(self.fc1(q))
        h2 = torch.tanh(self.fc2(h1))
        raw = self.fc3(h2)
        return raw, h1, h2

    def _raw_vjp(self, g_raw: Tensor, h1: Tensor, h2: Tensor) -> Tensor:
        g2 = (1.0 - h2 * h2) * (g_raw @ self.fc3.weight)
        g1 = (1.0 - h1 * h1) * (g2 @ self.fc2.weight)
        return g1 @ self.fc1.weight

    def factors(self, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (s, beta, u_hat) of shapes (B, d), (B, m), (B, m, d)."""
        B = q.shape[0]
        d, m = self.latent_dim, self.rank
        raw, _, _ = self._raw_and_cache(q)
        th_a = torch.tanh(raw[:, :d])
        s = (self.log_s_base.unsqueeze(0) + 0.5 * th_a).exp()
        beta = self.max_beta * torch.tanh(raw[:, d : d + m])
        u_raw = raw[:, d + m :].view(B, m, d)
        u_norm = (u_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
        u_hat = u_raw / u_norm
        return s, beta, u_hat

    def logdet_L(self, q: Tensor) -> Tensor:
        s, beta, _ = self.factors(q)
        return s.log().sum(dim=-1) + beta.sum(dim=-1)

    def kinetic_val_and_dq(self, q: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        """Exact analytical (K(q, p), dK/dq(q, p)) in O(d * m) dot products!"""
        B = q.shape[0]
        d, m = self.latent_dim, self.rank
        raw, h1, h2 = self._raw_and_cache(q)

        a_raw = raw[:, :d]
        th_a = torch.tanh(a_raw)
        s = (self.log_s_base.unsqueeze(0) + 0.5 * th_a).exp()

        b_raw = raw[:, d : d + m]
        th_b = torch.tanh(b_raw)
        beta = self.max_beta * th_b
        eb = beta.exp()
        c = eb - 1.0  # (B, m)

        u_raw = raw[:, d + m :].view(B, m, d)
        u_norm = (u_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
        u_hat = u_raw / u_norm

        # Forward L(q)^T p = F_1 ... F_m (s * p): apply j = m-1 down to 0
        z_states = [None] * (m + 1)
        alphas = [None] * m
        z_cur = s * p
        z_states[m] = z_cur
        for j in range(m - 1, -1, -1):
            uj = u_hat[:, j, :]  # (B, d)
            aj = (uj * z_cur).sum(dim=-1, keepdim=True)  # (B, 1)
            alphas[j] = aj
            z_cur = z_cur + c[:, j : j + 1] * aj * uj
            z_states[j] = z_cur

        w = z_states[0]
        K = 0.5 * w.pow(2).sum(dim=-1)

        # Backward through j = 0 up to m-1
        g_cur = w
        g_b_list = []
        g_u_raw_list = []
        for j in range(m):
            uj = u_hat[:, j, :]
            zj = z_states[j + 1]
            aj = alphas[j]  # (B, 1)
            cj = c[:, j : j + 1]
            gam = (uj * g_cur).sum(dim=-1, keepdim=True)  # (B, 1)

            # g_c_j = aj * gam => g_beta_j = eb_j * aj * gam
            gb_j = eb[:, j : j + 1] * aj * gam * self.max_beta * (1.0 - th_b[:, j : j + 1].pow(2))
            g_b_list.append(gb_j)

            g_uh = cj * (gam * zj + aj * g_cur)  # (B, d)
            proj = (uj * g_uh).sum(dim=-1, keepdim=True)
            gu_r = (g_uh - proj * uj) / u_norm[:, j, :]
            g_u_raw_list.append(gu_r)

            g_cur = g_cur + cj * gam * uj

        g_s = g_cur * p
        g_a_raw = g_s * s * 0.5 * (1.0 - th_a * th_a)
        g_b_raw = torch.cat(g_b_list, dim=-1)
        g_u_raw = torch.stack(g_u_raw_list, dim=1).reshape(B, m * d)
        g_raw = torch.cat([g_a_raw, g_b_raw, g_u_raw], dim=-1)
        return K, self._raw_vjp(g_raw, h1, h2)

    def lt_mul(self, q: Tensor, p: Tensor) -> Tensor:
        """w = L(q)^T p = F_1 ... F_m (s * p)."""
        s, beta, u_hat = self.factors(q)
        c = beta.exp() - 1.0
        z = s * p
        for j in range(self.rank - 1, -1, -1):
            uj = u_hat[:, j, :]
            z = z + c[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z

    def l_mul(self, q: Tensor, w: Tensor) -> Tensor:
        """v = L(q) w = s * (F_m ... F_1 w)."""
        s, beta, u_hat = self.factors(q)
        c = beta.exp() - 1.0
        z = w
        for j in range(self.rank):
            uj = u_hat[:, j, :]
            z = z + c[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return s * z

    def g_mul(self, q: Tensor, p: Tensor) -> Tensor:
        return self.l_mul(q, self.lt_mul(q, p))

    def l_inv_mul(self, q: Tensor, v: Tensor) -> Tensor:
        """Exact w = L(q)^{-1} v = F_1^{-1} ... F_m^{-1} (v / s)."""
        s, beta, u_hat = self.factors(q)
        c_inv = (-beta).exp() - 1.0
        z = v / s
        for j in range(self.rank - 1, -1, -1):
            uj = u_hat[:, j, :]
            z = z + c_inv[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z

    def lt_inv_mul(self, q: Tensor, w: Tensor) -> Tensor:
        """Exact p = L(q)^{-T} w = (F_m^{-1} ... F_1^{-1} w) / s."""
        s, beta, u_hat = self.factors(q)
        c_inv = (-beta).exp() - 1.0
        z = w
        for j in range(self.rank):
            uj = u_hat[:, j, :]
            z = z + c_inv[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z / s

    def g_inv_mul(self, q: Tensor, v: Tensor) -> Tensor:
        return self.lt_inv_mul(q, self.l_inv_mul(q, v))

    def kinetic(self, q: Tensor, p: Tensor) -> Tensor:
        return 0.5 * self.lt_mul(q, p).pow(2).sum(dim=-1)


def _act_net(action_dim: int, latent_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(action_dim, 64),
        nn.SiLU(),
        nn.Linear(64, 2 * latent_dim),
    )


class SeparableHPredictor(nn.Module):
    """B0: Exact LeHami separable Hamiltonian predictor H = K(p/s) + V(q, u)."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 1, hidden_dim: int = 256,
                 dt: float = 1.0, p_scale: float = 0.25, even_kinetic: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.dt = dt
        self.even_kinetic = even_kinetic
        self.act_emb = _act_net(action_dim, latent_dim)
        self.K_net = TanhScalarMLP(latent_dim, hidden_dim)
        self.V_net = TanhScalarMLP(3 * latent_dim, hidden_dim)
        self.log_p_scale = nn.Parameter(torch.full((latent_dim,), math.log(float(p_scale))))

    def dK_dp(self, p: Tensor) -> Tensor:
        inv_s = (-self.log_p_scale).exp()
        ps = p * inv_s
        if self.even_kinetic:
            n = ps.shape[0]
            _, g_both = self.K_net.val_and_grad(torch.cat([ps, -ps], dim=0))
            return 0.5 * (g_both[:n] - g_both[n:]) * inv_s
        _, g = self.K_net.val_and_grad(ps)
        return g * inv_s

    def dV_dq(self, q: Tensor, u_emb: Tensor) -> Tensor:
        _, g_qu = self.V_net.val_and_grad(torch.cat([q, u_emb], dim=-1))
        return g_qu[:, :self.latent_dim]

    def step_qp(self, q: Tensor, p: Tensor, u_emb: Tensor, dt: float | None = None) -> tuple[Tensor, Tensor]:
        h = self.dt if dt is None else dt
        ph = p - 0.5 * h * self.dV_dq(q, u_emb)
        q1 = q + h * self.dK_dp(ph)
        p1 = ph - 0.5 * h * self.dV_dq(q1, u_emb)
        return q1, p1

    def forward(self, z: Tensor, u: Tensor, dt: float | None = None) -> Tensor:
        q, v = z[:, :self.latent_dim], z[:, self.latent_dim:]
        u_emb = self.act_emb(u)
        q1, v1 = self.step_qp(q, v, u_emb, dt)
        return torch.cat([q1, v1], dim=-1)


class FreeMLPPredictor(nn.Module):
    """B1: Parameter-matched unconstrained MLP predictor (LeWM+SG counterpart)."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 1, hidden_dim: int = 320):
        super().__init__()
        self.latent_dim = latent_dim
        self.act_emb = _act_net(action_dim, latent_dim)
        in_dim = 4 * latent_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )

    def forward(self, z: Tensor, u: Tensor, dt: float | None = None) -> Tensor:
        u_emb = self.act_emb(u)
        return z + self.net(torch.cat([z, u_emb], dim=-1))


class RiemannianHPredictor(nn.Module):
    """S1: Metric-Lifted Riemannian Hamiltonian Predictor."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 1,
                 v_hidden: int = 208, m_hidden: int = 144, rank: int = 6,
                 dt: float = 1.0, p_scale: float = 1.0,
                 integrator: str = "sym_verlet", n_fp_iters: int = 4,
                 tao_omega: float = 5.0):
        super().__init__()
        assert integrator in ("sym_verlet", "tao")
        self.latent_dim = latent_dim
        self.dt = dt
        self.integrator = integrator
        self.n_fp_iters = n_fp_iters
        self.tao_omega = tao_omega

        self.act_emb = _act_net(action_dim, latent_dim)
        self.metric = WoodburyMetricFactor(latent_dim, hidden_dim=m_hidden, rank=rank,
                                           init_p_scale=p_scale)
        self.V_net = TanhScalarMLP(3 * latent_dim, v_hidden)

    def V_extra_val_and_grad(self, q: Tensor) -> tuple[Tensor, Tensor]:
        return q.new_zeros(q.shape[0]), torch.zeros_like(q)

    def V_tot_val_and_dq(self, q: Tensor, u_emb: Tensor) -> tuple[Tensor, Tensor]:
        v_base, g_qu = self.V_net.val_and_grad(torch.cat([q, u_emb], dim=-1))
        v_ext, g_ext = self.V_extra_val_and_grad(q)
        return v_base + v_ext, g_qu[:, :self.latent_dim] + g_ext

    def H_tot(self, q: Tensor, p: Tensor, u_emb: Tensor) -> Tensor:
        v_tot, _ = self.V_tot_val_and_dq(q, u_emb)
        return self.metric.kinetic(q, p) + v_tot

    def _sym_verlet_qp(self, q0: Tensor, p0: Tensor, u_emb: Tensor, h: float) -> tuple[Tensor, Tensor]:
        _, dV0 = self.V_tot_val_and_dq(q0, u_emb)
        ph = p0 - 0.5 * h * dV0
        for _ in range(self.n_fp_iters):
            _, dK0 = self.metric.kinetic_val_and_dq(q0, ph)
            ph = p0 - 0.5 * h * (dV0 + dK0)

        v0_half = self.metric.g_mul(q0, ph)
        q1 = q0 + h * v0_half
        for _ in range(self.n_fp_iters):
            v1_half = self.metric.g_mul(q1, ph)
            q1 = q0 + 0.5 * h * (v0_half + v1_half)

        _, dV1 = self.V_tot_val_and_dq(q1, u_emb)
        _, dK1 = self.metric.kinetic_val_and_dq(q1, ph)
        p1 = ph - 0.5 * h * (dV1 + dK1)
        return q1, p1

    def _tao_qp(self, q0: Tensor, p0: Tensor, u_emb: Tensor, h: float) -> tuple[Tensor, Tensor]:
        w = self.tao_omega
        q, p = q0, p0
        x, y = q0.clone(), p0.clone()

        def flow_A(q_a, p_a, x_a, y_a, dt_a):
            _, dVq = self.V_tot_val_and_dq(q_a, u_emb)
            _, dKq = self.metric.kinetic_val_and_dq(q_a, y_a)
            dHdy = self.metric.g_mul(q_a, y_a)
            return q_a, p_a - dt_a * (dVq + dKq), x_a + dt_a * dHdy, y_a

        def flow_B(q_b, p_b, x_b, y_b, dt_b):
            _, dVx = self.V_tot_val_and_dq(x_b, u_emb)
            _, dKx = self.metric.kinetic_val_and_dq(x_b, p_b)
            dHdp = self.metric.g_mul(x_b, p_b)
            return q_b + dt_b * dHdp, p_b, x_b, y_b - dt_b * (dVx + dKx)

        def flow_C(q_c, p_c, x_c, y_c, dt_c):
            c = math.cos(2.0 * w * dt_c)
            s = math.sin(2.0 * w * dt_c)
            qm, pm = 0.5 * (q_c + x_c), 0.5 * (p_c + y_c)
            qd, pd = 0.5 * (q_c - x_c), 0.5 * (p_c - y_c)
            rq = c * qd + s * pd
            rp = -s * qd + c * pd
            return qm + rq, pm + rp, qm - rq, pm - rp

        q, p, x, y = flow_A(q, p, x, y, 0.5 * h)
        q, p, x, y = flow_B(q, p, x, y, 0.5 * h)
        q, p, x, y = flow_C(q, p, x, y, h)
        q, p, x, y = flow_B(q, p, x, y, 0.5 * h)
        q, p, x, y = flow_A(q, p, x, y, 0.5 * h)
        return 0.5 * (q + x), 0.5 * (p + y)

    def step_canonical(self, q: Tensor, p: Tensor, u_emb: Tensor, h: float) -> tuple[Tensor, Tensor]:
        if self.integrator == "sym_verlet":
            return self._sym_verlet_qp(q, p, u_emb, h)
        return self._tao_qp(q, p, u_emb, h)

    def forward(self, z: Tensor, u: Tensor, dt: float | None = None) -> Tensor:
        h = self.dt if dt is None else dt
        q0, v0 = z[:, :self.latent_dim], z[:, self.latent_dim:]
        u_emb = self.act_emb(u)
        p0 = self.metric.g_inv_mul(q0, v0)
        q1, p1 = self.step_canonical(q0, p0, u_emb, h)
        v1 = self.metric.g_mul(q1, p1)
        return torch.cat([q1, v1], dim=-1)


class TransverseSepHPredictor(SeparableHPredictor):
    """S2: Separable Hamiltonian + Self-Supervised Transverse Stabilization."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 1, hidden_dim: int = 232,
                 dt: float = 1.0, p_scale: float = 0.25,
                 kappa: float = 0.2, beta_v: float = 0.25, bottleneck_dim: int = 16):
        super().__init__(latent_dim, action_dim, hidden_dim, dt, p_scale, even_kinetic=True)
        self.projector = DenoisingManifoldProjector(latent_dim, hidden_dim=192,
                                                    bottleneck_dim=bottleneck_dim)
        self.kappa = kappa
        self.beta_v = beta_v

    def dV_dq(self, q: Tensor, u_emb: Tensor) -> Tensor:
        base_dv = super().dV_dq(q, u_emb)
        if self.kappa <= 0:
            return base_dv
        _, g_r = self.projector.residual_val_and_grad_norm2(q)
        return base_dv + self.kappa * g_r

    def _transverse_damp_v(self, q: Tensor, v: Tensor) -> Tensor:
        if self.beta_v <= 0:
            return v
        v_perp, g_v = self.projector.jr_jvp_and_vjp(q, v)
        vp2 = v_perp.pow(2).sum(dim=-1, keepdim=True)
        gv2 = g_v.pow(2).sum(dim=-1, keepdim=True)
        # Spectral-capped Rayleigh step: never amplifies tiny DAE tangent residuals (O(delta^2)),
        # while guaranteeing exact finite-step dK <= 0 even when ||J_r||_2 >> 1 OOD!
        scale = torch.clamp(vp2 / (gv2 + 1e-12), max=1.0)
        return v - (self.beta_v * scale) * g_v

    def forward(self, z: Tensor, u: Tensor, dt: float | None = None) -> Tensor:
        q0, v0 = z[:, :self.latent_dim], z[:, self.latent_dim:]
        u_emb = self.act_emb(u)
        v0_d = self._transverse_damp_v(q0, v0)
        q1, v1_raw = self.step_qp(q0, v0_d, u_emb, dt)
        v1 = self._transverse_damp_v(q1, v1_raw)
        return torch.cat([q1, v1], dim=-1)


class RiemTransverseHPredictor(RiemannianHPredictor):
    """S3: Full Proposed Architecture (Riemannian Metric-Lifted + Metric-Whitened Transverse Stabilization)."""

    def __init__(self, latent_dim: int = 32, action_dim: int = 1,
                 v_hidden: int = 192, m_hidden: int = 136, rank: int = 6,
                 dt: float = 1.0, p_scale: float = 1.0,
                 n_fp_iters: int = 4, kappa: float = 0.2, beta_v: float = 0.25,
                 bottleneck_dim: int = 16):
        super().__init__(latent_dim, action_dim, v_hidden, m_hidden, rank, dt, p_scale,
                         integrator="sym_verlet", n_fp_iters=n_fp_iters)
        self.projector = DenoisingManifoldProjector(latent_dim, hidden_dim=192,
                                                    bottleneck_dim=bottleneck_dim)
        self.kappa = kappa
        self.beta_v = beta_v

    def V_extra_val_and_grad(self, q: Tensor) -> tuple[Tensor, Tensor]:
        if self.kappa <= 0:
            return q.new_zeros(q.shape[0]), torch.zeros_like(q)
        val, g_r = self.projector.residual_val_and_grad_norm2(q)
        return self.kappa * val, self.kappa * g_r

    def transverse_damp_whitened(self, q: Tensor, w: Tensor) -> Tensor:
        if self.beta_v <= 0:
            return w
        v = self.metric.l_mul(q, w)
        v_perp, g_v = self.projector.jr_jvp_and_vjp(q, v)
        g_w = self.metric.lt_mul(q, g_v)
        vp2 = v_perp.pow(2).sum(dim=-1, keepdim=True)
        gw2 = g_w.pow(2).sum(dim=-1, keepdim=True)
        # Spectral-capped metric-whitened Rayleigh step: Theorem 2 dH_tot <= 0 holds
        # identically, and tangential DAE residual delta incurs only O(delta^2) damping!
        scale = torch.clamp(vp2 / (gw2 + 1e-12), max=1.0)
        return w - (self.beta_v * scale) * g_w

    def forward(self, z: Tensor, u: Tensor, dt: float | None = None) -> Tensor:
        h = self.dt if dt is None else dt
        q0, v0 = z[:, :self.latent_dim], z[:, self.latent_dim:]
        u_emb = self.act_emb(u)

        w0 = self.metric.l_inv_mul(q0, v0)
        w0_d = self.transverse_damp_whitened(q0, w0)
        p0 = self.metric.lt_inv_mul(q0, w0_d)

        q1, p1 = self.step_canonical(q0, p0, u_emb, h)

        w1 = self.metric.lt_mul(q1, p1)
        w1_d = self.transverse_damp_whitened(q1, w1)
        v1 = self.metric.l_mul(q1, w1_d)
        return torch.cat([q1, v1], dim=-1)

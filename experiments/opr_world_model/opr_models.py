"""Orthogonal Port-Riemannian World Model (OPR-WM) core modules.

Unifies conservative curved-manifold Hamiltonian dynamics and multi-regime / anisotropic
physical dissipation in high-dimensional visual latent spaces (q_dim >> intrinsic DOF)
without physical state or damping supervision:

  1. Zero-solve Rank-m Eigen-Stretch Riemannian inverse-mass factor L_phi(q),
     G_phi(q) = L_phi(q) L_phi(q)^T > 0, giving exact O(d*m) Legendre transforms
     p = G(q)^{-1} v, whitened velocity w = L(q)^{-1} v, K(q,p) = 1/2 ||w||^2.
  2. Deadzone-gated self-supervised Transverse Stabilization Port P_perp:
     C^1 tubular deadzone potential V_perp(q) = kappa/2 * max(0, ||r_psi(q)|| - tau_r)^2
     and tube-gated spectral-capped Rayleigh half-steps. Bitwise transparent inside
     the clean manifold tube (||r_psi|| <= tau_r and ||v_perp|| <= tau_v, avoiding
     ||v|| -> 0 turning-point singularities), preventing residual DAE damping from
     contaminating conservative or weak-damping rollouts.
  3. Orthogonal Physical Dissipation Port P_phys in whitened velocity space:
     - Mode 'scalar_exp': w^+ = exp(-h/2 * gamma_phys) w, coupled with scale-invariant
       Riemannian History Energy-Balance estimation gamma_hat_Riem >= 0.
     - Mode 'cayley_lowrank': w^+ = w - 2*alpha * B (I_r + alpha B^T B)^{-1} B^T w
       (alpha = h/4), exact unconditionally contractive rank-r dissipation satisfying
       1/2 ||w^+||^2 - 1/2 ||w||^2 = -(h/2) ||(I_r + h/4 B^T B)^{-1} B^T w||^2 <= 0
       while leaving the (d-r)-dimensional frictionless nullspace ker(B^T) conservative.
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
        h1 = torch.tanh(self.fc1(x))
        h2 = torch.tanh(self.fc2(h1))
        val = self.fc3(h2).squeeze(-1)
        g2 = (1.0 - h2 * h2) * self.fc3.weight
        g1 = (1.0 - h1 * h1) * (g2 @ self.fc2.weight)
        gx = g1 @ self.fc1.weight
        return val, gx


def _silu_and_deriv(z: Tensor) -> tuple[Tensor, Tensor]:
    sig = torch.sigmoid(z)
    val = z * sig
    deriv = sig * (1.0 + z * (1.0 - sig))
    return val, deriv


class DenoisingManifoldProjector(nn.Module):
    """Self-supervised tangent-consistent denoising projector A_psi: R^d -> R^d."""

    def __init__(self, latent_dim: int, hidden_dim: int = 192, bottleneck_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, bottleneck_dim)
        self.fc3 = nn.Linear(bottleneck_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, latent_dim)
        self.register_buffer("tau_r", torch.tensor(0.0))
        self.register_buffer("tau_v", torch.tensor(0.0))

    def forward(self, q: Tensor) -> Tensor:
        h1 = F.silu(self.fc1(q))
        h2 = F.silu(self.fc2(h1))
        h3 = F.silu(self.fc3(h2))
        return self.fc4(h3)

    def residual(self, q: Tensor) -> Tensor:
        return q - self.forward(q)

    def residual_and_jr_t_r(self, q: Tensor) -> tuple[Tensor, Tensor]:
        """Return (r(q), J_r(q)^T r(q)) analytically."""
        z1 = self.fc1(q)
        h1, d1 = _silu_and_deriv(z1)
        z2 = self.fc2(h1)
        h2, d2 = _silu_and_deriv(z2)
        z3 = self.fc3(h2)
        h3, d3 = _silu_and_deriv(z3)
        a = self.fc4(h3)
        r = q - a
        ga3 = (r @ self.fc4.weight) * d3
        ga2 = (ga3 @ self.fc3.weight) * d2
        ga1 = (ga2 @ self.fc2.weight) * d1
        da_t_r = ga1 @ self.fc1.weight
        return r, r - da_t_r

    def deadzone_potential_and_grad(self, q: Tensor, kappa: float) -> tuple[Tensor, Tensor]:
        """C^1-smooth deadzone normal potential:
             V_perp(q) = (kappa / 2) * max(0, ||r(q)||_2 - tau_r)^2.
        Bitwise zero value and gradient whenever ||r(q)||_2 <= tau_r.
        """
        if kappa <= 0.0:
            return q.new_zeros(q.shape[0]), torch.zeros_like(q)
        r, jr_t_r = self.residual_and_jr_t_r(q)
        r_norm2 = r.pow(2).sum(dim=-1)
        tau_r = float(self.tau_r.item())
        if tau_r <= 0.0:
            return 0.5 * kappa * r_norm2, kappa * jr_t_r
        r_norm = (r_norm2 + 1e-20).sqrt()
        excess = F.relu(r_norm - tau_r)
        val = 0.5 * kappa * excess.pow(2)
        coeff = torch.where(r_norm > tau_r, kappa * (excess / r_norm), torch.zeros_like(r_norm))
        return val, coeff.unsqueeze(-1) * jr_t_r

    def jr_jvp_and_vjp(self, q: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (r_norm, v_perp, g_v) where v_perp = J_r(q) v and g_v = J_r(q)^T v_perp."""
        z1 = self.fc1(q)
        h1, d1 = _silu_and_deriv(z1)
        z2 = self.fc2(h1)
        h2, d2 = _silu_and_deriv(z2)
        z3 = self.fc3(h2)
        h3, d3 = _silu_and_deriv(z3)
        r = q - self.fc4(h3)
        r_norm = (r.pow(2).sum(dim=-1, keepdim=True) + 1e-20).sqrt()

        jv1 = F.linear(v, self.fc1.weight) * d1
        jv2 = F.linear(jv1, self.fc2.weight) * d2
        jv3 = F.linear(jv2, self.fc3.weight) * d3
        da_v = F.linear(jv3, self.fc4.weight)
        v_perp = v - da_v

        gv3 = (v_perp @ self.fc4.weight) * d3
        gv2 = (gv3 @ self.fc3.weight) * d2
        gv1 = (gv2 @ self.fc2.weight) * d1
        da_t_vp = gv1 @ self.fc1.weight
        g_v = v_perp - da_t_vp
        return r_norm, v_perp, g_v

    @torch.no_grad()
    def calibrate_deadzone(self, q_clean: Tensor, v_clean: Tensor,
                           r_quantile: float = 0.98, v_quantile: float = 0.98,
                           safety_mult: float = 1.25) -> dict[str, float]:
        """Calibrate (tau_r, tau_v) strictly on clean training encodings (zero labels).

        Uses absolute off-manifold normal speed ||v_perp|| = ||(I - DA(q)) v||_2 rather
        than the singular ratio ||v_perp|| / ||v||, guaranteeing that zero-velocity
        turning points (v -> 0 => ||v_perp|| -> 0 <= tau_v) remain strictly inside the
        deadzone with bitwise zero gate activation.
        """
        r_norm, v_perp, _ = self.jr_jvp_and_vjp(q_clean, v_clean)
        rn = r_norm.squeeze(-1)
        vp_abs = v_perp.norm(dim=-1)
        tr = float(torch.quantile(rn, r_quantile).item()) * safety_mult
        tv = float(torch.quantile(vp_abs, v_quantile).item()) * safety_mult
        self.tau_r.fill_(tr)
        self.tau_v.fill_(tv)
        return {"tau_r": tr, "tau_v": tv}

    def deadzone_gate(
        self,
        r_norm: Tensor,
        v_perp: Tensor,
        tau_r: float | None = None,
        tau_v: float | None = None,
        v_full: Tensor | None = None,
        tau_v_rel: float = 0.0,
    ) -> Tensor:
        """Compute C^1 tubular deadzone gate in [0, 1) from spatial residual & normal speed.

        Bitwise 0 whenever ||r(q)|| <= tau_r and ||v_perp|| <= tau_v + tau_v_rel * ||v||
        (including turning points v -> 0).
        """
        tr = float(self.tau_r.item()) if tau_r is None else float(tau_r)
        tv = float(self.tau_v.item()) if tau_v is None else float(tau_v)
        tv_rel = float(tau_v_rel)
        if tr <= 0.0 and tv <= 0.0 and tv_rel <= 0.0:
            return torch.ones_like(r_norm)
        if tr > 0.0:
            ex_r = F.relu(r_norm - tr)
            gate_r = ex_r.pow(2) / (ex_r.pow(2) + (tr + 1e-12) ** 2)
        else:
            gate_r = torch.zeros_like(r_norm)
        if tv > 0.0 or (tv_rel > 0.0 and v_full is not None):
            vp_norm = (v_perp.pow(2).sum(dim=-1, keepdim=True) + 1e-20).sqrt()
            if tv_rel > 0.0 and v_full is not None:
                v_norm = (v_full.pow(2).sum(dim=-1, keepdim=True) + 1e-20).sqrt()
                tv_eff = tv + tv_rel * v_norm
            else:
                tv_eff = tv
            ex_v = F.relu(vp_norm - tv_eff)
            gate_v = ex_v.pow(2) / (ex_v.pow(2) + (tv_eff + 1e-12) ** 2)
        else:
            gate_v = torch.zeros_like(r_norm)
        return torch.maximum(gate_r, gate_v)


class WoodburyMetricFactor(nn.Module):
    """Zero-solve exact SPD inverse-mass factor via Rank-m Eigen-Stretch Cascade:
         L_phi(q) = diag(s(q)) * F_m(q) * ... * F_1(q),
         F_j(q)   = I + (exp(beta_j(q)) - 1) u_hat_j(q) u_hat_j(q)^T.
    """

    def __init__(self, latent_dim: int, hidden_dim: int = 144, rank: int = 6,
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

    def cached_state(self, q: Tensor) -> dict[str, Tensor]:
        """Compute MLP factors at q ONCE so all operators at q reuse them with 1 autograd graph."""
        B = q.shape[0]
        d, m = self.latent_dim, self.rank
        raw, h1, h2 = self._raw_and_cache(q)
        th_a = torch.tanh(raw[:, :d])
        s = (self.log_s_base.unsqueeze(0) + 0.5 * th_a).exp()
        th_b = torch.tanh(raw[:, d : d + m])
        beta = self.max_beta * th_b
        eb = beta.exp()
        c = eb - 1.0
        c_inv = (-beta).exp() - 1.0
        u_raw = raw[:, d + m :].view(B, m, d)
        u_norm = (u_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
        u_hat = u_raw / u_norm
        return {
            "h1": h1, "h2": h2, "th_a": th_a, "s": s,
            "th_b": th_b, "eb": eb, "c": c, "c_inv": c_inv,
            "u_norm": u_norm, "u_hat": u_hat,
        }

    def lt_mul_cached(self, st: dict[str, Tensor], p: Tensor) -> Tensor:
        s, c, u_hat = st["s"], st["c"], st["u_hat"]
        z = s * p
        for j in range(self.rank - 1, -1, -1):
            uj = u_hat[:, j, :]
            z = z + c[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z

    def l_mul_cached(self, st: dict[str, Tensor], w: Tensor) -> Tensor:
        s, c, u_hat = st["s"], st["c"], st["u_hat"]
        z = w
        for j in range(self.rank):
            uj = u_hat[:, j, :]
            z = z + c[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return s * z

    def g_mul_cached(self, st: dict[str, Tensor], p: Tensor) -> Tensor:
        return self.l_mul_cached(st, self.lt_mul_cached(st, p))

    def l_inv_mul_cached(self, st: dict[str, Tensor], v: Tensor) -> Tensor:
        s, c_inv, u_hat = st["s"], st["c_inv"], st["u_hat"]
        z = v / s
        for j in range(self.rank - 1, -1, -1):
            uj = u_hat[:, j, :]
            z = z + c_inv[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z

    def lt_inv_mul_cached(self, st: dict[str, Tensor], w: Tensor) -> Tensor:
        s, c_inv, u_hat = st["s"], st["c_inv"], st["u_hat"]
        z = w
        for j in range(self.rank):
            uj = u_hat[:, j, :]
            z = z + c_inv[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z / s

    def kinetic_val_and_dq_cached(self, st: dict[str, Tensor], p: Tensor) -> tuple[Tensor, Tensor]:
        B = p.shape[0]
        d, m = self.latent_dim, self.rank
        s, th_a, th_b = st["s"], st["th_a"], st["th_b"]
        eb, c, u_norm, u_hat = st["eb"], st["c"], st["u_norm"], st["u_hat"]

        z_states = [None] * (m + 1)
        alphas = [None] * m
        z_cur = s * p
        z_states[m] = z_cur
        for j in range(m - 1, -1, -1):
            uj = u_hat[:, j, :]
            aj = (uj * z_cur).sum(dim=-1, keepdim=True)
            alphas[j] = aj
            z_cur = z_cur + c[:, j : j + 1] * aj * uj
            z_states[j] = z_cur

        w = z_states[0]
        K = 0.5 * w.pow(2).sum(dim=-1)

        g_cur = w
        g_b_list = []
        g_u_raw_list = []
        for j in range(m):
            uj = u_hat[:, j, :]
            zj = z_states[j + 1]
            aj = alphas[j]
            cj = c[:, j : j + 1]
            gam = (uj * g_cur).sum(dim=-1, keepdim=True)
            gb_j = eb[:, j : j + 1] * aj * gam * self.max_beta * (1.0 - th_b[:, j : j + 1].pow(2))
            g_b_list.append(gb_j)
            g_uh = cj * (gam * zj + aj * g_cur)
            proj = (uj * g_uh).sum(dim=-1, keepdim=True)
            gu_r = (g_uh - proj * uj) / u_norm[:, j, :]
            g_u_raw_list.append(gu_r)
            g_cur = g_cur + cj * gam * uj

        g_s = g_cur * p
        g_a_raw = g_s * s * 0.5 * (1.0 - th_a * th_a)
        g_b_raw = torch.cat(g_b_list, dim=-1)
        g_u_raw = torch.stack(g_u_raw_list, dim=1).reshape(B, m * d)
        g_raw = torch.cat([g_a_raw, g_b_raw, g_u_raw], dim=-1)
        return K, self._raw_vjp(g_raw, st["h1"], st["h2"])

    def factors(self, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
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
        c = eb - 1.0

        u_raw = raw[:, d + m :].view(B, m, d)
        u_norm = (u_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
        u_hat = u_raw / u_norm

        z_states = [None] * (m + 1)
        alphas = [None] * m
        z_cur = s * p
        z_states[m] = z_cur
        for j in range(m - 1, -1, -1):
            uj = u_hat[:, j, :]
            aj = (uj * z_cur).sum(dim=-1, keepdim=True)
            alphas[j] = aj
            z_cur = z_cur + c[:, j : j + 1] * aj * uj
            z_states[j] = z_cur

        w = z_states[0]
        K = 0.5 * w.pow(2).sum(dim=-1)

        g_cur = w
        g_b_list = []
        g_u_raw_list = []
        for j in range(m):
            uj = u_hat[:, j, :]
            zj = z_states[j + 1]
            aj = alphas[j]
            cj = c[:, j : j + 1]
            gam = (uj * g_cur).sum(dim=-1, keepdim=True)

            gb_j = eb[:, j : j + 1] * aj * gam * self.max_beta * (1.0 - th_b[:, j : j + 1].pow(2))
            g_b_list.append(gb_j)

            g_uh = cj * (gam * zj + aj * g_cur)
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
        s, beta, u_hat = self.factors(q)
        c = beta.exp() - 1.0
        z = s * p
        for j in range(self.rank - 1, -1, -1):
            uj = u_hat[:, j, :]
            z = z + c[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z

    def l_mul(self, q: Tensor, w: Tensor) -> Tensor:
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
        s, beta, u_hat = self.factors(q)
        c_inv = (-beta).exp() - 1.0
        z = v / s
        for j in range(self.rank - 1, -1, -1):
            uj = u_hat[:, j, :]
            z = z + c_inv[:, j : j + 1] * (uj * z).sum(dim=-1, keepdim=True) * uj
        return z

    def lt_inv_mul(self, q: Tensor, w: Tensor) -> Tensor:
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


class LowRankCayleyPort(nn.Module):
    """Exact unconditionally contractive rank-r anisotropic Rayleigh port in whitened space:
         w^+ = (I_d + alpha B B^T)^{-1} (I_d - alpha B B^T) w
             = w - 2*alpha * B (I_r + alpha B^T B)^{-1} B^T w,   alpha = h / 4.

    Exact finite-step energy identity:
         1/2 ||w^+||^2 - 1/2 ||w||^2 = -(h / 2) ||(I_r + h/4 B^T B)^{-1} B^T w||^2 <= 0.
    """

    def __init__(
        self,
        latent_dim: int,
        context_dim: int = 1,
        rank: int = 1,
        hidden_dim: int = 96,
        unit_direction_only: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.rank = rank
        self.unit_direction_only = bool(unit_direction_only)
        in_dim = latent_dim if self.unit_direction_only else (latent_dim + context_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim * rank),
        )
        if self.unit_direction_only:
            nn.init.normal_(self.net[-1].weight, std=0.1)
            nn.init.normal_(self.net[-1].bias, std=0.1)
        else:
            nn.init.normal_(self.net[-1].weight, std=0.02)
            nn.init.zeros_(self.net[-1].bias)

    def direction_B_hat(self, q: Tensor) -> Tensor:
        """Context-free unit direction field B_hat(q) of shape (B, d, r) with unit-norm columns (M5)."""
        assert self.unit_direction_only, "direction_B_hat requires unit_direction_only=True"
        B_raw = self.net(q).view(q.shape[0], self.latent_dim, self.rank)
        col_norm = (B_raw.pow(2).sum(dim=1, keepdim=True) + 1e-16).sqrt()
        return B_raw / col_norm

    def factor_B(self, q: Tensor, context: Tensor) -> Tensor:
        """Return B(q, c) of shape (B, d, r), gated by sqrt(max(context[:,0], 0)) when context_dim>=1."""
        amp = context[:, :1].clamp_min(0.0).sqrt().unsqueeze(-1)  # (B, 1, 1)
        if self.unit_direction_only:
            return amp * self.direction_B_hat(q)
        B_raw = self.net(torch.cat([q, context], dim=-1)).view(q.shape[0], self.latent_dim, self.rank)
        return amp * B_raw

    def half_step(self, q: Tensor, w: Tensor, h: Tensor | float, context: Tensor) -> tuple[Tensor, Tensor]:
        """Apply half-step of duration h/2 (so alpha = h/4). Returns (w_next, exact_dissipated_energy >= 0)."""
        B = self.factor_B(q, context)  # (N, d, r)
        if isinstance(h, Tensor):
            h_col = h.view(-1, 1)
            alpha = 0.25 * h.view(-1, 1, 1)
        else:
            h_col = w.new_full((w.shape[0], 1), float(h))
            alpha = 0.25 * float(h)

        bt_w = torch.bmm(B.transpose(1, 2), w.unsqueeze(-1))  # (N, r, 1)
        if self.rank == 1:
            b_norm2 = B.pow(2).sum(dim=1, keepdim=True)  # (N, 1, 1)
            z = bt_w / (1.0 + alpha * b_norm2)  # (N, 1, 1)
        else:
            eye = torch.eye(self.rank, dtype=w.dtype, device=w.device).unsqueeze(0)
            gram = eye + alpha * torch.bmm(B.transpose(1, 2), B)  # (N, r, r)
            z = torch.linalg.solve(gram, bt_w)  # (N, r, 1)

        bz = torch.bmm(B, z).squeeze(-1)  # (N, d)
        alpha_2d = 0.25 * h_col
        w_next = w - (2.0 * alpha_2d) * bz
        # Exact analytical dissipation: (h / 4) * ||z||^2 for a half-step (since one full step has two half-steps)
        # Wait: 1/2 ||w - 2*alpha bz||^2 - 1/2 ||w||^2 = -2*alpha * ||z||^2 = -(h/2) * ||z||^2!
        diss = (2.0 * alpha_2d.squeeze(-1)) * z.squeeze(-1).pow(2).sum(dim=-1)
        return w_next, diss


def _act_net(action_dim: int, latent_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(action_dim, 64),
        nn.SiLU(),
        nn.Linear(64, 2 * latent_dim),
    )


class OPRPredictor(nn.Module):
    """Unified Orthogonal Port-Riemannian Predictor (OPR-WM).

    Supports:
      - metric_enabled=True/False (Riemannian G(q) vs Euclidean M=I ablation)
      - transverse_enabled=True/False with C^1 tubular deadzone (tau_r, tau_v)
      - damping_mode in {'none', 'scalar_exp', 'cayley_lowrank'}
    """

    def __init__(
        self,
        latent_dim: int = 16,
        action_dim: int = 1,
        v_hidden: int = 192,
        m_hidden: int = 128,
        rank: int = 4,
        dt: float = 0.1,
        p_scale: float = 1.0,
        n_fp_iters: int = 4,
        metric_enabled: bool = True,
        transverse_enabled: bool = True,
        kappa: float = 0.2,
        beta_perp: float = 0.25,
        bottleneck_dim: int = 12,
        damping_mode: str = "none",
        context_dim: int = 1,
        cayley_rank: int = 1,
        transverse_conserve_energy: bool = False,
        transverse_jacobian_proj: bool = False,
        transverse_position_proj: bool = False,
        tau_v_rel: float = 0.0,
        cayley_unit_direction: bool = False,
    ):
        super().__init__()
        assert damping_mode in ("none", "scalar_exp", "cayley_lowrank")
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.dt = dt
        self.n_fp_iters = n_fp_iters
        self.metric_enabled = metric_enabled
        self.transverse_enabled = transverse_enabled
        self.kappa = kappa
        self.beta_perp = beta_perp
        self.damping_mode = damping_mode
        self.transverse_conserve_energy = bool(transverse_conserve_energy)
        self.transverse_jacobian_proj = bool(transverse_jacobian_proj)
        self.transverse_position_proj = bool(transverse_position_proj)
        self.tau_v_rel = float(tau_v_rel)
        # Optional non-Module callables for zero-training local-kNN projector replacement tests
        self.position_projector_override = None
        self.velocity_tangent_override = None

        self.act_emb = _act_net(action_dim, latent_dim)
        self.V_net = TanhScalarMLP(3 * latent_dim, v_hidden)
        if metric_enabled:
            self.metric = WoodburyMetricFactor(latent_dim, hidden_dim=m_hidden, rank=rank, init_p_scale=p_scale)
        else:
            self.metric = None
            self.log_s_diag = nn.Parameter(torch.full((latent_dim,), -math.log(float(p_scale))))

        if transverse_enabled:
            self.projector = DenoisingManifoldProjector(latent_dim, hidden_dim=192, bottleneck_dim=bottleneck_dim)
        else:
            self.projector = None

        if damping_mode == "cayley_lowrank":
            self.cayley_port = LowRankCayleyPort(
                latent_dim,
                context_dim=context_dim,
                rank=cayley_rank,
                unit_direction_only=cayley_unit_direction,
            )
        else:
            self.cayley_port = None

        # Optional 2-scalar affine calibration gamma = relu(a * gamma_hat + c0) for scalar_exp
        self.gamma_scale = nn.Parameter(torch.tensor(1.0))
        self.gamma_bias = nn.Parameter(torch.tensor(0.0))

    # ── Whitening / Legendre helpers (unified for Riemannian & Euclidean M=I) ──

    def v_to_w(self, q: Tensor, v: Tensor) -> Tensor:
        if self.metric is not None:
            return self.metric.l_inv_mul(q, v)
        return v / self.log_s_diag.exp()

    def w_to_v(self, q: Tensor, w: Tensor) -> Tensor:
        if self.metric is not None:
            return self.metric.l_mul(q, w)
        return w * self.log_s_diag.exp()

    def w_to_p(self, q: Tensor, w: Tensor) -> Tensor:
        if self.metric is not None:
            return self.metric.lt_inv_mul(q, w)
        return w / self.log_s_diag.exp()

    def p_to_w(self, q: Tensor, p: Tensor) -> Tensor:
        if self.metric is not None:
            return self.metric.lt_mul(q, p)
        return p * self.log_s_diag.exp()

    def g_mul(self, q: Tensor, p: Tensor) -> Tensor:
        if self.metric is not None:
            return self.metric.g_mul(q, p)
        s2 = (2.0 * self.log_s_diag).exp()
        return p * s2

    def g_inv_mul(self, q: Tensor, v: Tensor) -> Tensor:
        if self.metric is not None:
            return self.metric.g_inv_mul(q, v)
        s2 = (2.0 * self.log_s_diag).exp()
        return v / s2

    def kinetic_from_v(self, q: Tensor, v: Tensor) -> Tensor:
        w = self.v_to_w(q, v)
        return 0.5 * w.pow(2).sum(dim=-1)

    def potential_val_and_dq(self, q: Tensor, u: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if u is None:
            u = q.new_zeros((q.shape[0], self.action_dim))
        u_emb = self.act_emb(u)
        v_base, g_qu = self.V_net.val_and_grad(torch.cat([q, u_emb], dim=-1))
        dv = g_qu[:, :self.latent_dim]
        if self.transverse_enabled and self.projector is not None and self.kappa > 0.0:
            v_perp, g_perp = self.projector.deadzone_potential_and_grad(q, self.kappa)
            return v_base + v_perp, dv + g_perp
        return v_base, dv

    def H_tot_from_qp(self, q: Tensor, p: Tensor, u: Tensor | None = None) -> Tensor:
        w = self.p_to_w(q, p)
        v_tot, _ = self.potential_val_and_dq(q, u)
        return 0.5 * w.pow(2).sum(dim=-1) + v_tot

    def H_cons_from_qv(self, q: Tensor, v: Tensor, u: Tensor | None = None) -> Tensor:
        """Conservative Riemannian mechanical energy 1/2 ||L(q)^{-1} v||^2 + V_phi(q, u)."""
        if u is None:
            u = q.new_zeros((q.shape[0], self.action_dim))
        u_emb = self.act_emb(u)
        v_base = self.V_net(torch.cat([q, u_emb], dim=-1))
        return self.kinetic_from_v(q, v) + v_base

    # ── Transverse Stabilization Port (Jacobian Projection OR Deadzone-Gated Steering) ──

    def transverse_half_step(
        self,
        q: Tensor,
        w: Tensor,
        m_st: dict[str, Tensor] | None = None,
        return_gate: bool = False,
    ):
        """Transverse velocity stabilization half-step on whitened velocity w.

        - When `transverse_jacobian_proj=True`: direct tangent projection
          `v <- DA(q) v` (or `velocity_tangent_override(q, v)`), whiten to `w_tilde = L(q)^{-1} v`,
          rescale back to `||w||` (no gate, no `beta_perp`, `diss_perp === 0`).
        - Otherwise (optional gated steering path): deadzone-gated spectral-capped Rayleigh
          half-step (with M4 energy-conserving norm rescale when `transverse_conserve_energy=True`).
        """
        if not self.transverse_enabled or (self.projector is None and self.velocity_tangent_override is None):
            zeros = w.new_zeros(w.shape[0])
            return (w, zeros, zeros) if return_gate else (w, zeros)

        if self.transverse_jacobian_proj:
            v = self.metric.l_mul_cached(m_st, w) if (self.metric is not None and m_st is not None) else self.w_to_v(q, w)
            if self.velocity_tangent_override is not None:
                v_tan = self.velocity_tangent_override(q, v)
            else:
                _, v_perp, _ = self.projector.jr_jvp_and_vjp(q, v)
                v_tan = v - v_perp
            w_tilde = self.metric.l_inv_mul_cached(m_st, v_tan) if (self.metric is not None and m_st is not None) else self.v_to_w(q, v_tan)
            w_norm = (w.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
            wt_norm = (w_tilde.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
            active_norm = wt_norm > 1e-12
            w_next = torch.where(active_norm, w_tilde * (w_norm / wt_norm.clamp_min(1e-12)), w)
            diss = w.new_zeros(w.shape[0])
            ones_gate = w.new_ones(w.shape[0])
            return (w_next, diss, ones_gate) if return_gate else (w_next, diss)

        if self.beta_perp <= 0.0 or self.projector is None:
            zeros = w.new_zeros(w.shape[0])
            return (w, zeros, zeros) if return_gate else (w, zeros)

        v = self.metric.l_mul_cached(m_st, w) if (self.metric is not None and m_st is not None) else self.w_to_v(q, w)
        r_norm, v_perp, g_v = self.projector.jr_jvp_and_vjp(q, v)
        g_w = self.metric.lt_mul_cached(m_st, g_v) if (self.metric is not None and m_st is not None) else self.p_to_w(q, g_v)

        gate = self.projector.deadzone_gate(r_norm, v_perp, v_full=v, tau_v_rel=self.tau_v_rel)

        vp2 = v_perp.pow(2).sum(dim=-1, keepdim=True)
        gw2 = g_w.pow(2).sum(dim=-1, keepdim=True)
        scale = torch.clamp(vp2 / (gw2 + 1e-12), max=1.0)
        w_tilde = w - (self.beta_perp * gate * scale) * g_w
        if self.transverse_conserve_energy:
            w_norm = (w.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
            wt_norm = (w_tilde.pow(2).sum(dim=-1, keepdim=True) + 1e-30).sqrt()
            active_norm = (gate > 0.0) & (wt_norm > 1e-12)
            w_next = torch.where(active_norm, w_tilde * (w_norm / wt_norm.clamp_min(1e-12)), w)
            diss = w.new_zeros(w.shape[0])
        else:
            w_next = w_tilde
            k0 = 0.5 * w.pow(2).sum(dim=-1)
            k1 = 0.5 * w_next.pow(2).sum(dim=-1)
            diss = k0 - k1
        if return_gate:
            return w_next, diss, gate.squeeze(-1)
        return w_next, diss

    # ── Physical Dissipation Port ─────────────────────────────────────────────

    def physical_half_step(self, q: Tensor, w: Tensor, h_col: Tensor,
                           context: Tensor | None, calibrated: bool = False) -> tuple[Tensor, Tensor]:
        if self.damping_mode == "none" or context is None:
            return w, w.new_zeros(w.shape[0])

        if self.damping_mode == "scalar_exp":
            gamma_raw = context[:, :1].clamp_min(0.0)
            if calibrated:
                gamma = F.relu(self.gamma_scale * gamma_raw + self.gamma_bias)
            else:
                gamma = gamma_raw
            decay = torch.exp(-0.5 * h_col * gamma)
            k0 = 0.5 * w.pow(2).sum(dim=-1)
            w_next = decay * w
            k1 = 0.5 * w_next.pow(2).sum(dim=-1)
            return w_next, (k0 - k1)

        assert self.cayley_port is not None
        return self.cayley_port.half_step(q, w, h_col, context)

    # ── Core Conservative Symplectic Step ─────────────────────────────────────

    def step_conservative_qp(
        self, q0: Tensor, p0: Tensor, u: Tensor, h_col: Tensor,
        st0: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor] | None]:
        _, dV0 = self.potential_val_and_dq(q0, u)
        if self.metric is None:
            ph = p0 - 0.5 * h_col * dV0
            q1 = q0 + h_col * self.g_mul(q0, ph)
            _, dV1 = self.potential_val_and_dq(q1, u)
            p1 = ph - 0.5 * h_col * dV1
            return q1, p1, None

        if st0 is None:
            st0 = self.metric.cached_state(q0)
        ph = p0 - 0.5 * h_col * dV0
        for _ in range(self.n_fp_iters):
            _, dK0 = self.metric.kinetic_val_and_dq_cached(st0, ph)
            ph = p0 - 0.5 * h_col * (dV0 + dK0)

        v0_half = self.metric.g_mul_cached(st0, ph)
        q1 = q0 + h_col * v0_half
        st1 = None
        for _ in range(self.n_fp_iters):
            st1 = self.metric.cached_state(q1)
            v1_half = self.metric.g_mul_cached(st1, ph)
            q1 = q0 + 0.5 * h_col * (v0_half + v1_half)

        st1 = self.metric.cached_state(q1)
        _, dV1 = self.potential_val_and_dq(q1, u)
        _, dK1 = self.metric.kinetic_val_and_dq_cached(st1, ph)
        p1 = ph - 0.5 * h_col * (dV1 + dK1)
        return q1, p1, st1

    # ── Full Symmetric Strang OPR Step ────────────────────────────────────────

    def step_qv(
        self,
        q0: Tensor,
        v0: Tensor,
        u: Tensor | None = None,
        dt: Tensor | float | None = None,
        context: Tensor | None = None,
        calibrated: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Symmetric composition:
             D_phys(h/2) -> D_perp -> Psi_Riem(h) -> D_perp -> D_phys(h/2).
        """
        if u is None:
            u = q0.new_zeros((q0.shape[0], self.action_dim))
        if dt is None:
            h_col = q0.new_full((q0.shape[0], 1), float(self.dt))
        elif isinstance(dt, Tensor):
            h_col = dt.view(q0.shape[0], 1).to(q0.dtype)
        else:
            h_col = q0.new_full((q0.shape[0], 1), float(dt))

        st0 = self.metric.cached_state(q0) if self.metric is not None else None
        w = self.metric.l_inv_mul_cached(st0, v0) if st0 is not None else self.v_to_w(q0, v0)
        w, diss_phys1 = self.physical_half_step(q0, w, h_col, context, calibrated=calibrated)
        w, diss_perp1, gate_perp1 = self.transverse_half_step(q0, w, m_st=st0, return_gate=True)
        p0 = self.metric.lt_inv_mul_cached(st0, w) if st0 is not None else self.w_to_p(q0, w)

        q1, p1, st1 = self.step_conservative_qp(q0, p0, u, h_col, st0=st0)
        if self.transverse_enabled and self.transverse_position_proj:
            pos_proj = self.position_projector_override if self.position_projector_override is not None else self.projector
            if pos_proj is not None:
                q1 = pos_proj(q1)
                st1 = self.metric.cached_state(q1) if self.metric is not None else None

        w1 = self.metric.lt_mul_cached(st1, p1) if st1 is not None else self.p_to_w(q1, p1)
        w1, diss_perp2, gate_perp2 = self.transverse_half_step(q1, w1, m_st=st1, return_gate=True)
        w1, diss_phys2 = self.physical_half_step(q1, w1, h_col, context, calibrated=calibrated)
        v1 = self.metric.l_mul_cached(st1, w1) if st1 is not None else self.w_to_v(q1, w1)

        diag = {
            "diss_phys": (diss_phys1 + diss_phys2).detach(),
            "diss_perp": (diss_perp1 + diss_perp2).detach(),
            "gate_perp": torch.maximum(gate_perp1, gate_perp2).detach(),
        }
        return q1, v1, diag

    def forward(
        self,
        z: Tensor,
        u: Tensor | None = None,
        dt: Tensor | float | None = None,
        context: Tensor | None = None,
        calibrated: bool = False,
    ) -> Tensor:
        q0, v0 = z[:, :self.latent_dim], z[:, self.latent_dim:]
        q1, v1, _ = self.step_qv(q0, v0, u=u, dt=dt, context=context, calibrated=calibrated)
        return torch.cat([q1, v1], dim=-1)


# ── Label-Free Scale-Invariant Riemannian History Damping Estimator ───────────

def centered_velocity_5pt(q_seq: Tensor, dt_seq: Tensor, order: int = 4) -> Tensor:
    """Centered 5-point polynomial derivative in physical seconds (supports irregular dt).
    order=4: exact 4th-order (kills q'', q''', q'''' amplitude shrinkage bias on curved swings!).
    order=2: Savitzky-Golay quadratic smoothing derivative.
    q_seq: (B, T, d), dt_seq: (B, T-1, 1) with T >= 5.
    Returns v_center of shape (B, T-4, d) aligned with q_seq[:, 2:-2].
    """
    assert order in (2, 4)
    B, T, d = q_seq.shape
    windows = q_seq.unfold(1, 5, 1).permute(0, 1, 3, 2).reshape(-1, 5, d)
    dt_win = dt_seq[..., 0].unfold(1, 4, 1).reshape(-1, 4)
    times = torch.cat([dt_win.new_zeros(dt_win.shape[0], 1), dt_win.cumsum(dim=1)], dim=1)
    span = times[:, -1:]
    tau = (times - times[:, 2:3]) / span
    vals = windows - windows[:, 2:3, :]
    if order == 2:
        design = torch.stack([torch.ones_like(tau), tau, tau.square()], dim=-1)  # (N, 5, 3)
        coeffs = torch.linalg.solve(design.transpose(1, 2) @ design, design.transpose(1, 2) @ vals)
        v = coeffs[:, 1, :] / span
    else:
        design = torch.stack([torch.ones_like(tau), tau, tau.pow(2), tau.pow(3), tau.pow(4)], dim=-1)  # (N, 5, 5)
        coeffs = torch.linalg.solve(design, vals)
        v = coeffs[:, 1, :] / span
    return v.reshape(B, T - 4, d)


def quadratic_velocity_5pt(q_seq: Tensor, dt_seq: Tensor) -> Tensor:
    return centered_velocity_5pt(q_seq, dt_seq, order=2)


def gate_damping_by_se(gamma: Tensor, gamma_se: Tensor, z_thresh: float = 2.0) -> Tensor:
    """One-sided statistical significance gate using OLS standard error:
    keep gamma > 0 iff gamma > z_thresh * gamma_se (scale- & noise-adaptive).
    Inactive trajectories (gamma == 0, gamma_se == 0) evaluate to False -> 0.
    Exact noiseless damped trajectories (gamma > 0, gamma_se == 0) evaluate to True -> gamma.
    """
    keep = (gamma > 0.0) & (gamma > float(z_thresh) * gamma_se)
    return torch.where(keep, gamma, torch.zeros_like(gamma))


def gate_damping_posterior_mean(gamma: Tensor, gamma_se: Tensor) -> Tensor:
    """Truncated-normal posterior mean E[gamma_true | gamma_hat, gamma_true >= 0]:
         gamma + se * phi(z) / Phi(z),   z = gamma / se.
    Uses exact scaled complementary error function `erfcx` in float64 for z <= 0
    and 2-term asymptotic expansion for z < -25 so there is never 0/0 or cancellation.
    """
    out_dtype = gamma.dtype
    g = gamma.to(torch.float64)
    s = gamma_se.to(torch.float64)
    pos_se = s > 1e-15
    s_safe = torch.where(pos_se, s, torch.ones_like(s))
    z = g / s_safe
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)

    # For z >= 0: phi(z) / Phi(z) is well-conditioned directly
    pdf_pos = torch.exp(-0.5 * z.clamp_min(0.0).pow(2)) / math.sqrt(2.0 * math.pi)
    cdf_pos = 0.5 * torch.special.erfc(-z.clamp_min(0.0) * inv_sqrt2)
    mills_pos = pdf_pos / cdf_pos.clamp_min(1e-300)
    val_pos = g + s_safe * mills_pos

    # For -25 <= z < 0: phi(z)/Phi(z) = sqrt(2/pi) / erfcx(-z/sqrt(2))
    z_mid = z.clamp(-25.0, 0.0)
    mills_mid = sqrt_2_over_pi / torch.special.erfcx(-z_mid * inv_sqrt2).clamp_min(1e-300)
    val_mid = (g + s_safe * mills_mid).clamp_min(0.0)

    # For z < -25: asymptotic z + phi(z)/Phi(z) = -1/z + 2/z^3 + O(1/z^5) > 0
    z_far = z.clamp_max(-25.0)
    val_far = s_safe * (-1.0 / z_far + 2.0 / z_far.pow(3)).clamp_min(0.0)

    val = torch.where(z >= 0.0, val_pos, torch.where(z >= -25.0, val_mid, val_far))
    fallback = g.clamp_min(0.0)
    return torch.where(pos_se, val, fallback).to(out_dtype)


def apply_damping_gate(gamma: Tensor, gamma_se: Tensor, mode: str = "se2.0") -> Tensor:
    """Unified gating dispatcher for Z4 comparison."""
    if mode == "clamp":
        return gamma.clamp_min(0.0)
    if mode == "se1.0":
        return gate_damping_by_se(gamma, gamma_se, z_thresh=1.0)
    if mode in ("se2.0", "se"):
        return gate_damping_by_se(gamma, gamma_se, z_thresh=2.0)
    if mode == "trunc_norm":
        return gate_damping_posterior_mean(gamma, gamma_se)
    raise ValueError(f"Unknown damping gate mode: {mode}")


@torch.no_grad()
def estimate_riemannian_history_damping(
    predictor: OPRPredictor,
    q_history: Tensor,
    past_dt: Tensor,
    past_actions: Tensor | None = None,
    work_floor: float = 1e-6,
    deriv_order: int = 4,
    cond_max: float = 30.0,
    force_2param: bool = False,
    v_mid_override: Tensor | None = None,
    projected_port: LowRankCayleyPort | None = None,
    return_info: bool = False,
):
    """Scale-, offset-, curvature-, and K:V-ratio-invariant label-free damping estimator (M1).

    Solves the per-trajectory 3-parameter energy ledger on the M = T - 4 interior points:
        K_t = c - lam * V_t - gamma * W_t,
    where K_t = 1/2 ||w_t||^2, W_t = int ||w||^2 dt (trapezoidal), and lam absorbs any
    relative kinetic-to-potential scale mismatch (e.g. velocity functional gain mismatch).

    By Frisch-Waugh-Lovell, centering (K, V, W) removes the intercept c (and any arbitrary
    constant potential offset c_0) algebraically before solving the 2x2 normal equations
    in float64. Falls back to the 2-parameter ledger (E_t = K_t + V_t = c - gamma * W_t,
    lam = 1) when V_t is degenerate or the column-normalized centered design matrix has
    condition number > cond_max.

    IMPORTANT: gamma is NOT clamped inside this function (clamping to >= 0 happens only
    at the dissipation port or via `gate_damping_by_se`).

    Returns:
        (gamma, lam, gamma_se) each of shape (B, 1) in q_history.dtype,
        or (gamma, lam, gamma_se, info_dict) if return_info=True.
    """
    B, T, d = q_history.shape
    out_dtype = q_history.dtype
    if v_mid_override is not None:
        v_mid = v_mid_override
        M = v_mid.shape[1]
        pad = (T - M) // 2
        assert T - 2 * pad == M, f"v_mid_override length {M} must be centered inside T={T}"
        q_mid = q_history[:, pad : pad + M, :]
        dt_mid = past_dt[:, pad : pad + M - 1, 0]
        if past_actions is not None:
            u_mid = past_actions[:, pad : pad + M, :].reshape(B * M, -1)
        else:
            u_mid = q_mid.new_zeros((B * M, predictor.action_dim))
    else:
        v_mid = centered_velocity_5pt(q_history, past_dt, order=deriv_order)  # (B, T-4, d)
        q_mid = q_history[:, 2:-2, :]  # (B, T-4, d)
        M = q_mid.shape[1]
        dt_mid = past_dt[:, 2 : 2 + M - 1, 0]  # (B, M-1)
        if past_actions is not None:
            u_mid = past_actions[:, 2 : 2 + M, :].reshape(B * M, -1)
        else:
            u_mid = q_mid.new_zeros((B * M, predictor.action_dim))

    qf = q_mid.reshape(B * M, d)
    vf = v_mid.reshape(B * M, d)
    wf = predictor.v_to_w(qf, vf)
    w_norm2 = wf.pow(2).sum(dim=-1).reshape(B, M).to(torch.float64)  # ||w||^2 = 2 * K_Riem
    v_pot = predictor.V_net(torch.cat([qf, predictor.act_emb(u_mid)], dim=-1)).reshape(B, M).to(torch.float64)
    K = 0.5 * w_norm2
    dt_mid64 = dt_mid.to(torch.float64)

    if projected_port is not None:
        # M5: Projected work integral W_B(t) = int ||B_hat(q)^T w||^2 dt along unit direction field B_hat(q)
        B_hat = projected_port.direction_B_hat(qf)  # (B*M, d, r)
        bt_w = torch.bmm(B_hat.transpose(1, 2), wf.unsqueeze(-1)).squeeze(-1)  # (B*M, r)
        diss_power = bt_w.pow(2).sum(dim=-1).reshape(B, M).to(torch.float64)
    else:
        diss_power = w_norm2

    inc = 0.5 * (diss_power[:, :-1] + diss_power[:, 1:]) * dt_mid64
    W = torch.cat([inc.new_zeros(B, 1), inc.cumsum(dim=1)], dim=1)  # (B, M)

    # Centered trajectories (exact intercept elimination)
    K_mean = K.mean(dim=1, keepdim=True)
    V_mean = v_pot.mean(dim=1, keepdim=True)
    W_mean = W.mean(dim=1, keepdim=True)
    Kc = K - K_mean
    Vc = v_pot - V_mean
    Wc = W - W_mean

    S_vv = Vc.pow(2).sum(dim=1, keepdim=True)
    S_ww = Wc.pow(2).sum(dim=1, keepdim=True)
    S_vw = (Vc * Wc).sum(dim=1, keepdim=True)
    S_vk = (Vc * Kc).sum(dim=1, keepdim=True)
    S_wk = (Wc * Kc).sum(dim=1, keepdim=True)
    total_work = W[:, -1:]

    active = (total_work > work_floor) & (S_ww > work_floor ** 2)

    # 2-parameter fallback: E_t = K_t + V_t = c - gamma * W_t  (lam = 1)
    Ec = Kc + Vc
    S_we = S_wk + S_vw
    gamma_2p_raw = -S_we / S_ww.clamp_min(1e-30)
    res_2p = Ec + gamma_2p_raw * Wc
    rss_2p = res_2p.pow(2).sum(dim=1, keepdim=True)
    dof_2p = max(M - 2, 1)
    se_2p_raw = (rss_2p / (dof_2p * S_ww.clamp_min(1e-30))).clamp_min(0.0).sqrt()

    # Scale-invariant collinearity / condition number of column-normalized [-Vc, -Wc]
    denom_norm = (S_vv * S_ww).clamp_min(1e-60).sqrt()
    abs_rho = (S_vw.abs() / denom_norm).clamp(0.0, 1.0)
    cond = ((1.0 + abs_rho) / (1.0 - abs_rho).clamp_min(1e-15)).sqrt()

    det = S_vv * S_ww - S_vw.pow(2)
    well_cond_3p = (
        active
        & (not force_2param)
        & (M >= 4)
        & (S_vv > 1e-18)
        & (cond <= float(cond_max))
        & (det > 1e-30 * (S_vv * S_ww).clamp_min(1e-30))
    )

    det_safe = det.clamp_min(1e-60)
    lam_3p = (-S_ww * S_vk + S_vw * S_wk) / det_safe
    gamma_3p = (S_vw * S_vk - S_vv * S_wk) / det_safe
    res_3p = Kc + lam_3p * Vc + gamma_3p * Wc
    rss_3p = res_3p.pow(2).sum(dim=1, keepdim=True)
    dof_3p = max(M - 3, 1)
    se_3p = ((rss_3p / dof_3p) * (S_vv / det_safe)).clamp_min(0.0).sqrt()

    zeros = torch.zeros_like(total_work)
    ones = torch.ones_like(total_work)

    gamma = torch.where(well_cond_3p, gamma_3p, torch.where(active, gamma_2p_raw, zeros))
    lam = torch.where(well_cond_3p, lam_3p, ones)
    gamma_se = torch.where(well_cond_3p, se_3p, torch.where(active, se_2p_raw, zeros))

    gamma_out = gamma.to(out_dtype)
    lam_out = lam.to(out_dtype)
    se_out = gamma_se.to(out_dtype)

    if not return_info:
        return gamma_out, lam_out, se_out

    c_hat = K_mean + lam * V_mean + gamma * W_mean
    K_fit = c_hat - lam * v_pot - gamma * W
    S_ee = Ec.pow(2).sum(dim=1, keepdim=True)
    r2_2p = torch.where(
        active & (S_ee > 1e-18),
        ((-S_we).clamp_min(0.0).pow(2) / (S_ww * S_ee).clamp_min(1e-30)).clamp(0.0, 1.0),
        zeros,
    )
    info = {
        "active": active,
        "fallback_2p": active & (~well_cond_3p),
        "cond": cond.to(out_dtype),
        "abs_rho": abs_rho.to(out_dtype),
        "gamma_2p": torch.where(active, gamma_2p_raw, zeros).to(out_dtype),
        "gamma_2p_se": torch.where(active, se_2p_raw, zeros).to(out_dtype),
        "r2_2p": r2_2p.to(out_dtype),
        "c_hat": c_hat.to(out_dtype),
        "K_fit": K_fit.to(out_dtype),
        "K_raw": K.to(out_dtype),
        "V_raw": v_pot.to(out_dtype),
        "W_raw": W.to(out_dtype),
    }
    return gamma_out, lam_out, se_out, info

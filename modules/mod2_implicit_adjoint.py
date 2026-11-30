r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 2: Dual-Timescale Implicit Adjoints & Delay-Robust Gradients
-------------------------------------------------------------------------
This module addresses the "self-fulfilling" bias by computing the exact 
total derivative through the singularly perturbed dual-timescale equilibrium.

Key Engineering Innovations:
1. Exact Matrix-Free Dual Adjoints: Evaluates Eq. 19-22 without EVER 
   inverting the fast subsystem Jacobian \nabla_z H or the reduced 
   Jacobian D\bar{F}.
2. Non-Symmetric Krylov Solvers (BiCGSTAB + Arnoldi/GMRES): Accurately solves
   general non-symmetric adjoint linear systems (\nabla_z H)^T \nu = b and
   (D\bar{F})^T \mu = \text{RHS} using pure Vector-Jacobian Products (vjp),
   overcoming the SPD restriction of classical Conjugate Gradient.
3. Rectification of Self-Fulfilling Biases: The cross-coupling terms are 
   fully tracked, forcing the AI out of sub-optimal plateaus.
"""

from typing import Callable
import torch
import torch.nn as nn
from torch.autograd import grad


class DualTimescaleImplicitAdjoint(nn.Module):
    def __init__(self, cg_max_iter: int = 50, cg_tol: float = 1e-6):
        """
        Initialize the Dual-Timescale Implicit Differentiation engine.

        Args:
            cg_max_iter (int): Maximum iterations for the matrix-free Krylov solver.
            cg_tol (float): Residual tolerance for convergence.
        """
        super(DualTimescaleImplicitAdjoint, self).__init__()
        self.cg_max_iter = int(cg_max_iter)
        self.cg_tol = float(cg_tol)

    @staticmethod
    def _vjp(outputs: torch.Tensor, inputs: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        r"""
        Compute Vector-Jacobian Product: (\nabla_{inputs} outputs)^T * v.
        """
        res = grad(
            outputs=outputs,
            inputs=inputs,
            grad_outputs=v,
            retain_graph=True,
            create_graph=True,
            allow_unused=True,
        )[0]
        if res is None:
            return torch.zeros_like(inputs)
        return res

    def _bicgstab_solve(
        self,
        A_v_func: Callable[[torch.Tensor], torch.Tensor],
        b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Matrix-Free BiCGSTAB solver for general non-symmetric linear systems A(x) = b.
        Operates independently across batch rows with automatic GMRES fallback if breakdown occurs.
        """
        x = torch.zeros_like(b)
        r = b - A_v_func(x)
        if torch.max(torch.norm(r.reshape(r.shape[0], -1), dim=-1)).item() < self.cg_tol:
            return x

        r_hat = r.clone()
        # Add tiny perturbation if r_hat is orthogonal to r
        rho_old = torch.ones((b.shape[0], 1), device=b.device, dtype=b.dtype)
        alpha = torch.ones((b.shape[0], 1), device=b.device, dtype=b.dtype)
        omega = torch.ones((b.shape[0], 1), device=b.device, dtype=b.dtype)

        v = torch.zeros_like(b)
        p = torch.zeros_like(b)

        orig_shape = b.shape
        b_2d = b.reshape(b.shape[0], -1)

        def reshape_col(t: torch.Tensor) -> torch.Tensor:
            view_shape = [b.shape[0]] + [1] * (b.dim() - 1)
            return t.reshape(view_shape)

        for _ in range(self.cg_max_iter):
            r_2d = r.reshape(b.shape[0], -1)
            r_hat_2d = r_hat.reshape(b.shape[0], -1)
            rho_new = torch.sum(r_hat_2d * r_2d, dim=-1, keepdim=True)

            if torch.min(torch.abs(rho_new)).item() < 1e-14:
                return self._gmres_solve(A_v_func, b, x_init=x)

            beta = (rho_new / (rho_old + 1e-14)) * (alpha / (omega + 1e-14))
            p = r + reshape_col(beta) * (p - reshape_col(omega) * v)
            v = A_v_func(p)

            v_2d = v.reshape(b.shape[0], -1)
            denom_alpha = torch.sum(r_hat_2d * v_2d, dim=-1, keepdim=True)
            if torch.min(torch.abs(denom_alpha)).item() < 1e-14:
                return self._gmres_solve(A_v_func, b, x_init=x)

            alpha = rho_new / denom_alpha
            s = r - reshape_col(alpha) * v

            s_2d = s.reshape(b.shape[0], -1)
            if torch.max(torch.norm(s_2d, dim=-1)).item() < self.cg_tol:
                x = x + reshape_col(alpha) * p
                break

            t = A_v_func(s)
            t_2d = t.reshape(b.shape[0], -1)
            tt = torch.sum(t_2d * t_2d, dim=-1, keepdim=True)
            omega = torch.sum(t_2d * s_2d, dim=-1, keepdim=True) / (tt + 1e-14)

            x = x + reshape_col(alpha) * p + reshape_col(omega) * s
            r = s - reshape_col(omega) * t

            res_norm = torch.max(torch.norm(r.reshape(b.shape[0], -1), dim=-1)).item()
            if res_norm < self.cg_tol:
                break

            rho_old = rho_new

        # Verify residual; fallback to Arnoldi/GMRES if BiCGSTAB did not reach tolerance
        final_r = b - A_v_func(x)
        if torch.max(torch.norm(final_r.reshape(b.shape[0], -1), dim=-1)).item() > 1e-3:
            return self._gmres_solve(A_v_func, b, x_init=x)
        return x.reshape(orig_shape)

    def _gmres_solve(
        self,
        A_v_func: Callable[[torch.Tensor], torch.Tensor],
        b: torch.Tensor,
        x_init: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Matrix-Free Arnoldi / GMRES solver for arbitrary non-symmetric linear systems A(x) = b.
        Guaranteed to monotonically minimize ||A x - b||_2 over the Krylov subspace K_m(A, r_0).
        """
        orig_shape = b.shape
        batch_size = b.shape[0]
        x = torch.zeros_like(b) if x_init is None else x_init.clone()
        r0 = b - A_v_func(x)

        r0_flat = r0.reshape(batch_size, -1)
        dim = r0_flat.shape[1]
        m_steps = min(self.cg_max_iter, dim)

        x_out = x.reshape(batch_size, dim).clone()

        for b_idx in range(batch_size):
            r_vec = r0_flat[b_idx]
            beta = torch.norm(r_vec)
            if beta.item() < self.cg_tol:
                continue

            Q = [r_vec / beta]
            H_cols = []

            for j in range(m_steps):
                probe = torch.zeros_like(b)
                probe.reshape(batch_size, dim)[b_idx] = Q[j]
                w_full = A_v_func(probe)
                w = w_full.reshape(batch_size, dim)[b_idx]

                h_col = torch.zeros(j + 2, device=b.device, dtype=b.dtype)
                for i in range(j + 1):
                    h_col[i] = torch.dot(w, Q[i])
                    w = w - h_col[i] * Q[i]

                h_col[j + 1] = torch.norm(w)
                H_cols.append(h_col)

                if h_col[j + 1].item() < 1e-12:
                    break
                Q.append(w / h_col[j + 1])

            k_actual = len(H_cols)
            H_mat = torch.zeros((k_actual + 1, k_actual), device=b.device, dtype=b.dtype)
            for j, col in enumerate(H_cols):
                H_mat[: j + 2, j] = col

            e1 = torch.zeros(k_actual + 1, device=b.device, dtype=b.dtype)
            e1[0] = beta

            y = torch.linalg.lstsq(H_mat, e1.unsqueeze(-1)).solution.squeeze(-1)
            Q_mat = torch.stack(Q[:k_actual], dim=1)  # (dim, k_actual)
            x_out[b_idx] = x_out[b_idx] + torch.matmul(Q_mat, y)

        return x_out.reshape(orig_shape)

    def _conjugate_gradient_solve(
        self,
        A_v_func: Callable[[torch.Tensor], torch.Tensor],
        b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Unified Matrix-Free Krylov Solver entry point.
        Dispatches to BiCGSTAB with automatic GMRES fallback so that both SPD and
        general non-symmetric adjoint operators (\nabla_z H)^T and (D\bar{F})^T are solved accurately.
        """
        return self._bicgstab_solve(A_v_func, b)

    def compute_implicit_gradients(
        self,
        H_func: Callable,
        F_func: Callable,
        J_meta_func: Callable,
        z_steady: torch.Tensor,
        x_eq: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Compute the exact implicit total gradient \nabla_\theta^{implicit} J_{meta}
        using the dual adjoint equations derived in Section 5.2 (Eq. 19-22).
        """
        z_steady = z_steady.detach().requires_grad_(True)
        x_eq = x_eq.detach().requires_grad_(True)
        theta = theta.detach().requires_grad_(True)

        # 1. Forward evaluations
        H_val = H_func(x_eq, z_steady, theta)
        F_val = F_func(x_eq, z_steady, theta)
        J_meta_val = J_meta_func(x_eq, z_steady, theta)

        # 2. Explicit partial derivatives of J_meta
        g_z = grad(J_meta_val, z_steady, retain_graph=True, allow_unused=True)[0]
        grad_J_z = g_z if g_z is not None else torch.zeros_like(z_steady)

        g_x = grad(J_meta_val, x_eq, retain_graph=True, allow_unused=True)[0]
        grad_J_x = g_x if g_x is not None else torch.zeros_like(x_eq)

        g_th = grad(J_meta_val, theta, retain_graph=True, allow_unused=True)[0]
        grad_J_theta = g_th if g_th is not None else torch.zeros_like(theta)

        # Step 1: Solve Fast Adjoint Variable \nu (Eq. 19): (\nabla_z H)^T \nu = \nabla_z J_meta
        def A_fast(v: torch.Tensor) -> torch.Tensor:
            return self._vjp(H_val, z_steady, v)

        nu = self._conjugate_gradient_solve(A_fast, grad_J_z)

        # Step 2: Compute RHS for Slow Adjoint (Eq. 21): RHS = \nabla_x J_meta - (\nabla_x H)^T \nu
        rhs_slow = grad_J_x - self._vjp(H_val, x_eq, nu)

        # Step 3: Solve Slow Adjoint Variable \mu (Eq. 21): (D\bar{F})^T \mu = RHS
        def A_slow(v: torch.Tensor) -> torch.Tensor:
            term1 = self._vjp(F_val, x_eq, v)
            u = self._vjp(F_val, z_steady, v)
            w = self._conjugate_gradient_solve(A_fast, u)
            term2 = self._vjp(H_val, x_eq, w)
            return term1 - term2

        mu = self._conjugate_gradient_solve(A_slow, rhs_slow)

        # Step 4: Assemble Final Implicit Gradient (Eq. 22)
        term_nu_H = self._vjp(H_val, theta, nu)
        term_mu_F = self._vjp(F_val, theta, mu)

        u_final = self._vjp(F_val, z_steady, mu)
        w_final = self._conjugate_gradient_solve(A_fast, u_final)
        cross_term = self._vjp(H_val, theta, w_final)

        implicit_grad_theta = grad_J_theta - term_nu_H - term_mu_F + cross_term
        return implicit_grad_theta

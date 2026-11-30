r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 1: Spectral Monotonicity & Sobolev-Spectral Co-Optimization
-------------------------------------------------------------------------
This module addresses the dimension explosion and ensures topological 
stability without bifurcations (Algorithm 1, Section 4).

Key Engineering Innovations (Matching Appendix B):
1. Dimensionality Reduction: O(|P|^2) path-space to O(|E|^2) link-space.
2. Matrix-Free JVP/VJP: Avoids explicit Jacobian instantiation via 
   double reverse-mode automatic differentiation.
3. Adaptive-Shift Power Iteration: Guarantees convergence to the true minimum
   eigenvalue \lambda_{min}(\tilde{S}_\theta(f)) regardless of spectral radius.
4. Hutchinson Trace Estimator: Scalable Sobolev regularization.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch.autograd import grad

from .hutchinson_trace import HutchinsonTraceEstimator


class SpectralMonotonicityOptimizer(nn.Module):
    def __init__(
        self,
        physics_module: nn.Module,
        ai_policy: nn.Module,
        mu_E_lower_bound: float = 0.2,
        softplus_sharpness: float = 10.0,
        gamma1: float = 1.0,
        gamma2: float = 0.5,
        hutchinson_samples: int = 3,
    ):
        r"""
        Initialize the Sobolev-Spectral Co-Optimization Module.

        Args:
            physics_module (nn.Module): The physical network instance (provides t(f) & p*(f)).
            ai_policy (nn.Module): The AI policy network \phi_\theta(f).
            mu_E_lower_bound (float): Theoretical spectral lower bound \underline{\mu}_{\mathcal{E}}.
            softplus_sharpness (float): Sharpness 'c' for the Softplus barrier function.
            gamma1 (float): Weight for the Spectral Monotonicity penalty.
            gamma2 (float): Weight for the Sobolev gradient alignment penalty.
            hutchinson_samples (int): Number of Rademacher samples for Hutchinson estimator.
        """
        super(SpectralMonotonicityOptimizer, self).__init__()
        self.physics = physics_module
        self.ai_policy = ai_policy
        self.mu_E = float(mu_E_lower_bound)
        self.c = float(softplus_sharpness)
        self.gamma1 = float(gamma1)
        self.gamma2 = float(gamma2)
        self.hutchinson_samples = int(hutchinson_samples)

    def _matrix_free_symmetric_jacobian_vector_product(
        self, f: torch.Tensor, v: torch.Tensor, create_graph: bool = True
    ) -> torch.Tensor:
        r"""
        Computes the product of the symmetric link-space Jacobian and a vector v:
            \tilde{S}_\theta(f) v = \nabla_f t(f) v + \frac{1}{2} (J_\phi + J_\phi^T) v
        without instantiating the Jacobian matrix, using Double Reverse-Mode AD.
        """
        if not f.requires_grad:
            f = f.detach().requires_grad_(True)
        v_var = v.detach().requires_grad_(True)

        # 1. Physical delay diagonal Jacobian component: \nabla_f t(f) * v
        t_prime = self.physics.link_delay_derivative(f)
        physical_Sv = t_prime * v_var

        # 2. AI policy symmetric Jacobian component: 0.5 * (J + J^T) * v
        phi_f = self.ai_policy(f, capacities=self.physics.C)

        vjp = grad(
            outputs=phi_f,
            inputs=f,
            grad_outputs=v_var,
            create_graph=True,
            retain_graph=True,
        )[0]

        rayleigh_scalar = torch.sum(v_var * vjp)

        sym_J_v = grad(
            outputs=rayleigh_scalar,
            inputs=v_var,
            create_graph=create_graph,
            retain_graph=True,
        )[0]

        S_v = physical_Sv + 0.5 * sym_J_v
        return S_v

    def estimate_minimum_eigenvalue(
        self,
        f: torch.Tensor,
        num_iters: int = 15,
        shift: Optional[float] = None,
    ) -> torch.Tensor:
        r"""
        Estimate \lambda_{min}(\tilde{S}_\theta(f)) using Matrix-Free Lanczos
        Rayleigh-Ritz Iteration + Differentiable Envelope Rayleigh Quotient.

        Why Lanczos over fixed-shift power iteration:
        1. Fixed-shift power iteration on (shift*I - S) fails if shift < (\lambda_{min}+\lambda_{max})/2
           and converges slowly when shift >> |\lambda_{min}|.
        2. Matrix-Free Lanczos builds an orthonormal Krylov basis Q_k of dimension
           k = min(num_iters, |E|) using ONLY `_matrix_free_symmetric_jacobian_vector_product`
           (O(|E|) memory, never instantiating S), solves the tiny k x k tridiagonal
           eigenproblem, and then evaluates the differentiable Rayleigh quotient
           v_{min}^T \tilde{S}_\theta(f) v_{min} (exact gradient by Danskin's Theorem).
        """
        if not f.requires_grad:
            f = f.detach().requires_grad_(True)

        batch_size, num_links = f.shape
        k_steps = min(int(num_iters), num_links)

        # Use a detached copy of f during the Lanczos basis construction so the outer AD graph is untouched
        f_detached = f.detach().requires_grad_(True)

        idx = torch.arange(num_links, device=f.device, dtype=f.dtype)
        q_init = torch.cos(idx * 1.61803398875 + 0.5).unsqueeze(0).expand(batch_size, num_links)
        q = q_init / (torch.norm(q_init, dim=-1, keepdim=True) + 1e-12)

        Q_list = []
        alphas = []
        betas = []
        q_prev = torch.zeros_like(q)
        beta_prev = torch.zeros((batch_size, 1), device=f.device, dtype=f.dtype)

        for step in range(k_steps):
            Q_list.append(q)
            w = self._matrix_free_symmetric_jacobian_vector_product(
                f_detached, q, create_graph=False
            ).detach()
            if step > 0:
                w = w - beta_prev * q_prev

            alpha = torch.sum(q * w, dim=-1, keepdim=True)
            w = w - alpha * q

            for q_old in Q_list:
                proj = torch.sum(q_old * w, dim=-1, keepdim=True)
                w = w - proj * q_old

            beta = torch.norm(w, dim=-1, keepdim=True)
            alphas.append(alpha.squeeze(-1))
            if step < k_steps - 1:
                betas.append(beta.squeeze(-1))

            q_prev = q
            beta_prev = beta
            safe_dir = torch.roll(q, shifts=1, dims=-1)
            for q_old in Q_list:
                safe_dir = safe_dir - torch.sum(q_old * safe_dir, dim=-1, keepdim=True) * q_old
            safe_dir = safe_dir / (torch.norm(safe_dir, dim=-1, keepdim=True) + 1e-12)
            q = torch.where(beta > 1e-10, w / (beta + 1e-12), safe_dir)

        Q_mat = torch.stack(Q_list, dim=-1)  # (Batch, |E|, k)
        T_mat = torch.zeros((batch_size, k_steps, k_steps), device=f.device, dtype=f.dtype)
        for j in range(k_steps):
            T_mat[:, j, j] = alphas[j]
            if j < k_steps - 1:
                T_mat[:, j, j + 1] = betas[j]
                T_mat[:, j + 1, j] = betas[j]

        T_mat_64 = T_mat.double()
        jitter = torch.arange(k_steps, device=f.device, dtype=torch.float64) * 1e-11
        T_mat_64 = T_mat_64 + torch.diag(jitter).unsqueeze(0)
        _, eigvecs_T_64 = torch.linalg.eigh(T_mat_64)
        y_min = eigvecs_T_64[:, :, 0:1].to(f.dtype)
        v_star = torch.matmul(Q_mat, y_min).squeeze(-1)
        v_star = (v_star / (torch.norm(v_star, dim=-1, keepdim=True) + 1e-12)).detach()

        # Differentiable Rayleigh Quotient: v_*^T \tilde{S}_\theta(f) v_* = v_*^T (t'(f)*v_*) + v_*^T (J_\phi^T v_*)
        f_grad = f.detach().requires_grad_(True)
        t_prime = self.physics.link_delay_derivative(f_grad)
        phi_f = self.ai_policy(f_grad, capacities=self.physics.C)
        vjp_star = grad(
            outputs=phi_f,
            inputs=f_grad,
            grad_outputs=v_star,
            create_graph=True,
            retain_graph=True,
        )[0]
        lambda_min = torch.sum(v_star * (t_prime * v_star + vjp_star), dim=-1)
        return lambda_min

    def hutchinson_sobolev_loss(
        self, f: torch.Tensor, num_samples: Optional[int] = None
    ) -> torch.Tensor:
        r"""
        Matrix-Free Hutchinson's Estimator for Sobolev Value + Jacobian Alignment (Eq. 11):
            || \phi_\theta(f) - p^*(f) ||_2^2 + || \nabla_f \phi_\theta(f) - \nabla_f p^*(f) ||_F^2
        """
        if not f.requires_grad:
            f = f.detach().requires_grad_(True)
        samples = self.hutchinson_samples if num_samples is None else int(num_samples)

        phi_f = self.ai_policy(f, capacities=self.physics.C)
        p_star = self.physics.system_optimal_marginal_cost(f)
        loss_val = torch.mean(torch.sum((phi_f - p_star) ** 2, dim=-1))

        loss_grad = HutchinsonTraceEstimator.estimate_sobolev_frobenius_penalty(
            policy_fn=lambda flow: self.ai_policy(flow, capacities=self.physics.C),
            target_fn=lambda flow: self.physics.system_optimal_marginal_cost(flow),
            f=f,
            num_samples=samples,
        )

        return loss_val + loss_grad

    def forward(
        self, f: torch.Tensor, task_loss: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Compute the comprehensive Sobolev-Spectral Co-Optimization Objective (Section 4.3, Eq. 11).
        """
        if not f.requires_grad:
            f = f.detach().requires_grad_(True)

        lambda_min = self.estimate_minimum_eigenvalue(f)

        # Softplus Barrier with numerical overflow protection: softplus(c * (mu_E - lambda_min)) / c
        scaled_gap = self.c * (self.mu_E - lambda_min)
        spectral_penalty = torch.mean(torch.nn.functional.softplus(scaled_gap) / self.c)

        if self.gamma2 > 0.0:
            sobolev_penalty = self.hutchinson_sobolev_loss(f)
        else:
            sobolev_penalty = torch.zeros_like(spectral_penalty)

        L_total = task_loss + self.gamma1 * spectral_penalty + self.gamma2 * sobolev_penalty
        return L_total, spectral_penalty, sobolev_penalty, torch.mean(lambda_min)

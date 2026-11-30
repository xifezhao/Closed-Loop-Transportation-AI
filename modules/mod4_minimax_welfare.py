r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 4: Minimax Robust Mechanism Design for Social Welfare Bounds
-------------------------------------------------------------------------
This module translates Theorem 1 (Section 7) into a differentiable training 
objective. It establishes a provable, deterministic upper bound on the 
macroscopic social welfare loss by linking the algorithmic prediction error 
and the human behavioral gap.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn

from .variational_gap import VariationalGapEvaluator


class MinimaxWelfareOptimizer(nn.Module):
    def __init__(
        self,
        physics_module: nn.Module,
        ai_policy: nn.Module,
        A_OD: torch.Tensor,
        demands: torch.Tensor,
        lambda_penalty: float = 1.1,
    ):
        r"""
        Initialize the Minimax Robust Mechanism Design Module.

        Args:
            physics_module (nn.Module): Physical network instance providing t(f) and p*(f).
            ai_policy (nn.Module): AI pricing/guidance policy \phi_\theta(f).
            A_OD (Tensor): OD-Path incidence matrix (|K|, |P|).
            demands (Tensor): Travel demands for each OD pair (|K|,).
            lambda_penalty (float): Penalty multiplier \lambda. MUST be >= 1.0.
        """
        super(MinimaxWelfareOptimizer, self).__init__()

        if lambda_penalty < 1.0:
            raise ValueError(
                f"Theoretical Violation: lambda_penalty must be >= 1.0 "
                f"to guarantee the welfare envelope. Got {lambda_penalty}."
            )

        self.physics = physics_module
        self.ai_policy = ai_policy
        self.lambda_penalty = float(lambda_penalty)

        self.register_buffer("A_OD", A_OD.float())
        self.register_buffer("demands", demands.float())

    def compute_algorithmic_error(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Compute the algorithmic prediction error squared norm scaled by strong convexity:
            Term 1: || \delta_\theta(f) ||_2^2 / (2 * m_J)
        where \delta_\theta(f) = \phi_\theta(f) - p^*(f) and p^*(f) = (\nabla_f t(f))^T f.
        """
        phi_f = self.ai_policy(f, capacities=self.physics.C)
        p_star = self.physics.system_optimal_marginal_cost(f, externality_only=True)

        delta = phi_f - p_star
        sq_norm_delta = torch.sum(delta ** 2, dim=-1)

        m_J_local = self.physics.get_strong_convexity_modulus(f)
        m_J_global = torch.min(m_J_local)

        error_penalty = sq_norm_delta / (2.0 * m_J_global)
        return error_penalty, sq_norm_delta

    def compute_variational_residual(self, x: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        r"""
        Exact computation of the Perceived Variational Residual \zeta(f, \theta) (Eq. 31):
            \zeta(f, \theta) = \max_{g \in \mathcal{Y}} \langle \nabla J(f) + \delta_\theta(f), f - g \rangle
                             = \langle c_{\text{perceived}}, x \rangle - \min_{y \in \mathcal{X}} \langle c_{\text{perceived}}, y \rangle
        """
        is_1d = x.dim() == 1
        if is_1d:
            x = x.unsqueeze(0)
            f = f.unsqueeze(0)

        t_f = self.physics.link_delay(f)
        phi_f = self.ai_policy(f, capacities=self.physics.C)
        c_link = t_f + phi_f

        if self.physics.use_sparse and self.physics.A_T_sparse is not None:
            from utils.math_utils import SparseTensorUtils
            c_path = SparseTensorUtils.batched_sparse_dense_matmul(self.physics.A_T_sparse, c_link)
        else:
            c_path = torch.matmul(c_link, self.physics.A)

        zeta = VariationalGapEvaluator.compute_exact_zeta(
            c_perceived=c_path,
            x_current=x,
            A_OD=self.A_OD,
            demands=self.demands,
        )
        return zeta.squeeze(0) if is_1d else zeta

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        r"""
        Compute the Minimax Robust Surrogate Bound \mathcal{J}_{\text{bound}}(\theta) (Eq. 33):
            \sup_{f \in \mathcal{Y}} \left[ \frac{||\delta_\theta(f)||_2^2}{2 m_J} + \lambda \zeta(f, \theta) \right]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        f = self.physics.compute_link_flow(x)

        error_penalty, sq_norm_delta = self.compute_algorithmic_error(f)
        zeta = self.compute_variational_residual(x, f)

        sample_bounds = error_penalty + self.lambda_penalty * zeta
        J_bound = torch.max(sample_bounds)

        stats = {
            "max_J_bound": J_bound.item(),
            "mean_ML_error": torch.mean(sq_norm_delta).item(),
            "max_ML_penalty": torch.max(error_penalty).item(),
            "max_zeta_residual": torch.max(zeta).item(),
            "lambda_zeta_term": (self.lambda_penalty * torch.max(zeta)).item(),
        }
        return J_bound, stats

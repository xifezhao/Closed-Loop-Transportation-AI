r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 4 (Sub-module): Variational Gap & Strong Convexity Evaluator
-------------------------------------------------------------------------
Provides differentiable, matrix-free evaluation of:
1. The Perceived Variational Residual \zeta(f, \theta) (Eq. 31)
2. The Global Strong Convexity Modulus m_J (Eq. 32)
"""

from typing import Union
import torch


class VariationalGapEvaluator:
    """
    Stateless utility class for computing exact variational residuals and
    system convexity bounds.
    """

    @staticmethod
    def compute_exact_zeta(
        c_perceived: torch.Tensor,
        x_current: torch.Tensor,
        A_OD: torch.Tensor,
        demands: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Computes the exact perceived variational residual \zeta(f, \theta):
            \zeta = \langle c_{\text{perceived}}, x_{\text{current}} \rangle
                    - \min_{y \in \mathcal{X}} \langle c_{\text{perceived}}, y \rangle
        Uses memory-safe OD chunking if |K| * |P| is large.
        """
        is_1d = c_perceived.dim() == 1
        if is_1d:
            c_perceived = c_perceived.unsqueeze(0)
            x_current = x_current.unsqueeze(0)

        current_total_cost = torch.sum(c_perceived * x_current, dim=-1)

        num_ods, num_paths = A_OD.shape
        batch_size = c_perceived.shape[0]
        demands_1d = demands.reshape(-1)

        # If tensor size is compact, evaluate in one vectorized shot; otherwise chunk over OD pairs
        if batch_size * num_ods * num_paths <= 2_000_000:
            c_expanded = c_perceived.unsqueeze(1)
            mask = (1.0 - A_OD.unsqueeze(0)) * 1e9
            c_masked = c_expanded + mask
            min_path_costs, _ = torch.min(c_masked, dim=-1)
            optimal_total_cost = torch.sum(min_path_costs * demands_1d.unsqueeze(0), dim=-1)
        else:
            optimal_total_cost = torch.zeros(
                batch_size, dtype=c_perceived.dtype, device=c_perceived.device
            )
            chunk_size = max(1, 500_000 // max(1, batch_size * num_paths))
            for start in range(0, num_ods, chunk_size):
                end = min(num_ods, start + chunk_size)
                A_chunk = A_OD[start:end]
                d_chunk = demands_1d[start:end]
                c_masked = c_perceived.unsqueeze(1) + (1.0 - A_chunk.unsqueeze(0)) * 1e9
                min_costs, _ = torch.min(c_masked, dim=-1)
                optimal_total_cost = optimal_total_cost + torch.sum(
                    min_costs * d_chunk.unsqueeze(0), dim=-1
                )

        zeta = torch.clamp(current_total_cost - optimal_total_cost, min=0.0)
        return zeta.squeeze(0) if is_1d else zeta

    @staticmethod
    def evaluate_strong_convexity_modulus(
        f: torch.Tensor,
        t0: torch.Tensor,
        C: torch.Tensor,
        alpha: Union[float, torch.Tensor] = 0.15,
        beta: Union[float, torch.Tensor] = 4.0,
        f_min_ratio: float = 0.10,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        r"""
        Computes the analytical global strong convexity modulus m_J over the compact domain Y_0:
            H_{ee}(f_e) = t_{0,e} \alpha_e \beta_e (\beta_e + 1) f_e^{\beta_e - 1} / C_e^{\beta_e}
        """
        f_safe = torch.clamp(f, min=torch.clamp(f_min_ratio * C, min=eps))
        constant_term = t0 * alpha * beta * (beta + 1.0)
        flow_term = torch.pow(f_safe, beta - 1.0)
        cap_term = torch.pow(C + eps, beta)

        hessian_diag = constant_term * flow_term / cap_term

        if hessian_diag.dim() == 1:
            m_J = torch.min(hessian_diag)
        else:
            m_J = torch.min(hessian_diag, dim=-1)[0]

        return torch.clamp(m_J, min=eps)

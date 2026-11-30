r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 1 (Sub-module): Matrix-Free Hutchinson's Trace Estimator
-------------------------------------------------------------------------
Implements Appendix B.3 of the paper:
1. Sobolev Frobenius norm alignment ||\nabla_f \phi_\theta - \nabla_f p^*||_F^2
   via Rademacher VJP probing.
2. Spectral barrier trace estimation Tr(\Phi(\tilde{S}_\theta(f))) via
   polynomial/Krylov matrix-vector probing without instantiating \tilde{S}_\theta.
"""

from typing import Callable
import torch
from torch.autograd import grad
from torch.autograd.functional import jvp


class HutchinsonTraceEstimator:
    """
    Scalable O(|E|)-memory toolkit for Matrix-Free Jacobian and Spectral Trace regularization.
    """

    @staticmethod
    def get_rademacher_like(tensor: torch.Tensor) -> torch.Tensor:
        """
        Generate a Rademacher random vector z in {-1, +1}^d with minimum variance for Hutchinson's trick.
        """
        return (
            torch.randint(0, 2, tensor.shape, dtype=tensor.dtype, device=tensor.device) * 2.0
            - 1.0
        )

    @staticmethod
    def estimate_sobolev_frobenius_penalty(
        policy_fn: Callable[[torch.Tensor], torch.Tensor],
        target_fn: Callable[[torch.Tensor], torch.Tensor],
        f: torch.Tensor,
        num_samples: int = 3,
    ) -> torch.Tensor:
        r"""
        Computes the Sobolev first-order gradient alignment penalty:
            || \nabla_f \phi_\theta(f) - \nabla_f p^*(f) ||_F^2
        using Hutchinson's estimator and Vector-Jacobian Products (vjp).
        """
        if not f.requires_grad:
            raise ValueError("Input flow tensor 'f' must have requires_grad=True to compute VJPs.")

        phi_f = policy_fn(f)
        p_star = target_fn(f)

        batch_size = f.shape[0]
        accumulated_loss = torch.zeros(batch_size, dtype=f.dtype, device=f.device)

        for _ in range(num_samples):
            z = HutchinsonTraceEstimator.get_rademacher_like(f)

            vjp_phi = grad(
                outputs=phi_f,
                inputs=f,
                grad_outputs=z,
                create_graph=True,
                retain_graph=True,
            )[0]

            vjp_pstar = grad(
                outputs=p_star,
                inputs=f,
                grad_outputs=z,
                create_graph=True,
                retain_graph=True,
            )[0]

            residual_vjp = vjp_phi - vjp_pstar
            sq_norm = torch.sum(residual_vjp ** 2, dim=-1)
            accumulated_loss = accumulated_loss + sq_norm

        expected_sq_norm = accumulated_loss / float(num_samples)
        return torch.mean(expected_sq_norm)

    @staticmethod
    def estimate_jacobian_trace(
        func: Callable[[torch.Tensor], torch.Tensor],
        f: torch.Tensor,
        num_samples: int = 5,
    ) -> torch.Tensor:
        r"""
        Estimate Tr(\nabla_f \phi_\theta(f)) \approx \frac{1}{M} \sum_{i=1}^M z_i^T J z_i.
        """
        if not f.requires_grad:
            f = f.detach().requires_grad_(True)

        batch_size = f.shape[0]
        accumulated_trace = torch.zeros(batch_size, dtype=f.dtype, device=f.device)

        for _ in range(num_samples):
            z = HutchinsonTraceEstimator.get_rademacher_like(f)
            _, jvp_val = jvp(func, (f,), (z,), create_graph=True)
            accumulated_trace = accumulated_trace + torch.sum(z * jvp_val, dim=-1)

        return torch.mean(accumulated_trace / float(num_samples))

    @staticmethod
    def estimate_spectral_barrier_trace(
        sym_matvec_fn: Callable[[torch.Tensor], torch.Tensor],
        f: torch.Tensor,
        mu_E: float = 0.2,
        num_samples: int = 4,
    ) -> torch.Tensor:
        r"""
        Implements Appendix B.3 (Eq. B.4):
        Estimates Tr(\Phi(\tilde{S}_\theta(f))) where \Phi(S) = (mu_E I - S)_+^2
        using Rademacher probing vectors z_i and Krylov/polynomial evaluation:
            z_i^T (mu_E I - S)^2 z_i = || (mu_E I - S) z_i ||_2^2
        """
        batch_size = f.shape[0]
        accumulated = torch.zeros(batch_size, dtype=f.dtype, device=f.device)

        for _ in range(num_samples):
            z = HutchinsonTraceEstimator.get_rademacher_like(f)
            S_z = sym_matvec_fn(z)
            # Rayleigh directional curvature along z
            rayleigh_z = torch.sum(z * S_z, dim=-1, keepdim=True) / (
                torch.sum(z * z, dim=-1, keepdim=True) + 1e-8
            )
            violation_mask = torch.sigmoid(10.0 * (mu_E - rayleigh_z))
            shifted_z = (mu_E * z - S_z) * violation_mask
            accumulated = accumulated + torch.sum(shifted_z ** 2, dim=-1)

        return torch.mean(accumulated / float(num_samples))

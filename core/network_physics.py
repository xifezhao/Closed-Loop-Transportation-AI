"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Core Module: Network Physics & Topologies
-------------------------------------------------------------------------
This module defines the fundamental physical environment, including the 
link-path topologies, BPR delay functions, and entropy regularizers. 
It strictly implements the analytical gradients and strong convexity 
moduli required for Theorem 1 and the Sobolev-spectral co-optimization.
"""

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn

from utils.math_utils import SparseTensorUtils


class NetworkPhysics(nn.Module):
    def __init__(
        self,
        link_path_matrix: torch.Tensor,
        free_flow_times: torch.Tensor,
        capacities: torch.Tensor,
        tau: float = 0.1,
        alpha: Union[float, torch.Tensor] = 0.15,
        beta: Union[float, torch.Tensor] = 4.0,
        eps: float = 1e-8,
        use_sparse: bool = False,
        f_min_ratio: float = 0.10,
    ):
        """
        Initialize the physical transportation network operator.

        Args:
            link_path_matrix (Tensor): Incidence matrix A of shape (|E|, |P|), dense or sparse COO.
            free_flow_times (Tensor): Free-flow travel times t_0 of shape (|E|,).
            capacities (Tensor): Link capacities C of shape (|E|,).
            tau (float): Temperature/dispersion parameter for entropy regularization.
            alpha (float or Tensor): BPR parameter(s) alpha (standard: 0.15).
            beta (float or Tensor): BPR parameter(s) beta (standard: 4.0).
            eps (float): Numerical stability threshold.
            use_sparse (bool): Whether to use O(nnz(A)) sparse-dense matmul for link-path mappings.
            f_min_ratio (float): Baseline flow-to-capacity lower bound ratio on compact domain Y_0.
        """
        super(NetworkPhysics, self).__init__()

        self.use_sparse = bool(use_sparse or link_path_matrix.is_sparse)
        if link_path_matrix.is_sparse:
            sparse_A = link_path_matrix.coalesce().float()
            sparse_A_T = sparse_A.t().coalesce()
            # Never materialize dense O(|E|*|P|) tensor for large sparse graphs
            if sparse_A.shape[0] * sparse_A.shape[1] <= 250000 and not use_sparse:
                dense_A = sparse_A.to_dense()
            else:
                dense_A = sparse_A
        else:
            dense_A = link_path_matrix.float()
            sparse_A = SparseTensorUtils.to_sparse_coo(dense_A) if self.use_sparse else None
            sparse_A_T = SparseTensorUtils.to_sparse_coo(dense_A.t().contiguous()) if self.use_sparse else None

        self.register_buffer("A", dense_A)                     # Shape: (|E|, |P|), sparse if large
        self.register_buffer("t0", free_flow_times.float())    # Shape: (|E|,)
        self.register_buffer("C", capacities.float())          # Shape: (|E|,)

        if sparse_A is not None:
            self.register_buffer("A_sparse", sparse_A)
            self.register_buffer("A_T_sparse", sparse_A_T)
        else:
            self.A_sparse = None
            self.A_T_sparse = None

        num_edges = free_flow_times.numel()
        if isinstance(alpha, torch.Tensor):
            alpha_t = alpha.float().reshape(-1)
        else:
            alpha_t = torch.full((num_edges,), float(alpha), dtype=torch.float32, device=free_flow_times.device)

        if isinstance(beta, torch.Tensor):
            beta_t = beta.float().reshape(-1)
        else:
            beta_t = torch.full((num_edges,), float(beta), dtype=torch.float32, device=free_flow_times.device)

        self.register_buffer("alpha_vec", alpha_t)
        self.register_buffer("beta_vec", beta_t)

        self.tau = float(tau)
        self.alpha = float(alpha_t.mean().item())
        self.beta = float(beta_t.mean().item())
        self.eps = float(eps)
        self.f_min_ratio = float(f_min_ratio)

    def compute_link_flow(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map path flows to physical link flows: f = A x.
        Uses O(nnz(A)) sparse multiplication when use_sparse is enabled.
        """
        if self.use_sparse and self.A_sparse is not None:
            return SparseTensorUtils.batched_sparse_dense_matmul(self.A_sparse, x)
        if x.dim() == 1:
            return torch.matmul(self.A, x)
        return torch.matmul(x, self.A.T)

    def link_delay(self, f: torch.Tensor) -> torch.Tensor:
        """
        Compute standard BPR physical link delay:
        t_e(f_e) = t_{0,e} * (1 + alpha_e * (f_e / C_e)^{beta_e})
        """
        flow_capacity_ratio = torch.clamp(f / (self.C + self.eps), min=0.0)
        return self.t0 * (1.0 + self.alpha_vec * torch.pow(flow_capacity_ratio + self.eps, self.beta_vec))

    def link_delay_derivative(self, f: torch.Tensor) -> torch.Tensor:
        """
        Compute first derivative of BPR physical link delay:
        t'_e(f_e) = t_{0,e} * alpha_e * beta_e * (f_e / C_e)^{beta_e - 1} / C_e
        """
        f_safe = torch.clamp(f, min=self.eps)
        return (
            self.t0
            * self.alpha_vec
            * self.beta_vec
            * torch.pow(f_safe / (self.C + self.eps), self.beta_vec - 1.0)
            / (self.C + self.eps)
        )

    def path_delay(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute physical path delay: c(x) = A^T t(A x).
        """
        f = self.compute_link_flow(x)
        t_f = self.link_delay(f)
        if self.use_sparse and self.A_T_sparse is not None:
            return SparseTensorUtils.batched_sparse_dense_matmul(self.A_T_sparse, t_f)
        if t_f.dim() == 1:
            return torch.matmul(self.A.T, t_f)
        return torch.matmul(t_f, self.A)

    def entropy_gradient(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Compute the behavioral dispersion gradient: \nabla_x R(x) = \tau (\ln x + 1).
        Corresponds to Section 3.2.
        """
        x_safe = torch.clamp(x, min=self.eps)
        return self.tau * (torch.log(x_safe) + 1.0)

    def pigouvian_externality_toll(self, f: torch.Tensor) -> torch.Tensor:
        r"""
        Compute the exact Pigouvian marginal externality toll:
            p^*_e(f_e) = f_e * t'_e(f_e) = t_{0,e} * alpha_e * beta_e * (f_e / C_e)^{beta_e}
        So that perceived link cost under toll \phi_\theta(f) satisfies:
            t(f) + \phi_\theta(f) = (t(f) + p^*(f)) + (\phi_\theta(f) - p^*(f))
                                  = \nabla J(f) + \delta_\theta(f)
        """
        flow_capacity_ratio = torch.clamp(f / (self.C + self.eps), min=0.0)
        return self.t0 * self.alpha_vec * self.beta_vec * torch.pow(flow_capacity_ratio + self.eps, self.beta_vec)

    def system_total_marginal_cost(self, f: torch.Tensor) -> torch.Tensor:
        r"""
        Compute total system marginal cost \nabla_f J(f) = t(f) + p^*(f):
            \nabla_{f_e} J(f) = t_{0,e} * [1 + alpha_e * (beta_e + 1) * (f_e / C_e)^{beta_e}]
        """
        return self.link_delay(f) + self.pigouvian_externality_toll(f)

    def system_optimal_marginal_cost(
        self, f: torch.Tensor, externality_only: bool = True
    ) -> torch.Tensor:
        r"""
        Compute the ideal marginal toll target p^*(f) required by Section 7.1 & Theorem 1.

        By default (`externality_only=True`), returns the exact Pigouvian externality toll
        p^*(f) = (\nabla_f t(f))^T f so that t(f) + \phi_\theta(f) = \nabla J(f) + \delta_\theta(f)
        without double-counting t(f). Set `externality_only=False` to obtain \nabla J(f).
        """
        if externality_only:
            return self.pigouvian_externality_toll(f)
        return self.system_total_marginal_cost(f)

    def get_strong_convexity_modulus(
        self,
        f: torch.Tensor,
        f_min_ratio: Optional[float] = None,
        min_floor: Optional[float] = None,
    ) -> torch.Tensor:
        r"""
        Compute the analytical strong convexity modulus m_J(f) of the System Cost J(f)
        over the compact positive operating domain \mathcal{Y}_0 (Section 7.2, Eq. 32).

        Analytical Hessian diagonal:
            H_{ee}(f_e) = 2 t'_e(f_e) + f_e t''_e(f_e)
                        = t_{0,e} * alpha_e * beta_e * (beta_e + 1) * f_e^{beta_e - 1} / C_e^{beta_e}
        """
        ratio = self.f_min_ratio if f_min_ratio is None else float(f_min_ratio)
        floor_val = self.eps if min_floor is None else float(min_floor)

        f_safe = torch.clamp(f, min= torch.clamp(ratio * self.C, min=self.eps))
        hessian_diag = (
            self.t0
            * self.alpha_vec
            * self.beta_vec
            * (self.beta_vec + 1.0)
            * torch.pow(f_safe, self.beta_vec - 1.0)
            / torch.pow(self.C + self.eps, self.beta_vec)
        )

        if hessian_diag.dim() == 1:
            m_J = torch.min(hessian_diag)
        else:
            m_J = torch.min(hessian_diag, dim=-1)[0]

        return torch.clamp(m_J, min=floor_val)

    def system_welfare_cost(self, f: torch.Tensor) -> torch.Tensor:
        r"""
        Compute macroscopic total travel time J(f) = \sum_{e \in E} f_e t_e(f_e).
        """
        t_f = self.link_delay(f)
        return torch.sum(f * t_f, dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Purely physical forward pass returning link flows f = Ax and link delays t(f).
        """
        f = self.compute_link_flow(x)
        t_f = self.link_delay(f)
        return f, t_f

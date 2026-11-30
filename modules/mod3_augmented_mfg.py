r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 3: Spectral Mean-Field Game & Multi-Platform Anti-Oscillation
-------------------------------------------------------------------------
This module addresses the competitive learning dynamics among N independent 
AI routing platforms (Section 6). 

Key Engineering Innovations:
1. Batched Belief Filters: Efficiently tracks the mean-field background flow 
   for multiple platforms using exponential moving averages (Eq. 25).
2. Optimistic Mirror Descent (OMD): Injects a synthetic second-order damping 
   (2 * grad_t - grad_{t-1}) to structurally suppress rotational vector fields 
   and Hopf bifurcations (Eq. 29).
3. Multi-OD Block-Simplex Projection: Mathematically guarantees flow conservation 
   and non-negativity across arbitrary product simplices \mathcal{X} = \prod_{k=1}^K \mathcal{X}_k.
4. Augmented Subspace Penalty: Supports V_crit extracted either in path space
   or in the full augmented state space w = (x, \bar{f}).
"""

from typing import Optional
import torch
import torch.nn as nn


class SpectralMFGController(nn.Module):
    def __init__(
        self,
        num_platforms: int,
        num_edges: int,
        alpha_filter: float = 0.5,
        penalty_c: float = 0.1,
    ):
        r"""
        Initialize the Spectral Mean-Field Game Controller.

        Args:
            num_platforms (int): Number of independent AI controllers (N).
            num_edges (int): Dimension of the physical link space |E|.
            alpha_filter (float): Time constant \alpha for the belief filter (0 < \alpha <= 1).
            penalty_c (float): Coefficient for the critical subspace penalty c.
        """
        super(SpectralMFGController, self).__init__()
        self.num_platforms = int(num_platforms)
        self.num_edges = int(num_edges)
        self.alpha_filter = float(alpha_filter)
        self.penalty_c = float(penalty_c)

        self.register_buffer("mean_field_beliefs", None)
        self.previous_gradients: Optional[torch.Tensor] = None

    def initialize_states(self, batch_size: int, device: torch.device) -> None:
        """
        Initialize beliefs and historical gradients at the start of a simulation episode.
        """
        self.mean_field_beliefs = torch.zeros(
            self.num_platforms, batch_size, self.num_edges, device=device
        )
        self.previous_gradients = None

    def update_belief_filters(self, current_link_flows: torch.Tensor) -> torch.Tensor:
        r"""
        Update the exponential moving average filter for each platform (Eq. 25):
            \bar{f}^{(i)}_{t+1} = (1-\alpha) \bar{f}^{(i)}_t + \alpha \sum_{j \neq i} f^{(j)}_{t+1}
        """
        total_flow = torch.sum(current_link_flows, dim=0)
        background_flows = total_flow.unsqueeze(0) - current_link_flows

        if self.mean_field_beliefs is None or self.mean_field_beliefs.shape != background_flows.shape:
            self.mean_field_beliefs = background_flows.clone()
        else:
            self.mean_field_beliefs = (
                1.0 - self.alpha_filter
            ) * self.mean_field_beliefs + self.alpha_filter * background_flows

        return self.mean_field_beliefs

    def _project_simplex_fast(
        self,
        v: torch.Tensor,
        d: torch.Tensor,
        A_OD: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Fast batched Euclidean projection onto the flow conservation polytope:
        - If `A_OD` is None or |K| == 1: projects onto a single simplex {x >= 0, \sum_p x_p = d}.
        - If `A_OD` has |K| > 1 rows: projects independently onto the product of OD simplices
          \mathcal{X} = \prod_{k=1}^K {x_{P_k} >= 0, \sum_{p \in P_k} x_p = d_k}.
        """
        if A_OD is not None and A_OD.dim() == 2 and A_OD.shape[0] > 1:
            return self._project_multi_od_simplex(v, d, A_OD)

        orig_shape = v.shape
        num_paths = orig_shape[-1]
        v_2d = v.reshape(-1, num_paths)

        if not isinstance(d, torch.Tensor):
            d = torch.tensor(d, device=v.device, dtype=v.dtype)
        d_flat = d.reshape(-1, 1)
        if d_flat.shape[0] == 1 and v_2d.shape[0] > 1:
            d_2d = d_flat.expand(v_2d.shape[0], 1)
        elif d_flat.shape[0] == v_2d.shape[0]:
            d_2d = d_flat
        else:
            # Sum demands across OD pairs if single simplex requested
            d_2d = d.reshape(v_2d.shape[0], -1).sum(dim=-1, keepdim=True)

        u, _ = torch.sort(v_2d, descending=True, dim=-1)
        cssv = torch.cumsum(u, dim=-1)

        rho_vec = torch.arange(1, num_paths + 1, device=v.device, dtype=v.dtype).unsqueeze(0)
        cond = u - (cssv - d_2d) / rho_vec > 0
        rho = torch.sum(cond, dim=-1, keepdim=True)

        gather_idx = (rho.long() - 1).clamp(min=0)
        selected_cssv = torch.gather(cssv, -1, gather_idx)
        theta = (selected_cssv - d_2d) / rho.clamp(min=1).to(v.dtype)

        w_2d = torch.clamp(v_2d - theta, min=0.0)
        return w_2d.reshape(orig_shape)

    def _project_multi_od_simplex(
        self,
        v: torch.Tensor,
        demands: torch.Tensor,
        A_OD: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Project path vector v onto the multi-OD product simplex \prod_{k=1}^K \mathcal{X}_k.
        """
        orig_shape = v.shape
        num_paths = orig_shape[-1]
        num_ods = A_OD.shape[0]
        v_2d = v.reshape(-1, num_paths)
        batch_flat = v_2d.shape[0]

        if not isinstance(demands, torch.Tensor):
            demands = torch.tensor(demands, device=v.device, dtype=v.dtype)
        if demands.numel() == num_ods:
            d_2d = demands.reshape(1, num_ods).expand(batch_flat, num_ods)
        else:
            d_2d = demands.reshape(batch_flat, num_ods)

        out_2d = torch.zeros_like(v_2d)
        for k in range(num_ods):
            mask_k = A_OD[k] > 0.5
            idx_k = torch.nonzero(mask_k, as_tuple=False).squeeze(-1)
            if idx_k.numel() == 0:
                continue
            v_k = v_2d[:, idx_k]
            d_k = d_2d[:, k : k + 1]
            out_2d[:, idx_k] = self._project_simplex_fast(v_k, d_k, A_OD=None)

        return out_2d.reshape(orig_shape)

    def optimistic_mirror_descent_step(
        self,
        current_x: torch.Tensor,
        current_grads: torch.Tensor,
        demands: torch.Tensor,
        eta: float,
        V_crit: Optional[torch.Tensor] = None,
        x_ref: Optional[torch.Tensor] = None,
        A_OD: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Execute the OMD update with the spectral subspace penalty (Section 6.3, Eq. 29):
            x_{t+1} = \Pi_{\mathcal{X}} [ x_t - \eta(2\nabla_t - \nabla_{t-1}) - \eta c P_{crit}(x_t - x_{ref}) ]
        """
        if self.previous_gradients is None:
            omd_direction = current_grads
        else:
            omd_direction = 2.0 * current_grads - self.previous_gradients

        self.previous_gradients = current_grads.detach().clone()
        update_step = omd_direction

        if V_crit is not None and x_ref is not None:
            delta_x = current_x - x_ref
            num_paths = current_x.shape[-1]
            # Support V_crit defined either in path space (|P|, m) or augmented state space (|w|, m)
            if V_crit.shape[0] == num_paths:
                V_path = V_crit
                v_t_delta = torch.matmul(delta_x, V_path)
                penalty_term = torch.matmul(v_t_delta, V_path.T)
            else:
                flat_delta = delta_x.reshape(-1)
                if V_crit.shape[0] >= flat_delta.numel():
                    V_sub = V_crit[: flat_delta.numel(), :]
                    pen_flat = V_sub @ (V_sub.T @ flat_delta)
                    penalty_term = pen_flat.reshape_as(delta_x)
                else:
                    V_path = V_crit[:num_paths, :]
                    penalty_term = torch.matmul(torch.matmul(delta_x, V_path), V_path.T)

            update_step = update_step + self.penalty_c * penalty_term

        x_pre_proj = current_x - float(eta) * update_step
        x_next = self._project_simplex_fast(x_pre_proj, demands, A_OD=A_OD)
        return x_next

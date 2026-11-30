r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Core Module: Dual-Timescale Simulator (Environment)
-------------------------------------------------------------------------
This module manages the coupled dynamical system described in Section 5.1.
It explicitly models the singular perturbation between the fast subsystem 
(AI parameter updates) and the slow subsystem (human behavioral adaptation
via Method of Successive Averages / Logit dynamics), including optional
information delay buffers (h >= 0) and Lyapunov-Krasovskii step control.
"""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn

from .network_physics import NetworkPhysics
from .policy_network import AnonymousLinkPolicy


class DualTimescaleSimulator(nn.Module):
    def __init__(
        self,
        physics: NetworkPhysics,
        ai_policy: AnonymousLinkPolicy,
        A_OD: torch.Tensor,
        demands: torch.Tensor,
        eta_slow: float = 0.05,
        eps_separation: float = 0.1,
        delay_steps: int = 0,
    ):
        r"""
        Initialize the Dual-Timescale Simulator.

        Args:
            physics (NetworkPhysics): The physical network operator t(f).
            ai_policy (AnonymousLinkPolicy): The algorithmic policy \phi_\theta(f).
            A_OD (Tensor): OD-Path incidence matrix of shape (|K|, |P|).
            demands (Tensor): Travel demand d_k for each OD pair, shape (|K|,).
            eta_slow (float): Step size for human behavioral adaptation (MSA).
            eps_separation (float): Timescale separation parameter \epsilon (Eq. 12).
            delay_steps (int): Information delay h (in discrete time steps) for delayed feedback.
        """
        super(DualTimescaleSimulator, self).__init__()

        self.physics = physics
        self.ai_policy = ai_policy

        self.register_buffer("A_OD", A_OD.float())
        self.register_buffer("demands", demands.float())

        self.eta_slow = float(eta_slow)
        self.eps_separation = float(eps_separation)
        self.eta_fast = self.eta_slow / max(self.eps_separation, 1e-8)
        self.delay_steps = max(0, int(delay_steps))

        x_init = self._uniform_initialization()
        self.register_buffer("x_current", x_init)
        self._delay_buffer: List[torch.Tensor] = [
            x_init.detach().clone() for _ in range(self.delay_steps + 1)
        ]

    def reset_state(self, x_init: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Reset slow human flow state and delay history buffer."""
        if x_init is None:
            x_init = self._uniform_initialization()
        self.x_current = x_init.detach().clone()
        self._delay_buffer = [
            self.x_current.detach().clone() for _ in range(self.delay_steps + 1)
        ]
        return self.x_current

    def _uniform_initialization(self) -> torch.Tensor:
        """Initialize path flows uniformly across all available paths for each OD pair."""
        paths_per_od = torch.matmul(
            self.A_OD, torch.ones(self.A_OD.shape[1], device=self.A_OD.device, dtype=self.A_OD.dtype)
        )
        avg_demand_per_path = self.demands / torch.clamp(paths_per_od, min=1.0)
        x_init = torch.matmul(self.A_OD.T, avg_demand_per_path)
        return x_init

    def perceived_path_costs(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Compute the closed-loop perceived path cost:
            c_{\text{perceived}}(x) = A^T [ t(Ax) + \phi_\theta(Ax) ]
        """
        is_1d = x.dim() == 1
        if is_1d:
            x = x.unsqueeze(0)

        f, t_f = self.physics(x)
        phi_f = self.ai_policy(f, capacities=self.physics.C)

        total_link_cost = t_f + phi_f
        c_path = torch.matmul(total_link_cost, self.physics.A)

        if is_1d:
            c_path = c_path.squeeze(0)
        return c_path

    def target_human_response(self, c_path: torch.Tensor) -> torch.Tensor:
        r"""
        Compute the optimal Logit-based Target Flow:
            x_{\text{target}, p} = d_k \frac{\exp(-c_p / \tau)}{\sum_{r \in \mathcal{P}_k} \exp(-c_r / \tau)}
        Strictly restricted to valid paths of each OD pair k via A_OD masking.
        """
        is_1d = c_path.dim() == 1
        if is_1d:
            c_path = c_path.unsqueeze(0)

        c_min = torch.min(c_path, dim=-1, keepdim=True)[0]
        exp_costs = torch.exp(-(c_path - c_min) / max(self.physics.tau, self.physics.eps))

        od_sums = torch.matmul(exp_costs, self.A_OD.T)
        path_denominators = torch.matmul(od_sums, self.A_OD)

        path_probs = exp_costs / (path_denominators + self.physics.eps)
        demand_broadcast = torch.matmul(self.demands.reshape(-1), self.A_OD).unsqueeze(0)

        x_target = demand_broadcast * path_probs
        if is_1d:
            x_target = x_target.squeeze(0)
        return x_target

    def step_human_dynamics(self, eta_override: Optional[float] = None) -> torch.Tensor:
        r"""
        Execute one step of the Slow Subsystem (Human Behavioral Adjustment):
            x_{t+1} = (1 - \eta_{\text{slow}}) x_t + \eta_{\text{slow}} x_{\text{target}}(x_{t-h})
        """
        eta = self.eta_slow if eta_override is None else float(eta_override)
        with torch.no_grad():
            if self.delay_steps > 0 and len(self._delay_buffer) > 0:
                observed_x = self._delay_buffer.pop(0)
            else:
                observed_x = self.x_current

            c_path = self.perceived_path_costs(observed_x)
            x_target = self.target_human_response(c_path)
            self.x_current = (1.0 - eta) * self.x_current + eta * x_target

            if self.delay_steps > 0:
                self._delay_buffer.append(self.x_current.detach().clone())

        return self.x_current

    def forward_simulation_step(
        self,
        ai_optimizer: torch.optim.Optimizer,
        ai_loss: torch.Tensor,
        sync_fast_lr: bool = False,
    ) -> torch.Tensor:
        r"""
        Execute the coupled dual-timescale dynamics (Section 5.1, Eq. 12).
        """
        if sync_fast_lr:
            for group in ai_optimizer.param_groups:
                group["lr"] = self.eta_fast

        ai_optimizer.zero_grad()
        ai_loss.backward()
        ai_optimizer.step()

        current_x = self.step_human_dynamics()
        return current_x

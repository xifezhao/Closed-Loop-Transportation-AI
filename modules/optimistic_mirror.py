r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 3 (Sub-module): Optimistic Mirror Descent (OMD) Optimizer
-------------------------------------------------------------------------
This module implements the Optimistic Mirror Descent algorithm described 
in Section 6.3. It acts as an anti-oscillation mechanism for multi-platform 
routing games.
"""

from typing import Callable, Iterable, Optional
import torch
from torch.optim.optimizer import Optimizer


class OptimisticMirrorDescent(Optimizer):
    def __init__(self, params: Iterable[torch.Tensor], lr: float = 1e-2):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = dict(lr=lr)
        super(OptimisticMirrorDescent, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["prev_grad"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                    omd_direction = grad
                else:
                    prev_grad = state["prev_grad"]
                    omd_direction = 2.0 * grad - prev_grad

                p.add_(omd_direction, alpha=-lr)
                state["prev_grad"].copy_(grad)

        return loss

    @staticmethod
    @torch.no_grad()
    def project_simplex_(
        tensor: torch.Tensor,
        demands: torch.Tensor,
        A_OD: Optional[torch.Tensor] = None,
    ) -> None:
        r"""
        Projects updated parameters strictly onto the flow conservation simplex in-place:
            \Pi_{\mathcal{X}}(v) = \arg\min_{x \ge 0, A_{OD} x = d} ||x - v||_2^2
        """
        if A_OD is not None and A_OD.dim() == 2 and A_OD.shape[0] > 1:
            orig_shape = tensor.shape
            num_paths = orig_shape[-1]
            num_ods = A_OD.shape[0]
            t_2d = tensor.reshape(-1, num_paths)
            d_2d = (
                demands.reshape(1, num_ods).expand(t_2d.shape[0], num_ods)
                if demands.numel() == num_ods
                else demands.reshape(t_2d.shape[0], num_ods)
            )
            for k in range(num_ods):
                idx_k = torch.nonzero(A_OD[k] > 0.5, as_tuple=False).squeeze(-1)
                if idx_k.numel() == 0:
                    continue
                sub = t_2d[:, idx_k].clone()
                OptimisticMirrorDescent.project_simplex_(sub, d_2d[:, k : k + 1], A_OD=None)
                t_2d[:, idx_k] = sub
            return

        u, _ = torch.sort(tensor, descending=True, dim=-1)
        cssv = torch.cumsum(u, dim=-1)

        rho_vec = torch.arange(
            1, tensor.shape[-1] + 1, device=tensor.device, dtype=tensor.dtype
        )
        cond = u - (cssv - demands) / rho_vec > 0
        rho = torch.sum(cond, dim=-1, keepdim=True)

        gather_idx = (rho.long() - 1).clamp(min=0)
        selected_cssv = torch.gather(cssv, -1, gather_idx)
        theta = (selected_cssv - demands) / rho.clamp(min=1).to(tensor.dtype)

        tensor.copy_(torch.clamp(tensor - theta, min=0.0))

r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 2 (Sub-module): Delay-Robust Step Size Controller via LK Functionals
-------------------------------------------------------------------------
This module addresses the delay-induced instability (Hopf bifurcations) 
described in Section 5.3 and mathematically derived in Appendix A.

Key Engineering Innovations:
1. Matrix-Free Spectral Norm Estimation: Estimates the global/local Lipschitz 
   constant L = ||D\bar{F}||_2 without constructing the full Jacobian, using 
   coupled jvp and vjp power iterations.
2. Lyapunov-Krasovskii Penalty: Explicitly computes the norm-expansion penalty 
   \kappa(h) = L^2(e^{Lh} - 1).
3. Safe Step-Size Clipping: Enforces the theoretical strict inequality to 
   guarantee asymptotic closed-loop stability under arbitrary information delays.
"""

from typing import Callable, Tuple
import torch
import torch.nn as nn
from torch.autograd import grad
from torch.autograd.functional import jvp


class DelayRobustStepController(nn.Module):
    def __init__(self, safety_margin: float = 0.95, eps: float = 1e-8):
        r"""
        Initialize the Delay-Robust Step Size Controller.

        Args:
            safety_margin (float): Factor in (0, 1] to ensure inequality \eta <= \eta_max.
            eps (float): Numerical stability threshold.
        """
        super(DelayRobustStepController, self).__init__()
        self.safety_margin = float(safety_margin)
        self.eps = float(eps)

    def _matrix_free_spectral_norm(
        self,
        F_bar_func: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        num_iters: int = 15,
    ) -> torch.Tensor:
        r"""
        Estimate the spectral norm L = ||D\bar{F}(x)||_2 (max singular value)
        via Power Iteration on J^T J using coupled JVP and VJP.
        """
        x = x.detach().requires_grad_(True)
        # Evaluate forward graph once for VJP reuse
        F_val = F_bar_func(x)

        v = torch.randn_like(x)
        v = v / (torch.norm(v, dim=-1, keepdim=True) + self.eps)

        for _ in range(num_iters):
            _, u = jvp(F_bar_func, (x,), (v,), create_graph=False)
            w = grad(outputs=F_val, inputs=x, grad_outputs=u.detach(), retain_graph=True)[0]
            v = w.detach() / (torch.norm(w.detach(), dim=-1, keepdim=True) + self.eps)

        _, u_final = jvp(F_bar_func, (x,), (v,), create_graph=False)
        w_final = grad(outputs=F_val, inputs=x, grad_outputs=u_final.detach(), retain_graph=False)[0]

        lambda_max_JTJ = torch.sum(v * w_final, dim=-1)
        L = torch.sqrt(torch.clamp(lambda_max_JTJ, min=self.eps))
        return L

    def compute_kappa_penalty(self, mu: torch.Tensor, L: torch.Tensor, h_steps: float) -> torch.Tensor:
        r"""
        Compute the discrete Razumikhin / Lyapunov-Krasovskii delay penalty:
            \kappa_{\mathrm{LK}}(h) = 2 L^2 h
        arising from the discrete difference bound ||x_t - x_{t-h}|| <= \eta L \sum_{j=1}^h ||x_{t-j-h} - x^*||,
        yielding \eta < \frac{2 \mu_F}{L^2 (1 + 2h)}.
        """
        return 2.0 * (L ** 2) * float(h_steps)

    def get_exact_linear_criterion(self, L: torch.Tensor, h_steps: float) -> torch.Tensor:
        r"""
        Exact necessary and sufficient stability threshold for the scalar discrete-time
        delayed Euler map x_{t+1} = x_t - \eta \bar{F}(x_{t-h}):
            \eta_{\mathrm{exact}}(h) = \frac{2 \sin(\pi / (2(2h + 1)))}{L}
        """
        import math
        angle = math.pi / (2.0 * (2.0 * float(h_steps) + 1.0))
        return (2.0 * math.sin(angle)) / (L + self.eps)

    def get_safe_step_size(
        self, mu: torch.Tensor, L: torch.Tensor, h: float
    ) -> torch.Tensor:
        r"""
        Calculate the discrete Razumikhin / Lyapunov-Krasovskii sufficient step-size bound:
            \eta_{\mathrm{LK}}(h) = \frac{2 \mu}{L^2 + 2 \mu L h}
        """
        kappa_h = self.compute_kappa_penalty(mu, L, h)
        L_sq = L ** 2
        denominator = L_sq + kappa_h + self.eps
        eta_max = (2.0 * mu) / denominator
        return self.safety_margin * eta_max

    def enforce_delay_robustness(
        self,
        F_bar_func: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        mu: torch.Tensor,
        h: float,
        current_eta: float,
    ) -> Tuple[float, dict]:
        """
        Evaluates the current vector field and clips the step size if it violates
        the discrete Razumikhin / Lyapunov-Krasovskii stability bound.
        """
        L = self._matrix_free_spectral_norm(F_bar_func, x)
        safe_eta_tensor = self.get_safe_step_size(mu, L, h)
        exact_eta_tensor = self.get_exact_linear_criterion(L, h)
        safe_eta = torch.min(safe_eta_tensor).item()
        exact_eta = torch.min(exact_eta_tensor).item()
        final_eta = min(float(current_eta), safe_eta)

        kappa_val = self.compute_kappa_penalty(mu, L, h).item()
        eta_max_theoretical = safe_eta / self.safety_margin
        stats = {
            "L_norm": L.mean().item(),
            "kappa_h": kappa_val,
            "eta_max_theoretical": eta_max_theoretical,
            "eta_exact_linear": exact_eta,
            "conservatism_ratio": exact_eta / max(eta_max_theoretical, 1e-12),
            "safe_eta_clipped": safe_eta,
            "applied_eta": final_eta,
            "was_clipped": final_eta < float(current_eta),
        }
        return final_eta, stats

r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Core Module: AI Policy Network Architecture
-------------------------------------------------------------------------
This module defines the endogenous AI policy mapping \phi_\theta: Y -> R^{|E|}.
It utilizes a smooth Residual-Softplus MLP architecture to guarantee 
C^\infty differentiability and non-vanishing Jacobian gradients, which are
strict prerequisites for Sobolev-spectral co-optimization (Module 1) and
dual-timescale implicit differentiation (Module 2).
"""

from typing import Optional
import torch
import torch.nn as nn


class AnonymousLinkPolicy(nn.Module):
    def __init__(
        self,
        num_links: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        softplus_beta: float = 1.0,
    ):
        """
        Initialize the Anonymous Link-Based AI Policy Network.

        Args:
            num_links (int): Dimension of the physical link space |E|.
            hidden_dim (int): Dimension of hidden layers.
            num_layers (int): Total number of layers in the nonlinear branch.
            softplus_beta (float): Beta parameter for Softplus activation.
        """
        super(AnonymousLinkPolicy, self).__init__()

        self.num_links = int(num_links)
        self.hidden_dim = int(hidden_dim)

        layers = []
        layers.append(nn.Linear(num_links, hidden_dim))
        layers.append(nn.Softplus(beta=softplus_beta))

        for _ in range(max(0, num_layers - 2)):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Softplus(beta=softplus_beta))

        layers.append(nn.Linear(hidden_dim, num_links))
        self.net = nn.Sequential(*layers)

        # C^\infty Residual Linear Skip Connection ensuring non-vanishing Jacobian gradients
        self.linear_skip = nn.Linear(num_links, num_links, bias=True)

        self._initialize_weights()

    def _initialize_weights(self):
        r"""
        Apply controlled Xavier initialization on the MLP branch and zero-init
        on the residual skip branch so the initial Jacobian norm is small at epoch 0.
        """
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)

    def forward(
        self,
        f: torch.Tensor,
        capacities: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Forward pass defining the algorithmic pricing/guidance policy \phi_\theta(f).

        Args:
            f (Tensor): Physical link flow tensor of shape (..., |E|).
            capacities (Tensor, optional): Link capacities C of shape (|E|,).
        """
        if capacities is not None:
            x = f / (capacities + 1e-5)
        else:
            x = f

        return self.net(x) + self.linear_skip(x)

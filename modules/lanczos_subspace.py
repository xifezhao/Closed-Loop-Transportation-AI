r"""
Closed-Loop Mathematical Framework for AI-Driven Transportation Systems
Module 3 (Sub-module): Matrix-Free Lanczos Subspace Extractor
-------------------------------------------------------------------------
This module implements the Implicitly Restarted Lanczos Method (IRLM) 
described in Appendix B.2 and Section 6.2.
"""

from typing import Callable, Tuple
import numpy as np
import torch
from torch.autograd import grad
from torch.autograd.functional import jvp
from scipy.sparse.linalg import LinearOperator, eigsh


class MatrixFreeLanczosExtractor:
    def __init__(self, tol: float = 1e-4, maxiter: int = 1000):
        self.tol = float(tol)
        self.maxiter = int(maxiter)

    @staticmethod
    def _compute_S_aug_v(
        W_alpha_func: Callable[[torch.Tensor], torch.Tensor],
        w: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Compute S_{aug} * v = 0.5 * (J_aug * v + J_aug^T * v) using coupled JVP and VJP.
        """
        _, jvp_v = jvp(W_alpha_func, (w,), (v,), create_graph=False)
        W_val_tracked = W_alpha_func(w)
        vjp_v = grad(outputs=W_val_tracked, inputs=w, grad_outputs=v, retain_graph=False)[0]
        return 0.5 * (jvp_v + vjp_v)

    def extract_critical_subspace(
        self,
        residual_func: Callable[[torch.Tensor], torch.Tensor],
        w_star: torch.Tensor,
        num_eigenvalues: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Extract the m smallest algebraic eigenvalues and eigenvectors (V_crit) of the
        symmetric part of the residual operator Jacobian S_{res} = Sym(\nabla G(w)) = Sym(I - J_{aug}).
        These correspond to the slowest-contracting directions near fixed points.
        """
        W_alpha_func = residual_func
        w_star = w_star.detach().requires_grad_(True)
        w_flat = w_star.view(-1)
        dim = w_flat.shape[0]

        if num_eigenvalues >= dim:
            raise ValueError(
                f"Number of requested eigenvalues ({num_eigenvalues}) must be smaller than state dimension ({dim})."
            )

        device = w_star.device
        dtype = w_star.dtype
        np_dtype = np.float64 if dtype == torch.float64 else np.float32

        def matvec_closure(v_np: np.ndarray) -> np.ndarray:
            v_pt = torch.from_numpy(v_np.astype(np_dtype, copy=False)).to(
                device=device, dtype=dtype
            ).view_as(w_star)
            S_v_pt = self._compute_S_aug_v(W_alpha_func, w_star, v_pt)
            return S_v_pt.detach().cpu().numpy().astype(np_dtype, copy=False).reshape(-1)

        S_operator = LinearOperator((dim, dim), matvec=matvec_closure, dtype=np_dtype)

        # Deterministic starting vector v0 for 100% reproducible ARPACK Lanczos runs
        idx = np.arange(dim, dtype=np_dtype)
        v0 = np.cos(idx * 1.61803398875 + 0.3)

        eigvals_np, V_crit_np = eigsh(
            S_operator,
            k=num_eigenvalues,
            which="SA",
            tol=self.tol,
            maxiter=self.maxiter,
            v0=v0,
        )

        # Canonicalize eigenvector signs (first largest-magnitude entry positive) for determinism
        for j in range(V_crit_np.shape[1]):
            col = V_crit_np[:, j]
            pivot = int(np.argmax(np.abs(col)))
            if col[pivot] < 0:
                V_crit_np[:, j] = -col

        eigenvalues = torch.from_numpy(eigvals_np).to(device=device, dtype=dtype)
        V_crit = torch.from_numpy(V_crit_np).to(device=device, dtype=dtype)
        return eigenvalues, V_crit

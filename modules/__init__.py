"""
Mathematical Theory Modules (1 to 4) for Closed-Loop Transportation AI.
"""

from .mod1_spectral_monotony import SpectralMonotonicityOptimizer
from .hutchinson_trace import HutchinsonTraceEstimator
from .mod2_implicit_adjoint import DualTimescaleImplicitAdjoint
from .delay_lk_bounds import DelayRobustStepController
from .mod3_augmented_mfg import SpectralMFGController
from .optimistic_mirror import OptimisticMirrorDescent
from .lanczos_subspace import MatrixFreeLanczosExtractor
from .mod4_minimax_welfare import MinimaxWelfareOptimizer
from .variational_gap import VariationalGapEvaluator

__all__ = [
    "SpectralMonotonicityOptimizer",
    "HutchinsonTraceEstimator",
    "DualTimescaleImplicitAdjoint",
    "DelayRobustStepController",
    "SpectralMFGController",
    "OptimisticMirrorDescent",
    "MatrixFreeLanczosExtractor",
    "MinimaxWelfareOptimizer",
    "VariationalGapEvaluator"
]

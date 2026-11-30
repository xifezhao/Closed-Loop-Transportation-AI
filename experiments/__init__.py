"""
Numerical Experiments for Closed-Loop Transportation AI Framework (Section 8 and Appendix B).
"""

from .exp1_bifurcation import main as run_exp1_bifurcation
from .exp2_delay_robustness import main as run_exp2_delay_robustness
from .exp3_multi_agent_mfg import main as run_exp3_multi_agent_mfg
from .exp4_welfare_bounds import main as run_exp4_welfare_bounds
from .exp5_scalability import main as run_exp5_scalability

__all__ = [
    "run_exp1_bifurcation",
    "run_exp2_delay_robustness",
    "run_exp3_multi_agent_mfg",
    "run_exp4_welfare_bounds",
    "run_exp5_scalability",
]

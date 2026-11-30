"""
Plot generators for publication-ready figures (PGF/TikZ CSV export & PDF rendering).
"""

from .plot_phase_portrait import (
    generate_data as generate_phase_portrait_data,
    plot_figure_1 as plot_phase_portrait_figure,
)
from .plot_complex_spectrum import (
    generate_data as generate_complex_spectrum_data,
    plot_figure as plot_complex_spectrum_figure,
)
from .plot_stacked_bounds import (
    generate_data as generate_stacked_bounds_data,
    plot_figure as plot_stacked_bounds_figure,
)

__all__ = [
    "generate_phase_portrait_data",
    "plot_phase_portrait_figure",
    "generate_complex_spectrum_data",
    "plot_complex_spectrum_figure",
    "generate_stacked_bounds_data",
    "plot_stacked_bounds_figure",
]

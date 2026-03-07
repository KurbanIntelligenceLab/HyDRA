"""Analysis modules: dimensionality reduction and correlation heatmap."""

from tio2_h2.analysis.dim_reduction import run_staged_reduction
from tio2_h2.analysis.correlation import plot_correlation_heatmap

__all__ = ["run_staged_reduction", "plot_correlation_heatmap"]

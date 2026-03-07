"""Publication-quality figure generation for Phase 1 (Tasks 1.3, 1.6, 1.7 + ESI).

Generates:
  parity_plot.png        — Fig 2: DFT vs ML Eads with error bands (main paper)
  volcano.png            — Fig 5: Eads vs top-SHAP-feature, Verdict coloring (main paper)
  model_comparison.png   — 6-model performance comparison
  ablation.png           — Feature group ablation bar chart
  y_scrambling.png       — ESI: null R² distribution
  learning_curves.png    — ESI: MAE vs training set size
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from tio2_h2.labels import feat_label, group_label, model_label
from tio2_h2.ml.ablation import AblationResult
from tio2_h2.ml.trainer import CVResult
from tio2_h2.ml.validation import YScramblingResult

logger = logging.getLogger(__name__)

# DOE reversible H₂ storage window
DOE_EADS_LOW = -0.60   # eV
DOE_EADS_HIGH = -0.20  # eV

# Verdict color map (0=Poor → 3=Excellent)
VERDICT_COLORS = {
    0: "#d32f2f",  # Poor: red
    1: "#f57c00",  # OK: orange
    2: "#388e3c",  # Good: green
    3: "#1565c0",  # Excellent: dark blue
}
VERDICT_LABELS = {0: "✗ Poor", 1: "⚠ OK", 2: "✓ Good", 3: "★ Excellent"}


def plot_parity(
    y_true: npt.NDArray[np.float64],
    y_pred: npt.NDArray[np.float64],
    elements: pd.Series,
    configs: pd.Series,
    hh_distances: pd.Series,
    output_dir: Path,
) -> None:
    """DFT vs ML parity plot (Fig 2).

    Color by orientation (h2=blue, h2_parallel=orange).
    Star marker for dissociated H₂ (H-H > 1.0 Å).
    ±0.1 and ±0.2 eV bands. Residual histogram inset.
    Outliers annotated by element name.
    """
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)
    residuals = y_pred - y_true

    fig, ax = plt.subplots(figsize=(7, 7))

    # Shaded error bands
    lim_min = float(min(y_true.min(), y_pred.min())) - 0.05
    lim_max = float(max(y_true.max(), y_pred.max())) + 0.05
    x_line = np.linspace(lim_min, lim_max, 200)

    ax.fill_between(x_line, x_line - 0.2, x_line + 0.2, alpha=0.10, color="gray", label="±0.2 eV")
    ax.fill_between(x_line, x_line - 0.1, x_line + 0.1, alpha=0.20, color="steelblue", label="±0.1 eV")
    ax.plot(x_line, x_line, "k--", linewidth=1.2, label="y = x", zorder=5)

    # Scatter: color by orientation, marker by dissociation
    for config_val, color, label in [
        ("h2", "#1565c0", "⊥ (perpendicular)"),
        ("h2_parallel", "#e65100", "∥ (parallel)"),
    ]:
        mask = configs.values == config_val
        dissociated = hh_distances.values[mask] > 1.0

        # Intact H₂ (circles)
        intact = ~dissociated
        if intact.any():
            ax.scatter(
                y_true[mask][intact], y_pred[mask][intact],
                c=color, marker="o", s=60, alpha=0.85,
                edgecolors="white", linewidths=0.5,
                label=f"{label} (molecular)", zorder=6,
            )
        # Dissociated H₂ (stars)
        if dissociated.any():
            ax.scatter(
                y_true[mask][dissociated], y_pred[mask][dissociated],
                c=color, marker="*", s=120, alpha=0.90,
                edgecolors="white", linewidths=0.5,
                label=f"{label} (dissociated)", zorder=7,
            )

    # Annotate outliers: |residual| > 0.15 eV
    outlier_mask = np.abs(residuals) > 0.15
    for i in np.where(outlier_mask)[0]:
        ax.annotate(
            str(elements.iloc[i]),
            xy=(float(y_true[i]), float(y_pred[i])),
            xytext=(5, 5), textcoords="offset points",
            fontsize=7, color="black", alpha=0.8,
        )

    ax.set_xlabel("DFT-computed E$_{ads}$ (eV)", fontsize=12)
    ax.set_ylabel("ML-predicted E$_{ads}$ (eV)", fontsize=12)
    ax.set_title("ML Parity Plot — Adsorption Energy", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3, linestyle="--")

    # Performance metrics text box
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals**2)))
    r2 = float(1 - np.var(y_pred - y_true) / np.var(y_true))
    ax.text(
        0.03, 0.97,
        f"MAE = {mae:.3f} eV\nRMSE = {rmse:.3f} eV\nR² = {r2:.3f}",
        transform=ax.transAxes, fontsize=9,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    # Residual histogram inset
    ax_inset = inset_axes(ax, width="35%", height="30%", loc="lower right")
    ax_inset.hist(residuals, bins=15, color="#2196F3", edgecolor="white", linewidth=0.5)
    ax_inset.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax_inset.set_xlabel("Residual (eV)", fontsize=7)
    ax_inset.set_ylabel("Count", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.set_title("Residuals", fontsize=7)

    plt.tight_layout()
    out_path = output_dir / "parity_plot.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved parity plot: %s", out_path)


def plot_volcano(
    df_ml: pd.DataFrame,
    top_shap_feature: str,
    output_dir: Path,
) -> None:
    """Volcano/activity map (Fig 5).

    X-axis: top SHAP feature. Y-axis: Eads (eV).
    Color: Verdict (0=Poor red, 3=Excellent blue).
    DOE window shaded. Element annotations for Verdict ≥ 2.
    """
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]
    from matplotlib.patches import Patch  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)

    eads = df_ml["Eads"].values
    feat_vals = df_ml[top_shap_feature].fillna(df_ml[top_shap_feature].median()).values
    verdicts = df_ml["Verdict"].fillna(0).values.astype(int)
    elements = df_ml["Element"].values

    fig, ax = plt.subplots(figsize=(8, 6))

    # DOE window horizontal band
    ax.axhspan(DOE_EADS_LOW, DOE_EADS_HIGH, alpha=0.12, color="green",
               label="DOE window (−0.20 to −0.60 eV)", zorder=1)
    ax.axhline(DOE_EADS_LOW, color="green", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(DOE_EADS_HIGH, color="green", linestyle="--", linewidth=0.8, alpha=0.6)

    # Dissociation boundary if x-axis is hh_distance
    if top_shap_feature == "hh_distance":
        ax.axvline(1.0, color="purple", linestyle=":", linewidth=1.2, alpha=0.7,
                   label="H-H = 1.0 Å (dissociation)")

    # Scatter by Verdict
    for verdict_val in [0, 1, 2, 3]:
        mask = verdicts == verdict_val
        if not mask.any():
            continue
        ax.scatter(
            feat_vals[mask], eads[mask],
            c=VERDICT_COLORS[verdict_val],
            label=VERDICT_LABELS[verdict_val],
            s=70, alpha=0.85, edgecolors="white", linewidths=0.6,
            zorder=4 + verdict_val,
        )
        # Annotate promising dopants (Good + Excellent)
        if verdict_val >= 2:
            for x, y_val, el in zip(feat_vals[mask], eads[mask], elements[mask]):
                ax.annotate(
                    str(el),
                    xy=(float(x), float(y_val)),
                    xytext=(4, 4), textcoords="offset points",
                    fontsize=8, fontweight="bold", color=VERDICT_COLORS[verdict_val],
                )

    ax.set_xlabel(feat_label(top_shap_feature), fontsize=12)
    ax.set_ylabel("E$_{ads}$ (eV)", fontsize=12)
    ax.set_title("Screening Map: E$_{ads}$ vs Top Descriptor", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="best", framealpha=0.9)
    ax.grid(alpha=0.3, linestyle="--")

    plt.tight_layout()
    out_path = output_dir / "volcano.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved volcano plot: %s", out_path)


def plot_model_comparison(
    results: list[CVResult],
    output_dir: Path,
) -> None:
    """Bar chart comparing 6 models: MAE and RMSE with 95% CI error bars."""
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)
    sorted_results = sorted(results, key=lambda r: r.rmse_mean)
    names = [model_label(r.model_name) for r in sorted_results]
    mae_means = [r.mae_mean for r in sorted_results]
    mae_errs = [r.mae_std for r in sorted_results]
    rmse_means = [r.rmse_mean for r in sorted_results]
    rmse_errs = [r.rmse_std for r in sorted_results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, means, errs, ylabel, color in [
        (axes[0], mae_means, mae_errs, "MAE (eV)", "#2196F3"),
        (axes[1], rmse_means, rmse_errs, "RMSE (eV)", "#f44336"),
    ]:
        x = np.arange(len(names))
        bars = ax.bar(x, means, yerr=errs, capsize=5, color=color, alpha=0.8,
                      edgecolor="white", linewidth=0.5, error_kw={"linewidth": 1.5})
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"Model Comparison: {ylabel}", fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.4, linestyle="--")
        # Value labels
        for bar_item, val in zip(bars, means):
            ax.text(
                bar_item.get_x() + bar_item.get_width() / 2,
                bar_item.get_height() + 0.002,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8,
            )

    plt.suptitle("6-Model CV Performance (10×5-fold Grouped CV)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = output_dir / "model_comparison.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved model comparison: %s", out_path)


def plot_ablation(
    results: list[AblationResult],
    output_dir: Path,
) -> None:
    """Horizontal bar chart of ΔRMSE for each feature group ablation."""
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)
    sorted_r = sorted(results, key=lambda r: r.delta_rmse, reverse=True)
    names = [group_label(r.group_name) for r in sorted_r]
    deltas = [r.delta_rmse for r in sorted_r]
    colors = ["#f44336" if d > 0 else "#9e9e9e" for d in deltas]

    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, deltas, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("ΔRMSE (eV) — positive = group carries signal", fontsize=11)
    ax.set_title("Feature Group Ablation Study", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.4, linestyle="--")

    # Value labels
    for pos, delta in zip(y_pos, deltas):
        ax.text(
            delta + (0.001 if delta >= 0 else -0.001),
            pos,
            f"{delta:+.4f}",
            va="center", ha="left" if delta >= 0 else "right",
            fontsize=8,
        )

    plt.tight_layout()
    out_path = output_dir / "ablation.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved ablation chart: %s", out_path)


def plot_y_scrambling(
    result: YScramblingResult,
    output_dir: Path,
) -> None:
    """Histogram of permuted R² null distribution vs real R² (ESI figure)."""
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(
        result.permuted_r2s, bins=40,
        color="#9e9e9e", edgecolor="white", linewidth=0.5,
        alpha=0.85, label="Permuted R² (null distribution)",
    )
    ax.axvline(result.real_r2, color="#f44336", linewidth=2.0,
               label=f"Real R² = {result.real_r2:.4f}", zorder=5)
    ax.axvline(result.percentile_99, color="#1565c0", linewidth=1.5,
               linestyle="--", label=f"99th pct = {result.percentile_99:.4f}", zorder=4)

    ax.set_xlabel("R² (cross-validated)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    status = "✓ Passes" if result.passes_test else "✗ Fails"
    ax.set_title(
        f"Y-Scrambling Validation — p = {result.p_value:.4f} ({status})",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, linestyle="--")

    plt.tight_layout()
    out_path = output_dir / "y_scrambling.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved y-scrambling plot: %s", out_path)


def plot_learning_curves(
    lc_data: dict[int, tuple[float, float]],
    output_dir: Path,
) -> None:
    """MAE vs training set size (ESI figure)."""
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)
    sizes = sorted(lc_data.keys())
    means = [lc_data[s][0] for s in sizes]
    stds = [lc_data[s][1] for s in sizes]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(sizes, means, yerr=stds, marker="o", color="#2196F3",
                linewidth=2.0, capsize=5, markersize=7, label="Test MAE")
    ax.fill_between(sizes,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.2, color="#2196F3")

    ax.set_xlabel("Training Set Size (rows)", fontsize=12)
    ax.set_ylabel("MAE (eV)", fontsize=12)
    ax.set_title("Learning Curve — Dataset Sufficiency Check", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_xticks(sizes)

    plt.tight_layout()
    out_path = output_dir / "learning_curves.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved learning curves: %s", out_path)

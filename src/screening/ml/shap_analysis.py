"""SHAP analysis for best model (Task 1.4).

Generates:
  - SHAP beeswarm plot (Fig 3a): feature importance + direction
  - SHAP dependence plots (Fig 3b): top-5 features with interaction coloring
  - SHAP bar plot (Fig 3c): mean |SHAP value| ranking

Uses TreeExplainer for RF/XGBoost, LinearExplainer for ElasticNet,
and PermutationExplainer for GPR/RF-SISSO (n=60 makes this feasible).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import shap  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline

from screening.labels import feat_label
from screening.ml.cv_strategy import ModelName, NDArrayFloat

logger = logging.getLogger(__name__)


@dataclass
class SHAPResult:
    """SHAP values and derived statistics for one fitted model."""

    shap_values: NDArrayFloat          # shape (n_samples, n_features)
    feature_names: list[str]
    mean_abs_shap: pd.Series           # sorted by descending importance
    top_feature: str                   # highest mean |SHAP|
    X_display: NDArrayFloat            # original (pre-pipeline) feature matrix


@dataclass
class SHAPInteractionResult:
    """SHAP interaction values for tree-based models (RF, XGBoost).

    interaction_values: (n_samples, n_features, n_features) — raw SHAP interactions.
    mean_abs_interaction: (n_features, n_features) — mean |interaction| for heatmap.
    feature_names: display names aligned with interaction matrix axes.
    """

    interaction_values: NDArrayFloat   # (n_samples, n_features, n_features)
    mean_abs_interaction: NDArrayFloat  # (n_features, n_features)
    feature_names: list[str]


def compute_shap(
    pipeline: Pipeline,
    X: NDArrayFloat,
    feature_names: list[str],
    model_name: ModelName,
) -> SHAPResult:
    """Compute SHAP values for the fitted pipeline.

    Dispatches to the appropriate SHAP explainer based on model type.
    X is the raw feature matrix (before imputer/scaler in the pipeline).

    Args:
        pipeline: Fitted sklearn Pipeline with steps imputer → scaler → model.
        X: Raw feature matrix (n_samples, n_features), before pipeline transforms.
        feature_names: Names for each column in X.
        model_name: Used to select the appropriate SHAP explainer.

    Returns:
        SHAPResult with shap_values and sorted feature importance.
    """
    # Transform X through imputer + scaler (all steps except the model)
    preprocessor = pipeline[:-1]  # Pipeline slice: imputer + scaler
    X_transformed: NDArrayFloat = preprocessor.transform(X)
    model = pipeline.named_steps["model"]

    logger.info("Computing SHAP values for model: %s", model_name)

    raw_shap: NDArrayFloat

    if model_name in ("rf", "xgboost"):
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X_transformed)
        raw_shap = np.array(explanation.values, dtype=np.float64)

    elif model_name == "elasticnet":
        explainer_linear = shap.LinearExplainer(model, X_transformed)
        explanation = explainer_linear(X_transformed)
        raw_shap = np.array(explanation.values, dtype=np.float64)

    else:
        # GPR, RF-SISSO: use PermutationExplainer (exact, feasible at n=60)
        predict_fn = pipeline.predict
        # Background: use median of training data
        background = shap.sample(X, min(20, len(X)))
        perm_explainer = shap.PermutationExplainer(predict_fn, background)
        explanation = perm_explainer(X)
        raw_shap = np.array(explanation.values, dtype=np.float64)

    # Ensure 2D (n_samples, n_features)
    if raw_shap.ndim == 1:
        raw_shap = raw_shap.reshape(-1, 1)

    mean_abs = pd.Series(
        np.abs(raw_shap).mean(axis=0),
        index=feature_names,
    ).sort_values(ascending=False)

    top_feature = str(mean_abs.index[0])
    logger.info("Top SHAP feature: %s (mean |SHAP|=%.4f)", top_feature, float(mean_abs.iloc[0]))

    return SHAPResult(
        shap_values=raw_shap,
        feature_names=[feat_label(f) for f in feature_names],  # display names for plots
        mean_abs_shap=mean_abs,   # indexed by raw names for top_feature / file naming
        top_feature=top_feature,  # raw column name (used for df_ml lookup)
        X_display=X,
    )


def plot_shap_beeswarm(
    result: SHAPResult,
    output_dir: Path,
    max_display: int = 15,
) -> None:
    """Publication-quality SHAP beeswarm plot."""
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))

    explanation = shap.Explanation(
        values=result.shap_values,
        data=result.X_display,
        feature_names=result.feature_names,
    )
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)

    plt.title("SHAP Feature Importance (Beeswarm)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = output_dir / "shap_beeswarm.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP beeswarm: %s", out_path)


def plot_shap_bar(result: SHAPResult, output_dir: Path) -> None:
    """Bar plot of mean |SHAP value| per feature (top 15)."""
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)
    top15 = result.mean_abs_shap.head(15)

    fig, ax = plt.subplots(figsize=(7, 6))
    bars = ax.barh(
        range(len(top15)),
        top15.values[::-1],
        color="#2196F3",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15.index[::-1], fontsize=10)
    ax.set_xlabel("Mean |SHAP Value| (eV)", fontsize=11)
    ax.set_title("Feature Importance (SHAP)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.4, linestyle="--")
    ax.set_xlim(left=0)

    plt.tight_layout()
    out_path = output_dir / "shap_bar.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP bar: %s", out_path)



def compute_shap_interactions(
    pipeline: Pipeline,
    X: NDArrayFloat,
    feature_names: list[str],
    model_name: ModelName,
) -> SHAPInteractionResult:
    """Compute SHAP interaction values for tree-based models (RF, XGBoost only).

    Uses shap.TreeExplainer.shap_interaction_values() which returns a 3D array
    of shape (n_samples, n_features, n_features). Diagonal entries are the main
    effects; off-diagonal entries are pairwise interaction effects.

    Args:
        pipeline: Fitted sklearn Pipeline (imputer → scaler → model).
        X: Raw feature matrix (n_samples, n_features), before pipeline transforms.
        feature_names: Column names for X.
        model_name: Must be "rf" or "xgboost"; raises ValueError otherwise.

    Returns:
        SHAPInteractionResult with raw interaction array and mean |interaction| matrix.
    """
    if model_name not in ("rf", "xgboost"):
        raise ValueError(
            f"SHAP interaction values require TreeExplainer; got model '{model_name}'. "
            "Only 'rf' and 'xgboost' are supported."
        )

    preprocessor = pipeline[:-1]
    X_transformed: NDArrayFloat = preprocessor.transform(X)
    model = pipeline.named_steps["model"]

    logger.info("Computing SHAP interaction values for model: %s", model_name)
    explainer = shap.TreeExplainer(model)
    raw_interactions: NDArrayFloat = np.array(
        explainer.shap_interaction_values(X_transformed), dtype=np.float64
    )  # shape: (n_samples, n_features, n_features)

    mean_abs: NDArrayFloat = np.abs(raw_interactions).mean(axis=0)
    display_names = [feat_label(f) for f in feature_names]

    logger.info(
        "SHAP interactions computed: shape %s, top pair: %s × %s",
        raw_interactions.shape,
        display_names[int(np.unravel_index(np.argmax(mean_abs - np.diag(np.diag(mean_abs))), mean_abs.shape)[0])],
        display_names[int(np.unravel_index(np.argmax(mean_abs - np.diag(np.diag(mean_abs))), mean_abs.shape)[1])],
    )

    return SHAPInteractionResult(
        interaction_values=raw_interactions,
        mean_abs_interaction=mean_abs,
        feature_names=display_names,
    )


def plot_shap_interaction_heatmap(
    result: SHAPInteractionResult,
    output_dir: Path,
) -> None:
    """Heatmap of mean |SHAP interaction| values (n_features × n_features).

    Diagonal entries (main effects) are masked so off-diagonal pairwise
    interactions dominate the color scale.
    """
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]
    import seaborn as sns  # type: ignore[import-untyped]

    output_dir.mkdir(parents=True, exist_ok=True)

    n = len(result.feature_names)
    matrix = result.mean_abs_interaction.copy()
    # Zero out diagonal so off-diagonal interactions dominate colormap
    np.fill_diagonal(matrix, 0.0)

    fig, ax = plt.subplots(figsize=(max(6, n * 0.65), max(5, n * 0.6)))
    sns.heatmap(
        matrix,
        xticklabels=result.feature_names,
        yticklabels=result.feature_names,
        cmap="YlOrRd",
        annot=n <= 12,
        fmt=".3f",
        linewidths=0.4,
        ax=ax,
        cbar_kws={"label": "Mean |SHAP Interaction| (eV)"},
    )
    ax.set_title("SHAP Pairwise Interaction Values", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    out_path = output_dir / "shap_interaction_heatmap.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved SHAP interaction heatmap: %s", out_path)



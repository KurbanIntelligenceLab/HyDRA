"""Phase 1 ML pipeline orchestrator.

Runs Tasks 1.1–1.7 in sequence:
  1.1  train_all_models()       — 6 models, 10×5 grouped nested CV
  1.2  run_y_scrambling()       — 500 permutations, null R² distribution
  1.2  run_learning_curves()    — MAE vs training set size
  1.3  plot_parity()            — DFT vs ML Eads (main paper figure)
  1.4  compute_shap()           — SHAP beeswarm + dependence + bar
  1.5  run_rf_sisso()           — symbolic expression + CV performance
  1.6  run_ablation()           — 7-group feature ablation
  1.7  plot_volcano()           — activity map (main paper figure)
  save  model_comparison.csv, model_predictions.csv, outputs/ml/

Usage:
    uv run python -m tio2_h2.ml_pipeline          # use cache if available
    uv run python -m tio2_h2.ml_pipeline --force  # re-train everything
    uv run python -m tio2_h2.ml_pipeline --figs   # regenerate figures only (requires cache)
"""

from __future__ import annotations

import asyncio
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tio2_h2.ml.ablation import ablation_to_dataframe, run_ablation
from tio2_h2.ml.cv_strategy import get_groups
from tio2_h2.ml.figures import (
    plot_ablation,
    plot_learning_curves,
    plot_model_comparison,
    plot_parity,
    plot_volcano,
    plot_y_scrambling,
)
from tio2_h2.ml.shap_analysis import (
    compute_shap,
    plot_shap_bar,
    plot_shap_beeswarm,
    plot_shap_dependence,
)
from tio2_h2.ml.sisso import run_rf_sisso, save_sisso_result
from tio2_h2.ml.trainer import (
    FEATURE_COLS,
    refit_on_all_data,
    results_to_dataframe,
    select_best_model,
    train_all_models,
)
from tio2_h2.ml.validation import run_learning_curves, run_y_scrambling
from tio2_h2.ml.models import get_model_specs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("outputs")
ML_DIR = OUTPUT_DIR / "ml"
FIG_DIR = OUTPUT_DIR / "figures"
CACHE_DIR = ML_DIR / "cache"
MASTER_DATASET = OUTPUT_DIR / "master_dataset_reduced.csv"
FULL_DATASET = OUTPUT_DIR / "master_dataset.csv"

# ── Cache helpers ──────────────────────────────────────────────────────────────

def _cache_valid(cache_file: Path, source: Path) -> bool:
    """Return True if cache file exists and is newer than the source dataset."""
    return cache_file.exists() and cache_file.stat().st_mtime >= source.stat().st_mtime


def _save(obj: object, name: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Cached %s → %s", name, CACHE_DIR / f"{name}.pkl")


def _load(name: str) -> Any:  # Any is necessary: pickle.load is inherently untyped
    with open(CACHE_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)  # noqa: S301


def load_ml_subset(use_reduced: bool = True) -> pd.DataFrame:
    """Load master dataset and filter to ML-labeled rows.

    Filters:
    - Config in ['h2', 'h2_parallel'] — bare rows are reference only
    - Element != 'pristine' — pristine excluded from training

    Returns 60 rows: 30 dopants × 2 orientations.
    """
    path = MASTER_DATASET if use_reduced else FULL_DATASET
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run Phase 0 first: "
            "uv run python -m tio2_h2.pipeline"
        )

    df = pd.read_csv(path)
    df_ml = df[
        df["Config"].isin(["h2", "h2_parallel"]) &
        (df["Element"] != "pristine") &
        df["Eads"].notna()
    ].reset_index(drop=True)

    n_expected = 62
    if len(df_ml) != n_expected:
        logger.warning(
            "Expected %d ML rows, got %d. Check dataset integrity.",
            n_expected, len(df_ml),
        )
    else:
        logger.info("Loaded ML subset: %d rows × %d columns", len(df_ml), len(df_ml.columns))

    n_groups = df_ml["Element"].nunique()
    logger.info("Groups (dopants): %d", n_groups)
    return df_ml


async def _run_ml_pipeline(*, use_cache: bool = True, figs_only: bool = False) -> None:
    """Execute Phase 1 tasks 1.1–1.7 asynchronously.

    Args:
        use_cache: Load cached intermediate results when available and fresh.
        figs_only: Skip all training/computation; only regenerate figures from cache.
                   Raises RuntimeError if cache is missing.
    """
    ML_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────────
    logger.info("=== Loading ML subset ===")
    df_ml = load_ml_subset(use_reduced=True)

    available_features = [c for c in FEATURE_COLS if c in df_ml.columns]
    logger.info("Features available: %d / %d", len(available_features), len(FEATURE_COLS))

    X_raw = df_ml[available_features].values.astype(np.float64)
    y = df_ml["Eads"].values.astype(np.float64)
    groups = get_groups(df_ml)

    source = MASTER_DATASET  # cache freshness reference

    # ── Task 1.1: Train all 6 models with nested grouped CV ───────────────────
    cv_cache = CACHE_DIR / "cv_results.pkl"
    if not figs_only and use_cache and _cache_valid(cv_cache, source):
        logger.info("=== Task 1.1: Loading cv_results from cache ===")
        cv_results = _load("cv_results")
    elif figs_only:
        if not cv_cache.exists():
            raise RuntimeError("--figs requires cached cv_results. Run without --figs first.")
        logger.info("=== Task 1.1: Loading cv_results from cache (--figs mode) ===")
        cv_results = _load("cv_results")
    else:
        logger.info("=== Task 1.1: Training 6 models (10×5 grouped nested CV) ===")
        cv_results = await train_all_models(df_ml, feature_cols=available_features)
        _save(cv_results, "cv_results")

    best_result = select_best_model(cv_results)
    logger.info(
        "Best model: %s (RMSE=%.4f±%.4f eV)",
        best_result.model_name, best_result.rmse_mean, best_result.rmse_std,
    )

    # Save model comparison table
    comparison_df = results_to_dataframe(cv_results)
    comparison_df.to_csv(ML_DIR / "model_comparison.csv", index=False)

    # Save OOF predictions
    pred_rows = []
    for r in cv_results:
        for i, (yt, yp) in enumerate(zip(y, r.oof_predictions)):
            pred_rows.append({
                "model": r.model_name,
                "sample_idx": i,
                "element": df_ml["Element"].iloc[i],
                "config": df_ml["Config"].iloc[i],
                "y_true": float(yt),
                "y_pred": float(yp),
            })
    pd.DataFrame(pred_rows).to_csv(ML_DIR / "model_predictions.csv", index=False)

    # ── Task 1.2: Statistical validation ──────────────────────────────────────
    best_spec = next(s for s in get_model_specs() if s.name == best_result.model_name)
    val_cache = CACHE_DIR / "validation.pkl"

    if not figs_only and use_cache and _cache_valid(val_cache, source):
        logger.info("=== Task 1.2: Loading validation results from cache ===")
        scramble_result, lc_data = _load("validation")
    elif figs_only:
        if not val_cache.exists():
            raise RuntimeError("--figs requires cached validation. Run without --figs first.")
        logger.info("=== Task 1.2: Loading validation results from cache (--figs mode) ===")
        scramble_result, lc_data = _load("validation")
    else:
        logger.info("=== Task 1.2: Y-scrambling and learning curves ===")
        y_scramble_task = asyncio.create_task(
            run_y_scrambling(best_spec, X_raw, y, groups, n_permutations=500)
        )
        learning_curve_task = asyncio.create_task(
            run_learning_curves(best_spec, X_raw, y, groups)
        )
        scramble_result, lc_data = await asyncio.gather(y_scramble_task, learning_curve_task)
        _save((scramble_result, lc_data), "validation")

    logger.info(
        "Y-scrambling: real R²=%.4f, 99th pct=%.4f, passes=%s",
        scramble_result.real_r2, scramble_result.percentile_99, scramble_result.passes_test,
    )

    # ── Task 1.3: Parity plot ─────────────────────────────────────────────────
    logger.info("=== Task 1.3: Parity plot ===")
    best_oof = best_result.oof_predictions
    hh_col = "hh_distance" if "hh_distance" in df_ml.columns else None
    hh_distances: pd.Series = (
        df_ml[hh_col] if hh_col else pd.Series(np.zeros(len(df_ml)))
    )
    plot_parity(
        y_true=y,
        y_pred=best_oof,
        elements=df_ml["Element"],
        configs=df_ml["Config"],
        hh_distances=hh_distances,
        output_dir=FIG_DIR,
    )

    # ── Task 1.4: SHAP analysis ────────────────────────────────────────────────
    shap_cache = CACHE_DIR / "shap_result.pkl"

    if not figs_only and use_cache and _cache_valid(shap_cache, source):
        logger.info("=== Task 1.4: Loading SHAP result from cache ===")
        shap_result = _load("shap_result")
    elif figs_only:
        if not shap_cache.exists():
            raise RuntimeError("--figs requires cached shap_result. Run without --figs first.")
        logger.info("=== Task 1.4: Loading SHAP result from cache (--figs mode) ===")
        shap_result = _load("shap_result")
    else:
        logger.info("=== Task 1.4: SHAP analysis ===")
        fitted_pipeline = await asyncio.to_thread(
            refit_on_all_data, best_result, df_ml, available_features
        )
        shap_result = await asyncio.to_thread(
            compute_shap, fitted_pipeline, X_raw, available_features, best_result.model_name
        )
        np.save(ML_DIR / "shap_values.npy", shap_result.shap_values)
        _save(shap_result, "shap_result")

    await asyncio.to_thread(plot_shap_beeswarm, shap_result, FIG_DIR)
    await asyncio.to_thread(plot_shap_bar, shap_result, FIG_DIR)
    await asyncio.to_thread(plot_shap_dependence, shap_result, df_ml, FIG_DIR)

    # ── Task 1.5: RF-SISSO symbolic regression ────────────────────────────────
    sisso_cache = CACHE_DIR / "sisso_result.pkl"

    if not figs_only and use_cache and _cache_valid(sisso_cache, source):
        logger.info("=== Task 1.5: Loading RF-SISSO result from cache ===")
        sisso_result = _load("sisso_result")
    elif figs_only:
        if not sisso_cache.exists():
            raise RuntimeError("--figs requires cached sisso_result. Run without --figs first.")
        logger.info("=== Task 1.5: Loading RF-SISSO result from cache (--figs mode) ===")
        sisso_result = _load("sisso_result")
    else:
        logger.info("=== Task 1.5: RF-SISSO symbolic regression ===")
        sisso_result = await asyncio.to_thread(run_rf_sisso, df_ml, available_features)
        _save(sisso_result, "sisso_result")

    save_sisso_result(sisso_result, ML_DIR)

    # ── Task 1.6: Feature group ablation ─────────────────────────────────────
    ablation_cache = CACHE_DIR / "ablation_results.pkl"

    if not figs_only and use_cache and _cache_valid(ablation_cache, source):
        logger.info("=== Task 1.6: Loading ablation results from cache ===")
        ablation_results = _load("ablation_results")
    elif figs_only:
        if not ablation_cache.exists():
            raise RuntimeError("--figs requires cached ablation_results. Run without --figs first.")
        logger.info("=== Task 1.6: Loading ablation results from cache (--figs mode) ===")
        ablation_results = _load("ablation_results")
    else:
        logger.info("=== Task 1.6: Feature group ablation ===")
        ablation_results = await run_ablation(
            spec=best_spec,
            df_ml=df_ml,
            all_feature_cols=available_features,
            baseline_rmse=best_result.rmse_mean,
        )
        _save(ablation_results, "ablation_results")

    ablation_df = ablation_to_dataframe(ablation_results)
    ablation_df.to_csv(ML_DIR / "ablation_results.csv", index=False)

    # ── Task 1.7: Volcano / activity map ─────────────────────────────────────
    logger.info("=== Task 1.7: Volcano/activity map ===")
    top_feat = shap_result.top_feature
    if top_feat in df_ml.columns:
        plot_volcano(df_ml, top_feat, FIG_DIR)
    else:
        logger.warning("Top SHAP feature '%s' not in df_ml — skipping volcano plot", top_feat)

    # ── All figures ───────────────────────────────────────────────────────────
    logger.info("=== Generating summary figures ===")
    plot_model_comparison(cv_results, FIG_DIR)
    plot_y_scrambling(scramble_result, FIG_DIR)
    plot_learning_curves(lc_data, FIG_DIR)
    plot_ablation(ablation_results, FIG_DIR)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=== Phase 1 Complete ===")
    logger.info("Best model: %s", best_result.model_name)
    logger.info("  MAE  = %.4f ± %.4f eV", best_result.mae_mean, best_result.mae_std)
    logger.info("  RMSE = %.4f ± %.4f eV", best_result.rmse_mean, best_result.rmse_std)
    logger.info("  R²   = %.4f ± %.4f", best_result.r2_mean, best_result.r2_std)
    logger.info("Y-scrambling: %s (p=%.4f)", "PASS" if scramble_result.passes_test else "FAIL", scramble_result.p_value)
    logger.info("RF-SISSO: %s", sisso_result.expression)
    logger.info("Top SHAP feature: %s", shap_result.top_feature)
    logger.info("Outputs: %s", ML_DIR)
    logger.info("Figures: %s", FIG_DIR)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON (10×5 Grouped Nested CV)")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print()
    print(f"RF-SISSO: {sisso_result.expression}  (MAE={sisso_result.cv_mae:.4f} eV)")
    print("=" * 70)


def run_ml_pipeline() -> None:
    """Synchronous entry point for Phase 1 ML pipeline."""
    args = set(sys.argv[1:])
    force = "--force" in args
    figs_only = "--figs" in args
    use_cache = not force
    if figs_only and force:
        logger.warning("--figs and --force are mutually exclusive; ignoring --figs")
        figs_only = False
    asyncio.run(_run_ml_pipeline(use_cache=use_cache, figs_only=figs_only))


if __name__ == "__main__":
    run_ml_pipeline()

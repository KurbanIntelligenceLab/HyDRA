"""ML pipeline orchestrator.

Steps:
  1. Staged dimensionality reduction (85 → N stable features)
  2. train_all_models()       — 5 models, 10×5 grouped nested CV
  3. run_y_scrambling()       — 500 permutations, null R² distribution
  4. run_learning_curves()    — MAE vs training set size
  5. compute_shap()           — SHAP values + interaction values
  6. run_rf_sisso()           — symbolic expression + CV performance
  7. run_ablation()           — 7-group feature ablation
  8. build_window_classification() — GPR uncertainty-aware window classification

Usage:
    uv run python -m screening.ml_pipeline          # use cache if available
    uv run python -m screening.ml_pipeline --force  # re-train everything
"""

from __future__ import annotations

import asyncio
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from screening.analysis.dim_reduction import run_staged_reduction
from screening.ml.ablation import ablation_to_dataframe, run_ablation
from screening.ml.cv_strategy import get_groups
from screening.ml.shap_analysis import compute_shap, compute_shap_interactions
from screening.ml.sisso import run_rf_sisso
from screening.ml.trainer import (
    refit_on_all_data,
    results_to_dataframe,
    select_best_model,
    train_all_models,
)
from screening.ml.validation import run_learning_curves, run_y_scrambling
from screening.ml.uncertainty import build_window_classification, write_window_outputs
from screening.ml.models import get_model_specs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
ML_DIR = OUTPUT_DIR / "ml"
CACHE_DIR = ML_DIR / "cache"
MASTER_DATASET = DATA_DIR / "master_dataset.csv"
# Tracked copy of the SI window-classification table for \input (outputs/ is gitignored).
MANUSCRIPT_SI_TEX = Path("revision/template/sections/generated/window_classification.tex")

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


def load_ml_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to ML-labeled rows.

    Filters:
    - Config in ['h2', 'h2_parallel'] — bare rows are reference only
    - Element != 'pristine' — pristine excluded from training

    Returns 60 rows: 30 dopants × 2 orientations.
    """
    df_ml = df[
        df["Config"].isin(["h2", "h2_parallel"]) &
        (df["Element"] != "pristine") &
        (df["Element"] != "La") &
        df["Eads"].notna()
    ].reset_index(drop=True)

    n_expected = 60  # 30 dopants × 2 H₂ configs (La filtered here)
    if len(df_ml) != n_expected:
        logger.warning(
            "Expected %d ML rows, got %d. Check dataset integrity.",
            n_expected, len(df_ml),
        )
    else:
        logger.info("Loaded ML subset: %d rows × %d columns", len(df_ml), len(df_ml.columns))

    n_groups = df_ml["Element"].nunique()
    logger.info("Groups (dopants): %d", n_groups)

    ml_subset_path = ML_DIR / "ml_dataset.csv"
    ML_DIR.mkdir(parents=True, exist_ok=True)
    df_ml.to_csv(ml_subset_path, index=False)
    logger.info("Saved ML subset: %s", ml_subset_path)

    return df_ml


async def _run_ml_pipeline(*, use_cache: bool = True) -> None:
    """Execute ML pipeline steps asynchronously.

    Args:
        use_cache: Load cached intermediate results when available and fresh.
    """
    ML_DIR.mkdir(parents=True, exist_ok=True)
    source = MASTER_DATASET  # cache freshness reference

    # ── Dimensionality reduction ────────────────────────────────────────────────
    logger.info("=== Staged dimensionality reduction ===")
    dim_cache = OUTPUT_DIR / "dim_reduction_audit_log.txt"
    if use_cache and _cache_valid(dim_cache, source):
        logger.info("Dim reduction outputs are fresh — reading stable features from reduced CSV")
        reduced_df = pd.read_csv(OUTPUT_DIR / "master_dataset_reduced.csv")
    else:
        df_full = pd.read_csv(MASTER_DATASET)
        reduced_df, _audit = run_staged_reduction(df_full, output_dir=OUTPUT_DIR, n_subsamples=1000)

    _ID_AND_TARGET_COLS = {
        "Element", "Config", "Eads", "Verdict", "H2_dissociated", "DOE_compliant",
    }
    available_features = [c for c in reduced_df.columns if c not in _ID_AND_TARGET_COLS]
    logger.info("Stable features from dim reduction: %d — %s", len(available_features), available_features)

    # ── Load data ──────────────────────────────────────────────────────────────
    logger.info("=== Loading ML subset ===")
    df_ml = load_ml_subset(reduced_df)

    X_raw = df_ml[available_features].values.astype(np.float64)
    y = df_ml["Eads"].values.astype(np.float64)
    groups = get_groups(df_ml)

    # ── Train all 5 models with nested grouped CV ──────────────────────────────
    cv_cache = CACHE_DIR / "cv_results.pkl"
    if use_cache and _cache_valid(cv_cache, source):
        logger.info("=== Loading cv_results from cache ===")
        cv_results = _load("cv_results")
    else:
        logger.info("=== Training 5 models (10×5 grouped nested CV) ===")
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

    # ── Statistical validation ──────────────────────────────────────────────────
    best_spec = next(s for s in get_model_specs() if s.name == best_result.model_name)
    val_cache = CACHE_DIR / "validation.pkl"

    if use_cache and _cache_valid(val_cache, source):
        logger.info("=== Loading validation results from cache ===")
        scramble_result, lc_data = _load("validation")
    else:
        logger.info("=== Y-scrambling and learning curves ===")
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
    np.save(ML_DIR / "y_scrambling_null.npy", scramble_result.permuted_r2s)
    pd.DataFrame({
        "real_r2": [scramble_result.real_r2],
        "p_value": [scramble_result.p_value],
        "percentile_99": [scramble_result.percentile_99],
        "passes_test": [scramble_result.passes_test],
    }).to_csv(ML_DIR / "y_scrambling_stats.csv", index=False)

    # ── SHAP analysis ───────────────────────────────────────────────────────────
    shap_cache = CACHE_DIR / "shap_result.pkl"

    if use_cache and _cache_valid(shap_cache, source):
        logger.info("=== Loading SHAP result from cache ===")
        shap_result = _load("shap_result")
    else:
        logger.info("=== SHAP analysis ===")
        fitted_pipeline = await asyncio.to_thread(
            refit_on_all_data, best_result, df_ml, available_features
        )
        shap_result = await asyncio.to_thread(
            compute_shap, fitted_pipeline, X_raw, available_features, best_result.model_name
        )
        np.save(ML_DIR / "shap_values.npy", shap_result.shap_values)
        _save(shap_result, "shap_result")

    if best_result.model_name == "gpr":
        logger.info("=== GPR uncertainty (saving y_std) ===")
        gpr_pipeline = await asyncio.to_thread(
            refit_on_all_data, best_result, df_ml, available_features
        )
        gpr_model = gpr_pipeline.named_steps["model"]
        preprocessor = gpr_pipeline[:-1]
        X_transformed: np.ndarray = preprocessor.transform(X_raw)
        _, y_std_arr = gpr_model.predict(X_transformed, return_std=True)
        np.save(ML_DIR / "gpr_y_std.npy", y_std_arr.astype(np.float64))
        logger.info("Saved GPR ±2σ uncertainty → %s/gpr_y_std.npy", ML_DIR)

    # ── Uncertainty-aware window classification (R2.2) ───────────────────────────
    uncertainty_cache = CACHE_DIR / "uncertainty.pkl"
    if use_cache and _cache_valid(uncertainty_cache, source):
        logger.info("=== Loading uncertainty-window classification from cache ===")
        unc_by_cfg, unc_by_dop = _load("uncertainty")
    else:
        logger.info("=== Uncertainty-aware window classification (GPR OOF posterior) ===")
        unc_by_cfg, unc_by_dop = await asyncio.to_thread(
            build_window_classification, df_ml, available_features
        )
        _save((unc_by_cfg, unc_by_dop), "uncertainty")

    # Refresh outputs (and the tracked SI \input copy if the manuscript tree is present).
    _si_tex = [MANUSCRIPT_SI_TEX] if MANUSCRIPT_SI_TEX.parent.parent.exists() else []
    write_window_outputs(unc_by_cfg, unc_by_dop, out_dir=ML_DIR, extra_tex_paths=_si_tex)
    unc_tiers = {t: int((unc_by_dop["tier"] == t).sum()) for t in ("high", "borderline", "low")}
    logger.info("Window classification tiers (n=%d): %s", len(unc_by_dop), unc_tiers)

    interactions_cache = CACHE_DIR / "shap_interactions.pkl"
    if not _cache_valid(interactions_cache, source):
        tree_results = [r for r in cv_results if r.model_name in ("rf", "xgboost")]
        if tree_results:
            tree_result = min(tree_results, key=lambda r: r.rmse_mean)
            logger.info("=== SHAP interaction values (using %s) ===", tree_result.model_name)
            interaction_pipeline = await asyncio.to_thread(
                refit_on_all_data, tree_result, df_ml, available_features
            )
            shap_interactions = await asyncio.to_thread(
                compute_shap_interactions,
                interaction_pipeline, X_raw, available_features, tree_result.model_name,
            )
            _save(shap_interactions, "shap_interactions")
            np.save(ML_DIR / "shap_interaction_values.npy", shap_interactions.interaction_values)
            (ML_DIR / "shap_interaction_feature_names.json").write_text(
                json.dumps(shap_interactions.feature_names)
            )
    else:
        logger.info("=== SHAP interactions cache is fresh — skipping ===")

    # ── RF-SISSO symbolic regression ─────────────────────────────────────────────
    sisso_cache = CACHE_DIR / "sisso_result.pkl"

    if use_cache and _cache_valid(sisso_cache, source):
        logger.info("=== Loading RF-SISSO result from cache ===")
        sisso_result = _load("sisso_result")
    else:
        logger.info("=== RF-SISSO symbolic regression ===")
        sisso_result = await asyncio.to_thread(run_rf_sisso, df_ml, available_features)
        _save(sisso_result, "sisso_result")

    (ML_DIR / "sisso_result.json").write_text(json.dumps({
        "expression":  sisso_result.expression,
        "cv_mae":      sisso_result.cv_mae,
        "cv_rmse":     sisso_result.cv_rmse,
        "cv_r2":       sisso_result.cv_r2,
        "dimension":   sisso_result.dimension,
        "top_features": sisso_result.top_features,
        "coef_a":      sisso_result.coef_a,
        "coef_b":      sisso_result.coef_b,
    }, indent=2))

    # ── Feature group ablation ───────────────────────────────────────────────────
    ablation_cache = CACHE_DIR / "ablation_results.pkl"

    if use_cache and _cache_valid(ablation_cache, source):
        logger.info("=== Loading ablation results from cache ===")
        ablation_results = _load("ablation_results")
    else:
        logger.info("=== Feature group ablation ===")
        ablation_results = await run_ablation(
            spec=best_spec,
            df_ml=df_ml,
            all_feature_cols=available_features,
            baseline_rmse=best_result.rmse_mean,
        )
        _save(ablation_results, "ablation_results")

    ablation_df = ablation_to_dataframe(ablation_results)
    ablation_df.to_csv(ML_DIR / "ablation_results.csv", index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=== ML pipeline complete ===")
    logger.info("Best model: %s", best_result.model_name)
    logger.info("  MAE  = %.4f ± %.4f eV", best_result.mae_mean, best_result.mae_std)
    logger.info("  RMSE = %.4f ± %.4f eV", best_result.rmse_mean, best_result.rmse_std)
    logger.info("  R²   = %.4f ± %.4f", best_result.r2_mean, best_result.r2_std)
    logger.info("Y-scrambling: %s (p=%.4f)", "PASS" if scramble_result.passes_test else "FAIL", scramble_result.p_value)
    logger.info("RF-SISSO: %s", sisso_result.expression)
    logger.info("Top SHAP feature: %s", shap_result.top_feature)
    logger.info("Outputs: %s", ML_DIR)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON (10×5 Grouped Nested CV)")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print()
    print(f"RF-SISSO: {sisso_result.expression}  (MAE={sisso_result.cv_mae:.4f} eV)")
    print("=" * 70)


def run_ml_pipeline() -> None:
    """Synchronous entry point for the ML pipeline."""
    force = "--force" in set(sys.argv[1:])
    asyncio.run(_run_ml_pipeline(use_cache=not force))


if __name__ == "__main__":
    run_ml_pipeline()

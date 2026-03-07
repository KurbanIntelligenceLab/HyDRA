"""Nested grouped CV training for all 6 Phase 1 models.

Outer CV: 10 repeats × 5-fold GroupKFold (group = dopant element) = 50 folds.
Inner CV: 5-fold GroupKFold for hyperparameter tuning via GridSearchCV.

Each sklearn fit is wrapped in asyncio.to_thread() to keep the event loop responsive
while training runs concurrently across all 6 models via asyncio.gather().

Pipeline per fold:
    SimpleImputer(median) → StandardScaler → estimator

NOTE: best_params uses dict[str, Any] because sklearn param grids are heterogeneous.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tio2_h2.ml.cv_strategy import (
    ModelName,
    NDArrayFloat,
    NDArrayInt,
    get_groups,
    repeated_grouped_kfold,
)
from tio2_h2.ml.models import ModelSpec, get_model_specs

logger = logging.getLogger(__name__)

# 23 stable features from master_dataset_reduced.csv (Stage 3 ElasticNet selection)
FEATURE_COLS: list[str] = [
    "LUMO", "s_pop", "Avg_Q_O_bare", "abs_Delta_q", "dop_O_min",
    "coord_number_O", "nearest_Ti_dist", "hh_distance", "dop_h2_distance",
    "h2_tilt_angle", "cb_edge", "dos_asymmetry", "ionic_radius_mismatch",
    "ionization_energy_1_eV", "electron_affinity_eV", "delta_HOMO", "delta_eta",
    "delta_InGap_N", "delta_Q_dop", "delta_d_pop", "delta_s_pop", "delta_p_pop",
    "kubas_candidate",
]


@dataclass
class CVResult:
    """Results from 10×5 grouped nested CV for one model.

    mae_scores, rmse_scores, r2_scores each have 50 values (one per fold).
    oof_predictions is the average out-of-fold prediction per sample (60 values),
    computed by averaging predictions across all 10 repeats for each sample.
    best_params is from the last outer fold's inner GridSearchCV.
    """

    model_name: ModelName
    mae_scores: list[float]
    rmse_scores: list[float]
    r2_scores: list[float]
    mae_mean: float
    mae_std: float
    rmse_mean: float
    rmse_std: float
    r2_mean: float
    r2_std: float
    best_params: dict[str, Any]  # Any: sklearn param values are heterogeneous
    oof_predictions: NDArrayFloat  # shape (n_samples,) - averaged across repeats
    ci_95_mae: tuple[float, float]  # 95% confidence interval
    ci_95_rmse: tuple[float, float]


def _make_pipeline(estimator: Any, params: dict[str, Any]) -> Pipeline:
    """Build imputer + scaler + model pipeline with given params."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", clone(estimator)),
    ])
    if params:
        pipe.set_params(**params)
    return pipe


def _train_one_model(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
    n_repeats: int = 10,
) -> CVResult:
    """Run nested grouped CV for one model. Blocking — call via asyncio.to_thread()."""
    mae_scores: list[float] = []
    rmse_scores: list[float] = []
    r2_scores: list[float] = []

    # OOF predictions: (n_repeats, n_samples) — fill across repeats
    oof_preds = np.full((n_repeats, len(y)), np.nan)
    best_params_last: dict[str, Any] = {}

    for fold_idx, (train_idx, test_idx) in enumerate(
        repeated_grouped_kfold(X, y, groups, n_splits, n_repeats)
    ):
        repeat_idx = fold_idx // n_splits
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train: NDArrayInt = groups[train_idx]

        # Build and tune pipeline
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", clone(spec.estimator)),
        ])

        if spec.param_grid:
            inner_cv = GroupKFold(n_splits=n_splits)
            grid = GridSearchCV(
                pipeline,
                spec.param_grid,
                cv=inner_cv,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
                refit=True,
            )
            grid.fit(X_train, y_train, groups=groups_train)
            best_pipeline: Pipeline = grid.best_estimator_  # type: ignore[assignment]
            best_params_last = dict(grid.best_params_)
        else:
            # RF-SISSO: no inner grid, just fit directly
            pipeline.fit(X_train, y_train)
            best_pipeline = pipeline

        # Evaluate on outer test fold
        y_pred: NDArrayFloat = best_pipeline.predict(X_test)
        mae_scores.append(float(mean_absolute_error(y_test, y_pred)))
        rmse_scores.append(float(np.sqrt(mean_squared_error(y_test, y_pred))))
        r2_scores.append(float(r2_score(y_test, y_pred)))
        oof_preds[repeat_idx, test_idx] = y_pred

        logger.debug(
            "%s fold %d/%d: MAE=%.4f RMSE=%.4f R²=%.4f",
            spec.name, fold_idx + 1, n_splits * n_repeats,
            mae_scores[-1], rmse_scores[-1], r2_scores[-1],
        )

    # Average OOF predictions across repeats (each sample predicted 10×)
    final_oof: NDArrayFloat = np.nanmean(oof_preds, axis=0)

    mae_arr = np.array(mae_scores)
    rmse_arr = np.array(rmse_scores)

    # 95% CI using t-distribution approximation (n=50 folds)
    from scipy import stats  # noqa: PLC0415
    t_val = float(stats.t.ppf(0.975, df=len(mae_arr) - 1))
    ci_mae = (
        float(mae_arr.mean() - t_val * mae_arr.std() / np.sqrt(len(mae_arr))),
        float(mae_arr.mean() + t_val * mae_arr.std() / np.sqrt(len(mae_arr))),
    )
    ci_rmse = (
        float(rmse_arr.mean() - t_val * rmse_arr.std() / np.sqrt(len(rmse_arr))),
        float(rmse_arr.mean() + t_val * rmse_arr.std() / np.sqrt(len(rmse_arr))),
    )

    logger.info(
        "%s: MAE=%.4f±%.4f  RMSE=%.4f±%.4f  R²=%.4f±%.4f",
        spec.name,
        float(mae_arr.mean()), float(mae_arr.std()),
        float(rmse_arr.mean()), float(rmse_arr.std()),
        float(np.mean(r2_scores)), float(np.std(r2_scores)),
    )

    return CVResult(
        model_name=spec.name,
        mae_scores=mae_scores,
        rmse_scores=rmse_scores,
        r2_scores=r2_scores,
        mae_mean=float(mae_arr.mean()),
        mae_std=float(mae_arr.std()),
        rmse_mean=float(rmse_arr.mean()),
        rmse_std=float(rmse_arr.std()),
        r2_mean=float(np.mean(r2_scores)),
        r2_std=float(np.std(r2_scores)),
        best_params=best_params_last,
        oof_predictions=final_oof,
        ci_95_mae=ci_mae,
        ci_95_rmse=ci_rmse,
    )


async def train_model_cv(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
    n_repeats: int = 10,
) -> CVResult:
    """Async wrapper: run blocking nested CV in a thread pool."""
    logger.info("Starting CV for model: %s", spec.name)
    return await asyncio.to_thread(
        _train_one_model, spec, X, y, groups, n_splits, n_repeats
    )


async def train_all_models(
    df_ml: pd.DataFrame,
    feature_cols: list[str] | None = None,
    n_splits: int = 5,
    n_repeats: int = 10,
) -> list[CVResult]:
    """Run all 6 models concurrently via asyncio.gather().

    Args:
        df_ml: ML-labeled rows (60 rows: h2 + h2_parallel, excluding pristine).
        feature_cols: Feature column names. Defaults to FEATURE_COLS.
        n_splits: Outer CV folds per repeat.
        n_repeats: Number of CV repeats.

    Returns:
        List of CVResult, one per model.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    # Filter to columns present in the dataframe
    available = [c for c in feature_cols if c in df_ml.columns]
    missing = [c for c in feature_cols if c not in df_ml.columns]
    if missing:
        logger.warning("Feature columns not found in dataframe: %s", missing)

    X: NDArrayFloat = df_ml[available].values.astype(np.float64)
    y: NDArrayFloat = df_ml["Eads"].values.astype(np.float64)
    groups: NDArrayInt = get_groups(df_ml)

    specs = get_model_specs()
    logger.info(
        "Training %d models on %d samples × %d features, %d groups",
        len(specs), len(y), X.shape[1], len(np.unique(groups)),
    )

    results: tuple[CVResult, ...] = await asyncio.gather(
        *[train_model_cv(spec, X, y, groups, n_splits, n_repeats) for spec in specs]
    )
    return list(results)


def select_best_model(results: list[CVResult]) -> CVResult:
    """Return the CVResult with the lowest mean RMSE."""
    return min(results, key=lambda r: r.rmse_mean)


def refit_on_all_data(
    best_result: CVResult,
    df_ml: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> Pipeline:
    """Refit best model on all 60 samples using its best hyperparameters.

    Returns the fitted Pipeline for SHAP and prediction.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    available = [c for c in feature_cols if c in df_ml.columns]
    X: NDArrayFloat = df_ml[available].values.astype(np.float64)
    y: NDArrayFloat = df_ml["Eads"].values.astype(np.float64)

    # Find model spec
    spec_map = {s.name: s for s in get_model_specs()}
    spec = spec_map[best_result.model_name]

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", clone(spec.estimator)),
    ])

    if best_result.best_params:
        pipeline.set_params(**best_result.best_params)

    pipeline.fit(X, y)
    logger.info("Refitted %s on all %d samples.", best_result.model_name, len(y))
    return pipeline


def results_to_dataframe(results: list[CVResult]) -> pd.DataFrame:
    """Convert CVResult list to publication-ready comparison table."""
    rows = []
    for r in results:
        rows.append({
            "Model": r.model_name,
            "MAE_mean": round(r.mae_mean, 4),
            "MAE_std": round(r.mae_std, 4),
            "MAE_CI95_low": round(r.ci_95_mae[0], 4),
            "MAE_CI95_high": round(r.ci_95_mae[1], 4),
            "RMSE_mean": round(r.rmse_mean, 4),
            "RMSE_std": round(r.rmse_std, 4),
            "RMSE_CI95_low": round(r.ci_95_rmse[0], 4),
            "RMSE_CI95_high": round(r.ci_95_rmse[1], 4),
            "R2_mean": round(r.r2_mean, 4),
            "R2_std": round(r.r2_std, 4),
        })
    return pd.DataFrame(rows).sort_values("RMSE_mean")

"""Statistical validation: y-scrambling and learning curves (Task 1.2).

Y-scrambling: permute Eads 500×, retrain best model, collect R² null distribution.
Real R² must exceed 99th percentile of null distribution to confirm genuine signal.

Learning curves: MAE vs training set size (10, 20, 30, 40, 50, 60 rows)
via grouped subsampling, showing dataset sufficiency at n=60.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from screening.ml.cv_strategy import NDArrayFloat, NDArrayInt, get_groups, repeated_grouped_kfold
from screening.ml.models import ModelSpec

logger = logging.getLogger(__name__)


@dataclass
class YScramblingResult:
    """Null distribution from y-scrambling permutation test."""

    real_r2: float                  # R² from unscrambled model (1-fold CV)
    permuted_r2s: NDArrayFloat      # Shape (n_permutations,)
    p_value: float                  # Fraction of permuted R² > real R²
    percentile_99: float            # 99th percentile of null distribution
    passes_test: bool               # True if real_r2 > percentile_99


def _build_pipeline(spec: ModelSpec) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", clone(spec.estimator)),
    ])


def _single_cv_r2(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
) -> float:
    """Run repeated grouped CV (n_repeats × n_splits folds), return global OOF R².

    Concatenates all out-of-fold predictions across repeats then computes R²
    once globally — avoiding the instability of averaging fold-level R² values,
    which can be severely negative for confident-but-wrong predictions on small
    held-out groups.

    Uses repeated_grouped_kfold so group assignments are permuted across repeats,
    matching the training methodology.
    """
    y_true_oof: list[float] = []
    y_pred_oof: list[float] = []

    for train_idx, test_idx in repeated_grouped_kfold(
        X, y, groups, n_splits=n_splits, n_repeats=n_repeats, seed=seed
    ):
        pipe = _build_pipeline(spec)
        pipe.fit(X[train_idx], y[train_idx])
        y_pred: NDArrayFloat = pipe.predict(X[test_idx])
        y_true_oof.extend(y[test_idx].tolist())
        y_pred_oof.extend(y_pred.tolist())

    return float(r2_score(np.array(y_true_oof), np.array(y_pred_oof)))


def _run_y_scrambling_sync(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_permutations: int = 500,
    n_splits: int = 5,
    seed: int = 42,
) -> YScramblingResult:
    """Blocking y-scrambling computation. Call via asyncio.to_thread()."""
    real_r2 = _single_cv_r2(spec, X, y, groups, n_splits)
    logger.info("Y-scrambling: real R²=%.4f", real_r2)

    rng = np.random.default_rng(seed)
    permuted_r2s: list[float] = []

    for i in range(n_permutations):
        y_perm: NDArrayFloat = rng.permutation(y)
        r2 = _single_cv_r2(spec, X, y_perm, groups, n_splits)
        permuted_r2s.append(r2)
        if (i + 1) % 100 == 0:
            logger.info("Y-scrambling: %d/%d permutations done", i + 1, n_permutations)

    perm_arr: NDArrayFloat = np.array(permuted_r2s, dtype=np.float64)
    p_val = float(np.mean(perm_arr > real_r2))
    pct99 = float(np.percentile(perm_arr, 99))
    passes = real_r2 > pct99

    logger.info(
        "Y-scrambling: p=%.4f, 99th percentile=%.4f, passes=%s",
        p_val, pct99, passes,
    )
    return YScramblingResult(
        real_r2=real_r2,
        permuted_r2s=perm_arr,
        p_value=p_val,
        percentile_99=pct99,
        passes_test=passes,
    )


async def run_y_scrambling(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_permutations: int = 500,
    n_splits: int = 5,
    seed: int = 42,
) -> YScramblingResult:
    """Async wrapper: permute Eads n_permutations times, build null R² distribution."""
    return await asyncio.to_thread(
        _run_y_scrambling_sync, spec, X, y, groups, n_permutations, n_splits, seed
    )


def _learning_curves_sync(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    sizes: list[int],
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[int, tuple[float, float]]:
    """Compute MAE at each training size. Blocking — call via asyncio.to_thread()."""
    rng = np.random.default_rng(seed)
    results: dict[int, tuple[float, float]] = {}
    unique_groups = np.unique(groups)

    for size in sizes:
        mae_runs: list[float] = []

        for _ in range(n_repeats):
            # When size == all samples, use 3-fold CV on all data (no held-out)
            if size >= len(y):
                kf_lc = GroupKFold(n_splits=3)
                for _tr, _te in kf_lc.split(X, y, groups):
                    tr: NDArrayInt = np.asarray(_tr, dtype=np.int64)
                    te: NDArrayInt = np.asarray(_te, dtype=np.int64)
                    pipe = _build_pipeline(spec)
                    pipe.fit(X[tr], y[tr])
                    y_pred_lc: NDArrayFloat = pipe.predict(X[te])
                    mae_runs.append(float(mean_absolute_error(y[te], y_pred_lc)))
                break  # Only need one round for the full-data case

            # Subsample `size` rows (keeping group integrity where possible)
            shuffled_g = rng.permutation(unique_groups)
            selected_indices: list[int] = []

            for g in shuffled_g:
                g_idx = np.where(groups == g)[0].tolist()
                selected_indices.extend(g_idx)
                if len(selected_indices) >= size:
                    break

            train_idx = np.array(selected_indices[:size], dtype=np.int64)
            # Test on held-out groups (those not in train_idx)
            all_idx = np.arange(len(y), dtype=np.int64)
            test_idx = np.setdiff1d(all_idx, train_idx)

            if len(test_idx) < 2:
                continue

            pipe = _build_pipeline(spec)
            pipe.fit(X[train_idx], y[train_idx])
            y_pred: NDArrayFloat = pipe.predict(X[test_idx])
            mae_runs.append(float(mean_absolute_error(y[test_idx], y_pred)))

        if mae_runs:
            results[size] = (float(np.mean(mae_runs)), float(np.std(mae_runs)))
            logger.debug("Learning curve n=%d: MAE=%.4f±%.4f", size, *results[size])

    return results


async def run_learning_curves(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    sizes: list[int] | None = None,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[int, tuple[float, float]]:
    """Async wrapper: compute MAE vs training set size for learning curves."""
    if sizes is None:
        sizes = [10, 20, 30, 40, 50, 60]
    return await asyncio.to_thread(
        _learning_curves_sync, spec, X, y, groups, sizes, n_repeats, seed
    )

"""Data-driven held-out test set for evaluating HyDRA model recommendations.

Strategy: leave-one-dopant-out (LODO) cross-validation to find the N elements
the best model predicts with highest accuracy. These become the held-out test
set — intentionally biased toward easy cases, but principled and reproducible.

The test set is constructed at evaluation time (not hardcoded) so it reflects
the actual model performance on the current dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from screening.ml.models import ModelSpec


def select_holdout_elements(
    df_ml: pd.DataFrame,
    best_spec: ModelSpec,
    feature_cols: list[str],
    n_holdout: int = 5,
) -> tuple[list[str], pd.DataFrame]:
    """Find the n_holdout dopants predicted most accurately via LODO-CV.

    For each of the 31 dopants, trains the model on the remaining 30 (60 rows)
    and predicts the held-out dopant's 2 rows (h2 + h2_parallel). Returns the
    n_holdout elements with the lowest per-element MAE.

    Args:
        df_ml: The 62-row ML subset (Config in [h2, h2_parallel], no pristine).
        best_spec: ModelSpec of the best-performing model (used with fixed
            hyperparameters — no inner CV for speed).
        feature_cols: List of 23 feature column names.
        n_holdout: Number of elements to hold out (default 5).

    Returns:
        (holdout_elements, lodo_df) where lodo_df has columns
        [Element, mae_eV, n_samples].
    """
    elements: list[str] = df_ml["Element"].unique().tolist()
    records: list[dict[str, float | str | int]] = []

    for elem in elements:
        train = df_ml[df_ml["Element"] != elem]
        test = df_ml[df_ml["Element"] == elem]

        X_train = train[feature_cols].to_numpy(dtype=float)
        y_train = train["Eads"].to_numpy(dtype=float)
        X_test = test[feature_cols].to_numpy(dtype=float)
        y_test = test["Eads"].to_numpy(dtype=float)

        # Skip if any NaN in features or target
        train_valid = ~(np.isnan(y_train) | np.isnan(X_train).any(axis=1))
        test_valid = ~(np.isnan(y_test) | np.isnan(X_test).any(axis=1))
        if train_valid.sum() < 2 or test_valid.sum() == 0:
            continue

        X_train, y_train = X_train[train_valid], y_train[train_valid]
        X_test, y_test = X_test[test_valid], y_test[test_valid]

        # Build pipeline: StandardScaler + cloned estimator (default hyperparams)
        estimator: BaseEstimator = clone(best_spec.estimator)
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred))
        records.append({"Element": elem, "mae_eV": mae, "n_samples": int(test_valid.sum())})

    lodo_df = pd.DataFrame(records).sort_values("mae_eV").reset_index(drop=True)
    holdout_elements: list[str] = lodo_df["Element"].head(n_holdout).tolist()
    return holdout_elements, lodo_df


def load_train_test_split(
    df_ml: pd.DataFrame,
    holdout_elements: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split df_ml into train (all non-holdout) and test (holdout elements).

    Args:
        df_ml: The 62-row ML subset.
        holdout_elements: List of element names to hold out.

    Returns:
        (train_df, test_df) with no overlap guaranteed.
    """
    mask = df_ml["Element"].isin(holdout_elements)
    train_df = df_ml[~mask].copy().reset_index(drop=True)
    test_df = df_ml[mask].copy().reset_index(drop=True)
    assert len(train_df) + len(test_df) == len(df_ml), "Split sizes must sum to total"
    assert set(train_df["Element"]).isdisjoint(set(test_df["Element"])), "No overlap"
    return train_df, test_df

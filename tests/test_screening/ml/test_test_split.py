"""Tests for screening.ml.test_split — LODO holdout selection and train/test split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from screening.ml.models import ModelSpec
from screening.ml.test_split import load_train_test_split, select_holdout_elements


def _make_df_ml(n_elements: int = 15, seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    """Create a synthetic 2-config-per-element ML dataframe."""
    rng = np.random.default_rng(seed)
    feat_cols = [f"f{i}" for i in range(5)]
    elements = [f"E{i:02d}" for i in range(n_elements)]
    rows = []
    for elem in elements:
        for cfg in ["h2", "h2_parallel"]:
            row: dict[str, object] = {
                "Element": elem,
                "Config": cfg,
                "Eads": float(rng.uniform(-0.7, 0.0)),
            }
            for fc in feat_cols:
                row[fc] = float(rng.standard_normal())
            rows.append(row)
    return pd.DataFrame(rows), feat_cols


def _make_spec() -> ModelSpec:
    return ModelSpec(name="rf", estimator=RandomForestRegressor(n_estimators=10, random_state=42), param_grid={})


# ── select_holdout_elements ────────────────────────────────────────────────────


def test_select_holdout_returns_correct_count() -> None:
    df_ml, feat_cols = _make_df_ml()
    spec = _make_spec()
    holdout, lodo_df = select_holdout_elements(df_ml, spec, feat_cols, n_holdout=5)
    assert len(holdout) == 5


def test_select_holdout_elements_are_unique() -> None:
    df_ml, feat_cols = _make_df_ml()
    spec = _make_spec()
    holdout, _ = select_holdout_elements(df_ml, spec, feat_cols, n_holdout=5)
    assert len(holdout) == len(set(holdout))


def test_select_holdout_lodo_df_sorted_by_mae() -> None:
    df_ml, feat_cols = _make_df_ml()
    spec = _make_spec()
    _, lodo_df = select_holdout_elements(df_ml, spec, feat_cols, n_holdout=5)
    assert list(lodo_df["mae_eV"]) == sorted(lodo_df["mae_eV"].tolist())


def test_select_holdout_lodo_df_covers_all_elements() -> None:
    n = 15
    df_ml, feat_cols = _make_df_ml(n_elements=n)
    spec = _make_spec()
    _, lodo_df = select_holdout_elements(df_ml, spec, feat_cols, n_holdout=3)
    assert len(lodo_df) == n


def test_select_holdout_elements_in_dataset() -> None:
    df_ml, feat_cols = _make_df_ml()
    spec = _make_spec()
    holdout, _ = select_holdout_elements(df_ml, spec, feat_cols, n_holdout=5)
    all_elements = set(df_ml["Element"].unique())
    assert set(holdout).issubset(all_elements)


# ── load_train_test_split ──────────────────────────────────────────────────────


def test_split_sizes_sum_to_total() -> None:
    df_ml, _ = _make_df_ml()
    holdout = df_ml["Element"].unique()[:5].tolist()
    train, test = load_train_test_split(df_ml, holdout)
    assert len(train) + len(test) == len(df_ml)


def test_split_no_overlap() -> None:
    df_ml, _ = _make_df_ml()
    holdout = df_ml["Element"].unique()[:5].tolist()
    train, test = load_train_test_split(df_ml, holdout)
    assert set(train["Element"]).isdisjoint(set(test["Element"]))


def test_split_test_contains_holdout_elements() -> None:
    df_ml, _ = _make_df_ml()
    holdout = df_ml["Element"].unique()[:5].tolist()
    _, test = load_train_test_split(df_ml, holdout)
    assert set(test["Element"]) == set(holdout)


def test_split_train_rows_correct() -> None:
    """Each held-out element contributes 2 rows (h2 + h2_parallel)."""
    df_ml, _ = _make_df_ml(n_elements=10)
    n_holdout = 3
    holdout = df_ml["Element"].unique()[:n_holdout].tolist()
    train, test = load_train_test_split(df_ml, holdout)
    assert len(test) == n_holdout * 2
    assert len(train) == (10 - n_holdout) * 2

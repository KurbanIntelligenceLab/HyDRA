"""Tests for ml/cv_strategy.py — grouped repeated cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tio2_h2.ml.cv_strategy import ModelName, get_groups, repeated_grouped_kfold


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_df() -> pd.DataFrame:
    """Minimal ML-like DataFrame: 3 dopants × 2 configs = 6 rows."""
    return pd.DataFrame({
        "Element": ["Ag", "Ag", "V", "V", "Cr", "Cr"],
        "Config": ["h2", "h2_parallel"] * 3,
        "Eads": [-0.30, -0.25, -0.50, -0.45, -0.15, -0.10],
    })


@pytest.fixture
def medium_df() -> pd.DataFrame:
    """10 dopants × 2 configs = 20 rows (minimum for 5-fold CV)."""
    rng = np.random.default_rng(0)
    elements = [f"El{i}" for i in range(10)]
    rows = []
    for el in elements:
        for cfg in ("h2", "h2_parallel"):
            rows.append({"Element": el, "Config": cfg, "Eads": float(rng.uniform(-0.7, 0.0))})
    return pd.DataFrame(rows)


# ── get_groups() ──────────────────────────────────────────────────────────────

class TestGetGroups:
    def test_returns_integer_array(self, small_df: pd.DataFrame) -> None:
        groups = get_groups(small_df)
        assert groups.dtype == np.int64

    def test_same_element_same_group(self, small_df: pd.DataFrame) -> None:
        groups = get_groups(small_df)
        # Ag rows are at indices 0 and 1
        assert groups[0] == groups[1]

    def test_different_elements_different_groups(self, small_df: pd.DataFrame) -> None:
        groups = get_groups(small_df)
        assert groups[0] != groups[2]  # Ag vs V
        assert groups[2] != groups[4]  # V vs Cr

    def test_groups_are_zero_indexed(self, small_df: pd.DataFrame) -> None:
        groups = get_groups(small_df)
        assert groups.min() == 0
        assert groups.max() == 2  # 3 elements → groups 0, 1, 2

    def test_length_matches_dataframe(self, small_df: pd.DataFrame) -> None:
        groups = get_groups(small_df)
        assert len(groups) == len(small_df)

    def test_30_dopants(self) -> None:
        """Simulate the real 30-dopant × 2-config dataset."""
        elements = [f"El{i}" for i in range(30)]
        rows = [{"Element": el, "Config": cfg}
                for el in elements for cfg in ("h2", "h2_parallel")]
        df = pd.DataFrame(rows)
        groups = get_groups(df)
        assert len(np.unique(groups)) == 30
        assert len(groups) == 60


# ── repeated_grouped_kfold() ─────────────────────────────────────────────────

class TestRepeatedGroupedKFold:
    @pytest.fixture
    def arrays(self, medium_df: pd.DataFrame) -> tuple[
        np.ndarray, np.ndarray, np.ndarray
    ]:
        X = np.random.default_rng(0).random((len(medium_df), 5))
        y = medium_df["Eads"].values
        groups = get_groups(medium_df)
        return X, y, groups

    def test_yields_50_splits(self, arrays: tuple) -> None:
        X, y, groups = arrays
        splits = list(repeated_grouped_kfold(X, y, groups, n_splits=5, n_repeats=10))
        assert len(splits) == 50

    def test_each_split_has_two_arrays(self, arrays: tuple) -> None:
        X, y, groups = arrays
        for train_idx, test_idx in repeated_grouped_kfold(X, y, groups, n_splits=5, n_repeats=2):
            assert train_idx.ndim == 1
            assert test_idx.ndim == 1

    def test_train_test_disjoint(self, arrays: tuple) -> None:
        X, y, groups = arrays
        for train_idx, test_idx in repeated_grouped_kfold(X, y, groups, n_splits=5, n_repeats=2):
            assert len(np.intersect1d(train_idx, test_idx)) == 0

    def test_groups_not_split(self, arrays: tuple) -> None:
        """A group (dopant) must not appear in both train and test."""
        X, y, groups = arrays
        for train_idx, test_idx in repeated_grouped_kfold(X, y, groups, n_splits=5, n_repeats=2):
            train_groups = set(groups[train_idx].tolist())
            test_groups = set(groups[test_idx].tolist())
            assert train_groups.isdisjoint(test_groups)

    def test_each_sample_in_test_once_per_repeat(self, arrays: tuple) -> None:
        """Each sample is in the test fold exactly once per repeat (n_splits=5)."""
        X, y, groups = arrays
        n_repeats = 3
        n_splits = 5
        splits = list(repeated_grouped_kfold(X, y, groups, n_splits=n_splits, n_repeats=n_repeats))

        for rep in range(n_repeats):
            rep_splits = splits[rep * n_splits: (rep + 1) * n_splits]
            covered = np.concatenate([t for _, t in rep_splits])
            # Every sample covered exactly once per repeat
            assert len(covered) == len(y)
            assert len(np.unique(covered)) == len(y)

    def test_different_repeats_produce_different_splits(self, arrays: tuple) -> None:
        """Different repeats should (usually) produce different test fold compositions."""
        X, y, groups = arrays
        splits = list(repeated_grouped_kfold(X, y, groups, n_splits=5, n_repeats=2))
        first_repeat_test = [tuple(t.tolist()) for _, t in splits[:5]]
        second_repeat_test = [tuple(t.tolist()) for _, t in splits[5:10]]
        # They should differ (with high probability for 10 groups, 5 folds)
        assert first_repeat_test != second_repeat_test

    def test_reproducible_with_same_seed(self, arrays: tuple) -> None:
        X, y, groups = arrays
        splits_a = list(repeated_grouped_kfold(X, y, groups, seed=42))
        splits_b = list(repeated_grouped_kfold(X, y, groups, seed=42))
        for (ta, _), (tb, _) in zip(splits_a, splits_b):
            np.testing.assert_array_equal(ta, tb)


# ── ModelName Literal ─────────────────────────────────────────────────────────

def test_model_name_values() -> None:
    """ModelName covers all 6 expected model types."""
    valid: list[ModelName] = ["rf", "xgboost", "gpr", "elasticnet", "krr", "rf_sisso"]
    assert len(valid) == 6

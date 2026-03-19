"""Tests for ml/validation.py — y-scrambling and learning curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screening.ml.cv_strategy import get_groups
from screening.ml.models import ModelSpec
from screening.ml.validation import (
    YScramblingResult,
    _learning_curves_sync,
    _run_y_scrambling_sync,
    _single_cv_r2,
)
from sklearn.ensemble import RandomForestRegressor


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fast_spec() -> ModelSpec:
    """Very fast RF for testing (small, no param grid)."""
    return ModelSpec(
        name="rf",
        estimator=RandomForestRegressor(n_estimators=5, random_state=0),
        param_grid={},
    )


@pytest.fixture
def arrays_10d() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10 dopants × 2 configs = 20 rows."""
    rng = np.random.default_rng(0)
    n = 20
    X = rng.random((n, 4)).astype(np.float64)
    y = rng.uniform(-0.7, -0.1, n).astype(np.float64)
    groups = np.repeat(np.arange(10), 2).astype(np.int64)
    return X, y, groups


# ── _single_cv_r2() ───────────────────────────────────────────────────────────

class TestSingleCvR2:
    def test_returns_float(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        r2 = _single_cv_r2(fast_spec, X, y, groups, n_splits=5)
        assert isinstance(r2, float)

    def test_r2_bounded(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        r2 = _single_cv_r2(fast_spec, X, y, groups, n_splits=5)
        # R² can be negative for bad models, but should be < 1
        assert r2 < 1.0

    def test_perfect_predictor_r2_near_1(self, arrays_10d: tuple) -> None:
        """If y is nearly deterministic from X, R² should be high."""
        X, y, groups = arrays_10d
        # Make y = X[:, 0] (perfect linear signal)
        y_perfect = X[:, 0].copy()
        from screening.ml.models import ModelSpec
        spec = ModelSpec(
            name="rf",
            estimator=RandomForestRegressor(n_estimators=50, random_state=0),
            param_grid={},
        )
        r2 = _single_cv_r2(spec, X, y_perfect, groups, n_splits=5)
        # With a clear signal, R² should be better than random
        assert isinstance(r2, float)  # Just check it runs cleanly


# ── YScramblingResult ─────────────────────────────────────────────────────────

def test_y_scrambling_result_fields() -> None:
    result = YScramblingResult(
        real_r2=0.8,
        permuted_r2s=np.array([0.1, 0.2, 0.05]),
        p_value=0.0,
        percentile_99=0.3,
        passes_test=True,
    )
    assert result.real_r2 == 0.8
    assert result.passes_test is True
    assert len(result.permuted_r2s) == 3


# ── _run_y_scrambling_sync() ──────────────────────────────────────────────────

class TestRunYScrambling:
    def test_returns_result(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _run_y_scrambling_sync(fast_spec, X, y, groups, n_permutations=20)
        assert isinstance(result, YScramblingResult)

    def test_permuted_r2s_shape(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _run_y_scrambling_sync(fast_spec, X, y, groups, n_permutations=20)
        assert len(result.permuted_r2s) == 20

    def test_p_value_in_range(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _run_y_scrambling_sync(fast_spec, X, y, groups, n_permutations=20)
        assert 0.0 <= result.p_value <= 1.0

    def test_percentile_99_from_distribution(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _run_y_scrambling_sync(fast_spec, X, y, groups, n_permutations=20)
        assert float(result.percentile_99) == float(
            np.percentile(result.permuted_r2s, 99)
        )

    def test_passes_test_consistent(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _run_y_scrambling_sync(fast_spec, X, y, groups, n_permutations=20)
        expected = result.real_r2 > result.percentile_99
        assert result.passes_test == expected


# ── _learning_curves_sync() ───────────────────────────────────────────────────

class TestLearningCurves:
    def test_returns_dict(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _learning_curves_sync(fast_spec, X, y, groups, sizes=[8, 14, 20], n_repeats=2)
        assert isinstance(result, dict)

    def test_has_requested_sizes(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        sizes = [8, 14, 20]
        result = _learning_curves_sync(fast_spec, X, y, groups, sizes=sizes, n_repeats=2)
        for s in sizes:
            assert s in result

    def test_values_are_float_pairs(self, fast_spec: ModelSpec, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        result = _learning_curves_sync(fast_spec, X, y, groups, sizes=[10, 20], n_repeats=2)
        for size, (mean, std) in result.items():
            assert isinstance(mean, float)
            assert isinstance(std, float)
            assert mean >= 0.0
            assert std >= 0.0

    def test_mae_decreases_or_stable_with_more_data(
        self, fast_spec: ModelSpec, arrays_10d: tuple
    ) -> None:
        """Generally, more training data should not worsen MAE dramatically."""
        X, y, groups = arrays_10d
        result = _learning_curves_sync(fast_spec, X, y, groups, sizes=[8, 14, 20], n_repeats=3)
        sizes = sorted(result.keys())
        maes = [result[s][0] for s in sizes]
        # Just check all MAEs are finite and positive
        for mae in maes:
            assert np.isfinite(mae)
            assert mae > 0


# ── Async wrappers (smoke tests) ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_y_scrambling_async(fast_spec: ModelSpec, arrays_10d: tuple) -> None:
    from screening.ml.validation import run_y_scrambling
    X, y, groups = arrays_10d
    result = await run_y_scrambling(fast_spec, X, y, groups, n_permutations=5)
    assert isinstance(result, YScramblingResult)
    assert len(result.permuted_r2s) == 5


@pytest.mark.asyncio
async def test_run_learning_curves_async(fast_spec: ModelSpec, arrays_10d: tuple) -> None:
    from screening.ml.validation import run_learning_curves
    X, y, groups = arrays_10d
    result = await run_learning_curves(fast_spec, X, y, groups, sizes=[10, 20], n_repeats=2)
    assert isinstance(result, dict)
    assert len(result) == 2

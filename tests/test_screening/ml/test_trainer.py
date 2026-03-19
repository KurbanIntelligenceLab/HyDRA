"""Tests for ml/trainer.py — nested CV training and model selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from screening.ml.cv_strategy import get_groups
from screening.ml.models import ModelSpec, RFSISSORegressor, get_model_specs
from screening.ml.trainer import (
    FEATURE_COLS,
    CVResult,
    _train_one_model,
    results_to_dataframe,
    select_best_model,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Synthetic ML-like DataFrame: 10 dopants × 2 configs = 20 rows.

    Uses real-ish Eads values (−0.1 to −0.7 eV) and a few feature columns.
    """
    rng = np.random.default_rng(42)
    elements = [f"El{i:02d}" for i in range(10)]
    rows = []
    for el in elements:
        for cfg in ("h2", "h2_parallel"):
            rows.append({
                "Element": el,
                "Config": cfg,
                "Eads": float(rng.uniform(-0.7, -0.1)),
                "hh_distance": float(rng.uniform(0.74, 1.2)),
                "dop_h2_distance": float(rng.uniform(1.8, 3.5)),
                "h2_tilt_angle": float(rng.uniform(0, 90)),
                "delta_HOMO": float(rng.uniform(-0.5, 0.5)),
                "delta_d_pop": float(rng.uniform(-0.2, 0.2)),
                "ionic_radius_mismatch": float(rng.uniform(-0.3, 0.5)),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def feature_cols() -> list[str]:
    return ["hh_distance", "dop_h2_distance", "h2_tilt_angle", "delta_HOMO", "delta_d_pop"]


@pytest.fixture
def synthetic_arrays(synthetic_df: pd.DataFrame, feature_cols: list[str]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray
]:
    X = synthetic_df[feature_cols].values.astype(np.float64)
    y = synthetic_df["Eads"].values.astype(np.float64)
    groups = get_groups(synthetic_df)
    return X, y, groups


# ── FEATURE_COLS constant ─────────────────────────────────────────────────────

def test_feature_cols_count() -> None:
    assert len(FEATURE_COLS) == 8


def test_feature_cols_has_key_features() -> None:
    # Core geometric + electronic delta features expected to survive threshold=0.70
    key_features = [
        "hh_distance", "dop_h2_distance", "delta_HOMO", "delta_d_pop",
    ]
    for feat in key_features:
        assert feat in FEATURE_COLS, f"Expected {feat} in FEATURE_COLS"


# ── get_model_specs() ─────────────────────────────────────────────────────────

def test_get_model_specs_returns_five() -> None:
    specs = get_model_specs()
    assert len(specs) == 5


def test_get_model_specs_names() -> None:
    specs = get_model_specs()
    names = {s.name for s in specs}
    assert names == {"rf", "xgboost", "gpr", "elasticnet", "rf_sisso"}


def test_model_specs_have_param_grids_or_empty() -> None:
    for spec in get_model_specs():
        assert isinstance(spec.param_grid, dict)
        # rf_sisso has empty param_grid; others have non-empty
        if spec.name == "rf_sisso":
            assert spec.param_grid == {}
        else:
            assert len(spec.param_grid) > 0


# ── RFSISSORegressor ──────────────────────────────────────────────────────────

class TestRFSISSORegressor:
    def test_fit_returns_self(self, synthetic_arrays: tuple) -> None:
        X, y, _ = synthetic_arrays
        model = RFSISSORegressor(top_k=3, seed=0)
        result = model.fit(X, y)
        assert result is model

    def test_expression_set_after_fit(self, synthetic_arrays: tuple) -> None:
        X, y, _ = synthetic_arrays
        model = RFSISSORegressor(top_k=3, seed=0)
        model.fit(X, y)
        assert hasattr(model, "expression_")
        assert "Eads" in model.expression_

    def test_predict_returns_correct_shape(self, synthetic_arrays: tuple) -> None:
        X, y, _ = synthetic_arrays
        model = RFSISSORegressor(top_k=3, seed=0)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == (len(y),)

    def test_predict_finite(self, synthetic_arrays: tuple) -> None:
        X, y, _ = synthetic_arrays
        model = RFSISSORegressor(top_k=3, seed=0)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert np.all(np.isfinite(y_pred))


# ── _train_one_model() ────────────────────────────────────────────────────────

class TestTrainOneModel:
    """Fast tests using 2 repeats × 5 folds = 10 evaluations, not full 50."""

    @pytest.fixture
    def rf_spec(self) -> ModelSpec:
        from sklearn.ensemble import RandomForestRegressor
        return ModelSpec(
            name="rf",
            estimator=RandomForestRegressor(n_estimators=10, random_state=0),
            param_grid={},  # skip inner grid for speed
        )

    def test_returns_cv_result(
        self, rf_spec: ModelSpec, synthetic_arrays: tuple
    ) -> None:
        X, y, groups = synthetic_arrays
        result = _train_one_model(rf_spec, X, y, groups, n_splits=5, n_repeats=2)
        assert isinstance(result, CVResult)

    def test_scores_count(
        self, rf_spec: ModelSpec, synthetic_arrays: tuple
    ) -> None:
        X, y, groups = synthetic_arrays
        result = _train_one_model(rf_spec, X, y, groups, n_splits=5, n_repeats=2)
        assert len(result.mae_scores) == 10  # 2 repeats × 5 folds
        assert len(result.rmse_scores) == 10
        assert len(result.r2_scores) == 10

    def test_metrics_positive(
        self, rf_spec: ModelSpec, synthetic_arrays: tuple
    ) -> None:
        X, y, groups = synthetic_arrays
        result = _train_one_model(rf_spec, X, y, groups, n_splits=5, n_repeats=2)
        assert result.mae_mean > 0
        assert result.rmse_mean > 0

    def test_oof_predictions_shape(
        self, rf_spec: ModelSpec, synthetic_arrays: tuple
    ) -> None:
        X, y, groups = synthetic_arrays
        result = _train_one_model(rf_spec, X, y, groups, n_splits=5, n_repeats=2)
        assert result.oof_predictions.shape == (len(y),)
        assert np.all(np.isfinite(result.oof_predictions))

    def test_model_name_preserved(
        self, rf_spec: ModelSpec, synthetic_arrays: tuple
    ) -> None:
        X, y, groups = synthetic_arrays
        result = _train_one_model(rf_spec, X, y, groups, n_splits=5, n_repeats=2)
        assert result.model_name == "rf"

    def test_95_ci_makes_sense(
        self, rf_spec: ModelSpec, synthetic_arrays: tuple
    ) -> None:
        X, y, groups = synthetic_arrays
        result = _train_one_model(rf_spec, X, y, groups, n_splits=5, n_repeats=2)
        lo, hi = result.ci_95_mae
        assert lo <= result.mae_mean <= hi


# ── select_best_model() ───────────────────────────────────────────────────────

def test_select_best_model_lowest_rmse() -> None:
    def _make_result(name: str, rmse: float) -> CVResult:
        arr = np.array([rmse] * 10)
        return CVResult(
            model_name=name,  # type: ignore[arg-type]
            mae_scores=[0.1] * 10,
            rmse_scores=[rmse] * 10,
            r2_scores=[0.5] * 10,
            mae_mean=0.1, mae_std=0.0,
            rmse_mean=rmse, rmse_std=0.0,
            r2_mean=0.5, r2_std=0.0,
            best_params={},
            oof_predictions=np.zeros(20),
            ci_95_mae=(0.09, 0.11),
            ci_95_rmse=(rmse - 0.01, rmse + 0.01),
        )

    results = [_make_result("rf", 0.15), _make_result("xgboost", 0.10), _make_result("gpr", 0.20)]
    best = select_best_model(results)
    assert best.model_name == "xgboost"


# ── results_to_dataframe() ────────────────────────────────────────────────────

def test_results_to_dataframe_shape() -> None:
    def _make_result(name: str) -> CVResult:
        return CVResult(
            model_name=name,  # type: ignore[arg-type]
            mae_scores=[0.1] * 10,
            rmse_scores=[0.15] * 10,
            r2_scores=[0.8] * 10,
            mae_mean=0.1, mae_std=0.01,
            rmse_mean=0.15, rmse_std=0.02,
            r2_mean=0.8, r2_std=0.05,
            best_params={},
            oof_predictions=np.zeros(20),
            ci_95_mae=(0.09, 0.11),
            ci_95_rmse=(0.13, 0.17),
        )

    results = [_make_result(n) for n in ["rf", "xgboost", "gpr"]]
    df = results_to_dataframe(results)
    assert len(df) == 3
    assert "Model" in df.columns
    assert "MAE_mean" in df.columns
    assert "RMSE_mean" in df.columns
    assert "R2_mean" in df.columns

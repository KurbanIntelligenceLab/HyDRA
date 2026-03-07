"""Model factory and hyperparameter grids for Phase 1.

Provides 6 model specifications: RF, XGBoost, GPR, ElasticNet, KRR, RF-SISSO.
Each wraps a sklearn-compatible estimator with a param_grid for GridSearchCV.

NOTE: param_grid values use list[Any] because sklearn grids contain heterogeneous
types (ints, floats, strings, kernel objects). This is the minimal necessary Any usage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor  # type: ignore[import-untyped]

from tio2_h2.ml.cv_strategy import ModelName, NDArrayFloat, NDArrayInt

logger = logging.getLogger(__name__)


@dataclass
class ModelSpec:
    """Specification for one ML model: name, estimator, hyperparameter grid.

    param_grid keys use sklearn Pipeline prefix "model__" for use with
    GridSearchCV(Pipeline([..., ('model', estimator)])).
    Empty param_grid means no inner CV tuning (e.g., RF-SISSO).
    """

    name: ModelName
    estimator: BaseEstimator
    param_grid: dict[str, list[Any]]  # Any: sklearn param grids are heterogeneous


class RFSISSORegressor(BaseEstimator, RegressorMixin):
    """RF importance pre-screening + single-term symbolic linear regression.

    Implements a simplified RF-SISSO approach:
    1. Fit RandomForest to rank feature importance.
    2. Select top_k features.
    3. Enumerate single-feature expressions (identity, log|f|, f², 1/f).
    4. Choose best via 3-fold CV on training data.
    5. Final model: LinearRegression on best constructed feature.

    The fitted expression is stored in self.expression_ for reporting.
    """

    def __init__(self, top_k: int = 10, seed: int = 42) -> None:
        self.top_k = top_k
        self.seed = seed

    def fit(
        self, X: NDArrayFloat, y: NDArrayFloat, **fit_params: Any
    ) -> "RFSISSORegressor":
        n_features = X.shape[1]

        # Step 1: RF importance ranking
        rf = RandomForestRegressor(
            n_estimators=100, random_state=self.seed, n_jobs=1
        )
        rf.fit(X, y)
        top_idx = np.argsort(rf.feature_importances_)[-self.top_k :][::-1]

        # Step 2: Enumerate expressions for each top feature
        best_mae = np.inf
        best_phi: NDArrayFloat = X[:, int(top_idx[0])].copy()
        best_expr = f"f{top_idx[0]}"

        for idx in top_idx:
            xi: NDArrayFloat = X[:, int(idx)].copy()

            candidates: list[tuple[str, NDArrayFloat]] = [
                (f"f{idx}", xi),
                (f"f{idx}^2", xi**2),
            ]
            # Safe log and reciprocal
            if np.all(xi > 0):
                candidates.append((f"log(f{idx})", np.log(xi + 1e-12)))
            xi_safe = np.where(np.abs(xi) > 1e-6, xi, 1e-6)
            candidates.append((f"1/f{idx}", 1.0 / xi_safe))

            for expr_str, phi in candidates:
                if not np.isfinite(phi).all():
                    continue
                phi_2d = phi.reshape(-1, 1)
                scaler = StandardScaler()
                phi_scaled = scaler.fit_transform(phi_2d)
                try:
                    scores = cross_val_score(
                        LinearRegression(),
                        phi_scaled,
                        y,
                        cv=3,
                        scoring="neg_mean_absolute_error",
                    )
                    mae = float(-scores.mean())
                    if mae < best_mae:
                        best_mae = mae
                        best_phi = phi
                        best_expr = expr_str
                except Exception:
                    continue

        # Step 3: Fit final linear model on best expression
        self._scaler = StandardScaler()
        phi_scaled = self._scaler.fit_transform(best_phi.reshape(-1, 1))
        self._lr = LinearRegression()
        self._lr.fit(phi_scaled, y)
        self.expression_: str = f"Eads ≈ a·({best_expr}) + b"
        self._best_phi_train: NDArrayFloat = best_phi
        # Store feature index for predict (use first top_k feature as fallback)
        self._top_idx: NDArrayInt = top_idx.astype(np.int64)
        self._best_expr_str: str = best_expr

        logger.info("RF-SISSO expression: %s  (inner CV MAE=%.4f eV)", self.expression_, best_mae)
        return self

    def predict(self, X: NDArrayFloat) -> NDArrayFloat:
        # Re-derive the same expression on new X
        idx = int(self._top_idx[0])
        xi: NDArrayFloat = X[:, idx].copy()

        if self._best_expr_str.startswith("f") and "^2" in self._best_expr_str:
            phi = xi**2
        elif self._best_expr_str.startswith("log"):
            phi = np.log(xi + 1e-12)
        elif self._best_expr_str.startswith("1/"):
            xi_safe = np.where(np.abs(xi) > 1e-6, xi, 1e-6)
            phi = 1.0 / xi_safe
        else:
            phi = xi

        phi_scaled = self._scaler.transform(phi.reshape(-1, 1))
        result: NDArrayFloat = self._lr.predict(phi_scaled)
        return result


def get_model_specs() -> list[ModelSpec]:
    """Return 6 ModelSpec instances with hyperparameter grids.

    Param grid keys use 'model__' prefix for sklearn Pipeline compatibility.
    """
    return [
        ModelSpec(
            name="rf",
            estimator=RandomForestRegressor(random_state=42, n_jobs=1),
            param_grid={
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 5, None],
                "model__max_features": ["sqrt", 0.5],
            },
        ),
        ModelSpec(
            name="xgboost",
            estimator=XGBRegressor(
                random_state=42,
                n_jobs=1,
                verbosity=0,
                eval_metric="mae",
            ),
            param_grid={
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 4, 5],
                "model__learning_rate": [0.05, 0.1, 0.2],
                "model__subsample": [0.8, 1.0],
            },
        ),
        ModelSpec(
            name="gpr",
            estimator=GaussianProcessRegressor(normalize_y=True, random_state=42),
            param_grid={
                "model__kernel": [RBF(), Matern(nu=1.5), Matern(nu=2.5)],
                "model__alpha": [1e-3, 1e-2, 0.1],
            },
        ),
        ModelSpec(
            name="elasticnet",
            estimator=ElasticNet(max_iter=5000, random_state=42),
            param_grid={
                "model__alpha": [0.001, 0.01, 0.1, 1.0],
                "model__l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
        ModelSpec(
            name="krr",
            estimator=KernelRidge(),
            param_grid={
                "model__kernel": ["rbf"],
                "model__alpha": [0.001, 0.01, 0.1, 1.0],
                "model__gamma": [0.01, 0.1, 1.0, 10.0],
            },
        ),
        ModelSpec(
            name="rf_sisso",
            estimator=RFSISSORegressor(top_k=10, seed=42),
            param_grid={},  # No inner grid: RF-SISSO does its own selection
        ),
    ]

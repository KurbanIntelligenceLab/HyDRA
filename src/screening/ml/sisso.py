"""RF-SISSO symbolic regression (Task 1.5).

Implements a simplified RF-SISSO approach:
1. RF importance pre-screens ~85 raw features to top-20 primary descriptors.
2. SISSO-style exhaustive search over 1D and 2D constructed features:
   - 1D: simple feature transforms (f, f², log|f|, 1/f)
   - 2D: binary operations (fi + fj, fi - fj, fi * fj) on top-k pairs
3. Best expression selected via grouped 5-fold CV on all 60 samples.
4. Final expression reported with CV MAE, RMSE, R².

The analytical expression (e.g., "Eads ≈ a·(hh_distance) + b") becomes an
interpretable design rule for the JMCA paper.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from screening.ml.cv_strategy import NDArrayFloat, NDArrayInt, get_groups

logger = logging.getLogger(__name__)


@dataclass
class SISSOResult:
    """Best symbolic expression found by RF-SISSO."""

    expression: str           # Human-readable expression string
    cv_mae: float             # Mean CV MAE across 5 folds (eV)
    cv_rmse: float            # Mean CV RMSE (eV)
    cv_r2: float              # Mean CV R²
    dimension: int            # 1 or 2 (number of constructed features)
    top_features: list[str]   # RF-selected top features used in search
    coef_a: float             # Linear coefficient
    coef_b: float             # Intercept


def _grouped_cv_metrics(
    phi: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
) -> tuple[float, float, float]:
    """Evaluate a 1D constructed feature via grouped CV. Returns (MAE, RMSE, R²)."""
    kf = GroupKFold(n_splits=n_splits)
    maes: list[float] = []
    rmses: list[float] = []
    r2s: list[float] = []

    phi_2d = phi.reshape(-1, 1)

    for train_idx, test_idx in kf.split(phi_2d, y, groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(phi_2d[train_idx])
        X_te = scaler.transform(phi_2d[test_idx])
        lr = LinearRegression()
        lr.fit(X_tr, y[train_idx])
        y_pred: NDArrayFloat = lr.predict(X_te)
        maes.append(float(mean_absolute_error(y[test_idx], y_pred)))
        rmses.append(float(np.sqrt(mean_squared_error(y[test_idx], y_pred))))
        r2s.append(float(r2_score(y[test_idx], y_pred)))

    return float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(r2s))


def _fit_linear(
    phi: NDArrayFloat, y: NDArrayFloat
) -> tuple[float, float]:
    """Fit LinearRegression on 1D constructed feature, return (coef, intercept)."""
    scaler = StandardScaler()
    phi_s = scaler.fit_transform(phi.reshape(-1, 1))
    lr = LinearRegression()
    lr.fit(phi_s, y)
    return float(lr.coef_[0]), float(lr.intercept_)


def run_rf_sisso(
    df_ml: pd.DataFrame,
    feature_cols: list[str],
    top_k: int = 20,
    seed: int = 42,
) -> SISSOResult:
    """Run RF-SISSO: RF importance pre-screen + symbolic expression search.

    Searches 1D and 2D constructed features from top_k RF-selected features.
    Returns the expression with lowest grouped CV MAE.

    Args:
        df_ml: ML-labeled rows (60 samples).
        feature_cols: Feature columns to consider.
        top_k: Number of RF-top features to use in symbolic search.
        seed: Random seed for RF.

    Returns:
        SISSOResult with best expression and CV performance.
    """
    available = [c for c in feature_cols if c in df_ml.columns]
    X_df = df_ml[available].copy().fillna(df_ml[available].median())
    X_arr: NDArrayFloat = X_df.values.astype(np.float64)
    y: NDArrayFloat = df_ml["Eads"].values.astype(np.float64)
    groups: NDArrayInt = get_groups(df_ml)

    # Step 1: RF importance pre-screen
    rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)
    rf.fit(X_arr, y)
    top_indices = np.argsort(rf.feature_importances_)[-top_k:][::-1]
    top_feats = [available[int(i)] for i in top_indices]
    logger.info("RF-SISSO top-%d features: %s", top_k, top_feats[:5])

    best_mae = np.inf
    best_rmse = np.inf
    best_r2 = -np.inf
    best_expr = ""
    best_phi: NDArrayFloat = X_arr[:, int(top_indices[0])]
    best_dim = 1

    # Step 2: 1D search — single feature with transforms
    for idx in top_indices:
        fname = available[int(idx)]
        xi: NDArrayFloat = X_arr[:, int(idx)]

        candidates_1d: list[tuple[str, NDArrayFloat]] = [
            (f"{fname}", xi.copy()),
            (f"({fname})²", xi**2),
        ]
        if np.all(xi > 0):
            candidates_1d.append((f"log({fname})", np.log(xi + 1e-12)))
        xi_safe = np.where(np.abs(xi) > 1e-6, xi, 1e-6)
        candidates_1d.append((f"1/({fname})", 1.0 / xi_safe))

        for expr_str, phi in candidates_1d:
            if not np.isfinite(phi).all():
                continue
            mae, rmse, r2 = _grouped_cv_metrics(phi, y, groups)
            if mae < best_mae:
                best_mae, best_rmse, best_r2 = mae, rmse, r2
                best_expr = expr_str
                best_phi = phi
                best_dim = 1

    logger.info("RF-SISSO 1D best: %s  MAE=%.4f", best_expr, best_mae)

    # Step 3: 2D search — binary operations on top-10 feature pairs
    top10 = top_indices[:10]
    ops: list[tuple[str, object]] = [
        ("+", lambda a, b: a + b),
        ("-", lambda a, b: a - b),
        ("×", lambda a, b: a * b),
    ]

    for i_pos, i in enumerate(top10):
        for j in top10[i_pos:]:
            fi = available[int(i)]
            fj = available[int(j)]
            xi = X_arr[:, int(i)]
            xj = X_arr[:, int(j)]

            for op_str, op_fn in ops:
                phi = op_fn(xi, xj)  # type: ignore[operator]
                phi_arr: NDArrayFloat = np.array(phi, dtype=np.float64)
                if not np.isfinite(phi_arr).all():
                    continue
                mae, rmse, r2 = _grouped_cv_metrics(phi_arr, y, groups)
                if mae < best_mae:
                    best_mae, best_rmse, best_r2 = mae, rmse, r2
                    best_expr = f"({fi} {op_str} {fj})"
                    best_phi = phi_arr
                    best_dim = 2

    logger.info("RF-SISSO 2D best: %s  MAE=%.4f", best_expr, best_mae)

    # Step 4: Fit final linear model on best expression
    coef_a, coef_b = _fit_linear(best_phi, y)
    full_expr = f"Eads ≈ {coef_a:.4f}·{best_expr} + {coef_b:.4f}"

    logger.info("RF-SISSO final expression: %s", full_expr)
    logger.info(
        "RF-SISSO CV: MAE=%.4f eV, RMSE=%.4f eV, R²=%.4f",
        best_mae, best_rmse, best_r2,
    )

    return SISSOResult(
        expression=full_expr,
        cv_mae=best_mae,
        cv_rmse=best_rmse,
        cv_r2=best_r2,
        dimension=best_dim,
        top_features=top_feats,
        coef_a=coef_a,
        coef_b=coef_b,
    )


def save_sisso_result(result: SISSOResult, output_dir: Path) -> None:
    """Save RF-SISSO expression and CV metrics to a text file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== RF-SISSO Symbolic Expression ===",
        "",
        f"Expression ({result.dimension}D): {result.expression}",
        "",
        f"Grouped 5-fold CV Performance:",
        f"  MAE  = {result.cv_mae:.4f} eV",
        f"  RMSE = {result.cv_rmse:.4f} eV",
        f"  R²   = {result.cv_r2:.4f}",
        "",
        f"RF pre-screen top features:",
    ] + [f"  {i+1}. {f}" for i, f in enumerate(result.top_features[:10])]

    out_path = output_dir / "sisso_expression.txt"
    out_path.write_text("\n".join(lines))
    logger.info("Saved RF-SISSO result: %s", out_path)

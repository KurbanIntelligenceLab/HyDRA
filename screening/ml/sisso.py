"""RF-SISSO symbolic regression.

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


@dataclass
class SISSOSweepResult:
    """One row in the RF-SISSO complexity sweep."""

    n_terms: int                # number of terms in the additive model
    mode: str                   # "plain" or "constructed"
    expression: str             # human-readable equation
    feature_names: list[str]    # raw features used
    cv_mae: float
    cv_rmse: float
    cv_r2: float
    coefficients: list[float]   # linear coefficients (one per term)
    intercept: float


def _grouped_cv_metrics_nd(
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
) -> tuple[float, float, float]:
    """Evaluate multi-column features via grouped CV. Returns (MAE, RMSE, R²)."""
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    kf = GroupKFold(n_splits=n_splits)
    maes: list[float] = []
    rmses: list[float] = []
    r2s: list[float] = []

    for train_idx, test_idx in kf.split(X, y, groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])
        lr = LinearRegression()
        lr.fit(X_tr, y[train_idx])
        y_pred: NDArrayFloat = lr.predict(X_te)
        maes.append(float(mean_absolute_error(y[test_idx], y_pred)))
        rmses.append(float(np.sqrt(mean_squared_error(y[test_idx], y_pred))))
        r2s.append(float(r2_score(y[test_idx], y_pred)))

    return float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(r2s))


def _generate_candidate_terms(
    X_arr: NDArrayFloat,
    feature_names: list[str],
    extended_ops: bool = True,
) -> list[tuple[str, NDArrayFloat]]:
    """Generate constructed feature candidates.

    Args:
        extended_ops: If True, include division, 3-way products, cross-powers,
            and log-products. If False, only basic operators (+, −, ×) and 1D transforms.
    """
    candidates: list[tuple[str, NDArrayFloat]] = []
    n_feats = len(feature_names)

    # 1D: raw, ², log, 1/f
    for i, fname in enumerate(feature_names):
        xi = X_arr[:, i]
        candidates.append((fname, xi.copy()))
        candidates.append((f"({fname})²", xi ** 2))
        if np.all(xi > 0):
            candidates.append((f"log({fname})", np.log(xi + 1e-12)))
        xi_safe = np.where(np.abs(xi) > 1e-6, xi, 1e-6)
        candidates.append((f"1/({fname})", 1.0 / xi_safe))

    # 2D: fi op fj (addition, subtraction, multiplication)
    ops: list[tuple[str, object]] = [
        ("+", lambda a, b: a + b),
        ("−", lambda a, b: a - b),
        ("×", lambda a, b: a * b),
    ]
    for i in range(n_feats):
        for j in range(i, n_feats):
            xi = X_arr[:, i]
            xj = X_arr[:, j]
            for op_str, op_fn in ops:
                phi = op_fn(xi, xj)  # type: ignore[operator]
                phi_arr = np.array(phi, dtype=np.float64)
                if np.isfinite(phi_arr).all():
                    candidates.append(
                        (f"({feature_names[i]} {op_str} {feature_names[j]})", phi_arr)
                    )

    if not extended_ops:
        return [(name, arr) for name, arr in candidates if np.isfinite(arr).all()]

    # ── Extended operators (division, 3-way, cross-power, log) ───────────────

    # 2D: division fi / fj
    for i in range(n_feats):
        for j in range(n_feats):
            if i == j:
                continue
            xj_safe = np.where(np.abs(X_arr[:, j]) > 1e-6, X_arr[:, j], 1e-6)
            phi = X_arr[:, i] / xj_safe
            if np.isfinite(phi).all():
                candidates.append(
                    (f"({feature_names[i]} / {feature_names[j]})", phi)
                )

    # 2D: log-ratio log(fi / fj) — only when both > 0
    for i in range(n_feats):
        for j in range(n_feats):
            if i == j:
                continue
            xi, xj = X_arr[:, i], X_arr[:, j]
            if np.all(xi > 0) and np.all(xj > 0):
                phi = np.log((xi + 1e-12) / (xj + 1e-12))
                if np.isfinite(phi).all():
                    candidates.append(
                        (f"log({feature_names[i]} / {feature_names[j]})", phi)
                    )

    # 3D: triple products fi × fj × fk
    for i in range(n_feats):
        for j in range(i, n_feats):
            for k in range(j, n_feats):
                phi = X_arr[:, i] * X_arr[:, j] * X_arr[:, k]
                if np.isfinite(phi).all():
                    candidates.append((
                        f"({feature_names[i]} × {feature_names[j]} × {feature_names[k]})",
                        phi,
                    ))

    # Cross-power: fi² × fj
    for i in range(n_feats):
        for j in range(n_feats):
            if i == j:
                continue
            phi = X_arr[:, i] ** 2 * X_arr[:, j]
            if np.isfinite(phi).all():
                candidates.append(
                    (f"({feature_names[i]}² × {feature_names[j]})", phi)
                )

    # Log-product: log(|fi × fj|)
    for i in range(n_feats):
        for j in range(i, n_feats):
            phi = np.log(np.abs(X_arr[:, i] * X_arr[:, j]) + 1e-12)
            if np.isfinite(phi).all():
                candidates.append(
                    (f"log|{feature_names[i]} × {feature_names[j]}|", phi)
                )

    # Filter non-finite
    return [(name, arr) for name, arr in candidates if np.isfinite(arr).all()]


def _format_equation(
    term_names: list[str],
    coefficients: NDArrayFloat,
    intercept: float,
) -> str:
    """Format a multi-term linear equation as a human-readable string."""
    parts: list[str] = []
    for coef, name in zip(coefficients, term_names):
        parts.append(f"{coef:.4f}·{name}")
    return "Eads ≈ " + " + ".join(parts) + f" + {intercept:.4f}"


def run_sisso_sweep(
    df_ml: pd.DataFrame,
    feature_cols: list[str],
    min_dim: int = 2,
    max_dim: int = 8,
    max_terms: int = 30,
    mae_threshold: float = 0.005,
    seed: int = 42,
    extended_ops: bool = True,
) -> list[SISSOSweepResult]:
    """Run RF-SISSO complexity sweep: plain linear + constructed greedy.

    Plain mode: D=min_dim..max_dim raw features via RF importance ranking.
    Constructed mode: greedy forward selection of 1D/2D terms, adaptive
    stopping when MAE improvement < mae_threshold or max_terms reached.

    Args:
        df_ml: ML-labeled rows (60 samples).
        feature_cols: Feature columns to consider.
        min_dim: Minimum number of features/terms.
        max_dim: Maximum raw features for plain mode.
        max_terms: Hard cap on constructed terms (adaptive).
        mae_threshold: Stop when MAE improvement per term < this.
        seed: Random seed for RF importance.

    Returns:
        List of SISSOSweepResult for each (n_terms, mode).
    """
    available = [c for c in feature_cols if c in df_ml.columns]
    X_df = df_ml[available].copy().fillna(df_ml[available].median())
    X_arr: NDArrayFloat = X_df.values.astype(np.float64)
    y: NDArrayFloat = df_ml["Eads"].values.astype(np.float64)
    groups: NDArrayInt = get_groups(df_ml)

    # RF importance ranking
    rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)
    rf.fit(X_arr, y)
    importance_order = np.argsort(rf.feature_importances_)[::-1]
    ranked_features = [available[int(i)] for i in importance_order]
    logger.info("SISSO sweep — RF-ranked features: %s", ranked_features)

    results: list[SISSOSweepResult] = []

    # ── Plain linear: D=min_dim..max_dim ─────────────────────────────────────
    for d in range(min_dim, min(max_dim, len(available)) + 1):
        selected = ranked_features[:d]
        col_indices = [available.index(f) for f in selected]
        X_sub = X_arr[:, col_indices]

        mae, rmse, r2 = _grouped_cv_metrics_nd(X_sub, y, groups)

        # Fit on all data for coefficients
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X_sub)
        lr = LinearRegression()
        lr.fit(X_s, y)

        expr = _format_equation(selected, lr.coef_, float(lr.intercept_))

        results.append(SISSOSweepResult(
            n_terms=d,
            mode="plain",
            expression=expr,
            feature_names=selected,
            cv_mae=mae,
            cv_rmse=rmse,
            cv_r2=r2,
            coefficients=[float(c) for c in lr.coef_],
            intercept=float(lr.intercept_),
        ))
        logger.info("SISSO sweep plain D=%d: MAE=%.4f R²=%.4f", d, mae, r2)

    # ── Constructed greedy forward ───────────────────────────────────────────
    all_candidates = _generate_candidate_terms(X_arr, available, extended_ops=extended_ops)
    logger.info("SISSO sweep — %d candidate terms generated", len(all_candidates))

    selected_terms: list[tuple[str, NDArrayFloat]] = []
    prev_mae = np.inf

    for step in range(max_terms):
        best_candidate_mae = np.inf
        best_candidate_idx = -1

        # Build current feature matrix
        if selected_terms:
            X_current = np.column_stack([arr for _, arr in selected_terms])
        else:
            X_current = np.empty((len(y), 0))

        for c_idx, (c_name, c_arr) in enumerate(all_candidates):
            # Skip if this exact term is already selected
            if any(c_name == s_name for s_name, _ in selected_terms):
                continue

            # Try adding this candidate
            if X_current.shape[1] == 0:
                X_trial = c_arr.reshape(-1, 1)
            else:
                X_trial = np.column_stack([X_current, c_arr])

            mae, _, _ = _grouped_cv_metrics_nd(X_trial, y, groups)
            if mae < best_candidate_mae:
                best_candidate_mae = mae
                best_candidate_idx = c_idx

        if best_candidate_idx < 0:
            break

        # Check adaptive stopping
        improvement = prev_mae - best_candidate_mae
        n_terms = len(selected_terms) + 1

        selected_terms.append(all_candidates[best_candidate_idx])
        prev_mae = best_candidate_mae

        # Evaluate full metrics for this step
        X_built = np.column_stack([arr for _, arr in selected_terms])
        mae, rmse, r2 = _grouped_cv_metrics_nd(X_built, y, groups)

        # Fit on all data for coefficients
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X_built)
        lr = LinearRegression()
        lr.fit(X_s, y)

        term_names = [name for name, _ in selected_terms]
        expr = _format_equation(term_names, lr.coef_, float(lr.intercept_))

        # Extract raw feature names used
        raw_feats_used: set[str] = set()
        for name, _ in selected_terms:
            for f in available:
                if f in name:
                    raw_feats_used.add(f)

        # Only record from min_dim onwards
        if n_terms >= min_dim:
            results.append(SISSOSweepResult(
                n_terms=n_terms,
                mode="constructed",
                expression=expr,
                feature_names=sorted(raw_feats_used),
                cv_mae=mae,
                cv_rmse=rmse,
                cv_r2=r2,
                coefficients=[float(c) for c in lr.coef_],
                intercept=float(lr.intercept_),
            ))
            logger.info(
                "SISSO sweep constructed D=%d: MAE=%.4f R²=%.4f  Δ=%.4f  %s",
                n_terms, mae, r2, improvement,
                all_candidates[best_candidate_idx][0],
            )

        # Adaptive stop check (only after min_dim)
        if n_terms >= max_dim and improvement < mae_threshold:
            logger.info(
                "SISSO sweep — adaptive stop at %d terms (Δ=%.4f < %.4f)",
                n_terms, improvement, mae_threshold,
            )
            break

    return results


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

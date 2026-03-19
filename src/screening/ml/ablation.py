"""Feature group ablation study (Task 1.6).

Drops one feature category at a time, retrains best model with 5-fold grouped CV,
measures ΔRMSE = RMSE_ablated - RMSE_baseline.

Positive ΔRMSE = the dropped group carries signal.
Zero ΔRMSE = the dropped group is redundant.

Groups are defined over the 23 stable features from master_dataset_reduced.csv.
Features not present in a given dataset are silently excluded per group.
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
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from screening.ml.cv_strategy import NDArrayFloat, NDArrayInt, get_groups
from screening.ml.models import ModelSpec

logger = logging.getLogger(__name__)

# Feature groups over the 23 stable features (master_dataset_reduced.csv)
# Charge transfer vs electronic comparison is the key scientific question
FEATURE_GROUPS: dict[str, list[str]] = {
    "electronic": [
        "LUMO", "delta_HOMO", "delta_eta", "delta_InGap_N", "cb_edge", "dos_asymmetry"
    ],
    "geometric": [
        "hh_distance", "dop_h2_distance", "h2_tilt_angle",
        "dop_O_min", "coord_number_O", "nearest_Ti_dist",
    ],
    "charge_transfer": [
        "delta_Q_dop", "delta_d_pop", "delta_s_pop", "delta_p_pop", "kubas_candidate"
    ],
    "orbital_populations": ["s_pop"],
    "defect_chemistry": ["abs_Delta_q", "ionic_radius_mismatch", "Avg_Q_O_bare"],
    "elemental": ["ionization_energy_1_eV", "electron_affinity_eV"],
    "all_deltas": [
        "delta_HOMO", "delta_eta", "delta_InGap_N",
        "delta_Q_dop", "delta_d_pop", "delta_s_pop", "delta_p_pop",
    ],
}


@dataclass
class AblationResult:
    """Result of dropping one feature group."""

    group_name: str
    features_dropped: list[str]    # Features actually dropped (present in dataset)
    n_features_remaining: int
    rmse_baseline: float           # RMSE with all features
    rmse_ablated: float            # RMSE without this group
    delta_rmse: float              # rmse_ablated - rmse_baseline (positive = group matters)
    pct_change: float              # delta_rmse / rmse_baseline * 100


def _cv_rmse(
    spec: ModelSpec,
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
) -> float:
    """5-fold grouped CV RMSE for one feature set. Returns mean RMSE."""
    kf = GroupKFold(n_splits=n_splits)
    rmses: list[float] = []

    for train_idx, test_idx in kf.split(X, y, groups):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", clone(spec.estimator)),
        ])
        if spec.best_params if hasattr(spec, "best_params") else False:
            pass  # params already set on estimator from refit
        pipe.fit(X[train_idx], y[train_idx])
        y_pred: NDArrayFloat = pipe.predict(X[test_idx])
        rmses.append(float(np.sqrt(mean_squared_error(y[test_idx], y_pred))))

    return float(np.mean(rmses))


def _run_ablation_sync(
    spec: ModelSpec,
    df_ml: pd.DataFrame,
    all_feature_cols: list[str],
    baseline_rmse: float,
    n_splits: int = 5,
) -> list[AblationResult]:
    """Run all 7 ablation experiments. Blocking — call via asyncio.to_thread()."""
    y: NDArrayFloat = df_ml["Eads"].values.astype(np.float64)
    groups: NDArrayInt = get_groups(df_ml)
    results: list[AblationResult] = []

    for group_name, group_features in FEATURE_GROUPS.items():
        # Only drop features actually present in the dataset
        to_drop = [f for f in group_features if f in all_feature_cols]
        remaining = [f for f in all_feature_cols if f not in to_drop]

        if not remaining:
            logger.warning("Ablation '%s': no features remaining after drop — skipping", group_name)
            continue

        if not to_drop:
            logger.info("Ablation '%s': no features to drop (none in dataset)", group_name)

        X_ablated: NDArrayFloat = df_ml[remaining].fillna(
            df_ml[remaining].median()
        ).values.astype(np.float64)

        ablated_rmse = _cv_rmse(spec, X_ablated, y, groups, n_splits)
        delta = ablated_rmse - baseline_rmse
        pct = (delta / baseline_rmse) * 100.0 if baseline_rmse > 0 else 0.0

        results.append(AblationResult(
            group_name=group_name,
            features_dropped=to_drop,
            n_features_remaining=len(remaining),
            rmse_baseline=baseline_rmse,
            rmse_ablated=ablated_rmse,
            delta_rmse=delta,
            pct_change=pct,
        ))
        logger.info(
            "Ablation [%s]: RMSE %.4f → %.4f (ΔRMSE=%+.4f, %+.1f%%)",
            group_name, baseline_rmse, ablated_rmse, delta, pct,
        )

    return sorted(results, key=lambda r: -r.delta_rmse)


async def run_ablation(
    spec: ModelSpec,
    df_ml: pd.DataFrame,
    all_feature_cols: list[str],
    baseline_rmse: float,
    n_splits: int = 5,
) -> list[AblationResult]:
    """Async wrapper: run all 7 ablation experiments in a thread pool."""
    return await asyncio.to_thread(
        _run_ablation_sync, spec, df_ml, all_feature_cols, baseline_rmse, n_splits
    )


def ablation_to_dataframe(results: list[AblationResult]) -> pd.DataFrame:
    """Convert ablation results to a display-ready DataFrame."""
    rows = []
    for r in results:
        rows.append({
            "Feature Group": r.group_name,
            "Dropped Features": ", ".join(r.features_dropped),
            "N Remaining": r.n_features_remaining,
            "RMSE Baseline (eV)": round(r.rmse_baseline, 4),
            "RMSE Ablated (eV)": round(r.rmse_ablated, 4),
            "ΔRMSE (eV)": round(r.delta_rmse, 4),
            "% Change": round(r.pct_change, 1),
        })
    return pd.DataFrame(rows)

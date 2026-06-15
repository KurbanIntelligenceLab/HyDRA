"""Uncertainty-aware classification of dopants against the reversible window.

Quantifies how the GPR model uncertainty (~0.3 eV) affects candidate
classification and dopant ranking against the DOE reversible-H2 adsorption
window [-0.60, -0.20] eV.

For every (dopant, H2 config) the best model (GPR) is evaluated *out-of-fold*
under the same 10x5 grouped nested CV as the main pipeline (group = dopant
element; a dopant's perpendicular and parallel configs never split across
train/test), capturing both the posterior mean ``mu`` and posterior std
``sigma`` via ``predict(return_std=True)``. Across the 10 repeats the predictive
distribution is pooled with the law of total variance::

    sigma_total^2 = mean_r(sigma_r^2) + var_r(mu_r)

The window-membership probability under N(mu, sigma_total^2) is::

    P = Phi((EMAX - mu)/sigma_total) - Phi((EMIN - mu)/sigma_total)

Each dopant is then assigned a confidence tier (high / borderline / low) from
``P``. This turns the point-prediction screen into a calibrated probabilistic
one and shows that uncertainty does not destabilise the recommended ranking.

Run:  uv run python -m screening.ml.uncertainty
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from screening.ml.cv_strategy import (
    NDArrayFloat,
    NDArrayInt,
    get_groups,
    repeated_grouped_kfold,
)
from screening.ml.models import get_model_specs

logger = logging.getLogger(__name__)

# DOE reversible-H2 window (eV) — must match screening.features.targets._DOE_EADS_*
EADS_WINDOW_MIN = -0.60
EADS_WINDOW_MAX = -0.20

# Confidence-tier thresholds on the window-membership probability P.
TIER_HIGH = 0.50
TIER_BORDERLINE = 0.20

# The eight stability-selected descriptors (output of dimensionality reduction).
FEATURES: list[str] = [
    "dop_O_min", "coord_number_O", "hh_distance", "dop_h2_distance",
    "h2_tilt_angle", "delta_HOMO", "delta_InGap_N", "delta_d_pop",
]

ML_DIR = Path("outputs/ml")
ML_DATASET = ML_DIR / "ml_dataset.csv"
CSV_CONFIG_NAME = "window_classification_byconfig.csv"
CSV_DOPANT_NAME = "window_classification_bydopant.csv"
TEX_NAME = "window_classification.tex"


def _tier(p: float) -> str:
    """Map a window-membership probability to a confidence tier."""
    if p >= TIER_HIGH:
        return "high"
    if p >= TIER_BORDERLINE:
        return "borderline"
    return "low"


def compute_oof_mu_sigma(
    x: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
    n_repeats: int = 10,
) -> tuple[NDArrayFloat, NDArrayFloat]:
    """Out-of-fold GPR posterior mean and pooled std for every sample.

    Mirrors ``screening.ml.trainer._train_one_model`` for the GPR spec (same
    imputer -> scaler -> GPR pipeline and inner grouped ``GridSearchCV``), and
    additionally records the posterior std on the held-out fold. Returns
    ``(mu_bar, sigma_total)`` each of shape ``(n_samples,)``.
    """
    spec = next(s for s in get_model_specs() if s.name == "gpr")
    n = len(y)
    mu_rep = np.full((n_repeats, n), np.nan, dtype=np.float64)
    sd_rep = np.full((n_repeats, n), np.nan, dtype=np.float64)

    for fold_idx, (tr, te) in enumerate(
        repeated_grouped_kfold(x, y, groups, n_splits, n_repeats)
    ):
        rep = fold_idx // n_splits
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", clone(spec.estimator)),
        ])
        grid = GridSearchCV(
            pipe,
            spec.param_grid,
            cv=GroupKFold(n_splits=n_splits),
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
        )
        grid.fit(x[tr], y[tr], groups=groups[tr])
        best = grid.best_estimator_
        # Split off the fitted preprocessor and call GPR.predict(return_std=True)
        # directly — the same pattern used in ml_pipeline.py for GPR uncertainty.
        x_te = best[:-1].transform(x[te])
        mu, sd = best.named_steps["model"].predict(x_te, return_std=True)
        mu_rep[rep, te] = mu
        sd_rep[rep, te] = sd

    mu_bar = np.nanmean(mu_rep, axis=0)
    within = np.nanmean(sd_rep ** 2, axis=0)      # E_r[Var]
    between = np.nanvar(mu_rep, axis=0)            # Var_r[E]
    sigma_total = np.sqrt(within + between)
    return mu_bar.astype(np.float64), sigma_total.astype(np.float64)


def window_probability(mu: NDArrayFloat, sigma: NDArrayFloat) -> NDArrayFloat:
    """P(EMIN <= Eads <= EMAX) under a N(mu, sigma^2) predictive distribution."""
    sig = np.clip(sigma, 1e-9, None)
    hi = norm.cdf((EADS_WINDOW_MAX - mu) / sig)
    lo = norm.cdf((EADS_WINDOW_MIN - mu) / sig)
    return np.asarray(hi - lo, dtype=np.float64)


def _cfg_symbol(cfg: str) -> str:
    return r"$\perp$" if cfg == "h2" else r"$\parallel$"


def _latex_table(by_dop: pd.DataFrame) -> str:
    """Render the per-dopant SI table body (sorted by P, descending)."""
    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Dopant & Config & $\hat{\mu}\pm\sigma$ (eV) & "
        r"$P(\Eads\!\in\!\text{window})$ & Tier & DFTB $\Eads$ (eV) \\",
        r"\midrule",
    ]
    for row in by_dop.itertuples(index=False):
        lines.append(
            f"{row.element} & {_cfg_symbol(str(row.config))} & "
            f"${row.mu:.2f}\\pm{row.sigma:.2f}$ & {row.p_window:.2f} & "
            f"{row.tier} & ${row.eads_true:.2f}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def build_window_classification(
    df_ml: pd.DataFrame, feature_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-(dopant, config) and per-dopant window-classification frames.

    Computes the GPR out-of-fold posterior mean/std (mirroring the main
    pipeline's CV), the window-membership probability, and the confidence tier.
    ``feature_cols`` should be the stability-selected descriptors from
    dimensionality reduction; pass the pipeline's live list so the wired-in
    stage never goes stale if the reduction changes.

    Returns ``(by_cfg, by_dop)``; ``by_dop`` keeps each dopant's more favourable
    configuration (highest window probability), sorted by ``P`` descending.
    """
    x = df_ml[feature_cols].to_numpy(dtype=np.float64)
    y = df_ml["Eads"].to_numpy(dtype=np.float64)
    groups = get_groups(df_ml)

    mu, sigma = compute_oof_mu_sigma(x, y, groups)
    p_window = window_probability(mu, sigma)

    by_cfg = pd.DataFrame({
        "element": df_ml["Element"].astype(str),
        "config": df_ml["Config"].astype(str),
        "eads_true": y,
        "mu": mu,
        "sigma": sigma,
        "p_window": p_window,
        "in_window_true": df_ml["DOE_compliant"].to_numpy(dtype=np.float64),
    })
    by_cfg["tier"] = [_tier(float(v)) for v in by_cfg["p_window"]]
    by_cfg = by_cfg.sort_values(["element", "config"]).reset_index(drop=True)

    # Per dopant: keep the more favourable config (highest window probability).
    keep = by_cfg.groupby("element")["p_window"].idxmax()
    by_dop = (
        by_cfg.loc[keep]
        .sort_values("p_window", ascending=False)
        .reset_index(drop=True)
    )
    return by_cfg, by_dop


def write_window_outputs(
    by_cfg: pd.DataFrame,
    by_dop: pd.DataFrame,
    *,
    out_dir: Path = ML_DIR,
    extra_tex_paths: Iterable[Path] = (),
) -> None:
    """Write the two CSVs and the LaTeX table body.

    The table is written to ``out_dir / TEX_NAME`` and to every path in
    ``extra_tex_paths`` — e.g. a tracked copy under the manuscript tree for
    ``\\input``, since ``outputs/`` is gitignored.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    by_cfg.to_csv(out_dir / CSV_CONFIG_NAME, index=False)
    by_dop.to_csv(out_dir / CSV_DOPANT_NAME, index=False)

    table = _latex_table(by_dop)
    for tex_path in (out_dir / TEX_NAME, *extra_tex_paths):
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        tex_path.write_text(table, encoding="utf-8")


def run() -> pd.DataFrame:
    """Standalone entry point: compute the tables from the cached ML dataset."""
    df = pd.read_csv(ML_DATASET)
    by_cfg, by_dop = build_window_classification(df, FEATURES)
    write_window_outputs(by_cfg, by_dop)

    counts = {t: int((by_dop["tier"] == t).sum()) for t in ("high", "borderline", "low")}
    logger.info("Per-dopant tier counts: %s", counts)
    print("=== uncertainty-window classification ===")
    print(f"per-dopant tier counts (n={len(by_dop)}): {counts}")
    print(f"mean OOF sigma (by config): {float(by_cfg['sigma'].mean()):.3f} eV   "
          f"median P(window): {float(by_dop['p_window'].median()):.2f}")
    print(f"wrote: {ML_DIR / CSV_CONFIG_NAME}\n       {ML_DIR / CSV_DOPANT_NAME}"
          f"\n       {ML_DIR / TEX_NAME}")
    return by_dop


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()


if __name__ == "__main__":
    main()

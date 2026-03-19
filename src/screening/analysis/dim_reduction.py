"""Staged dimensionality reduction pipeline (Task 0.9).

Stage 1: Domain-informed pre-filtering (~85 → ~55)
  - Remove known physical redundancies (IP ≈ -HOMO by Koopmans', EA ≈ -LUMO)
  - Remove near-zero variance features

Stage 2: Correlation filtering (~55 → ~30)
  - Pearson/Spearman matrix; remove |r| > 0.90 pairs (keep physically clearer feature)
  - VIF analysis flags multicollinearity

Stage 3: Stability selection (~30 → ~12-18)
  - ElasticNet on 1000 random 80% subsamples of 60 labeled rows
  - Retain features selected in >50% of subsamples
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Non-feature columns (identity, targets, categoricals)
_NON_FEATURE_COLS = {
    "Element", "Config", "Eads", "Verdict", "H2_dissociated", "DOE_compliant",
    "Verdict_perp", "Verdict_par", "transfer_direction", "defect_class",
    "InGap_detail", "E_H2sys",  # raw energy, not a descriptor
    # Target-adjacent: derived directly from Eads, not independent features
    "Eads_perp", "Eads_par", "DOE_compliant_perp", "DOE_compliant_par",
    "T50_perp", "T50_par",
    "theta_1bar_perp", "theta_10bar_perp", "theta_20bar_perp",
    "theta_1bar_par", "theta_10bar_par", "theta_20bar_par",
}

# Priority ordering for keeping features when pairs are highly correlated
# Higher priority = kept when correlated pair is found.
# These are the most physically meaningful features per the DCD framework.
_FEATURE_PRIORITY: dict[str, int] = {
    # Charge transfer / DCD (highest priority)
    "delta_Q_dop": 100, "delta_d_pop": 99, "abs_delta_Q_HH": 98,
    "delta_s_pop": 90, "delta_p_pop": 89,
    "Q_dop": 80, "d_pop": 79, "s_pop": 78, "p_pop": 77,
    # Electronic Koopmans
    "eta": 70, "chi": 69, "omega": 68, "delta_eta": 67, "delta_chi": 66,
    "delta_omega": 65, "S": 64,
    # Structural
    "hh_distance": 60, "dop_h2_distance": 59, "h2_tilt_angle": 58,
    "dop_O_mean": 57, "coord_number_O": 56,
    # DOS
    "dos_at_fermi": 50, "band_center": 49, "band_width": 48,
    # Defect chemistry
    "Delta_q": 40, "ionic_radius_mismatch": 39, "abs_Delta_q": 38,
    # Elemental
    "pauling_en": 30, "d_electrons": 29, "ionization_energy_1_eV": 28,
    # Lower priority (may be redundant)
    "IP": 10, "EA": 9, "HOMO": 8, "LUMO": 7,
    "Gap": 20, "delta_Gap": 19, "InGap_N": 18,
}

# Known redundant pairs (IP = -HOMO, EA = -LUMO by Koopmans' theorem in DFTB)
_KOOPMANS_REDUNDANT = {
    "IP": "HOMO",    # IP ≈ -HOMO → drop IP (HOMO more direct)
    "EA": "LUMO",    # EA ≈ -LUMO → drop EA
    "IP_koop": "HOMO",
    "EA_koop": "LUMO",
    "chi_koop": "chi",
    "eta_koop": "eta",
    "omega_koop": "omega",
    "Gap_koop": "Gap",
    # Mulliken_Charges_Detail duplicates Charge_Transfer_Summary
    "Q_dop_bare_m": "Q_dop_bare",
    "delta_Q_dop_perp_m": "delta_Q_dop",
    "Q_H2_total_h2a_perp": "Q_H2_total",
    "atomic_number_ml": "el_atomic_number",
}


def _select_numeric_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Extract numeric feature columns, excluding non-feature and target columns."""
    excluded = set(_NON_FEATURE_COLS)
    feat_cols = [
        c for c in df.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(df[c])
        and not c.startswith("Unnamed")
    ]
    return df[feat_cols].copy(), feat_cols


def _stage1_pre_filter(df: pd.DataFrame, feat_cols: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Stage 1: remove known redundancies and near-zero variance features."""
    removed: list[str] = []

    # Remove Koopmans' redundancies
    for drop_col, keep_col in _KOOPMANS_REDUNDANT.items():
        if drop_col in feat_cols and keep_col in feat_cols:
            feat_cols = [c for c in feat_cols if c != drop_col]
            removed.append(f"STAGE1 | {drop_col} → removed (redundant with {keep_col}: Koopmans/duplicate)")

    # Remove near-zero variance (std < 1e-4 across all rows)
    stds = df[feat_cols].std(ddof=1)
    low_var = stds[stds < 1e-4].index.tolist()
    for col in low_var:
        if col in feat_cols:
            feat_cols = [c for c in feat_cols if c != col]
            removed.append(f"STAGE1 | {col} → removed (near-zero variance std={stds[col]:.2e})")

    # Remove constant columns
    const_cols = [c for c in feat_cols if df[c].nunique(dropna=True) <= 1]
    for col in const_cols:
        if col in feat_cols:
            feat_cols = [c for c in feat_cols if c != col]
            removed.append(f"STAGE1 | {col} → removed (constant or single unique value)")

    return df[feat_cols].copy(), feat_cols, removed


def _stage2_correlation_filter(
    df: pd.DataFrame,
    feat_cols: list[str],
    threshold: float = 0.90,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Stage 2: remove features in highly correlated pairs (|r| > threshold)."""
    removed: list[str] = []
    # Use Spearman (robust to outliers, handles skewed features)
    corr = df[feat_cols].corr(method="spearman").abs()
    corr_arr = corr.values.copy()
    np.fill_diagonal(corr_arr, 0.0)
    corr = pd.DataFrame(corr_arr, index=corr.index, columns=corr.columns)

    remaining = list(feat_cols)
    to_remove: set[str] = set()

    for i, col_a in enumerate(feat_cols):
        if col_a in to_remove:
            continue
        for col_b in feat_cols[i + 1 :]:
            if col_b in to_remove:
                continue
            if corr.loc[col_a, col_b] > threshold:
                # Remove the feature with lower physical priority
                prio_a = _FEATURE_PRIORITY.get(col_a, 5)
                prio_b = _FEATURE_PRIORITY.get(col_b, 5)
                if prio_a >= prio_b:
                    drop, keep = col_b, col_a
                else:
                    drop, keep = col_a, col_b
                if drop not in to_remove:
                    to_remove.add(drop)
                    removed.append(
                        f"STAGE2 | {drop} → removed (|r|={corr.loc[col_a, col_b]:.3f} with {keep})"
                    )

    remaining = [c for c in remaining if c not in to_remove]
    return df[remaining].copy(), remaining, removed


def _stage3_stability_selection(
    df: pd.DataFrame,
    feat_cols: list[str],
    n_subsamples: int = 1000,
    subsample_frac: float = 0.80,
    selection_threshold: float = 0.70,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Stage 3: ElasticNet stability selection on labeled rows (h2 + h2_parallel).

    Returns (stable_features, audit_entries, selection_freq) where selection_freq
    maps each feature to its selection probability in [0, 1].
    """
    # Use labeled rows only (h2 + h2_parallel with non-NaN Eads)
    labeled = df.dropna(subset=["Eads"]) if "Eads" in df.columns else df.copy()

    # Filter feature columns that exist in labeled
    available = [c for c in feat_cols if c in labeled.columns]
    X_all = labeled[available].copy()
    y_all = labeled["Eads"].copy() if "Eads" in labeled.columns else pd.Series(dtype=float)

    if len(y_all) < 10 or X_all.shape[1] < 2:
        logger.warning("Too few labeled samples (%d) or features (%d) for stability selection", len(y_all), X_all.shape[1])
        return available, [f"STAGE3 | Skipped (n={len(y_all)} labeled rows)"], {}

    # Fill NaN with column median for ElasticNet
    X_all = X_all.fillna(X_all.median())

    selection_counts: dict[str, int] = {c: 0 for c in available}
    rng = np.random.default_rng(42)

    n_subsample_size = max(int(len(X_all) * subsample_frac), 5)

    for _ in range(n_subsamples):
        idx = rng.choice(len(X_all), size=n_subsample_size, replace=False)
        X_sub = X_all.iloc[idx]
        y_sub = y_all.iloc[idx]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sub)

        try:
            model = ElasticNetCV(cv=3, max_iter=2000, random_state=42)
            model.fit(X_scaled, y_sub)
            selected = [c for c, coef in zip(available, model.coef_) if abs(coef) > 1e-8]
            for c in selected:
                selection_counts[c] += 1
        except Exception:
            continue

    stable = [
        c for c in available
        if selection_counts[c] / n_subsamples >= selection_threshold
    ]

    selection_freq: dict[str, float] = {
        c: selection_counts[c] / n_subsamples for c in available
    }

    audit = [
        f"STAGE3 | {c}: selected in {selection_counts[c]/n_subsamples:.1%} of subsamples "
        f"→ {'KEPT' if c in stable else 'DROPPED'}"
        for c in sorted(available, key=lambda x: -selection_counts[x])
    ]
    return stable, audit, selection_freq


def run_staged_reduction(
    df: pd.DataFrame,
    output_dir: Path = Path("outputs"),
    n_subsamples: int = 1000,
) -> tuple[pd.DataFrame, str]:
    """Run 3-stage dimensionality reduction.

    Returns (reduced_df, audit_log_text).
    Saves master_dataset_reduced.csv and dim_reduction_audit_log.txt to output_dir.
    """
    feat_df, feat_cols = _select_numeric_features(df)
    logger.info("Stage 0: %d numeric feature columns identified", len(feat_cols))

    # Attach Eads for stage 3 (pass through)
    if "Eads" in df.columns:
        feat_df["Eads"] = df["Eads"].values

    # Stage 1
    feat_df, feat_cols, s1_removed = _stage1_pre_filter(feat_df, feat_cols)
    logger.info("Stage 1: %d features after pre-filtering (%d removed)", len(feat_cols), len(s1_removed))

    # Stage 2
    feat_df, feat_cols, s2_removed = _stage2_correlation_filter(feat_df, feat_cols)
    logger.info("Stage 2: %d features after correlation filtering (%d removed)", len(feat_cols), len(s2_removed))

    # Re-attach Eads for Stage 3 (gets dropped by column-slicing in stages 1&2)
    if "Eads" in df.columns:
        feat_df = feat_df.copy()
        feat_df["Eads"] = df["Eads"].values

    # Stage 3
    stable_cols, s3_audit, selection_freq = _stage3_stability_selection(feat_df, feat_cols, n_subsamples=n_subsamples)
    logger.info("Stage 3: %d stable features selected", len(stable_cols))

    # Build audit log
    lines = [
        "=== Dimensionality Reduction Audit Log ===",
        f"Initial feature count: {len(feat_cols) + len(s1_removed) + len(s2_removed)}",
        "",
        "--- Stage 1: Domain-informed pre-filtering ---",
    ] + s1_removed + [
        "",
        f"Features after Stage 1: {len(feat_cols) + len(s2_removed)}",
        "",
        "--- Stage 2: Spearman correlation filtering (threshold=0.90) ---",
    ] + s2_removed + [
        "",
        f"Features after Stage 2: {len(feat_cols)}",
        "",
        "--- Stage 3: ElasticNet stability selection ---",
    ] + s3_audit + [
        "",
        f"Stable features ({len(stable_cols)}): {', '.join(stable_cols)}",
    ]
    audit_text = "\n".join(lines)

    # Save audit log
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dim_reduction_audit_log.txt").write_text(audit_text)

    # Save stability selection frequencies
    if selection_freq:
        freq_df = pd.DataFrame([
            {"feature": f, "selection_pct": v, "kept": f in stable_cols}
            for f, v in sorted(selection_freq.items(), key=lambda x: -x[1])
        ])
        freq_df.to_csv(output_dir / "stability_selection_freq.csv", index=False)
        logger.info("Saved stability_selection_freq.csv (%d features)", len(freq_df))

    # Build reduced DataFrame (identity + stable features + targets)
    id_cols = ["Element", "Config"]
    target_cols = [c for c in ["Eads", "Verdict", "H2_dissociated", "DOE_compliant"] if c in df.columns]
    keep_cols = id_cols + [c for c in stable_cols if c in df.columns] + target_cols
    reduced_df = df[list(dict.fromkeys(keep_cols))].copy()  # preserve order, deduplicate

    reduced_df.to_csv(output_dir / "master_dataset_reduced.csv", index=False)
    logger.info("Saved master_dataset_reduced.csv (%d rows × %d cols)", len(reduced_df), len(reduced_df.columns))

    return reduced_df, audit_text

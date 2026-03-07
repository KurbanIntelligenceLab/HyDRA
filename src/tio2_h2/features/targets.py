"""Assign target variables (Task 0.8).

Eads is orientation-matched:
  - h2 rows → Eads = Eads_perp (from All_Data Eads⊥)
  - h2_parallel rows → Eads = Eads_par (from All_Data Eads∥)
  - bare rows → Eads = NaN (reference states, not prediction targets)

Verdict is also orientation-matched (from Best_Perpendicular / Best_Parallel sheets).
"""

from __future__ import annotations

import pandas as pd

# Map raw Verdict strings to ordinal codes
_VERDICT_MAP: dict[str, int] = {
    "★ Excellent": 3,
    "★Excellent": 3,
    "✓ Good": 2,
    "✓Good": 2,
    "⚠ OK": 1,
    "⚠OK": 1,
    "✗ Poor": 0,
    "✗Poor": 0,
}

# DOE reversible H2 storage window (eV)
_DOE_EADS_MIN = -0.60
_DOE_EADS_MAX = -0.20

# H2 dissociation threshold (Å)
_HH_DISSOCIATION_THRESHOLD = 1.0


def _encode_verdict(raw: str) -> float:
    """Convert raw Verdict string to ordinal code (0–3), or NaN if empty."""
    if not raw or raw == "nan":
        return float("nan")
    # Strip surrounding whitespace and try direct match
    raw = raw.strip()
    if raw in _VERDICT_MAP:
        return float(_VERDICT_MAP[raw])
    # Partial match fallback
    for key, code in _VERDICT_MAP.items():
        if key.replace(" ", "") in raw.replace(" ", ""):
            return float(code)
    return float("nan")


def assign_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Assign Eads, Verdict, H2_dissociated, and DOE_compliant columns.

    Requires:
    - 'Config' column with values 'bare' / 'h2' / 'h2_parallel'
    - 'Eads_perp', 'Eads_par' columns (from All_Data)
    - 'Verdict_perp', 'Verdict_par' columns (from Best_Perpendicular/Parallel)
    - 'hh_distance' column (from xyz_parser)
    """
    df = df.copy()

    # Initialize
    df["Eads"] = float("nan")
    df["Verdict"] = float("nan")

    h2_mask = df["Config"] == "h2"
    par_mask = df["Config"] == "h2_parallel"

    # h2 rows → Eads⊥ and Verdict_perp
    df.loc[h2_mask, "Eads"] = df.loc[h2_mask, "Eads_perp"]
    df.loc[h2_mask, "Verdict"] = df.loc[h2_mask, "Verdict_perp"].apply(
        lambda v: _encode_verdict(str(v))
    )

    # h2_parallel rows → Eads∥ and Verdict_par
    df.loc[par_mask, "Eads"] = df.loc[par_mask, "Eads_par"]
    df.loc[par_mask, "Verdict"] = df.loc[par_mask, "Verdict_par"].apply(
        lambda v: _encode_verdict(str(v))
    )

    # H2 dissociation: H-H > 1.0 Å (NaN for bare)
    df["H2_dissociated"] = float("nan")
    h2_all = h2_mask | par_mask
    df.loc[h2_all, "H2_dissociated"] = (
        df.loc[h2_all, "hh_distance"] > _HH_DISSOCIATION_THRESHOLD
    ).astype(float)

    # DOE compliance: -0.60 ≤ Eads ≤ -0.20 eV (NaN for bare)
    df["DOE_compliant"] = float("nan")
    df.loc[h2_all, "DOE_compliant"] = (
        (df.loc[h2_all, "Eads"] >= _DOE_EADS_MIN)
        & (df.loc[h2_all, "Eads"] <= _DOE_EADS_MAX)
    ).astype(float)

    return df

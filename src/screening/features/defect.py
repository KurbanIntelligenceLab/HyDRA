"""Defect chemistry derived features (Task 0.5).

Uses OS_Ti_site and Delta_q from tio2_dopant_ml_descriptors.xlsx (ML_Matrix sheet).
Adds Shannon ionic radius mismatch and Goldschmidt tolerance proxy.
"""

from __future__ import annotations

import pandas as pd

# Shannon ionic radii (Å) for CN=6, from Shannon (1976)
# Keys: (element, oxidation_state)
# Source: CRC Handbook / https://iopscience.iop.org/article/10.1088/0953-8984/18/28/013
SHANNON_RADII: dict[tuple[str, int], float] = {
    # Reference: Ti4+ CN=6 = 0.605 Å
    ("Ti", 4): 0.605,
    # Dopants at their OS_Ti_site oxidation state
    ("Ag", 1): 1.150,
    ("Al", 3): 0.535,
    ("Au", 3): 0.850,
    ("Cd", 2): 0.950,
    ("Co", 3): 0.545,  # low-spin Co3+
    ("Cr", 3): 0.615,
    ("Cu", 2): 0.730,
    ("Fe", 3): 0.645,  # high-spin Fe3+
    ("Hf", 4): 0.710,
    ("Hg", 2): 1.020,
    ("Ir", 3): 0.680,
    ("La", 3): 1.032,
    ("Mn", 3): 0.645,  # high-spin Mn3+
    ("Mo", 4): 0.650,
    ("Nb", 4): 0.680,
    ("Ni", 3): 0.560,  # low-spin Ni3+
    ("Os", 4): 0.630,
    ("Pd", 4): 0.615,
    ("Pt", 4): 0.625,
    ("Re", 4): 0.630,
    ("Rh", 3): 0.665,
    ("Ru", 4): 0.620,
    ("Sc", 3): 0.745,
    ("Sn", 4): 0.690,
    ("Ta", 4): 0.680,
    ("Tc", 4): 0.645,
    ("V", 4): 0.580,
    ("W", 4): 0.660,
    ("Y", 3): 0.900,
    ("Zn", 2): 0.740,
    ("Zr", 4): 0.720,
    # Pristine Ti site (reference)
    ("pristine", 4): 0.605,
}

_TI4_RADIUS = 0.605  # Å, Ti4+ CN=6


def add_defect_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived defect chemistry features to the DataFrame.

    Requires 'Delta_q', 'OS_Ti_site', and 'Element' columns (from ML_Matrix join).
    Adds:
    - abs_Delta_q: |Delta_q|
    - ionic_radius_mismatch: (r_dopant / r_Ti4) - 1
    - goldschmidt_proxy: |ionic_radius_mismatch|
    """
    df = df.copy()

    # abs_Delta_q (may already be computed in loader; ensure it exists)
    if "abs_Delta_q" not in df.columns:
        df["abs_Delta_q"] = df["Delta_q"].abs()

    # Ionic radius mismatch
    def _mismatch(row: pd.Series) -> float:
        elem = str(row["Element"])
        os_site = row.get("OS_Ti_site")
        if pd.isna(os_site):
            return float("nan")
        os_int = int(os_site)
        r_dop = SHANNON_RADII.get((elem, os_int))
        if r_dop is None:
            # Fallback: try Ti radius for pristine
            if elem == "pristine":
                r_dop = SHANNON_RADII.get(("Ti", os_int), float("nan"))
            else:
                return float("nan")
        return (float(r_dop) / _TI4_RADIUS) - 1.0

    df["ionic_radius_mismatch"] = df.apply(_mismatch, axis=1)
    df["goldschmidt_proxy"] = df["ionic_radius_mismatch"].abs()

    return df

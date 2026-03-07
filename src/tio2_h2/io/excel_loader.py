"""Load and merge all 4 Excel data sources into a single long-format DataFrame.

Tasks 0.1 + 0.7: merge output_smart.xlsx, thermo_output.xlsx,
charge_transfer.xlsx, and tio2_dopant_ml_descriptors.xlsx on (Element, Config).

Category A features (config-dependent) are pulled from per-row calculations.
Category B features (dopant-constant) are merged from per-element sheets.
Delta features (Category C) are computed in features/delta.py.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")

# Map ⊥/∥ suffix labels to Config Literal values
_PERP_CONFIG = "h2"
_PAR_CONFIG = "h2_parallel"

# Verdict normalization — strip symbols/spaces for consistent comparison
_VERDICT_RAW_TO_CODE: dict[str, int] = {}


def _normalize_dopant(name: str) -> str:
    """Normalize dopant names across sheets.

    'Ti (pristine)' and 'Ti(pristine)' → 'pristine'.
    All others returned as-is.
    """
    if re.match(r"Ti\s*\(pristine\)", str(name)):
        return "pristine"
    return str(name).strip()


def _clean_ct_dopant_col(df: pd.DataFrame) -> pd.DataFrame:
    """Remove footer/legend rows from charge_transfer sheets and normalize names."""
    df = df.copy()
    df["Dopant"] = df["Dopant"].astype(str)
    # Drop rows where Dopant is NaN, empty, or contains legend text
    df = df[
        df["Dopant"].notna()
        & (df["Dopant"] != "nan")
        & ~df["Dopant"].str.contains(r"Q_dop|Mulliken|charge", case=False, na=False)
    ].copy()
    df["Element"] = df["Dopant"].apply(_normalize_dopant)
    return df.drop(columns=["Dopant"])


# ---------------------------------------------------------------------------
# Loaders (each wraps a blocking pd.read_excel in asyncio.to_thread)
# ---------------------------------------------------------------------------


async def _read_excel(path: Path, sheet_name: str, **kwargs: object) -> pd.DataFrame:
    """Non-blocking Excel read via asyncio.to_thread."""
    return await asyncio.to_thread(
        pd.read_excel, path, sheet_name=sheet_name, **kwargs
    )


async def _load_output_smart() -> pd.DataFrame:
    """Load output_smart.xlsx All_Data + Koopmans_Descriptors and merge."""
    all_data, koopmans = await asyncio.gather(
        _read_excel(DATA_DIR / "output_smart.xlsx", "All_Data"),
        _read_excel(DATA_DIR / "output_smart.xlsx", "Koopmans_Descriptors"),
    )

    # Rename for consistency
    all_data = all_data.rename(
        columns={
            "System": "Config",
            "HOMO (eV)": "HOMO",
            "LUMO (eV)": "LUMO",
            "Gap (eV)": "Gap",
            "Fermi (eV)": "Fermi",
            "E_total (eV)": "E_total",
            "E_bare (eV)": "E_bare",
            "E_H2sys (eV)": "E_H2sys",
            "Eads⊥ (eV)": "Eads_perp",
            "Eads∥ (eV)": "Eads_par",
            "IP (eV)": "IP",
            "EA (eV)": "EA",
            "χ (eV)": "chi",
            "η (eV)": "eta",
            "ω (eV)": "omega",
            "InGap_E1 (eV)": "InGap_E1",
        }
    ).drop(columns=["InGap_detail"], errors="ignore")

    koopmans = koopmans.rename(
        columns={
            "System": "Config",
            "Gap (eV)": "Gap_koop",
            "IP (eV)": "IP_koop",
            "EA (eV)": "EA_koop",
            "μ (eV)": "mu",
            "χ (eV)": "chi_koop",
            "η (eV)": "eta_koop",
            "S (1/eV)": "S",
            "ω (eV)": "omega_koop",
            "ω⁻ (eV)": "omega_minus",
            "ω⁺ (eV)": "omega_plus",
            "ΔNmax": "delta_N_max",
        }
    )

    # Merge on (Element, Config); use Koopmans for S, omega_minus, omega_plus, delta_N_max, mu
    merged = all_data.merge(
        koopmans[
            ["Element", "Config", "mu", "S", "omega_minus", "omega_plus", "delta_N_max"]
        ],
        on=["Element", "Config"],
        how="left",
    )
    return merged


async def _load_verdicts() -> dict[str, tuple[str, str]]:
    """Load Verdict per element from Best_Perpendicular and Best_Parallel sheets.

    Returns dict: {element: (verdict_perp, verdict_par)}
    """
    perp, par = await asyncio.gather(
        _read_excel(DATA_DIR / "output_smart.xlsx", "Best_Perpendicular"),
        _read_excel(DATA_DIR / "output_smart.xlsx", "Best_Parallel"),
    )
    perp_map = {
        str(row["Element"]).strip(): str(row["Verdict"]).strip()
        for _, row in perp.iterrows()
        if pd.notna(row.get("Verdict"))
    }
    par_map = {
        str(row["Element"]).strip(): str(row["Verdict"]).strip()
        for _, row in par.iterrows()
        if pd.notna(row.get("Verdict"))
    }
    elements = set(perp_map) | set(par_map)
    return {
        e: (perp_map.get(e, ""), par_map.get(e, "")) for e in elements
    }


async def _load_geometry() -> pd.DataFrame:
    """Load thermo_output Geometry (wide) → long format per (Element, Config).

    The Geometry sheet has one row per dopant with separate ⊥ and ∥ columns.
    Returns long-format with columns: Element, Config, hh_distance, dop_h2_distance, Eads_thermo.
    """
    geo = await _read_excel(DATA_DIR / "thermo_output.xlsx", "Geometry")
    geo["Element"] = geo["Dopant"].apply(_normalize_dopant)

    # Build long format: h2 rows
    h2_rows = geo[["Element", "H-H (perp) [A]", "Dop-H2 (perp) [A]"]].copy()
    h2_rows["Config"] = _PERP_CONFIG
    h2_rows = h2_rows.rename(
        columns={
            "H-H (perp) [A]": "hh_distance_thermo",
            "Dop-H2 (perp) [A]": "dop_h2_distance_thermo",
        }
    )

    # h2_parallel rows
    par_rows = geo[["Element", "H-H (par) [A]", "Dop-H2 (par) [A]"]].copy()
    par_rows["Config"] = _PAR_CONFIG
    par_rows = par_rows.rename(
        columns={
            "H-H (par) [A]": "hh_distance_thermo",
            "Dop-H2 (par) [A]": "dop_h2_distance_thermo",
        }
    )

    return pd.concat([h2_rows, par_rows], ignore_index=True)


async def _load_coverage() -> pd.DataFrame:
    """Load Coverage_Perp and Coverage_Parallel (wide) → per-element columns.

    Returns one row per Element with T50_perp/par, DOE_compliant_perp/par, theta columns.
    """
    cov_perp, cov_par = await asyncio.gather(
        _read_excel(DATA_DIR / "thermo_output.xlsx", "Coverage_Perp"),
        _read_excel(DATA_DIR / "thermo_output.xlsx", "Coverage_Parallel"),
    )

    def _clean_cov(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
        df = df.copy()
        df["Element"] = df["Dopant"].apply(_normalize_dopant)
        rename = {
            "T50\n[K]": f"T50_{suffix}",
            "DOE\nCompliant?": f"DOE_compliant_{suffix}_str",
            "theta\nP=1.0 bar": f"theta_1bar_{suffix}",
            "theta\nP=10.0 bar": f"theta_10bar_{suffix}",
            "theta\nP=20.0 bar": f"theta_20bar_{suffix}",
        }
        df = df.rename(columns=rename)
        df[f"DOE_compliant_{suffix}"] = (
            df[f"DOE_compliant_{suffix}_str"].str.strip().str.upper() == "YES"
        ).astype(int)
        cols = [
            "Element",
            f"T50_{suffix}",
            f"DOE_compliant_{suffix}",
            f"theta_1bar_{suffix}",
            f"theta_10bar_{suffix}",
            f"theta_20bar_{suffix}",
        ]
        return df[cols]

    perp_df = _clean_cov(cov_perp, "perp")
    par_df = _clean_cov(cov_par, "par")
    return perp_df.merge(par_df, on="Element", how="outer")


async def _load_charge_transfer() -> pd.DataFrame:
    """Load all charge_transfer.xlsx sheets and return long-format per (Element, Config).

    All sheets have a title in row 0; real headers are in row 1 → header=1.
    Returns long-format with per-config charge transfer features.
    """
    ct_sum, orbital, h2a, mulliken = await asyncio.gather(
        _read_excel(DATA_DIR / "charge_transfer.xlsx", "Charge_Transfer_Summary", header=1),
        _read_excel(DATA_DIR / "charge_transfer.xlsx", "Orbital_Populations", header=1),
        _read_excel(DATA_DIR / "charge_transfer.xlsx", "H2_Atom_Charges", header=1),
        _read_excel(DATA_DIR / "charge_transfer.xlsx", "Mulliken_Charges_Detail", header=1),
    )

    ct_sum = _clean_ct_dopant_col(ct_sum)
    orbital = _clean_ct_dopant_col(orbital)
    h2a = _clean_ct_dopant_col(h2a)
    mulliken = _clean_ct_dopant_col(mulliken)

    # Rename CT summary columns
    ct_sum = ct_sum.rename(
        columns={
            "Q_dop\nbare (e)": "Q_dop_bare",
            "Q_dop\nh2 (e)": "Q_dop_h2",
            "Q_dop\npar (e)": "Q_dop_par",
            "ΔQ_dop\n⊥ (e)": "delta_Q_dop_perp",
            "ΔQ_dop\n∥ (e)": "delta_Q_dop_par",
            "Q_H2\n⊥ (e)": "Q_H2_total_perp",
            "Q_H2\n∥ (e)": "Q_H2_total_par",
            "Q_H1\n⊥ (e)": "Q_H1_perp",
            "Q_H2atom\n⊥ (e)": "Q_H2atom_perp",
            "Q_H1\n∥ (e)": "Q_H1_par",
            "Q_H2atom\n∥ (e)": "Q_H2atom_par",
            "Transfer\nDirection⊥": "transfer_direction_perp",
            "Transfer\nDirection∥": "transfer_direction_par",
        }
    )

    orbital = orbital.rename(
        columns={
            "s\nbare": "s_pop_bare",
            "p\nbare": "p_pop_bare",
            "d\nbare": "d_pop_bare",
            "s\nh2⊥": "s_pop_h2",
            "p\nh2⊥": "p_pop_h2",
            "d\nh2⊥": "d_pop_h2",
            "s\nh2∥": "s_pop_par",
            "p\nh2∥": "p_pop_par",
            "d\nh2∥": "d_pop_par",
            "Δd\n⊥": "delta_d_pop_perp",
            "Δd\n∥": "delta_d_pop_par",
        }
    )

    h2a = h2a.rename(
        columns={
            "H1 charge\n⊥ (e)": "Q_H1_perp",
            "H2 charge\n⊥ (e)": "Q_H2atom_perp",
            "H2 total\n⊥ (e)": "Q_H2_total_h2a_perp",
            "|ΔQ_HH|\n⊥ (e)": "abs_delta_Q_HH_perp",
            "H1 charge\n∥ (e)": "Q_H1_par",
            "H2 charge\n∥ (e)": "Q_H2atom_par",
            "H2 total\n∥ (e)": "Q_H2_total_h2a_par",
            "|ΔQ_HH|\n∥ (e)": "abs_delta_Q_HH_par",
        }
    )

    mulliken = mulliken.rename(
        columns={
            "Q_dopant\nbare(e)": "Q_dop_bare_m",
            "Q_dopant\nh2(e)": "Q_dop_h2_m",
            "Q_dopant\npar(e)": "Q_dop_par_m",
            "Avg Q_O\nbare(e)": "Avg_Q_O_bare",
            "Avg Q_Ti\nbare(e)": "Avg_Q_Ti_bare",
            "ΔQ_dopant\n⊥(e)": "delta_Q_dop_perp_m",
            "ΔQ_dopant\n∥(e)": "delta_Q_dop_par_m",
        }
    )

    # Merge all CT sheets per element (they share the Dopant/Element key)
    ct = ct_sum.merge(
        orbital[
            [
                "Element",
                "s_pop_bare", "p_pop_bare", "d_pop_bare",
                "s_pop_h2", "p_pop_h2", "d_pop_h2",
                "s_pop_par", "p_pop_par", "d_pop_par",
                "delta_d_pop_perp", "delta_d_pop_par",
            ]
        ],
        on="Element", how="left",
    )
    ct = ct.merge(
        h2a[["Element", "abs_delta_Q_HH_perp", "abs_delta_Q_HH_par"]],
        on="Element", how="left",
    )
    ct = ct.merge(
        mulliken[["Element", "Avg_Q_O_bare", "Avg_Q_Ti_bare"]],
        on="Element", how="left",
    )

    # Build long format: one row per (Element, Config)
    # bare config
    bare_rows = ct[["Element", "Q_dop_bare", "s_pop_bare", "p_pop_bare", "d_pop_bare",
                    "Avg_Q_O_bare", "Avg_Q_Ti_bare"]].copy()
    bare_rows["Config"] = "bare"
    bare_rows = bare_rows.rename(columns={
        "Q_dop_bare": "Q_dop",
        "s_pop_bare": "s_pop",
        "p_pop_bare": "p_pop",
        "d_pop_bare": "d_pop",
    })
    for col in ["Q_H2_total", "Q_H1", "Q_H2atom", "abs_delta_Q_HH", "transfer_direction"]:
        bare_rows[col] = np.nan if col != "transfer_direction" else ""

    # h2 (perp) config
    h2_rows = ct[[
        "Element", "Q_dop_h2", "s_pop_h2", "p_pop_h2", "d_pop_h2",
        "Q_H2_total_perp", "Q_H1_perp", "Q_H2atom_perp",
        "abs_delta_Q_HH_perp", "transfer_direction_perp",
        "Avg_Q_O_bare", "Avg_Q_Ti_bare",
    ]].copy()
    h2_rows["Config"] = _PERP_CONFIG
    h2_rows = h2_rows.rename(columns={
        "Q_dop_h2": "Q_dop",
        "s_pop_h2": "s_pop",
        "p_pop_h2": "p_pop",
        "d_pop_h2": "d_pop",
        "Q_H2_total_perp": "Q_H2_total",
        "Q_H1_perp": "Q_H1",
        "Q_H2atom_perp": "Q_H2atom",
        "abs_delta_Q_HH_perp": "abs_delta_Q_HH",
        "transfer_direction_perp": "transfer_direction",
    })

    # h2_parallel config
    par_rows = ct[[
        "Element", "Q_dop_par", "s_pop_par", "p_pop_par", "d_pop_par",
        "Q_H2_total_par", "Q_H1_par", "Q_H2atom_par",
        "abs_delta_Q_HH_par", "transfer_direction_par",
        "Avg_Q_O_bare", "Avg_Q_Ti_bare",
    ]].copy()
    par_rows["Config"] = _PAR_CONFIG
    par_rows = par_rows.rename(columns={
        "Q_dop_par": "Q_dop",
        "s_pop_par": "s_pop",
        "p_pop_par": "p_pop",
        "d_pop_par": "d_pop",
        "Q_H2_total_par": "Q_H2_total",
        "Q_H1_par": "Q_H1",
        "Q_H2atom_par": "Q_H2atom",
        "abs_delta_Q_HH_par": "abs_delta_Q_HH",
        "transfer_direction_par": "transfer_direction",
    })

    long_ct = pd.concat([bare_rows, h2_rows, par_rows], ignore_index=True)

    # Normalize transfer_direction strings (H₂ → H2, strip spaces)
    long_ct["transfer_direction"] = (
        long_ct["transfer_direction"]
        .astype(str)
        .str.replace("₂", "2", regex=False)
        .str.replace("→", "→", regex=False)
        .str.strip()
        .replace("nan", "")
    )

    return long_ct


async def _load_ml_matrix() -> pd.DataFrame:
    """Load tio2_dopant_ml_descriptors ML_Matrix (per-element Category B features)."""
    ml = await _read_excel(
        DATA_DIR / "tio2_dopant_ml_descriptors.xlsx", "ML_Matrix"
    )
    return ml[["Element", "AtomicNumber", "OS_Ti_site", "Delta_q", "d_count", "VE",
               "Class", "Class_Code"]].rename(
        columns={
            "AtomicNumber": "atomic_number_ml",
            "OS_Ti_site": "OS_Ti_site",
            "Delta_q": "Delta_q",
            "d_count": "d_count",
            "VE": "VE",
            "Class": "defect_class",
            "Class_Code": "class_code",
        }
    )


# ---------------------------------------------------------------------------
# Main async merger
# ---------------------------------------------------------------------------


async def load_master_base() -> pd.DataFrame:
    """Load and merge all Excel sources → 96-row long-format DataFrame.

    96 rows = 32 elements (31 dopants + pristine) × 3 configs.
    Li removal (if Li present) is handled in pipeline.py.

    Merge strategy:
    - Base: All_Data (long) + Koopmans_Descriptors (long) merged on (Element, Config)
    - Left join: Geometry (wide→long) on (Element, Config)
    - Left join: Coverage (wide→per-element) on Element
    - Left join: Charge_Transfer (wide→long) on (Element, Config)
    - Left join: ML_Matrix (per-element) on Element
    """
    base, verdicts, geometry, coverage, charge_transfer, ml_matrix = await asyncio.gather(
        _load_output_smart(),
        _load_verdicts(),
        _load_geometry(),
        _load_coverage(),
        _load_charge_transfer(),
        _load_ml_matrix(),
    )

    # Attach verdicts per element (one verdict per orientation)
    base["Verdict_perp"] = base["Element"].map(
        lambda e: verdicts.get(str(e), ("", ""))[0]
    )
    base["Verdict_par"] = base["Element"].map(
        lambda e: verdicts.get(str(e), ("", ""))[1]
    )

    # Left join geometry (only h2 and h2_parallel rows have geometry data)
    base = base.merge(geometry, on=["Element", "Config"], how="left")

    # Left join coverage (dopant-constant; same value regardless of config)
    base = base.merge(coverage, on="Element", how="left")

    # Left join charge transfer (per-config)
    base = base.merge(charge_transfer, on=["Element", "Config"], how="left")

    # Left join ML_Matrix (per-element; Category B)
    base = base.merge(ml_matrix, on="Element", how="left")

    # Compute transfer_direction_code from string
    _dir_code: dict[str, int] = {
        "H2→Dopant": -1,
        "Dopant→H2": 1,
        "Negligible": 0,
        "": 0,
    }
    base["transfer_direction_code"] = base["transfer_direction"].map(
        lambda v: _dir_code.get(str(v).strip(), 0)
    )

    # abs_Delta_q
    base["abs_Delta_q"] = base["Delta_q"].abs()

    return base.reset_index(drop=True)

"""Phase 0 pipeline orchestrator.

Runs tasks 0.1–0.10 in sequence:
  0.1 + 0.7  load_master_base()        — merge all Excel sources
  0.2        remove_lithium()           — Li removal + row assertion
  0.3        attach_xyz_features()      — structural descriptors from XYZ
  0.4        attach_dos_features()      — DOS descriptors from .dat
  0.5        add_defect_features()      — defect chemistry derived features
  0.6        add_elemental_features()   — hardcoded elemental properties
  0.7 (C)    compute_delta_features()  — Category C delta features
  0.8        assign_targets()           — Eads, Verdict, DOE_compliant, H2_dissociated
  save       master_dataset.csv, feature_dictionary.json, kroger_vink_table.csv
  0.9        run_staged_reduction()     — 3-stage dimensionality reduction
  0.10       plot_correlation_heatmap() — correlation heatmap figure

Usage:
    uv run python -m tio2_h2.pipeline
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from tio2_h2.analysis.correlation import plot_correlation_heatmap
from tio2_h2.analysis.dim_reduction import run_staged_reduction
from tio2_h2.features.defect import add_defect_features
from tio2_h2.features.delta import compute_delta_features
from tio2_h2.features.elemental import add_elemental_features
from tio2_h2.features.targets import assign_targets
from tio2_h2.io.dos_parser import attach_dos_features
from tio2_h2.io.excel_loader import load_master_base
from tio2_h2.io.xyz_parser import attach_xyz_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("outputs")
DATA_DIR = Path("data")


# ---------------------------------------------------------------------------
# Task 0.2: Li removal + assertions
# ---------------------------------------------------------------------------


def remove_lithium(df: pd.DataFrame) -> pd.DataFrame:
    """Remove Li rows (safety check) and validate row count.

    Expected: 96 rows = 32 elements (31 dopants + pristine) × 3 configs.
    Note: Li is not present in the current dataset; this is a safeguard.
    """
    n_before = len(df)
    df = df[df["Element"] != "Li"].reset_index(drop=True)
    n_after = len(df)

    if n_before != n_after:
        logger.info("Removed %d Li rows (from %d → %d)", n_before - n_after, n_before, n_after)
    else:
        logger.info("Li removal: no Li rows found (expected for current dataset)")

    expected = 96  # 32 elements × 3 configs
    if n_after != expected:
        logger.warning(
            "Row count after Li removal: %d (expected %d). "
            "Check for missing or extra rows.",
            n_after, expected,
        )
    else:
        logger.info("Row count assertion passed: %d rows", n_after)

    return df


# ---------------------------------------------------------------------------
# Config crosscheck report
# ---------------------------------------------------------------------------


def write_config_crosscheck(df: pd.DataFrame, output_dir: Path) -> None:
    """Write a report verifying XYZ and DOS files exist for all (Element, Config) rows."""
    lines = ["Config Crosscheck Report", "=" * 40, ""]
    missing_xyz: list[str] = []
    missing_dos: list[str] = []

    for _, row in df.iterrows():
        elem = str(row["Element"])
        config = str(row["Config"])
        xyz = DATA_DIR / "opt_geometries" / f"{elem}_{config}.xyz"
        dos = DATA_DIR / "total_dos" / f"{elem}_{config}.dat"
        if not xyz.exists():
            missing_xyz.append(f"  MISSING XYZ: {xyz}")
        if not dos.exists():
            missing_dos.append(f"  MISSING DOS: {dos}")

    if not missing_xyz and not missing_dos:
        lines.append("All 96 XYZ and DOS files verified. ✓")
    else:
        lines.extend(missing_xyz + missing_dos)

    (output_dir / "config_crosscheck_report.txt").write_text("\n".join(lines))
    logger.info("Config crosscheck: %d missing XYZ, %d missing DOS", len(missing_xyz), len(missing_dos))


# ---------------------------------------------------------------------------
# Feature dictionary
# ---------------------------------------------------------------------------

_FEATURE_METADATA: dict[str, dict[str, str]] = {
    # Category A: Electronic
    "HOMO": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "HOMO energy"},
    "LUMO": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "LUMO energy"},
    "Gap": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "HOMO-LUMO gap"},
    "Fermi": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "Fermi level"},
    "E_total": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "Total DFT energy"},
    "E_bare": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "Bare surface total energy"},
    "mu": {"unit": "eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Electronic chemical potential μ = (HOMO+LUMO)/2"},
    "chi": {"unit": "eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Electronegativity χ = -μ"},
    "eta": {"unit": "eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Chemical hardness η = (LUMO-HOMO)/2"},
    "S": {"unit": "1/eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Global softness S = 1/(2η)"},
    "omega": {"unit": "eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Electrophilicity ω = μ²/(2η)"},
    "omega_minus": {"unit": "eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Nucleofugality ω⁻"},
    "omega_plus": {"unit": "eV", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Electrofugality ω⁺"},
    "delta_N_max": {"unit": "dimensionless", "source": "output_smart/Koopmans_Descriptors", "category": "A", "meaning": "Maximum electron acceptance ΔNmax"},
    "InGap_N": {"unit": "count", "source": "output_smart/All_Data", "category": "A", "meaning": "Number of in-gap states"},
    "InGap_E1": {"unit": "eV", "source": "output_smart/All_Data", "category": "A", "meaning": "Energy of first in-gap state"},
    # Category A: Charge transfer
    "Q_dop": {"unit": "e", "source": "charge_transfer/Charge_Transfer_Summary", "category": "A", "meaning": "Mulliken charge on dopant for this config"},
    "s_pop": {"unit": "e", "source": "charge_transfer/Orbital_Populations", "category": "A", "meaning": "s-orbital population on dopant"},
    "p_pop": {"unit": "e", "source": "charge_transfer/Orbital_Populations", "category": "A", "meaning": "p-orbital population on dopant"},
    "d_pop": {"unit": "e", "source": "charge_transfer/Orbital_Populations", "category": "A", "meaning": "d-orbital population on dopant"},
    "Q_H2_total": {"unit": "e", "source": "charge_transfer/Charge_Transfer_Summary", "category": "A", "meaning": "Total Mulliken charge on H2 molecule"},
    "Q_H1": {"unit": "e", "source": "charge_transfer/H2_Atom_Charges", "category": "A", "meaning": "Charge on H atom 1"},
    "Q_H2atom": {"unit": "e", "source": "charge_transfer/H2_Atom_Charges", "category": "A", "meaning": "Charge on H atom 2"},
    "abs_delta_Q_HH": {"unit": "e", "source": "charge_transfer/H2_Atom_Charges", "category": "A", "meaning": "|ΔQ_HH| bond polarization = |Q_H1 - Q_H2|"},
    "transfer_direction_code": {"unit": "dimensionless", "source": "charge_transfer/Charge_Transfer_Summary", "category": "A", "meaning": "H2→Dopant=-1, Dopant→H2=+1, Negligible=0"},
    # Category A: Structural
    "dop_O_mean": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Mean dopant-O distance within 3.0 Å"},
    "dop_O_min": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Min dopant-O distance within 3.0 Å"},
    "dop_O_max": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Max dopant-O distance within 3.0 Å"},
    "dop_O_std": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Std of dopant-O distances within 3.0 Å"},
    "coord_number_O": {"unit": "dimensionless", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "O atoms within 2.5 Å of dopant (coordination number)"},
    "dop_displacement": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Dopant z-displacement from mean Ti-layer z"},
    "nearest_Ti_dist": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Distance to nearest Ti atom"},
    "hh_distance": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "H-H bond length (NaN for bare)"},
    "dop_h2_distance": {"unit": "Å", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "Dopant to H2 midpoint distance (NaN for bare)"},
    "h2_tilt_angle": {"unit": "degrees", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "H2 axis tilt angle from surface normal (NaN for bare)"},
    "has_H2": {"unit": "binary", "source": "opt_geometries/*.xyz", "category": "A", "meaning": "1 if H atoms present in XYZ (h2/h2_parallel), 0 otherwise"},
    # Category A: DOS
    "dos_at_fermi": {"unit": "1/eV", "source": "total_dos/*.dat", "category": "A", "meaning": "DOS at Fermi level D(E_F)"},
    "band_center": {"unit": "eV", "source": "total_dos/*.dat", "category": "A", "meaning": "First moment of occupied DOS (band center)"},
    "band_width": {"unit": "eV", "source": "total_dos/*.dat", "category": "A", "meaning": "Second moment (width) of occupied DOS"},
    "vb_edge": {"unit": "eV", "source": "total_dos/*.dat", "category": "A", "meaning": "Valence band edge energy"},
    "cb_edge": {"unit": "eV", "source": "total_dos/*.dat", "category": "A", "meaning": "Conduction band edge energy"},
    "dos_gap": {"unit": "eV", "source": "total_dos/*.dat", "category": "A", "meaning": "Band gap from DOS (cb_edge - vb_edge)"},
    "dos_integrated_below_fermi": {"unit": "e", "source": "total_dos/*.dat", "category": "A", "meaning": "Integrated DOS below Fermi level"},
    "dos_peak_energy": {"unit": "eV", "source": "total_dos/*.dat", "category": "A", "meaning": "Energy of maximum DOS in valence band"},
    "dos_asymmetry": {"unit": "dimensionless", "source": "total_dos/*.dat", "category": "A", "meaning": "Skewness of occupied DOS distribution"},
    # Category B: Dopant-constant
    "OS_Ti_site": {"unit": "dimensionless", "source": "tio2_dopant_ml_descriptors/ML_Matrix", "category": "B", "meaning": "Oxidation state the dopant adopts at the Ti4+ site"},
    "Delta_q": {"unit": "dimensionless", "source": "tio2_dopant_ml_descriptors/ML_Matrix", "category": "B", "meaning": "Effective charge mismatch = OS_Ti_site - 4 (q_eff in Kröger-Vink)"},
    "abs_Delta_q": {"unit": "dimensionless", "source": "tio2_dopant_ml_descriptors/ML_Matrix", "category": "B", "meaning": "|Delta_q|"},
    "class_code": {"unit": "dimensionless", "source": "tio2_dopant_ml_descriptors/ML_Matrix", "category": "B", "meaning": "5-tier defect class code: -2=strong_acceptor, -1=acceptor, 0=matched, +1=donor, +2=strong_donor"},
    "d_count": {"unit": "dimensionless", "source": "tio2_dopant_ml_descriptors/ML_Matrix", "category": "B", "meaning": "d-electron count in the Ti-site oxidation state"},
    "VE": {"unit": "dimensionless", "source": "tio2_dopant_ml_descriptors/ML_Matrix", "category": "B", "meaning": "Valence electrons"},
    "ionic_radius_mismatch": {"unit": "dimensionless", "source": "Shannon(1976)", "category": "B", "meaning": "(r_dopant/r_Ti4+) - 1 at OS_Ti_site; CN=6"},
    "goldschmidt_proxy": {"unit": "dimensionless", "source": "Shannon(1976)", "category": "B", "meaning": "|ionic_radius_mismatch|"},
    "Q_dop_bare": {"unit": "e", "source": "charge_transfer/Mulliken_Charges_Detail", "category": "B", "meaning": "Dopant Mulliken charge in bare lattice (reference)"},
    "d_pop_bare": {"unit": "e", "source": "charge_transfer/Orbital_Populations", "category": "B", "meaning": "Dopant d-orbital population in bare lattice (reference)"},
    "Avg_Q_O_bare": {"unit": "e", "source": "charge_transfer/Mulliken_Charges_Detail", "category": "B", "meaning": "Average O sublattice Mulliken charge (bare lattice)"},
    "Avg_Q_Ti_bare": {"unit": "e", "source": "charge_transfer/Mulliken_Charges_Detail", "category": "B", "meaning": "Average Ti sublattice Mulliken charge (bare lattice)"},
    "pauling_en": {"unit": "dimensionless", "source": "CRC Handbook", "category": "B", "meaning": "Pauling electronegativity"},
    "d_electrons": {"unit": "dimensionless", "source": "CRC Handbook", "category": "B", "meaning": "d-electron count (neutral atom)"},
    "ionization_energy_1_eV": {"unit": "eV", "source": "CRC Handbook", "category": "B", "meaning": "First ionization energy"},
    "electron_affinity_eV": {"unit": "eV", "source": "CRC Handbook", "category": "B", "meaning": "Electron affinity"},
    "period": {"unit": "dimensionless", "source": "CRC Handbook", "category": "B", "meaning": "Period in periodic table"},
    "group": {"unit": "dimensionless", "source": "CRC Handbook", "category": "B", "meaning": "Group in periodic table"},
    # Category C: Delta features
    "delta_Gap": {"unit": "eV", "source": "computed", "category": "C", "meaning": "ΔGap = Gap(config) - Gap(bare)"},
    "delta_HOMO": {"unit": "eV", "source": "computed", "category": "C", "meaning": "ΔHOMO = HOMO(config) - HOMO(bare)"},
    "delta_eta": {"unit": "eV", "source": "computed", "category": "C", "meaning": "Δη = η(config) - η(bare)"},
    "delta_chi": {"unit": "eV", "source": "computed", "category": "C", "meaning": "Δχ = χ(config) - χ(bare)"},
    "delta_omega": {"unit": "eV", "source": "computed", "category": "C", "meaning": "Δω = ω(config) - ω(bare)"},
    "delta_Q_dop": {"unit": "e", "source": "computed", "category": "C", "meaning": "ΔQ_dop = Q_dop(config) - Q_dop(bare); >0=forward donation (metal→H2 σ*), <0=back-donation"},
    "delta_d_pop": {"unit": "e", "source": "computed", "category": "C", "meaning": "Δd_pop = d_pop(config) - d_pop(bare); |Δd|>0.1 flags Kubas interaction"},
    "kubas_candidate": {"unit": "binary", "source": "computed", "category": "C", "meaning": "1 if |delta_d_pop| > 0.1 (Kubas interaction candidate)"},
    # Targets
    "Eads": {"unit": "eV", "source": "computed", "category": "target", "meaning": "Adsorption energy (orientation-matched); NaN for bare rows"},
    "Verdict": {"unit": "ordinal 0-3", "source": "output_smart/Best_Perpendicular+Parallel", "category": "target", "meaning": "★Excellent=3, ✓Good=2, ⚠OK=1, ✗Poor=0; NaN for bare"},
    "H2_dissociated": {"unit": "binary", "source": "computed", "category": "target", "meaning": "1 if H-H > 1.0 Å (dissociative chemisorption); NaN for bare"},
    "DOE_compliant": {"unit": "binary", "source": "computed", "category": "target", "meaning": "1 if -0.60 ≤ Eads ≤ -0.20 eV (DOE reversible H2 storage window); NaN for bare"},
}


def write_feature_dictionary(df: pd.DataFrame, output_dir: Path) -> None:
    """Write feature_dictionary.json with metadata for all columns."""
    feat_dict: dict[str, dict[str, str]] = {}
    for col in df.columns:
        if col in _FEATURE_METADATA:
            feat_dict[col] = _FEATURE_METADATA[col]
        else:
            feat_dict[col] = {
                "unit": "unknown", "source": "unknown",
                "category": "unknown", "meaning": col,
            }

    out_path = output_dir / "feature_dictionary.json"
    out_path.write_text(json.dumps(feat_dict, indent=2))
    logger.info("Saved feature_dictionary.json (%d entries)", len(feat_dict))


def write_kroger_vink_table(df: pd.DataFrame, output_dir: Path) -> None:
    """Write kroger_vink_table.csv with defect classification per element."""
    cols = [c for c in ["Element", "OS_Ti_site", "Delta_q", "defect_class", "class_code"] if c in df.columns]
    # One row per element (take first occurrence)
    kv = df[cols].drop_duplicates(subset=["Element"]).sort_values("Element")
    kv.to_csv(output_dir / "kroger_vink_table.csv", index=False)
    logger.info("Saved kroger_vink_table.csv (%d elements)", len(kv))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


async def _run_pipeline() -> pd.DataFrame:
    """Execute all Phase 0 tasks asynchronously."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    # Tasks 0.1 + 0.7 (Category A config-matched charge transfer)
    logger.info("=== Task 0.1 + 0.7: Loading and merging Excel sources ===")
    df = await load_master_base()
    logger.info("Base DataFrame: %d rows × %d columns", len(df), len(df.columns))

    # Task 0.2: Li removal
    logger.info("=== Task 0.2: Li removal ===")
    df = remove_lithium(df)

    # Config crosscheck
    write_config_crosscheck(df, OUTPUT_DIR)

    # Task 0.3: Structural descriptors from XYZ
    logger.info("=== Task 0.3: Parsing XYZ structural features (all %d rows) ===", len(df))
    df = await attach_xyz_features(df)

    # Task 0.4: DOS descriptors
    logger.info("=== Task 0.4: Parsing DOS features (all %d rows) ===", len(df))
    df = await attach_dos_features(df)

    # Task 0.5: Defect chemistry
    logger.info("=== Task 0.5: Adding defect chemistry features ===")
    df = add_defect_features(df)

    # Task 0.6: Elemental properties
    logger.info("=== Task 0.6: Adding elemental properties ===")
    df = add_elemental_features(df)

    # Task 0.7 (Category C): Delta features
    logger.info("=== Task 0.7 (C): Computing delta features ===")
    df = compute_delta_features(df)

    # Task 0.8: Target variables
    logger.info("=== Task 0.8: Assigning target variables ===")
    df = assign_targets(df)

    # Save master dataset
    master_path = OUTPUT_DIR / "master_dataset.csv"
    df.to_csv(master_path, index=False)
    logger.info("Saved master_dataset.csv: %d rows × %d columns", len(df), len(df.columns))

    # Ancillary outputs
    write_feature_dictionary(df, OUTPUT_DIR)
    write_kroger_vink_table(df, OUTPUT_DIR)

    # Task 0.9: Staged dimensionality reduction
    logger.info("=== Task 0.9: Staged dimensionality reduction ===")
    df_reduced, audit_text = run_staged_reduction(df, output_dir=OUTPUT_DIR, n_subsamples=1000)
    logger.info("Reduced dataset: %d rows × %d columns", len(df_reduced), len(df_reduced.columns))

    # Task 0.10: Correlation heatmap
    logger.info("=== Task 0.10: Generating correlation heatmap ===")
    plot_correlation_heatmap(df, output_dir=OUTPUT_DIR / "figures")

    logger.info("=== Phase 0 complete ===")
    return df


def run_pipeline() -> pd.DataFrame:
    """Synchronous entry point for the pipeline."""
    return asyncio.run(_run_pipeline())


if __name__ == "__main__":
    run_pipeline()

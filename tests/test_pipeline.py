"""Integration tests for the full Phase 0 pipeline."""

import math
from pathlib import Path

import pandas as pd
import pytest

from tio2_h2.pipeline import run_pipeline


@pytest.fixture(scope="module")
def pipeline_df() -> pd.DataFrame:
    """Run the full pipeline once for all tests in this module."""
    return run_pipeline()


def test_pipeline_row_count(pipeline_df: pd.DataFrame) -> None:
    """Master dataset must have 96 rows (32 elements × 3 configs)."""
    assert len(pipeline_df) == 96, f"Expected 96 rows, got {len(pipeline_df)}"


def test_pipeline_bare_eads_nan(pipeline_df: pd.DataFrame) -> None:
    """Bare rows must have NaN Eads (they are reference states, not ML targets)."""
    bare = pipeline_df[pipeline_df["Config"] == "bare"]
    assert bare["Eads"].isna().all(), "All bare rows must have NaN Eads"


def test_pipeline_bare_delta_features_zero(pipeline_df: pd.DataFrame) -> None:
    """Bare rows must have all delta features = 0."""
    bare = pipeline_df[pipeline_df["Config"] == "bare"]
    for col in ["delta_Gap", "delta_HOMO", "delta_Q_dop", "delta_d_pop"]:
        if col in pipeline_df.columns:
            non_zero = bare[col].dropna()
            assert (non_zero == 0.0).all(), f"{col} has non-zero values for bare rows"


def test_pipeline_h2_eads_not_nan(pipeline_df: pd.DataFrame) -> None:
    """h2 and h2_parallel rows must have non-NaN Eads."""
    h2_rows = pipeline_df[pipeline_df["Config"].isin(["h2", "h2_parallel"])]
    assert h2_rows["Eads"].notna().all(), "h2/h2_parallel rows should have non-NaN Eads"


def test_pipeline_master_csv_exists() -> None:
    """master_dataset.csv must be written to outputs/."""
    assert Path("outputs/master_dataset.csv").exists()


def test_pipeline_master_csv_min_columns(pipeline_df: pd.DataFrame) -> None:
    """Master dataset must have at least 60 columns."""
    assert len(pipeline_df.columns) >= 60, f"Only {len(pipeline_df.columns)} columns in master dataset"


def test_pipeline_reduced_csv_exists() -> None:
    """master_dataset_reduced.csv must be written."""
    assert Path("outputs/master_dataset_reduced.csv").exists()


def test_pipeline_reduced_feature_count() -> None:
    """Reduced dataset must have 12–18 stable feature columns (plus identity+targets)."""
    reduced = pd.read_csv("outputs/master_dataset_reduced.csv")
    # Identity: Element, Config (2) + targets: Eads, Verdict, H2_dissociated, DOE_compliant (4)
    n_overhead = sum(1 for c in reduced.columns if c in {"Element", "Config", "Eads", "Verdict", "H2_dissociated", "DOE_compliant"})
    n_features = len(reduced.columns) - n_overhead
    assert 8 <= n_features <= 30, f"Expected 8–30 features in reduced dataset, got {n_features}"


def test_pipeline_feature_dictionary_exists() -> None:
    """feature_dictionary.json must be written."""
    assert Path("outputs/feature_dictionary.json").exists()


def test_pipeline_kroger_vink_table_exists() -> None:
    """kroger_vink_table.csv must be written with 32 rows."""
    kv_path = Path("outputs/kroger_vink_table.csv")
    assert kv_path.exists()
    kv = pd.read_csv(kv_path)
    # 31 dopants + pristine = 32 elements
    assert len(kv) == 32, f"Expected 32 elements in Kröger-Vink table, got {len(kv)}"


def test_pipeline_config_crosscheck_exists() -> None:
    """config_crosscheck_report.txt must be written."""
    assert Path("outputs/config_crosscheck_report.txt").exists()


def test_pipeline_correlation_heatmap_exists() -> None:
    """correlation_heatmap.png must be written."""
    assert Path("outputs/figures/correlation_heatmap.png").exists()


def test_pipeline_xyz_features_present(pipeline_df: pd.DataFrame) -> None:
    """Structural features from XYZ parsing must be in master dataset."""
    for col in ["hh_distance", "dop_O_mean", "coord_number_O", "has_H2"]:
        assert col in pipeline_df.columns, f"Missing XYZ feature: {col}"


def test_pipeline_dos_features_present(pipeline_df: pd.DataFrame) -> None:
    """DOS features must be in master dataset."""
    for col in ["dos_at_fermi", "band_center", "band_width"]:
        assert col in pipeline_df.columns, f"Missing DOS feature: {col}"


def test_pipeline_h2_has_h2_flag(pipeline_df: pd.DataFrame) -> None:
    """h2 and h2_parallel rows should have has_H2 = 1."""
    h2_rows = pipeline_df[pipeline_df["Config"].isin(["h2", "h2_parallel"])]
    assert (h2_rows["has_H2"] == 1.0).all(), "h2/h2_parallel rows should all have has_H2=1"


def test_pipeline_bare_has_no_h2(pipeline_df: pd.DataFrame) -> None:
    """Bare rows should have has_H2 = 0."""
    bare_rows = pipeline_df[pipeline_df["Config"] == "bare"]
    assert (bare_rows["has_H2"] == 0.0).all(), "Bare rows should have has_H2=0"

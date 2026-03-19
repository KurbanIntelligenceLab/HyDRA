"""Tests for io/excel_loader.py."""

import pandas as pd
import pytest

from screening.io.excel_loader import load_master_base


@pytest.mark.asyncio
async def test_load_master_base_shape() -> None:
    """93 rows = 31 elements × 3 configs (La excluded at load time)."""
    df = await load_master_base()
    assert len(df) == 93, f"Expected 93 rows, got {len(df)}"


@pytest.mark.asyncio
async def test_load_master_base_config_values() -> None:
    """Config column must only contain the three known values."""
    df = await load_master_base()
    assert set(df["Config"].unique()) == {"bare", "h2", "h2_parallel"}


@pytest.mark.asyncio
async def test_load_master_base_no_null_element() -> None:
    """Element column must be fully populated."""
    df = await load_master_base()
    assert df["Element"].notna().all(), "Element column has NaN values"


@pytest.mark.asyncio
async def test_load_master_base_electronic_columns() -> None:
    """Key electronic columns must be present."""
    df = await load_master_base()
    for col in ["HOMO", "LUMO", "Gap", "Fermi", "chi", "eta", "omega", "S"]:
        assert col in df.columns, f"Missing column: {col}"


@pytest.mark.asyncio
async def test_load_master_base_charge_transfer_columns() -> None:
    """Charge transfer columns must be present (may be NaN for La)."""
    df = await load_master_base()
    for col in ["Q_dop", "d_pop", "Avg_Q_O_bare", "Avg_Q_Ti_bare"]:
        assert col in df.columns, f"Missing charge transfer column: {col}"


@pytest.mark.asyncio
async def test_load_master_base_ml_matrix_columns() -> None:
    """ML_Matrix columns must be joined."""
    df = await load_master_base()
    for col in ["OS_Ti_site", "Delta_q", "defect_class", "class_code"]:
        assert col in df.columns, f"Missing ML_Matrix column: {col}"


@pytest.mark.asyncio
async def test_load_master_base_eads_in_all_data() -> None:
    """Eads_perp and Eads_par must come from All_Data."""
    df = await load_master_base()
    assert "Eads_perp" in df.columns
    assert "Eads_par" in df.columns
    # Bare rows should have non-NaN Eads_perp/par (they come from All_Data)
    bare = df[df["Config"] == "bare"]
    assert bare["Eads_perp"].notna().any()

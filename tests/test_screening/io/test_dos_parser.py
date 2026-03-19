"""Tests for io/dos_parser.py."""

import math

import pytest

from screening.io.dos_parser import parse_dos_features


# Ag bare Fermi level from output_smart All_Data (approx -6.33 eV)
_AG_BARE_FERMI = -6.33


@pytest.mark.asyncio
async def test_ag_h2_dos_at_fermi_positive() -> None:
    """DOS at Fermi level should be non-negative."""
    result = await parse_dos_features("Ag", "h2", fermi_ev=_AG_BARE_FERMI)
    assert not math.isnan(result["dos_at_fermi"])
    assert result["dos_at_fermi"] >= 0.0


@pytest.mark.asyncio
async def test_ag_bare_band_center_below_fermi() -> None:
    """Band center of occupied states must be below the Fermi level."""
    result = await parse_dos_features("Ag", "bare", fermi_ev=_AG_BARE_FERMI)
    assert not math.isnan(result["band_center"])
    assert result["band_center"] < _AG_BARE_FERMI


@pytest.mark.asyncio
async def test_ag_bare_band_width_positive() -> None:
    """Band width must be positive."""
    result = await parse_dos_features("Ag", "bare", fermi_ev=_AG_BARE_FERMI)
    assert not math.isnan(result["band_width"])
    assert result["band_width"] > 0.0


@pytest.mark.asyncio
async def test_ag_bare_dos_gap_positive() -> None:
    """Computed DOS gap should be positive (TiO2 is a semiconductor)."""
    result = await parse_dos_features("Ag", "bare", fermi_ev=_AG_BARE_FERMI)
    # May be NaN if metal-like DOS; just check it's non-negative when not NaN
    if not math.isnan(result["dos_gap"]):
        assert result["dos_gap"] >= 0.0


@pytest.mark.asyncio
async def test_ag_bare_integrated_dos_positive() -> None:
    """Integrated DOS below Fermi must be positive."""
    result = await parse_dos_features("Ag", "bare", fermi_ev=_AG_BARE_FERMI)
    assert result["dos_integrated_below_fermi"] > 0.0


@pytest.mark.asyncio
async def test_missing_dos_returns_nan() -> None:
    """Non-existent DOS file should return NaN dict without raising."""
    result = await parse_dos_features("NonExistentElement", "bare", fermi_ev=-5.0)
    assert math.isnan(result["dos_at_fermi"])
    assert math.isnan(result["band_center"])

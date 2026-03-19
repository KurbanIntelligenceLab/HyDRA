"""Tests for io/xyz_parser.py."""

import math

import pytest

from screening.io.xyz_parser import parse_xyz_features


@pytest.mark.asyncio
async def test_ag_h2_xyz_has_h2_flag() -> None:
    """Ag_h2.xyz has H atoms → has_H2 = 1."""
    result = await parse_xyz_features("Ag", "h2")
    assert result["has_H2"] == 1.0


@pytest.mark.asyncio
async def test_ag_bare_xyz_no_h2() -> None:
    """Ag_bare.xyz has no H atoms → has_H2 = 0, hh_distance = NaN."""
    result = await parse_xyz_features("Ag", "bare")
    assert result["has_H2"] == 0.0
    assert math.isnan(result["hh_distance"])
    assert math.isnan(result["dop_h2_distance"])


@pytest.mark.asyncio
async def test_ag_h2_xyz_hh_distance_reasonable() -> None:
    """H-H distance for Ag_h2 should be > 0.7 Å (elongated from 0.74 Å)."""
    result = await parse_xyz_features("Ag", "h2")
    assert not math.isnan(result["hh_distance"])
    assert result["hh_distance"] > 0.7
    assert result["hh_distance"] < 3.0  # Not dissociated to infinity


@pytest.mark.asyncio
async def test_ag_bare_xyz_coord_number_positive() -> None:
    """Dopant should have at least 1 O neighbor within 2.5 Å."""
    result = await parse_xyz_features("Ag", "bare")
    assert result["coord_number_O"] > 0


@pytest.mark.asyncio
async def test_ag_h2_xyz_dop_o_mean_reasonable() -> None:
    """Mean dopant-O distance should be in a physically reasonable range (1-3 Å)."""
    result = await parse_xyz_features("Ag", "h2")
    assert not math.isnan(result["dop_O_mean"])
    assert 1.0 < result["dop_O_mean"] < 3.0


@pytest.mark.asyncio
async def test_pristine_bare_xyz_parses() -> None:
    """pristine_bare.xyz should parse without error."""
    result = await parse_xyz_features("pristine", "bare")
    assert result["has_H2"] == 0.0
    assert result["coord_number_O"] >= 0


@pytest.mark.asyncio
async def test_missing_xyz_returns_nan() -> None:
    """Non-existent XYZ file should return NaN dict without raising."""
    result = await parse_xyz_features("NonExistentElement", "bare")
    assert math.isnan(result["hh_distance"])
    assert math.isnan(result["dop_O_mean"])

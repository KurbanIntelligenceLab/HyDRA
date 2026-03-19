"""Shared pytest fixtures for screening tests."""

from pathlib import Path

import pytest

# Paths to real data files (tests read actual data)
DATA_DIR = Path("data")
XYZ_DIR = DATA_DIR / "opt_geometries"
DOS_DIR = DATA_DIR / "total_dos"


@pytest.fixture
def ag_h2_xyz_path() -> Path:
    return XYZ_DIR / "Ag_h2.xyz"


@pytest.fixture
def ag_bare_xyz_path() -> Path:
    return XYZ_DIR / "Ag_bare.xyz"


@pytest.fixture
def ag_h2_dos_path() -> Path:
    return DOS_DIR / "Ag_h2.dat"


@pytest.fixture
def ag_bare_dos_path() -> Path:
    return DOS_DIR / "Ag_bare.dat"

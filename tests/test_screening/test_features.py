"""Tests for features/ modules: delta, targets, defect, elemental."""

import math

import pandas as pd
import pytest

from screening.features.defect import add_defect_features
from screening.features.delta import compute_delta_features
from screening.features.elemental import ELEMENTAL_DATA, add_elemental_features
from screening.features.targets import assign_targets


def _make_mini_df() -> pd.DataFrame:
    """Build a minimal 3-row DataFrame (bare, h2, h2_parallel) for Nb."""
    return pd.DataFrame(
        [
            {
                "Element": "Nb", "Config": "bare",
                "Gap": 3.79, "HOMO": -8.1, "LUMO": -4.3,
                "Fermi": -6.2, "chi": 6.2, "eta": 1.9, "omega": 10.1,
                "S": 0.26, "InGap_N": 616.0,
                "Q_dop": 2.60, "d_pop": 3.80, "s_pop": 0.35, "p_pop": 0.25,
                "Eads_perp": -0.47, "Eads_par": -0.47,
                "Verdict_perp": "★ Excellent", "Verdict_par": "★ Excellent",
                "hh_distance": float("nan"),
                "OS_Ti_site": 4, "Delta_q": 0,
            },
            {
                "Element": "Nb", "Config": "h2",
                "Gap": 3.80, "HOMO": -8.1, "LUMO": -4.3,
                "Fermi": -6.2, "chi": 6.2, "eta": 1.9, "omega": 10.1,
                "S": 0.26, "InGap_N": 616.0,
                "Q_dop": 2.55, "d_pop": 3.85, "s_pop": 0.33, "p_pop": 0.24,
                "Eads_perp": -0.47, "Eads_par": -0.47,
                "Verdict_perp": "★ Excellent", "Verdict_par": "★ Excellent",
                "hh_distance": 0.76,
                "OS_Ti_site": 4, "Delta_q": 0,
            },
            {
                "Element": "Nb", "Config": "h2_parallel",
                "Gap": 3.80, "HOMO": -8.1, "LUMO": -4.3,
                "Fermi": -6.2, "chi": 6.2, "eta": 1.9, "omega": 10.1,
                "S": 0.26, "InGap_N": 616.0,
                "Q_dop": 2.62, "d_pop": 3.78, "s_pop": 0.34, "p_pop": 0.25,
                "Eads_perp": -0.47, "Eads_par": -0.47,
                "Verdict_perp": "★ Excellent", "Verdict_par": "★ Excellent",
                "hh_distance": 0.77,
                "OS_Ti_site": 4, "Delta_q": 0,
            },
        ]
    )


# --- Delta features ---


def test_bare_delta_features_are_zero() -> None:
    """Bare rows must have delta features = 0."""
    df = compute_delta_features(_make_mini_df())
    bare = df[df["Config"] == "bare"].iloc[0]
    for col in ["delta_Gap", "delta_HOMO", "delta_Q_dop", "delta_d_pop"]:
        assert bare[col] == 0.0, f"{col} should be 0 for bare rows, got {bare[col]}"


def test_h2_delta_Q_dop_sign() -> None:
    """delta_Q_dop for h2 row = Q_dop(h2) - Q_dop(bare) = 2.55 - 2.60 = -0.05."""
    df = compute_delta_features(_make_mini_df())
    h2 = df[df["Config"] == "h2"].iloc[0]
    expected = 2.55 - 2.60
    assert abs(h2["delta_Q_dop"] - expected) < 1e-6, f"Expected {expected}, got {h2['delta_Q_dop']}"


def test_kubas_candidate_flag() -> None:
    """kubas_candidate should only be set for h2/h2_parallel rows with |Δd| > 0.1."""
    df = compute_delta_features(_make_mini_df())
    # Nb h2: delta_d_pop = 3.85 - 3.80 = 0.05 → NOT Kubas (< 0.1)
    h2 = df[df["Config"] == "h2"].iloc[0]
    assert h2["kubas_candidate"] == 0
    # Bare row must never be Kubas candidate
    bare = df[df["Config"] == "bare"].iloc[0]
    assert bare["kubas_candidate"] == 0


def test_q_dop_bare_propagated() -> None:
    """Q_dop_bare must be propagated to all 3 config rows."""
    df = compute_delta_features(_make_mini_df())
    assert (df["Q_dop_bare"] == 2.60).all()


# --- Target variables ---


def test_eads_nan_for_bare() -> None:
    df = assign_targets(compute_delta_features(_make_mini_df()))
    bare = df[df["Config"] == "bare"].iloc[0]
    assert math.isnan(bare["Eads"])


def test_eads_assigned_for_h2() -> None:
    df = assign_targets(compute_delta_features(_make_mini_df()))
    h2 = df[df["Config"] == "h2"].iloc[0]
    assert not math.isnan(h2["Eads"])
    assert h2["Eads"] == pytest.approx(-0.47)


def test_verdict_encoded_for_h2() -> None:
    df = assign_targets(compute_delta_features(_make_mini_df()))
    h2 = df[df["Config"] == "h2"].iloc[0]
    assert h2["Verdict"] == 3.0  # ★ Excellent


def test_h2_dissociated_correct() -> None:
    """hh_distance=0.76 < 1.0 → H2_dissociated=0."""
    df = assign_targets(compute_delta_features(_make_mini_df()))
    h2 = df[df["Config"] == "h2"].iloc[0]
    assert h2["H2_dissociated"] == 0.0


def test_doe_compliant_for_nb() -> None:
    """-0.47 eV is in DOE window → DOE_compliant=1."""
    df = assign_targets(compute_delta_features(_make_mini_df()))
    h2 = df[df["Config"] == "h2"].iloc[0]
    assert h2["DOE_compliant"] == 1.0


# --- Defect features ---


def test_abs_delta_q_non_negative() -> None:
    df = add_defect_features(_make_mini_df())
    assert (df["abs_Delta_q"] >= 0).all()


def test_nb_ionic_radius_mismatch() -> None:
    """Nb4+ CN=6 = 0.68 Å; Ti4+ = 0.605 Å; mismatch = (0.68/0.605) - 1 ≈ 0.124."""
    df = add_defect_features(_make_mini_df())
    nb_row = df[df["Element"] == "Nb"].iloc[0]
    expected = (0.680 / 0.605) - 1.0
    assert abs(nb_row["ionic_radius_mismatch"] - expected) < 0.01


# --- Elemental data ---


def test_elemental_data_completeness() -> None:
    """All 31 dopants + pristine should be in ELEMENTAL_DATA."""
    required = [
        "pristine", "Ag", "Al", "Au", "Cd", "Co", "Cr", "Cu", "Fe", "Hf",
        "Hg", "Ir", "La", "Mn", "Mo", "Nb", "Ni", "Os", "Pd", "Pt", "Re",
        "Rh", "Ru", "Sc", "Sn", "Ta", "Tc", "V", "W", "Y", "Zn", "Zr",
    ]
    for elem in required:
        assert elem in ELEMENTAL_DATA, f"Missing elemental data for {elem}"


def test_add_elemental_features_merges() -> None:
    df = add_elemental_features(_make_mini_df())
    assert "pauling_en" in df.columns
    nb_row = df[df["Element"] == "Nb"].iloc[0]
    assert nb_row["pauling_en"] == pytest.approx(1.60)

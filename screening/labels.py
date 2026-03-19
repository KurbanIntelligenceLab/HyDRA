"""Central display-name registry for features, models, and feature groups.

All figure-generating modules import from here so that axis labels are
consistent and publication-ready throughout Phases 1–3.
"""

from __future__ import annotations

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    # ── Geometric ──────────────────────────────────────────────────────────
    "dop_h2_distance":        "Dop–H₂ (Å)",
    "hh_distance":            "H–H (Å)",
    "h2_tilt_angle":          "H₂ Tilt (°)",
    "dop_O_min":              "Dop–O (Å)",
    "coord_number_O":         "O Coord. No.",
    "nearest_Ti_dist":        "Ti Dist. (Å)",
    # ── Electronic ─────────────────────────────────────────────────────────
    "LUMO":                   r"$E_{\mathrm{L}}$ (eV)",
    "HOMO":                   r"$E_{\mathrm{H}}$ (eV)",
    "Gap":                    "HOMO-LUMO Gap (eV)",
    "Fermi":                  "Fermi Energy (eV)",
    "cb_edge":                "CB Edge (eV)",
    "dos_asymmetry":          "DOS Asymmetry",
    "InGap_N":                "In-Gap States N",
    "delta_HOMO":             r"$\Delta E_{\mathrm{H}}$ (eV)",
    "delta_LUMO":             r"$\Delta E_{\mathrm{L}}$ (eV)",
    "delta_Gap":              "ΔGap (eV)",
    "delta_eta":              "Δη (eV)",
    "delta_chi":              "Δχ (eV)",
    "delta_omega":            "Δω (eV)",
    "delta_S":                "ΔS (eV)",
    "delta_InGap_N":          "ΔIn-Gap N",
    # ── Charge transfer / orbital ──────────────────────────────────────────
    "s_pop":                  "s-pop (e)",
    "p_pop":                  "p-pop (e)",
    "d_pop":                  "d-pop (e)",
    "delta_s_pop":            "Δs-pop (e)",
    "delta_p_pop":            "Δp-pop (e)",
    "delta_d_pop":            "Δd-pop (e)",
    "delta_Q_dop":            "ΔQ_dop (e)",
    "Q_dop":                  "Q_dop (e)",
    "Q_dop_bare":             "Q_dop bare (e)",
    "Q_H2_total":             "Q_H₂ (e)",
    "kubas_candidate":        "Kubas Candidate",
    # ── Defect chemistry ───────────────────────────────────────────────────
    "abs_Delta_q":            "|Δq|",
    "Delta_q":                "Δq",
    "ionic_radius_mismatch":  "Ionic Mismatch",
    "Avg_Q_O_bare":           "Avg Q_O (e)",
    "Avg_Q_Ti_bare":          "Avg Q_Ti (e)",
    # ── Elemental ──────────────────────────────────────────────────────────
    "ionization_energy_1_eV": "IE₁ (eV)",
    "electron_affinity_eV":   "El. Affinity (eV)",
    "pauling_en":             "Pauling EN",
    "d_electrons":            "d-Electrons",
    "covalent_radius_pm":     "Cov. Radius (pm)",
    "atomic_radius_pm":       "At. Radius (pm)",
    "el_atomic_number":       "Atomic Number",
    "VE":                     "Val. Electrons",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "rf":         "Random Forest",
    "xgboost":    "XGBoost",
    "gpr":        "GPR",
    "elasticnet": "ElasticNet",
"rf_sisso":   "RF-SISSO",
}

GROUP_DISPLAY_NAMES: dict[str, str] = {
    "electronic":         "Electronic",
    "geometric":          "Geometric",
    "charge_transfer":    "Charge Transfer",
    "orbital_populations":"Orbital Populations",
    "defect_chemistry":   "Defect Chemistry",
    "elemental":          "Elemental",
    "all_deltas":         "All Δ Features",
}


def feat_label(key: str) -> str:
    """Return a publication-ready display name for a feature column key.

    Falls back to replacing underscores with spaces if no entry found.
    """
    return FEATURE_DISPLAY_NAMES.get(key, key.replace("_", " "))


def model_label(key: str) -> str:
    """Return a publication-ready display name for a model identifier."""
    return MODEL_DISPLAY_NAMES.get(key, key.upper())


def group_label(key: str) -> str:
    """Return a publication-ready display name for a feature group key."""
    return GROUP_DISPLAY_NAMES.get(key, key.replace("_", " ").title())


def feat_label_abs(key: str) -> str:
    """Return display name wrapped in absolute-value notation: |...|.

    Used for orbital bar charts where absolute changes are plotted.
    """
    base = feat_label(key)
    return f"|{base}|"

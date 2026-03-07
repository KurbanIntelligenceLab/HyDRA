"""Hardcoded intrinsic elemental properties (Task 0.6).

Values from CRC Handbook (103rd ed.) and WebElements.
All 31 dopants + pristine (Ti reference).
"""

from __future__ import annotations

import pandas as pd

# ELEMENTAL_DATA[element] = dict of elemental properties
# Keys: atomic_number, mass, pauling_en, covalent_radius_pm, atomic_radius_pm,
#       d_electrons, ionization_energy_1_eV, electron_affinity_eV, period, group, common_os
ELEMENTAL_DATA: dict[str, dict[str, float | int]] = {
    "pristine": {  # Ti reference site
        "atomic_number": 22, "mass": 47.867, "pauling_en": 1.54,
        "covalent_radius_pm": 160, "atomic_radius_pm": 140,
        "d_electrons": 2, "ionization_energy_1_eV": 6.828,
        "electron_affinity_eV": 0.079, "period": 4, "group": 4, "common_os": 4,
    },
    "Ag": {
        "atomic_number": 47, "mass": 107.868, "pauling_en": 1.93,
        "covalent_radius_pm": 145, "atomic_radius_pm": 144,
        "d_electrons": 10, "ionization_energy_1_eV": 7.576,
        "electron_affinity_eV": 1.302, "period": 5, "group": 11, "common_os": 1,
    },
    "Al": {
        "atomic_number": 13, "mass": 26.982, "pauling_en": 1.61,
        "covalent_radius_pm": 121, "atomic_radius_pm": 143,
        "d_electrons": 0, "ionization_energy_1_eV": 5.986,
        "electron_affinity_eV": 0.441, "period": 3, "group": 13, "common_os": 3,
    },
    "Au": {
        "atomic_number": 79, "mass": 196.967, "pauling_en": 2.54,
        "covalent_radius_pm": 136, "atomic_radius_pm": 144,
        "d_electrons": 10, "ionization_energy_1_eV": 9.226,
        "electron_affinity_eV": 2.309, "period": 6, "group": 11, "common_os": 3,
    },
    "Cd": {
        "atomic_number": 48, "mass": 112.411, "pauling_en": 1.69,
        "covalent_radius_pm": 144, "atomic_radius_pm": 151,
        "d_electrons": 10, "ionization_energy_1_eV": 8.994,
        "electron_affinity_eV": 0.0, "period": 5, "group": 12, "common_os": 2,
    },
    "Co": {
        "atomic_number": 27, "mass": 58.933, "pauling_en": 1.88,
        "covalent_radius_pm": 126, "atomic_radius_pm": 125,
        "d_electrons": 7, "ionization_energy_1_eV": 7.881,
        "electron_affinity_eV": 0.662, "period": 4, "group": 9, "common_os": 3,
    },
    "Cr": {
        "atomic_number": 24, "mass": 51.996, "pauling_en": 1.66,
        "covalent_radius_pm": 127, "atomic_radius_pm": 128,
        "d_electrons": 5, "ionization_energy_1_eV": 6.767,
        "electron_affinity_eV": 0.666, "period": 4, "group": 6, "common_os": 3,
    },
    "Cu": {
        "atomic_number": 29, "mass": 63.546, "pauling_en": 1.90,
        "covalent_radius_pm": 138, "atomic_radius_pm": 128,
        "d_electrons": 10, "ionization_energy_1_eV": 7.727,
        "electron_affinity_eV": 1.235, "period": 4, "group": 11, "common_os": 2,
    },
    "Fe": {
        "atomic_number": 26, "mass": 55.845, "pauling_en": 1.83,
        "covalent_radius_pm": 125, "atomic_radius_pm": 126,
        "d_electrons": 6, "ionization_energy_1_eV": 7.902,
        "electron_affinity_eV": 0.151, "period": 4, "group": 8, "common_os": 3,
    },
    "Hf": {
        "atomic_number": 72, "mass": 178.49, "pauling_en": 1.30,
        "covalent_radius_pm": 175, "atomic_radius_pm": 156,
        "d_electrons": 2, "ionization_energy_1_eV": 6.825,
        "electron_affinity_eV": 0.0, "period": 6, "group": 4, "common_os": 4,
    },
    "Hg": {
        "atomic_number": 80, "mass": 200.59, "pauling_en": 2.00,
        "covalent_radius_pm": 149, "atomic_radius_pm": 151,
        "d_electrons": 10, "ionization_energy_1_eV": 10.438,
        "electron_affinity_eV": 0.0, "period": 6, "group": 12, "common_os": 2,
    },
    "Ir": {
        "atomic_number": 77, "mass": 192.217, "pauling_en": 2.20,
        "covalent_radius_pm": 137, "atomic_radius_pm": 136,
        "d_electrons": 7, "ionization_energy_1_eV": 9.000,
        "electron_affinity_eV": 1.565, "period": 6, "group": 9, "common_os": 3,
    },
    "La": {
        "atomic_number": 57, "mass": 138.905, "pauling_en": 1.10,
        "covalent_radius_pm": 207, "atomic_radius_pm": 187,
        "d_electrons": 1, "ionization_energy_1_eV": 5.577,
        "electron_affinity_eV": 0.470, "period": 6, "group": 3, "common_os": 3,
    },
    "Mn": {
        "atomic_number": 25, "mass": 54.938, "pauling_en": 1.55,
        "covalent_radius_pm": 139, "atomic_radius_pm": 127,
        "d_electrons": 5, "ionization_energy_1_eV": 7.434,
        "electron_affinity_eV": 0.0, "period": 4, "group": 7, "common_os": 3,
    },
    "Mo": {
        "atomic_number": 42, "mass": 95.96, "pauling_en": 2.16,
        "covalent_radius_pm": 154, "atomic_radius_pm": 139,
        "d_electrons": 5, "ionization_energy_1_eV": 7.092,
        "electron_affinity_eV": 0.748, "period": 5, "group": 6, "common_os": 4,
    },
    "Nb": {
        "atomic_number": 41, "mass": 92.906, "pauling_en": 1.60,
        "covalent_radius_pm": 164, "atomic_radius_pm": 146,
        "d_electrons": 4, "ionization_energy_1_eV": 6.759,
        "electron_affinity_eV": 0.917, "period": 5, "group": 5, "common_os": 4,
    },
    "Ni": {
        "atomic_number": 28, "mass": 58.693, "pauling_en": 1.91,
        "covalent_radius_pm": 124, "atomic_radius_pm": 125,
        "d_electrons": 8, "ionization_energy_1_eV": 7.640,
        "electron_affinity_eV": 1.156, "period": 4, "group": 10, "common_os": 3,
    },
    "Os": {
        "atomic_number": 76, "mass": 190.23, "pauling_en": 2.20,
        "covalent_radius_pm": 144, "atomic_radius_pm": 135,
        "d_electrons": 6, "ionization_energy_1_eV": 8.440,
        "electron_affinity_eV": 1.100, "period": 6, "group": 8, "common_os": 4,
    },
    "Pd": {
        "atomic_number": 46, "mass": 106.42, "pauling_en": 2.20,
        "covalent_radius_pm": 139, "atomic_radius_pm": 137,
        "d_electrons": 10, "ionization_energy_1_eV": 8.337,
        "electron_affinity_eV": 0.562, "period": 5, "group": 10, "common_os": 4,
    },
    "Pt": {
        "atomic_number": 78, "mass": 195.084, "pauling_en": 2.28,
        "covalent_radius_pm": 136, "atomic_radius_pm": 139,
        "d_electrons": 9, "ionization_energy_1_eV": 9.020,
        "electron_affinity_eV": 2.128, "period": 6, "group": 10, "common_os": 4,
    },
    "Re": {
        "atomic_number": 75, "mass": 186.207, "pauling_en": 1.90,
        "covalent_radius_pm": 151, "atomic_radius_pm": 137,
        "d_electrons": 5, "ionization_energy_1_eV": 7.880,
        "electron_affinity_eV": 0.150, "period": 6, "group": 7, "common_os": 4,
    },
    "Rh": {
        "atomic_number": 45, "mass": 102.906, "pauling_en": 2.28,
        "covalent_radius_pm": 142, "atomic_radius_pm": 134,
        "d_electrons": 8, "ionization_energy_1_eV": 7.459,
        "electron_affinity_eV": 1.137, "period": 5, "group": 9, "common_os": 3,
    },
    "Ru": {
        "atomic_number": 44, "mass": 101.07, "pauling_en": 2.20,
        "covalent_radius_pm": 146, "atomic_radius_pm": 134,
        "d_electrons": 7, "ionization_energy_1_eV": 7.361,
        "electron_affinity_eV": 1.050, "period": 5, "group": 8, "common_os": 4,
    },
    "Sc": {
        "atomic_number": 21, "mass": 44.956, "pauling_en": 1.36,
        "covalent_radius_pm": 170, "atomic_radius_pm": 161,
        "d_electrons": 1, "ionization_energy_1_eV": 6.561,
        "electron_affinity_eV": 0.188, "period": 4, "group": 3, "common_os": 3,
    },
    "Sn": {
        "atomic_number": 50, "mass": 118.71, "pauling_en": 1.96,
        "covalent_radius_pm": 141, "atomic_radius_pm": 145,
        "d_electrons": 0, "ionization_energy_1_eV": 7.344,
        "electron_affinity_eV": 1.112, "period": 5, "group": 14, "common_os": 4,
    },
    "Ta": {
        "atomic_number": 73, "mass": 180.948, "pauling_en": 1.50,
        "covalent_radius_pm": 170, "atomic_radius_pm": 146,
        "d_electrons": 3, "ionization_energy_1_eV": 7.550,
        "electron_affinity_eV": 0.322, "period": 6, "group": 5, "common_os": 4,
    },
    "Tc": {
        "atomic_number": 43, "mass": 98.0, "pauling_en": 1.90,
        "covalent_radius_pm": 156, "atomic_radius_pm": 136,
        "d_electrons": 5, "ionization_energy_1_eV": 7.280,
        "electron_affinity_eV": 0.550, "period": 5, "group": 7, "common_os": 4,
    },
    "V": {
        "atomic_number": 23, "mass": 50.942, "pauling_en": 1.63,
        "covalent_radius_pm": 153, "atomic_radius_pm": 134,
        "d_electrons": 3, "ionization_energy_1_eV": 6.746,
        "electron_affinity_eV": 0.525, "period": 4, "group": 5, "common_os": 4,
    },
    "W": {
        "atomic_number": 74, "mass": 183.84, "pauling_en": 2.36,
        "covalent_radius_pm": 162, "atomic_radius_pm": 141,
        "d_electrons": 4, "ionization_energy_1_eV": 7.980,
        "electron_affinity_eV": 0.815, "period": 6, "group": 6, "common_os": 4,
    },
    "Y": {
        "atomic_number": 39, "mass": 88.906, "pauling_en": 1.22,
        "covalent_radius_pm": 190, "atomic_radius_pm": 178,
        "d_electrons": 1, "ionization_energy_1_eV": 6.217,
        "electron_affinity_eV": 0.307, "period": 5, "group": 3, "common_os": 3,
    },
    "Zn": {
        "atomic_number": 30, "mass": 65.38, "pauling_en": 1.65,
        "covalent_radius_pm": 122, "atomic_radius_pm": 134,
        "d_electrons": 10, "ionization_energy_1_eV": 9.394,
        "electron_affinity_eV": 0.0, "period": 4, "group": 12, "common_os": 2,
    },
    "Zr": {
        "atomic_number": 40, "mass": 91.224, "pauling_en": 1.33,
        "covalent_radius_pm": 175, "atomic_radius_pm": 159,
        "d_electrons": 2, "ionization_energy_1_eV": 6.634,
        "electron_affinity_eV": 0.426, "period": 5, "group": 4, "common_os": 4,
    },
}


def add_elemental_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge hardcoded elemental properties into the DataFrame on Element."""
    el_df = pd.DataFrame.from_dict(ELEMENTAL_DATA, orient="index").reset_index()
    el_df = el_df.rename(columns={"index": "Element"})
    # Rename to avoid collision with ML_Matrix's atomic_number_ml
    el_df = el_df.rename(columns={"atomic_number": "el_atomic_number"})
    return df.merge(el_df, on="Element", how="left")

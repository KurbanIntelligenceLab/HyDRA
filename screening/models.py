"""Typed dataclasses, Literal enums, and Protocols for the TiO2-H2 pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

# ---------------------------------------------------------------------------
# Type aliases (Literal enums)
# ---------------------------------------------------------------------------

Config = Literal["bare", "h2", "h2_parallel"]
DefectClass = Literal[
    "strong_acceptor", "acceptor", "matched", "donor", "strong_donor"
]
TransferDirection = Literal["H2→Dopant", "Dopant→H2", "Negligible"]
Block = Literal["s", "p", "d", "f"]

# Numeric encoding for transfer direction
TRANSFER_DIRECTION_CODE: dict[str, int] = {
    "H2→Dopant": -1,
    "Dopant→H2": 1,
    "Negligible": 0,
}

VERDICT_CODE: dict[str, int] = {
    "★Excellent": 3,
    "✓Good": 2,
    "⚠OK": 1,
    "✗Poor": 0,
}

CONFIG_VALUES: tuple[str, ...] = ("bare", "h2", "h2_parallel")


# ---------------------------------------------------------------------------
# Protocol interfaces (for dependency injection in tests)
# ---------------------------------------------------------------------------


class FeatureExtractor(Protocol):
    """Interface for config-specific feature extractors (XYZ, DOS)."""

    async def extract(self, element: str, config: Config) -> dict[str, float]: ...


# ---------------------------------------------------------------------------
# MasterRow dataclass
# ---------------------------------------------------------------------------


@dataclass
class MasterRow:
    """One row of the master dataset (one dopant × one configuration).

    Category A: config-dependent (varies per bare/h2/h2_parallel row).
    Category B: dopant-constant (same value for all 3 configs).
    Category C: delta features (this_config − bare); zero for bare rows.
    """

    # --- Identity ---
    element: str
    config: str  # Config literal stored as str for CSV round-trips

    # --- Category A: Electronic (output_smart.xlsx / Koopmans_Descriptors) ---
    HOMO: float = float("nan")
    LUMO: float = float("nan")
    Gap: float = float("nan")
    Fermi: float = float("nan")
    E_total: float = float("nan")
    E_bare: float = float("nan")
    IP: float = float("nan")
    EA: float = float("nan")
    mu: float = float("nan")  # μ — chemical potential
    chi: float = float("nan")  # χ — electronegativity
    eta: float = float("nan")  # η — chemical hardness
    S: float = float("nan")  # global softness
    omega: float = float("nan")  # ω — electrophilicity
    omega_minus: float = float("nan")  # ω⁻
    omega_plus: float = float("nan")  # ω⁺
    delta_N_max: float = float("nan")  # ΔNmax
    InGap_N: float = float("nan")
    InGap_E1: float = float("nan")

    # --- Category A: Charge transfer (charge_transfer.xlsx, per-config) ---
    Q_dop: float = float("nan")  # Mulliken charge on dopant for this config
    s_pop: float = float("nan")  # s-orbital population
    p_pop: float = float("nan")  # p-orbital population
    d_pop: float = float("nan")  # d-orbital population
    Q_H2_total: float = float("nan")  # total H2 charge (h2/h2_parallel only)
    Q_H1: float = float("nan")  # charge on H atom 1
    Q_H2atom: float = float("nan")  # charge on H atom 2
    abs_delta_Q_HH: float = float("nan")  # |ΔQ_HH| bond polarization
    transfer_direction: str = ""  # H2→Dopant / Dopant→H2 / Negligible
    transfer_direction_code: int = 0  # numeric encoding

    # --- Category A: Structural (xyz_parser.py) ---
    dop_O_mean: float = float("nan")
    dop_O_min: float = float("nan")
    dop_O_max: float = float("nan")
    dop_O_std: float = float("nan")
    coord_number_O: int = 0
    dop_displacement: float = float("nan")
    nearest_Ti_dist: float = float("nan")
    hh_distance: float = float("nan")  # NaN for bare
    dop_h2_distance: float = float("nan")  # NaN for bare
    h2_tilt_angle: float = float("nan")  # NaN for bare
    has_H2: int = 0  # 0/1 flag

    # --- Category A: DOS descriptors (dos_parser.py) ---
    dos_at_fermi: float = float("nan")
    band_center: float = float("nan")
    band_width: float = float("nan")
    vb_edge: float = float("nan")
    cb_edge: float = float("nan")
    dos_gap: float = float("nan")
    dos_integrated_below_fermi: float = float("nan")
    dos_peak_energy: float = float("nan")
    dos_asymmetry: float = float("nan")

    # --- Category B: Dopant-constant (ML_Matrix / elemental hardcoded) ---
    atomic_number: int = 0
    mass: float = float("nan")
    pauling_en: float = float("nan")
    covalent_radius_pm: float = float("nan")
    atomic_radius_pm: float = float("nan")
    d_electrons: int = 0
    ionization_energy_1_eV: float = float("nan")
    electron_affinity_eV: float = float("nan")
    period: int = 0
    group: int = 0
    common_os: int = 0
    OS_Ti_site: int = 0
    Delta_q: int = 0  # = OS_Ti_site − 4 (q_eff in Kröger-Vink)
    d_count: int = 0
    VE: int = 0
    defect_class: str = ""  # 5-tier string
    class_code: int = 0  # numeric −2 to +2
    block: str = ""
    abs_Delta_q: int = 0
    ionic_radius_mismatch: float = float("nan")
    goldschmidt_proxy: float = float("nan")
    # Reference values from bare-config charge transfer
    Q_dop_bare: float = float("nan")
    d_pop_bare: float = float("nan")
    Avg_Q_O_bare: float = float("nan")
    Avg_Q_Ti_bare: float = float("nan")
    # Thermodynamic (from thermo_output.xlsx)
    T50_perp: float = float("nan")
    T50_par: float = float("nan")
    DOE_compliant_perp: int = 0
    DOE_compliant_par: int = 0
    theta_1bar_perp: float = float("nan")
    theta_10bar_perp: float = float("nan")
    theta_20bar_perp: float = float("nan")
    theta_1bar_par: float = float("nan")
    theta_10bar_par: float = float("nan")
    theta_20bar_par: float = float("nan")

    # --- Category C: Delta features (delta.py) ---
    delta_Gap: float = 0.0
    delta_HOMO: float = 0.0
    delta_LUMO: float = 0.0
    delta_Fermi: float = 0.0
    delta_chi: float = 0.0
    delta_eta: float = 0.0
    delta_omega: float = 0.0
    delta_S: float = 0.0
    delta_InGap_N: float = 0.0
    delta_Q_dop: float = 0.0  # positive = forward donation (metal→H2 σ*)
    delta_d_pop: float = 0.0  # negative = d→σ* donation; |Δd|>0.1 = Kubas
    delta_s_pop: float = 0.0
    delta_p_pop: float = 0.0
    kubas_candidate: int = 0  # 1 if |delta_d_pop| > 0.1

    # --- Target variables (targets.py) ---
    Eads: float = float("nan")  # eV; NaN for bare rows
    Verdict: float = float("nan")  # 0–3 ordinal; NaN for bare
    H2_dissociated: float = float("nan")  # 0/1; NaN for bare
    DOE_compliant: float = float("nan")  # 0/1; NaN for bare

    def to_row(self) -> dict[str, Any]:
        """Serialize to flat dict (for CSV and SQLite storage)."""
        return asdict(self)

    @classmethod
    def from_row(cls, d: dict[str, Any]) -> "MasterRow":
        """Deserialize from flat dict."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def fields(cls) -> list[str]:
        """Return all field names (for schema validation)."""
        return list(cls.__dataclass_fields__.keys())

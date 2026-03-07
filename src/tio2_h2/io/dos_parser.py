"""Parse DOS descriptors from two-column .dat files.

Task 0.4: for each (Element, Config) row, extract config-matched DOS features
from data/total_dos/{Element}_{Config}.dat.
"""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path

import aiofiles
import numpy as np
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)

DATA_DIR = Path("data") / "total_dos"

# Threshold for significant DOS (fraction of max DOS)
_DOS_EDGE_THRESHOLD = 0.01


def _parse_dos_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse two-column DOS file → (energy_eV, dos) arrays."""
    energies: list[float] = []
    dos_vals: list[float] = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            energies.append(float(parts[0]))
            dos_vals.append(float(parts[1]))
    return np.array(energies), np.array(dos_vals)


def _compute_dos_features(
    energy: np.ndarray,
    dos: np.ndarray,
    fermi_ev: float,
) -> dict[str, float]:
    """Compute DOS-derived descriptors."""
    if len(energy) < 2:
        nan = float("nan")
        return {k: nan for k in [
            "dos_at_fermi", "band_center", "band_width", "vb_edge", "cb_edge",
            "dos_gap", "dos_integrated_below_fermi", "dos_peak_energy", "dos_asymmetry",
        ]}

    de = energy[1] - energy[0]  # energy step (uniform grid assumed)

    # DOS at Fermi level via linear interpolation
    dos_at_fermi = float(np.interp(fermi_ev, energy, dos))

    # Occupied states (E < Fermi)
    occ_mask = energy < fermi_ev
    occ_e = energy[occ_mask]
    occ_dos = dos[occ_mask]

    if occ_dos.sum() < 1e-10:
        nan = float("nan")
        return {
            "dos_at_fermi": dos_at_fermi,
            "band_center": nan, "band_width": nan, "vb_edge": nan, "cb_edge": nan,
            "dos_gap": nan, "dos_integrated_below_fermi": 0.0,
            "dos_peak_energy": nan, "dos_asymmetry": nan,
        }

    # Integrated DOS below Fermi
    dos_integrated = float(np.trapezoid(occ_dos, occ_e))

    # Band center (first moment)
    band_center = float(np.trapezoid(occ_e * occ_dos, occ_e) / (dos_integrated + 1e-30))

    # Band width (second moment)
    second_moment = float(np.trapezoid((occ_e - band_center) ** 2 * occ_dos, occ_e) / (dos_integrated + 1e-30))
    band_width = float(math.sqrt(max(second_moment, 0.0)))

    # Valence band edge (highest E with DOS > threshold in occupied region)
    dos_max_occ = float(np.max(occ_dos)) if len(occ_dos) > 0 else 1.0
    threshold = _DOS_EDGE_THRESHOLD * dos_max_occ
    sig_occ_mask = occ_dos > threshold
    vb_edge = float(occ_e[sig_occ_mask][-1]) if np.any(sig_occ_mask) else float("nan")

    # Conduction band edge (lowest E with DOS > threshold in unoccupied region)
    unocc_mask = energy >= fermi_ev
    unocc_e = energy[unocc_mask]
    unocc_dos = dos[unocc_mask]
    dos_max_unocc = float(np.max(unocc_dos)) if len(unocc_dos) > 0 else 1.0
    thresh_unocc = _DOS_EDGE_THRESHOLD * dos_max_unocc
    sig_unocc_mask = unocc_dos > thresh_unocc
    cb_edge = float(unocc_e[sig_unocc_mask][0]) if np.any(sig_unocc_mask) else float("nan")

    dos_gap = (cb_edge - vb_edge) if not (math.isnan(cb_edge) or math.isnan(vb_edge)) else float("nan")

    # Peak DOS energy in valence band
    if len(occ_dos) > 0:
        peak_idx = int(np.argmax(occ_dos))
        dos_peak_energy = float(occ_e[peak_idx])
    else:
        dos_peak_energy = float("nan")

    # DOS asymmetry (skewness of occupied DOS distribution)
    if len(occ_dos) > 2 and occ_dos.sum() > 1e-10:
        # Treat DOS as a weighted distribution of energies
        weights = occ_dos / (occ_dos.sum() + 1e-30)
        dos_asymmetry = float(sp_stats.skew(occ_e, bias=False))
        # Weighted skewness
        mean = float(np.average(occ_e, weights=weights))
        var = float(np.average((occ_e - mean) ** 2, weights=weights))
        std = math.sqrt(max(var, 1e-30))
        dos_asymmetry = float(np.average(((occ_e - mean) / std) ** 3, weights=weights))
    else:
        dos_asymmetry = float("nan")

    return {
        "dos_at_fermi": dos_at_fermi,
        "band_center": band_center,
        "band_width": band_width,
        "vb_edge": vb_edge,
        "cb_edge": cb_edge,
        "dos_gap": dos_gap,
        "dos_integrated_below_fermi": dos_integrated,
        "dos_peak_energy": dos_peak_energy,
        "dos_asymmetry": dos_asymmetry,
    }


async def parse_dos_features(
    element: str,
    config: str,
    fermi_ev: float,
) -> dict[str, float]:
    """Async: load DOS .dat file and return DOS feature dict."""
    dos_path = DATA_DIR / f"{element}_{config}.dat"
    try:
        async with aiofiles.open(dos_path) as f:
            text = await f.read()
        energy, dos = _parse_dos_text(text)
        return _compute_dos_features(energy, dos, fermi_ev)
    except FileNotFoundError:
        logger.error("DOS file not found: %s", dos_path)
        return {k: float("nan") for k in [
            "dos_at_fermi", "band_center", "band_width", "vb_edge", "cb_edge",
            "dos_gap", "dos_integrated_below_fermi", "dos_peak_energy", "dos_asymmetry",
        ]}


async def attach_dos_features(df: "import pandas as pd; pd.DataFrame") -> "pd.DataFrame":  # type: ignore[valid-type]
    """Attach DOS-derived features to master DataFrame.

    Uses asyncio.Semaphore(20) to cap concurrent file I/O.
    Requires 'Fermi' column in df (from output_smart All_Data).
    """
    import pandas as pd

    sem = asyncio.Semaphore(20)

    async def _bounded(element: str, config: str, fermi: float) -> dict[str, float]:
        async with sem:
            return await parse_dos_features(element, config, fermi)

    tasks = [
        _bounded(
            str(row["Element"]),
            str(row["Config"]),
            float(row.get("Fermi", float("nan")) or float("nan")),
        )
        for _, row in df.iterrows()
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    dos_df = pd.DataFrame([
        r if isinstance(r, dict) else {k: float("nan") for k in [
            "dos_at_fermi", "band_center", "band_width", "vb_edge", "cb_edge",
            "dos_gap", "dos_integrated_below_fermi", "dos_peak_energy", "dos_asymmetry",
        ]}
        for r in results
    ])
    return pd.concat([df.reset_index(drop=True), dos_df], axis=1)

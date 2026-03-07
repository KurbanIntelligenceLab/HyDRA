"""Parse structural descriptors from XYZ geometry files.

Task 0.3: for each (Element, Config) row, extract config-matched structural
features from data/opt_geometries/{Element}_{Config}.xyz.
"""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path

import aiofiles
import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = Path("data") / "opt_geometries"

# Distance thresholds (Å)
_DOPANT_O_MAX = 3.0
_COORD_O_MAX = 2.5
_TI_SEARCH_MAX = 4.0
_DOS_THRESHOLD = 1e-3  # not used here — kept for reference


def _parse_xyz_text(text: str) -> tuple[list[str], np.ndarray]:
    """Parse XYZ file text → (symbols list, coords array shape (N,3))."""
    lines = text.strip().splitlines()
    n_atoms = int(lines[0].strip())
    # Line 1 is comment; atoms start at line 2
    symbols: list[str] = []
    coords: list[list[float]] = []
    for line in lines[2 : 2 + n_atoms]:
        parts = line.split()
        symbols.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return symbols, np.array(coords)


def _compute_xyz_features(
    element: str,
    symbols: list[str],
    coords: np.ndarray,
    thermo_hh: float | None = None,
    thermo_dop_h2: float | None = None,
) -> dict[str, float]:
    """Compute structural features from parsed XYZ atoms."""
    # Find dopant atom — use element symbol, fallback to last matching atom
    # "pristine" → dopant is the TiO2 tube itself; we use "Ti" as reference
    lookup_sym = "Ti" if element == "pristine" else element
    dopant_indices = [i for i, s in enumerate(symbols) if s == lookup_sym]

    if not dopant_indices:
        logger.warning("Dopant symbol '%s' not found in XYZ; using index 0", lookup_sym)
        dopant_indices = [0]

    # For pristine with multiple Ti atoms: pick the Ti closest to the H2 midpoint
    # (H2 is adsorbed on a specific Ti site, not the arbitrary first Ti in the file).
    # For dopants: only one atom matches the dopant symbol, so this is a no-op.
    h_indices_all = [i for i, s in enumerate(symbols) if s == "H"]
    if element == "pristine" and len(h_indices_all) >= 2:
        h2_mid = (coords[h_indices_all[0]] + coords[h_indices_all[1]]) / 2.0
        dop_idx = min(dopant_indices, key=lambda i: float(np.linalg.norm(coords[i] - h2_mid)))
    else:
        dop_idx = dopant_indices[0]
    dop_pos = coords[dop_idx]

    # O atoms
    o_indices = [i for i, s in enumerate(symbols) if s == "O"]
    o_coords = coords[o_indices]
    if len(o_coords) == 0:
        dop_O_dists = np.array([])
    else:
        dop_O_dists = np.linalg.norm(o_coords - dop_pos, axis=1)
    nearby_O_dists = dop_O_dists[dop_O_dists <= _DOPANT_O_MAX]
    coord_O = int(np.sum(dop_O_dists <= _COORD_O_MAX))

    # Ti atoms (excluding the dopant itself if it's Ti)
    ti_indices = [
        i for i, s in enumerate(symbols) if s == "Ti" and i != dop_idx
    ]
    if ti_indices:
        ti_coords = coords[ti_indices]
        ti_dists = np.linalg.norm(ti_coords - dop_pos, axis=1)
        nearest_Ti = float(np.min(ti_dists))
        # Displacement from mean Ti z-layer
        ti_z_mean = float(np.mean(ti_coords[:, 2]))
        dop_displacement = float(dop_pos[2]) - ti_z_mean
    else:
        nearest_Ti = float("nan")
        dop_displacement = float("nan")

    # H atoms (for H2 configs)
    h_indices = [i for i, s in enumerate(symbols) if s == "H"]
    has_H2 = 1 if len(h_indices) >= 2 else 0
    hh_distance = float("nan")
    dop_h2_distance = float("nan")
    h2_tilt_angle = float("nan")

    if has_H2:
        h_coords = coords[h_indices[:2]]  # Take first two H atoms
        hh_distance = float(np.linalg.norm(h_coords[0] - h_coords[1]))
        h2_mid = (h_coords[0] + h_coords[1]) / 2.0
        dop_h2_distance = float(np.linalg.norm(dop_pos - h2_mid))
        # Tilt angle: angle between H-H vector and surface normal (z-axis)
        hh_vec = h_coords[1] - h_coords[0]
        hh_norm = np.linalg.norm(hh_vec)
        if hh_norm > 1e-6:
            z_hat = np.array([0.0, 0.0, 1.0])
            cos_angle = abs(float(np.dot(hh_vec / hh_norm, z_hat)))
            h2_tilt_angle = float(math.degrees(math.acos(min(cos_angle, 1.0))))

        # Cross-validate vs thermo values
        if thermo_hh is not None and not math.isnan(thermo_hh):
            if abs(hh_distance - thermo_hh) > 0.05:
                logger.warning(
                    "H-H distance mismatch: XYZ=%.4f Å, thermo=%.4f Å",
                    hh_distance, thermo_hh,
                )
        if thermo_dop_h2 is not None and not math.isnan(thermo_dop_h2):
            if abs(dop_h2_distance - thermo_dop_h2) > 0.05:
                logger.warning(
                    "Dop-H2 distance mismatch: XYZ=%.4f Å, thermo=%.4f Å",
                    dop_h2_distance, thermo_dop_h2,
                )

    result: dict[str, float] = {
        "dop_O_mean": float(np.mean(nearby_O_dists)) if len(nearby_O_dists) > 0 else float("nan"),
        "dop_O_min": float(np.min(nearby_O_dists)) if len(nearby_O_dists) > 0 else float("nan"),
        "dop_O_max": float(np.max(nearby_O_dists)) if len(nearby_O_dists) > 0 else float("nan"),
        "dop_O_std": float(np.std(nearby_O_dists)) if len(nearby_O_dists) > 1 else 0.0,
        "coord_number_O": float(coord_O),
        "dop_displacement": dop_displacement,
        "nearest_Ti_dist": nearest_Ti,
        "hh_distance": hh_distance,
        "dop_h2_distance": dop_h2_distance,
        "h2_tilt_angle": h2_tilt_angle,
        "has_H2": float(has_H2),
    }
    return result


async def parse_xyz_features(
    element: str,
    config: str,
    thermo_hh: float | None = None,
    thermo_dop_h2: float | None = None,
) -> dict[str, float]:
    """Async: load XYZ file and return structural feature dict."""
    xyz_path = DATA_DIR / f"{element}_{config}.xyz"
    try:
        async with aiofiles.open(xyz_path) as f:
            text = await f.read()
        symbols, coords = _parse_xyz_text(text)
        return _compute_xyz_features(element, symbols, coords, thermo_hh, thermo_dop_h2)
    except FileNotFoundError:
        logger.error("XYZ file not found: %s", xyz_path)
        return {k: float("nan") for k in [
            "dop_O_mean", "dop_O_min", "dop_O_max", "dop_O_std",
            "coord_number_O", "dop_displacement", "nearest_Ti_dist",
            "hh_distance", "dop_h2_distance", "h2_tilt_angle", "has_H2",
        ]}


async def attach_xyz_features(df: "import pandas as pd; pd.DataFrame") -> "pd.DataFrame":  # type: ignore[valid-type]
    """Attach XYZ-derived structural features to the master DataFrame.

    Uses asyncio.Semaphore(20) to cap concurrent file I/O.
    """
    import pandas as pd

    sem = asyncio.Semaphore(20)

    async def _bounded(element: str, config: str, thh: float, tdh: float) -> dict[str, float]:
        async with sem:
            return await parse_xyz_features(
                element, config,
                thermo_hh=thh if not (isinstance(thh, float) and math.isnan(thh)) else None,
                thermo_dop_h2=tdh if not (isinstance(tdh, float) and math.isnan(tdh)) else None,
            )

    tasks = [
        _bounded(
            str(row["Element"]),
            str(row["Config"]),
            float(row.get("hh_distance_thermo", float("nan")) or float("nan")),
            float(row.get("dop_h2_distance_thermo", float("nan")) or float("nan")),
        )
        for _, row in df.iterrows()
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    xyz_df = pd.DataFrame([
        r if isinstance(r, dict) else {k: float("nan") for k in [
            "dop_O_mean", "dop_O_min", "dop_O_max", "dop_O_std",
            "coord_number_O", "dop_displacement", "nearest_Ti_dist",
            "hh_distance", "dop_h2_distance", "h2_tilt_angle", "has_H2",
        ]}
        for r in results
    ])

    # Drop thermo cross-check columns; XYZ values are authoritative
    df = df.drop(columns=["hh_distance_thermo", "dop_h2_distance_thermo"], errors="ignore")
    return pd.concat([df.reset_index(drop=True), xyz_df], axis=1)

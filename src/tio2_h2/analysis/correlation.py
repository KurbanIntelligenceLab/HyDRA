"""Publication-quality correlation heatmap grouped by 6 feature categories (Task 0.10).

Groups:
  1. Electronic (Koopmans + band structure)
  2. Geometric (bond lengths, coordination)
  3. Charge Transfer (Mulliken charges, ΔQ_dop)
  4. Orbital Populations (s/p/d populations, Δd_pop)
  5. Defect Chemistry (Delta_q, Class, |q_eff|)
  6. Elemental (atomic properties)
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from tio2_h2.labels import feat_label

logger = logging.getLogger(__name__)

# Columns excluded from the heatmap — targets, target-adjacent, and categoricals
_EXCLUDE_COLS = {
    "Element", "Config", "Eads", "Verdict", "H2_dissociated", "DOE_compliant",
    "Verdict_perp", "Verdict_par", "transfer_direction", "defect_class",
    "InGap_detail", "E_H2sys",
    # Target-adjacent: directly derived from Eads, not independent features
    "Eads_perp", "Eads_par", "DOE_compliant_perp", "DOE_compliant_par",
    "T50_perp", "T50_par",
    "theta_1bar_perp", "theta_10bar_perp", "theta_20bar_perp",
    "theta_1bar_par", "theta_10bar_par", "theta_20bar_par",
}

# Feature groupings for correlation heatmap
FEATURE_GROUPS: dict[str, list[str]] = {
    "Electronic": [
        "HOMO", "LUMO", "Gap", "Fermi", "mu", "chi", "eta", "S", "omega",
        "omega_minus", "omega_plus", "delta_N_max", "InGap_N", "InGap_E1",
        "delta_Gap", "delta_HOMO", "delta_LUMO", "delta_Fermi",
        "delta_chi", "delta_eta", "delta_omega", "delta_S", "delta_InGap_N",
        "dos_at_fermi", "band_center", "band_width", "vb_edge", "cb_edge",
        "dos_gap", "dos_integrated_below_fermi", "dos_peak_energy", "dos_asymmetry",
        "E_bare", "E_total",
    ],
    "Geometric": [
        "hh_distance", "dop_h2_distance", "h2_tilt_angle",
        "dop_O_mean", "dop_O_min", "dop_O_max", "dop_O_std",
        "coord_number_O", "dop_displacement", "nearest_Ti_dist", "has_H2",
    ],
    "Charge Transfer": [
        "Q_dop", "Q_dop_bare", "Q_H2_total", "Q_H1", "Q_H2atom",
        "abs_delta_Q_HH", "transfer_direction_code",
        "delta_Q_dop", "Avg_Q_O_bare", "Avg_Q_Ti_bare",
    ],
    "Orbital Populations": [
        "s_pop", "p_pop", "d_pop", "d_pop_bare",
        "delta_d_pop", "delta_s_pop", "delta_p_pop", "kubas_candidate",
    ],
    "Defect Chemistry": [
        "OS_Ti_site", "Delta_q", "abs_Delta_q", "class_code",
        "ionic_radius_mismatch", "goldschmidt_proxy",
    ],
    "Elemental": [
        "el_atomic_number", "mass", "pauling_en", "covalent_radius_pm",
        "atomic_radius_pm", "d_electrons", "ionization_energy_1_eV",
        "electron_affinity_eV", "period", "group", "common_os",
        "VE", "d_count",
    ],
}

_GROUP_COLORS = {
    "Electronic": "#4E79A7",
    "Geometric": "#F28E2B",
    "Charge Transfer": "#E15759",
    "Orbital Populations": "#76B7B2",
    "Defect Chemistry": "#59A14F",
    "Elemental": "#EDC948",
}


def _ordered_feature_list(df: pd.DataFrame) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Build ordered feature list grouped by category.

    Returns (ordered_cols, group_spans) where group_spans = [(name, start, end), ...].
    """
    ordered: list[str] = []
    spans: list[tuple[str, int, int]] = []

    for group_name, candidates in FEATURE_GROUPS.items():
        present = [
            c for c in candidates
            if c in df.columns
            and pd.api.types.is_numeric_dtype(df[c])
            and c not in _EXCLUDE_COLS
        ]
        if present:
            start = len(ordered)
            ordered.extend(present)
            spans.append((group_name, start, len(ordered)))

    # Add any numeric columns not in any group and not excluded
    covered = set(ordered)
    extras = [
        c for c in df.columns
        if c not in covered
        and c not in _EXCLUDE_COLS
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if extras:
        start = len(ordered)
        ordered.extend(extras)
        spans.append(("Other", start, len(ordered)))

    return ordered, spans


def plot_correlation_heatmap(
    df: pd.DataFrame,
    output_dir: Path = Path("outputs/figures"),
    method: str = "spearman",
) -> None:
    """Per-group correlation heatmaps in a 2×3 grid — readable at publication scale.

    Each subplot shows the within-group Spearman correlation matrix for one
    feature group. Correlation values are annotated directly in each cell
    (1 decimal place); no shared colorbar is needed. Feature names are
    converted to publication-ready display labels via feat_label().

    Saves to outputs/figures/correlation_heatmap.png.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    ordered_cols, group_spans = _ordered_feature_list(df)
    if len(ordered_cols) < 2:
        logger.warning("Too few numeric features for correlation heatmap")
        return

    n_groups = len(group_spans)
    ncols = 3
    nrows = int(np.ceil(n_groups / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(22, 7 * nrows))
    axes_flat: list[plt.Axes] = list(np.array(axes).flatten())

    for ax, (group_name, start, end) in zip(axes_flat, group_spans):
        cols = ordered_cols[start:end]
        corr_sub = (
            df[cols]
            .corr(method=method)  # type: ignore[call-arg]
        )

        n_g = len(cols)
        # Scale annotation and tick font sizes down for larger groups
        ann_fs = max(5, 9 - n_g // 5)
        tick_fs = max(6, 9 - n_g // 6)

        # Apply display names to both axes
        display_labels = [feat_label(c) for c in corr_sub.columns]
        corr_sub.index = display_labels
        corr_sub.columns = display_labels

        color = _GROUP_COLORS.get(group_name, "#888888")

        sns.heatmap(
            corr_sub,
            ax=ax,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.4,
            linecolor="white",
            cbar=False,
            annot=True,
            fmt=".1f",
            annot_kws={"size": ann_fs},
        )

        ax.set_title(
            group_name,
            fontsize=11,
            fontweight="bold",
            color="white",
            pad=6,
            bbox={"facecolor": color, "edgecolor": "none", "pad": 4},
        )
        ax.tick_params(axis="x", rotation=40, labelsize=tick_fs)
        ax.tick_params(axis="y", rotation=0, labelsize=tick_fs)
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Hide any unused subplot cells
    for ax in list(axes_flat)[n_groups:]:
        ax.set_visible(False)

    fig.suptitle(
        f"Within-Group Feature Correlations ({method.capitalize()})",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = output_dir / "correlation_heatmap.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved correlation heatmap to %s (%d groups, %d features)", out_path, n_groups, len(ordered_cols))

"""Compute Category C delta features: this_config − bare.

Delta features quantify the electronic and charge response to H2 adsorption.
The key DCD (Dewar-Chatt-Duncanson) indicators:
  - delta_Q_dop > 0: net electron flow from dopant to H2 (π-back-donation: metal d → H2 σ_u*)
  - delta_Q_dop < 0: net electron flow from H2 to dopant (σ-donation: H2 σ_g → metal d)
  - |delta_d_pop| > 0.1: Kubas interaction candidate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Electronic features for which deltas are computed
_ELECTRONIC_DELTA_COLS = [
    "Gap", "HOMO", "LUMO", "Fermi", "chi", "eta", "omega", "S", "InGap_N",
]

# Charge transfer features for delta computation
_CT_DELTA_COLS = ["Q_dop", "d_pop", "s_pop", "p_pop"]

# Kubas interaction threshold
_KUBAS_D_POP_THRESHOLD = 0.1


def compute_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Category C delta features for each (Element, Config) row.

    For each dopant, finds the bare row as reference and computes
    delta = value(config) - value(bare) for h2 and h2_parallel rows.
    Bare rows get delta = 0 by definition.

    Also adds:
    - Q_dop_bare / d_pop_bare: Category B reference values
    - kubas_candidate: 1 if |delta_d_pop| > 0.1 (for h2/h2_parallel rows)
    """
    df = df.copy()

    # Initialize all delta columns to 0.0
    all_delta_cols = (
        [f"delta_{c}" for c in _ELECTRONIC_DELTA_COLS]
        + ["delta_Q_dop", "delta_d_pop", "delta_s_pop", "delta_p_pop"]
    )
    for col in all_delta_cols:
        if col not in df.columns:
            df[col] = 0.0

    # Category B reference values (computed from bare rows)
    if "Q_dop_bare" not in df.columns:
        df["Q_dop_bare"] = float("nan")
    if "d_pop_bare" not in df.columns:
        df["d_pop_bare"] = float("nan")

    df["kubas_candidate"] = 0

    # Process each dopant group
    for element, group in df.groupby("Element"):
        bare_mask = group["Config"] == "bare"
        if not bare_mask.any():
            continue

        bare_row = group[bare_mask].iloc[0]
        bare_idx = bare_row.name  # DataFrame index of bare row

        # Set Category B references on all rows for this element
        q_dop_bare = bare_row.get("Q_dop", float("nan"))
        d_pop_bare = bare_row.get("d_pop", float("nan"))

        df.loc[group.index, "Q_dop_bare"] = q_dop_bare
        df.loc[group.index, "d_pop_bare"] = d_pop_bare

        # Compute deltas for h2 and h2_parallel rows
        non_bare = group[~bare_mask]
        for idx in non_bare.index:
            row = df.loc[idx]

            # Electronic deltas
            for feat in _ELECTRONIC_DELTA_COLS:
                bare_val = bare_row.get(feat, float("nan"))
                this_val = row.get(feat, float("nan"))
                if pd.notna(bare_val) and pd.notna(this_val):
                    df.loc[idx, f"delta_{feat}"] = float(this_val) - float(bare_val)
                else:
                    df.loc[idx, f"delta_{feat}"] = float("nan")

            # Charge transfer deltas
            for feat, delta_name in [
                ("Q_dop", "delta_Q_dop"),
                ("d_pop", "delta_d_pop"),
                ("s_pop", "delta_s_pop"),
                ("p_pop", "delta_p_pop"),
            ]:
                bare_val = bare_row.get(feat, float("nan"))
                this_val = row.get(feat, float("nan"))
                if pd.notna(bare_val) and pd.notna(this_val):
                    df.loc[idx, delta_name] = float(this_val) - float(bare_val)
                else:
                    df.loc[idx, delta_name] = float("nan")

            # Kubas candidate flag
            ddp = df.loc[idx, "delta_d_pop"]
            if pd.notna(ddp) and abs(float(ddp)) > _KUBAS_D_POP_THRESHOLD:
                df.loc[idx, "kubas_candidate"] = 1

    return df

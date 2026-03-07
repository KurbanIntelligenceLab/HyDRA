"""Grouped repeated cross-validation strategy for Phase 1 ML pipeline.

Outer CV: 10 repeats × 5-fold GroupKFold (group = dopant element).
Each repeat permutes group assignment to produce different test fold compositions,
yielding 50 (train, test) split pairs total.

Critical: entire dopants are held out together — a dopant's ⊥ and ∥ configs
never appear in both train and test of the same fold.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import GroupKFold

logger = logging.getLogger(__name__)

# Literal type for the 6 model names used across Phase 1
ModelName = Literal["rf", "xgboost", "gpr", "elasticnet", "krr", "rf_sisso"]

NDArrayFloat = npt.NDArray[np.float64]
NDArrayInt = npt.NDArray[np.int64]


def get_groups(df: pd.DataFrame) -> NDArrayInt:
    """Return integer group array from Element column (one group per dopant).

    All rows belonging to the same element receive the same group index.
    Groups are 0-indexed: 0, 1, ..., n_elements-1.
    """
    elements = [str(e) for e in df["Element"].values]
    unique = sorted(set(elements))
    mapping: dict[str, int] = {e: i for i, e in enumerate(unique)}
    return np.array([mapping[e] for e in elements], dtype=np.int64)


def repeated_grouped_kfold(
    X: NDArrayFloat,
    y: NDArrayFloat,
    groups: NDArrayInt,
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 42,
) -> Iterator[tuple[NDArrayInt, NDArrayInt]]:
    """Yield (train_idx, test_idx) for n_repeats × n_splits grouped CV.

    Each repeat permutes the group labels before splitting so GroupKFold
    assigns groups to different folds each repeat. Yields exactly
    n_repeats * n_splits = 50 (train, test) pairs total.

    Args:
        X: Feature matrix (n_samples, n_features).
        y: Target vector (n_samples,).
        groups: Integer group array from get_groups() (n_samples,).
        n_splits: Number of folds per repeat. Default 5.
        n_repeats: Number of repeats. Default 10.
        seed: Random seed for reproducibility.

    Yields:
        (train_idx, test_idx) index arrays for each fold.
    """
    n_groups = len(np.unique(groups))
    rng = np.random.default_rng(seed)
    kf = GroupKFold(n_splits=n_splits)

    for _ in range(n_repeats):
        # Permute group labels → GroupKFold assigns groups to different folds
        perm: NDArrayInt = rng.permutation(n_groups).astype(np.int64)
        # groups is 0..n_groups-1 from get_groups(), so direct indexing works
        remapped: NDArrayInt = perm[groups]

        for train_idx, test_idx in kf.split(X, y, remapped):
            yield train_idx.astype(np.int64), test_idx.astype(np.int64)

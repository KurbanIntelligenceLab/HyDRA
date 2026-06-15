"""Tests for ml/uncertainty.py — GPR window-membership classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import screening.ml.uncertainty as unc


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def arrays_10d() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10 dopants × 2 configs = 20 rows (mirrors test_validation.py)."""
    rng = np.random.default_rng(0)
    n = 20
    X = rng.random((n, 4)).astype(np.float64)
    y = rng.uniform(-0.7, -0.1, n).astype(np.float64)
    groups = np.repeat(np.arange(10), 2).astype(np.int64)
    return X, y, groups


@pytest.fixture
def df_ml_tiny() -> pd.DataFrame:
    """A minimal ML frame with the columns build_window_classification needs."""
    rng = np.random.default_rng(1)
    rows = [
        {"Element": f"E{i}", "Config": cfg}
        for i in range(10)
        for cfg in ("h2", "h2_parallel")
    ]
    df = pd.DataFrame(rows)
    n = len(df)
    df["Eads"] = rng.uniform(-0.7, -0.1, n)
    df["DOE_compliant"] = df["Eads"].between(-0.60, -0.20).astype(float)
    for f in ("f0", "f1", "f2", "f3"):
        df[f] = rng.random(n)
    return df


FEATURE_COLS = ["f0", "f1", "f2", "f3"]


# ── window_probability() ──────────────────────────────────────────────────────

class TestWindowProbability:
    def test_bounded(self) -> None:
        mu = np.array([-0.4, 0.0, -1.5])
        sigma = np.array([0.1, 0.3, 0.5])
        p = unc.window_probability(mu, sigma)
        assert np.all((p >= 0.0) & (p <= 1.0))

    def test_centered_is_high(self) -> None:
        # Window centre is (-0.60 + -0.20)/2 = -0.40; tight sigma ⇒ ~1.
        p = unc.window_probability(np.array([-0.40]), np.array([0.05]))
        assert p[0] > 0.99

    def test_far_outside_is_low(self) -> None:
        p = unc.window_probability(np.array([-2.0]), np.array([0.1]))
        assert p[0] < 0.01


# ── _tier() ───────────────────────────────────────────────────────────────────

class TestTier:
    def test_boundaries(self) -> None:
        assert unc._tier(0.50) == "high"
        assert unc._tier(0.49) == "borderline"
        assert unc._tier(0.20) == "borderline"
        assert unc._tier(0.19) == "low"


# ── compute_oof_mu_sigma() (GPR smoke) ────────────────────────────────────────

class TestComputeOofMuSigma:
    def test_shapes_and_positive_sigma(self, arrays_10d: tuple) -> None:
        X, y, groups = arrays_10d
        mu, sigma = unc.compute_oof_mu_sigma(X, y, groups, n_splits=2, n_repeats=1)
        assert mu.shape == (len(y),)
        assert sigma.shape == (len(y),)
        assert np.all(sigma > 0.0)
        assert np.all(np.isfinite(mu))


# ── build_window_classification() ─────────────────────────────────────────────

class TestBuildWindowClassification:
    def test_columns_and_one_row_per_dopant(
        self, monkeypatch: pytest.MonkeyPatch, df_ml_tiny: pd.DataFrame
    ) -> None:
        # Stub the expensive GPR CV with deterministic posteriors.
        n = len(df_ml_tiny)
        monkeypatch.setattr(
            unc, "compute_oof_mu_sigma",
            lambda x, y, g: (np.full(n, -0.40), np.full(n, 0.10)),
        )
        by_cfg, by_dop = unc.build_window_classification(df_ml_tiny, FEATURE_COLS)

        assert set(by_cfg.columns) == {
            "element", "config", "eads_true", "mu", "sigma",
            "p_window", "in_window_true", "tier",
        }
        assert len(by_cfg) == n
        # One row per dopant, sorted by P descending.
        assert len(by_dop) == df_ml_tiny["Element"].nunique()
        assert by_dop["p_window"].is_monotonic_decreasing
        assert set(by_dop["tier"]).issubset({"high", "borderline", "low"})
        # mu = -0.40 (window centre), sigma = 0.10 ⇒ all high-confidence.
        assert (by_dop["tier"] == "high").all()


# ── write_window_outputs() ────────────────────────────────────────────────────

class TestWriteWindowOutputs:
    def test_writes_csvs_and_tex_copies(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch, df_ml_tiny: pd.DataFrame
    ) -> None:
        n = len(df_ml_tiny)
        monkeypatch.setattr(
            unc, "compute_oof_mu_sigma",
            lambda x, y, g: (np.full(n, -0.40), np.full(n, 0.10)),
        )
        by_cfg, by_dop = unc.build_window_classification(df_ml_tiny, FEATURE_COLS)

        out_dir = tmp_path / "out"
        extra = tmp_path / "manuscript" / "generated" / "window_classification.tex"
        unc.write_window_outputs(by_cfg, by_dop, out_dir=out_dir, extra_tex_paths=[extra])

        assert (out_dir / unc.CSV_CONFIG_NAME).exists()
        assert (out_dir / unc.CSV_DOPANT_NAME).exists()
        assert (out_dir / unc.TEX_NAME).exists()
        # The manuscript \input copy is written too, with identical table content.
        assert extra.exists()
        assert r"\begin{tabular}" in extra.read_text(encoding="utf-8")
        assert extra.read_text(encoding="utf-8") == (out_dir / unc.TEX_NAME).read_text(encoding="utf-8")

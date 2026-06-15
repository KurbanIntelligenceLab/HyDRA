# Explainable Machine Learning Reveals Orbital Design Rules for Reversible H₂ Adsorption on Single-Atom-Doped TiO₂ Nanoparticles

**Mustafa Kurban**<sup>1,2,\*</sup>, Can Polat<sup>3</sup>, Erchin Serpedin<sup>3</sup>, **Hasan Kurban**<sup>4,\*</sup>

<sup>1</sup> Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey
<sup>2</sup> Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar
<sup>3</sup> Department of Electrical and Computer Engineering, Texas A&M University, College Station, TX, USA
<sup>4</sup> College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar

<sup>\*</sup> Corresponding authors: kurbanm@ankara.edu.tr (M. Kurban), hkurban@hbku.edu.qa (H. Kurban)

---

## Abstract

Hydrogen is a promising energy carrier for decarbonized technologies, but reversible on-board storage remains challenging because efficient uptake and release under near-ambient conditions require a narrow adsorption-energy window. Here, we combine high-throughput electronic-structure calculations with explainable machine learning to uncover the governing factors of molecular hydrogen adsorption on single-atom-doped TiO₂ nanoparticles. Screening 30 dopants across perpendicular and parallel H₂ adsorption geometries reveals substantial variation in adsorption strength and clear configuration-dependent behavior. From a broad descriptor space, a three-stage feature-selection strategy identifies eight robust predictors, which are further reduced through symbolic regression to an analytical and interpretable model. The resulting descriptor space is governed by H–H activation, dopant–H₂ distance, and *d*-electron rearrangement. Adsorption within the target window is associated with balanced σ-donation and π-back-donation, with Group 4 and 5 transition metals emerging as the most robust candidates across geometries. Combined with Langmuir-based desorption estimates, these results provide a mechanism-based screening rule for reversible hydrogen storage on doped TiO₂.

**Keywords:** hydrogen storage · single-atom catalysts · TiO₂ nanoparticles · explainable machine learning · symbolic regression · adsorption mechanisms · electronic structure descriptors · materials informatics

## Citation

Published in *Materials & Design* (2026).

```bibtex
@article{kurban2026explainable,
  title     = {Explainable machine learning reveals orbital design rules for reversible H2 adsorption on single-atom-doped TiO2 nanoparticles},
  author    = {Kurban, Mustafa and Polat, Can and Serpedin, Erchin and Kurban, Hasan},
  journal   = {Materials \& Design},
  pages     = {116401},
  year      = {2026},
  publisher = {Elsevier}
}
```

## Quick Start

```bash
uv sync                                            # install dependencies
uv run python -m screening.ml_pipeline             # run pipeline (cached)
uv run python -m screening.ml_pipeline --force     # force retrain
uv run pytest tests/test_screening/ -v             # run tests
```

## Pipeline Overview

The ML pipeline (`screening/ml_pipeline.py`) runs end-to-end in a single command:

1. **Dimensionality reduction** — 3-stage feature selection (85 → 8 stable features)
   - Stage 1: Domain-informed pre-filtering (Koopmans' redundancies, near-zero variance)
   - Stage 2: Spearman correlation filtering (|r| > 0.90)
   - Stage 3: ElasticNet stability selection (1000 subsamples, threshold 70%)
2. **Model training** — 5 models (RF, XGBoost, GPR, ElasticNet, RF-SISSO) with 10×5 grouped nested CV (30 groups = 30 dopant elements)
3. **Statistical validation** — Y-scrambling (500 permutations) + learning curves
4. **Interpretability** — SHAP values, SHAP interaction values, RF-SISSO symbolic regression
5. **Feature ablation** — 7 feature-group drop-one-out analysis
6. **Uncertainty-aware classification** — GPR posterior window-membership probability P(E_ads ∈ [−0.60, −0.20] eV) with high/borderline/low confidence tiers per dopant

All intermediate results are cached in `outputs/ml/cache/`. Use `--force` to retrain from scratch.

## Data

The master dataset contains 96 rows (32 elements × 3 configurations: bare, h₂⊥, h₂∥) and 108 features spanning electronic structure, charge transfer, structural geometry, DOS, defect chemistry, and elemental properties. La is excluded at ML load time, leaving 30 dopants. The ML subset uses 60 rows (30 dopants × 2 H₂ configs, excluding bare reference rows and pristine).

| Path | Description |
|------|-------------|
| `data/master_dataset.csv` | Full feature matrix (96 × 108) |
| `data/opt_geometries/*.xyz` | 98 optimized geometries (30 dopants × 3 configs + pristine) |
| `data/total_dos/*.dat` | 98 density-of-states files |

## Outputs

| Path | Description |
|------|-------------|
| `outputs/master_dataset_reduced.csv` | Reduced dataset (96 × 8 stable features + ID/targets) |
| `outputs/dim_reduction_audit_log.txt` | Full 3-stage reduction audit trail |
| `outputs/stability_selection_freq.csv` | Per-feature selection frequency from Stage 3 |
| `outputs/ml/model_comparison.csv` | Model performance summary (MAE, RMSE, R², 95% CI) |
| `outputs/ml/model_predictions.csv` | Out-of-fold predictions per model per sample |
| `outputs/ml/shap_values.npy` | SHAP value array for best model |
| `outputs/ml/sisso_result.json` | RF-SISSO symbolic expression + CV metrics |
| `outputs/ml/ablation_results.csv` | Feature group ablation (ΔRMSE per group) |
| `outputs/ml/y_scrambling_stats.csv` | Y-scrambling null distribution statistics |
| `outputs/ml/ml_dataset.csv` | 60-row ML subset used for training |
| `outputs/ml/window_classification_byconfig.csv` | Per-(dopant, config) GPR posterior μ, σ, window probability P, confidence tier |
| `outputs/ml/window_classification_bydopant.csv` | Per-dopant uncertainty ranking (more favourable config), μ±σ, P, tier |
| `outputs/ml/window_classification.tex` | Generated SI window-classification table body (`\input` into the manuscript) |

## Project Structure

```
screening/                  installable package (flat layout)
  ml_pipeline.py            pipeline orchestrator (dim reduction → training → validation)
  models.py                 typed dataclasses and Literal enums
  labels.py                 display-name registry for features and models
  io/
    excel_loader.py         load and merge Excel data sources
    xyz_parser.py           structural descriptors from XYZ geometry files
    dos_parser.py           DOS descriptors from .dat files
  features/
    defect.py               defect chemistry derived features
    delta.py                delta features (config − bare reference)
    elemental.py            intrinsic elemental properties (30 dopants)
    targets.py              target variable assignment (Eads, Verdict)
  analysis/
    dim_reduction.py        3-stage dimensionality reduction
    correlation.py          correlation heatmap analysis
  ml/
    cv_strategy.py          repeated grouped K-fold CV (10×5 = 50 folds)
    models.py               5 ModelSpec definitions + RFSISSORegressor
    trainer.py              nested CV training → CVResult dataclass
    validation.py           Y-scrambling + learning curves
    shap_analysis.py        SHAP values + interaction analysis
    sisso.py                RF-SISSO symbolic expression search
    ablation.py             feature group ablation (7 groups)
    figures.py              figure utilities
    test_split.py           LODO-CV test set selection

local_analysis/             analysis scripts, figures, tables (not in package)
data/                       input data (master dataset, XYZ, DOS)
tests/test_screening/       unit and integration tests
outputs/                    all pipeline outputs and ML cache
```

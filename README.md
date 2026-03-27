# Explainable Machine Learning Reveals Orbital Design Rules for Reversible Hydrogen Storage on Doped TiO₂

**Mustafa Kurban**<sup>1,2,\*</sup>, Can Polat<sup>3</sup>, Erchin Serpedin<sup>3</sup>, **Hasan Kurban**<sup>4,\*</sup>

<sup>1</sup> Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey
<sup>2</sup> Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar
<sup>3</sup> Department of Electrical and Computer Engineering, Texas A&M University, College Station, TX, USA
<sup>4</sup> College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar

<sup>\*</sup> Corresponding authors: kurbanm@ankara.edu.tr (M. Kurban), hkurban@hbku.edu.qa (H. Kurban)

---

## Abstract

Hydrogen is a promising energy carrier for decarbonised technologies, yet reversible on-board storage remains a fundamental challenge due to the narrow binding-energy window required for efficient uptake and release under near-ambient conditions. Here we combine high-throughput electronic-structure calculations with explainable machine learning to uncover the governing principles of molecular H₂ adsorption on single-atom-doped TiO₂ nanoparticles. Screening 30 transition-metal dopants across two adsorption geometries reveals strong variation in adsorption strength and pronounced orientation-dependent behaviour. From a high-dimensional descriptor space, a three-stage feature-selection framework identifies eight robust predictors, which are further distilled into a compact analytical model using symbolic regression. The resulting descriptors converge on a minimal physically interpretable subspace defined by H–H activation, dopant–H₂ distance, and *d*-electron rearrangement. Strikingly, these data-driven descriptors map directly onto the Dewar–Chatt–Duncanson bonding framework, demonstrating that adsorption strength is governed by the balance between σ-donation and π-back-donation rather than conventional charge-transfer metrics. This correspondence yields a simple and predictive design rule: optimal molecular H₂ adsorption arises from moderate σ-donation combined with moderate π-back-donation, with Group 4–5 transition metals identified as robust candidates across configurations. More broadly, this work shows that interpretable machine learning can recover chemical bonding mechanisms directly from high-throughput data, providing a bridge between data-driven modelling and physical understanding in materials discovery.

**Keywords:** hydrogen storage · single-atom catalysts · TiO₂ nanoparticles · explainable machine learning · symbolic regression · adsorption mechanisms · electronic structure descriptors · materials informatics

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

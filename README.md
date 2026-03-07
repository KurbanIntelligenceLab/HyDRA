# ML-Accelerated Screening of Single-Atom Doped TiO₂ Nanotubes for Reversible H₂ Storage

Screens 31 transition-metal dopants on TiO₂ nanotubes using DFTB-computed data and ML to identify promising reversible H₂ storage candidates. Design rules extracted via Dewar-Chatt-Duncanson bonding theory and SHAP analysis. Target publication: Journal of Materials Chemistry A.

## Setup

```bash
uv sync
```

## Run Phase 0 Pipeline

Builds `outputs/master_dataset.csv` (96 rows × ~85 features) from raw DFTB data:

```bash
uv run python -m tio2_h2.pipeline
```

## Run Phase 1 ML Pipeline

Trains 6 ML models (RF, XGBoost, GPR, ElasticNet, KRR, RF-SISSO) on the 62 labeled H₂ rows,
validates statistically, and produces publication figures:

```bash
uv run python -m tio2_h2.ml_pipeline          # use cache if available (default)
uv run python -m tio2_h2.ml_pipeline --force  # re-train all models from scratch
uv run python -m tio2_h2.ml_pipeline --figs   # regenerate figures only (requires cache)
```

Intermediate results (CV, SHAP, SISSO, ablation) are cached in `outputs/ml/cache/` after the first run. Subsequent `--figs` runs take ~10 s instead of ~20 min.

## Run Tests

```bash
uv run pytest -v
```

## Output Files

### Phase 0
| File | Description |
|------|-------------|
| `outputs/master_dataset.csv` | 96 rows × ~85 features (full dataset) |
| `outputs/master_dataset_reduced.csv` | 96 rows × 23 stable features after staged selection |
| `outputs/feature_dictionary.json` | All features with units, source, category (A/B/C), physical meaning |
| `outputs/kroger_vink_table.csv` | Kröger-Vink defect notation for all 31 dopants |
| `outputs/config_crosscheck_report.txt` | Verification of XYZ/DOS file mapping for all (Element, Config) pairs |
| `outputs/figures/correlation_heatmap.png` | Spearman correlation heatmap grouped by 6 feature categories |
| `outputs/dim_reduction_audit_log.txt` | Features removed at each reduction stage with justification |

### Phase 1
| File | Description |
|------|-------------|
| `outputs/ml/model_comparison.csv` | 6 models × MAE/RMSE/R² mean±std (10×5 grouped nested CV) |
| `outputs/ml/model_predictions.csv` | OOF predictions per model (62 rows) |
| `outputs/ml/shap_values.npy` | SHAP values array (62 × 23) |
| `outputs/ml/sisso_expression.txt` | RF-SISSO symbolic expression + CV performance |
| `outputs/ml/ablation_results.csv` | ΔRMSE for 7 feature group ablations |
| `outputs/figures/parity_plot.png` | DFT vs ML Eads — main paper figure |
| `outputs/figures/shap_beeswarm.png` | SHAP beeswarm — main paper figure |
| `outputs/figures/shap_dependence_*.png` | SHAP dependence plots (top 5 features) |
| `outputs/figures/shap_bar.png` | Mean \|SHAP\| feature importance bar chart |
| `outputs/figures/volcano.png` | Activity map (Eads vs top SHAP feature) |
| `outputs/figures/y_scrambling.png` | Y-scrambling null R² distribution (ESI) |
| `outputs/figures/learning_curves.png` | MAE vs training set size (ESI) |
| `outputs/figures/ablation.png` | Feature group ablation bar chart |
| `outputs/figures/model_comparison.png` | 6-model comparison plot |

## Data Sources (all in `data/`, gitignored)

| File | Contents |
|------|----------|
| `output_smart.xlsx` | Electronic/Koopmans descriptors (HOMO, LUMO, Gap, Fermi, IP, EA, χ, η, S, ω…) |
| `thermo_output.xlsx` | Geometry (H-H, Dop-H₂ distances), Eads⊥/∥, coverage isotherms, Verdict |
| `charge_transfer.xlsx` | Mulliken charges, orbital populations (s/p/d), H₂ charges, bond polarization |
| `tio2_dopant_ml_descriptors.xlsx` | Derived OS_Ti_site, Delta_q, defect_class (5-tier), elemental properties |
| `opt_geometries/*.xyz` | 98 XYZ files — 31 dopants × 3 configs (bare, h2⊥, h2∥) + pristine |
| `total_dos/*.dat` | 98 two-column DOS files (Energy, DOS density) |

## Project Structure

```
src/tio2_h2/
  pipeline.py        — Phase 0 async orchestrator
  ml_pipeline.py     — Phase 1 ML async orchestrator
  models.py          — Typed dataclasses and Literal enums
  io/
    excel_loader.py  — Load and merge all 4 Excel sources
    xyz_parser.py    — Structural descriptors from XYZ files
    dos_parser.py    — DOS descriptors from .dat files
  features/
    delta.py         — Category C delta features (config − bare)
    defect.py        — Defect chemistry derived features
    elemental.py     — Hardcoded elemental properties
    targets.py       — Target variable assignment
  analysis/
    dim_reduction.py — Staged dimensionality reduction (85 → 23)
    correlation.py   — Correlation heatmap (publication figure)
  ml/
    cv_strategy.py   — Repeated grouped K-fold CV (10×5 = 50 folds)
    models.py        — 6 ModelSpec instances + RFSISSORegressor
    trainer.py       — Nested CV orchestrator → CVResult dataclass
    validation.py    — Y-scrambling (500 permutations) + learning curves
    shap_analysis.py — SHAP beeswarm, dependence, bar plots
    sisso.py         — RF-SISSO symbolic expression search
    ablation.py      — Feature group ablation (7 groups)
    figures.py       — All publication figures
```

## Implementation Phases

- **Phase 0** ✅: Data consolidation & feature engineering
- **Phase 1** ✅: ML screening — 6 models, grouped nested CV, SHAP, RF-SISSO
- **Phase 2**: Literature validation & DCD electronic structure analysis
- **Phase 3**: Paper writing — 7–8 main figures
- **Phase 4**: Submission & Zenodo deposit

See `docs/implementation_plan.md` for full task specifications.

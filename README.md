# ML-Accelerated Screening of Single-Atom Doped TiO₂ Nanotubes for Reversible H₂ Storage

Screens 31 transition-metal dopants on TiO₂ nanotubes using DFTB-computed data and ML to identify promising reversible H₂ storage candidates. Design rules extracted via Dewar-Chatt-Duncanson bonding theory and SHAP analysis. Target publication: Journal of Materials Chemistry A.

## Setup

```bash
uv sync
```

## Run Phase 0 Pipeline

Builds `outputs/master_dataset.csv` (93 rows × ~85 features) from raw DFTB data:

```bash
uv run python -m tio2_h2.pipeline
```

## Run Tests

```bash
uv run pytest -v
```

## Output Files

| File | Description |
|------|-------------|
| `outputs/master_dataset.csv` | 93 rows × ~85 features (full dataset) |
| `outputs/master_dataset_reduced.csv` | 93 rows × 12–18 stable features after staged selection |
| `outputs/feature_dictionary.json` | All features with units, source, category (A/B/C), physical meaning |
| `outputs/kroger_vink_table.csv` | Kröger-Vink defect notation for all 31 dopants |
| `outputs/config_crosscheck_report.txt` | Verification of XYZ/DOS file mapping for all 93 (Element, Config) pairs |
| `outputs/figures/correlation_heatmap.png` | 85×85 Spearman correlation heatmap grouped by 6 feature categories |
| `outputs/dim_reduction_audit_log.txt` | Features removed at each reduction stage with justification |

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
  models.py          — Typed dataclasses and Literal enums
  pipeline.py        — Async orchestrator (entry point)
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
    dim_reduction.py — Staged dimensionality reduction (85 → 12–18)
    correlation.py   — Correlation heatmap (publication figure)
```

## Implementation Phases

- **Phase 0** (this pipeline): Data consolidation & feature engineering
- **Phase 1**: ML screening — 6 models, grouped nested CV, SHAP, RF-SISSO
- **Phase 2**: Literature validation & DCD electronic structure analysis
- **Phase 3**: Paper writing — 7–8 main figures
- **Phase 4**: Submission & Zenodo deposit

See `docs/implementation_plan.md` for full task specifications.

# Machine Learning-Based Prediction and Multi-Objective Optimization of Electrothermal Membrane Distillation for Scale-Up Applications

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code and data accompanying the manuscript *Machine Learning-Based Prediction and Multi-Objective Optimization of Electrothermal Membrane Distillation for Scale-Up Applications* (Ebrahimzadeh, Shokrollahi, Bui, Banad; manuscript under review).

<p align="center">
  <img src="docs/images/etmd_schematic.png" alt="Electrothermal direct-contact membrane distillation (ET-DCMD) with a CNT-coated Joule-heated membrane" width="520">
</p>

## Overview

Electrothermal membrane distillation (ETMD) heats the membrane surface directly by Joule heating, which mitigates temperature polarization during hypersaline desalination. The coupled electrical, thermal, hydrodynamic, and concentration effects make ETMD difficult to design and scale up.

This repository implements a CFD-driven machine-learning framework that:

1. Trains surrogate models on CFD datasets (106 simulations per scale) for four responses: permeate flux *J*, heat utilization efficiency (HUE), feed recovery *R*, and average membrane surface temperature *T*<sub>m</sub>.
2. Compares six algorithms (Random Forest, Extremely Randomized Trees, XGBoost, LightGBM, CatBoost, and an ANN ensemble) against a reduced second-order polynomial (ANOVA) baseline.
3. Uses the best surrogate for each response inside a multi-objective optimizer (weighted-sum differential evolution, NSGA-II, and NSGA-III) to maximize *J* and HUE under operating constraints.
4. Maps synergistic parameter effects and compares predictions with published experimental data.

Inputs are feed salinity *S* (g/L), feed velocity *V* (m/s), electrical power density *P* (kW/m²), and membrane length *L* (cm).

## Workflow

| Stage | Method |
|---|---|
| Data split | 90 training/validation samples and 16 held-out test samples per scale, split before any feature processing |
| Feature engineering | 38 candidate features from the four inputs (powers, pairwise products, ratios, square roots, logarithms) |
| Feature selection | SHAP (XGBoost TreeExplainer), smallest subset covering 90 % of cumulative importance, selected separately for each response |
| Scaling | RobustScaler fitted on training folds only |
| Model selection | 10-fold cross-validation over six algorithms, one model selected per response |
| Optimization | Weighted-sum DE (25 weights), NSGA-II and NSGA-III (2000 trials each), pooled non-dominated sorting, equally weighted best compromise |

Surrogates used by the optimizer and by `predict.py`:

| Scale | *J* | HUE | *R* | *T*<sub>m</sub> |
|---|---|---|---|---|
| Laboratory | CatBoost | LightGBM | Random Forest | CatBoost |
| Large | ANN ensemble | ANN ensemble | ANN ensemble | ANN ensemble |

## Key results

All values below are those reported in the manuscript.

### Prediction accuracy

Held-out test R² of the selected surrogate for each response, compared with the reduced second-order polynomial baseline:

| Scale | Model | *J* | HUE | *R* | *T*<sub>m</sub> |
|---|---|---|---|---|---|
| Laboratory | Selected ML surrogate | 0.949 | 0.982 | 0.923 | 0.972 |
| Laboratory | Polynomial baseline | 0.859 | 0.833 | 0.809 | 0.915 |
| Large | Selected ML surrogate (ANN) | 0.998 | 0.980 | 0.948 | 0.996 |
| Large | Polynomial baseline | 0.996 | 0.999 | 0.650 | 0.997 |

- Machine learning matters most for the laboratory-scale responses and for feed recovery at both scales. At large scale, *J*, HUE and *T*<sub>m</sub> are smooth enough that a quadratic response surface is already nearly as accurate.
- No single algorithm is best for every response. Tree-based ensembles lead at laboratory scale, and the ANN leads at large scale.
- Electrical power density is the dominant operating parameter, with a pronounced interaction between membrane length and power density.

### Multi-objective optimization

Constraints: *T*<sub>m</sub> ≤ 80 °C and membrane-surface salt concentration ≤ 230 g/L. Best-compromise operating points use equal weighting of *J* and HUE.

| Scenario | Scale | *S* (g/L) | *V* (m/s) | *P* (kW/m²) | *L* (cm) | *J* (kg m⁻² h⁻¹) | HUE (%) | *T*<sub>m</sub> (°C) |
|---|---|---|---|---|---|---|---|---|
| 1 | Laboratory | 50 | 0.0083 | 49.8 | 5 | 32.07 | 48.13 | 45.1 |
| 2 | Laboratory | 110 | 0.0183 | 49.72 | 5 | 26.31 | 42.27 | 42.4 |
| 3 | Large | 50 | 0.0175 | 50.00 | 50 | 19.76 | 46.87 | 80.0 |
| 4 | Large | 110 | 0.0183 | 50.00 | 50 | 19.07 | 46.07 | 80.0 |
| 5 | Large | 200 | 0.022 | 50.00 | 50 | 18.21 | 44.22 | 80.0 |

Laboratory-scale ETMD is transport-controlled: *T*<sub>m</sub> stays well below the 80 °C limit. Large-scale ETMD is thermally and concentration-constrained: the temperature limit is active in every scenario, and the optimizer responds to higher salinity by increasing feed velocity. The laboratory-scale 110 g/L scenario lies above the 0–100 g/L training range and therefore involves extrapolation in salinity.

### External comparison

Against published experiments (Zuo et al.), the laboratory-scale surrogates reproduce the measured trends with power density over 15–40 kW/m²:

- Flux: MAPE 20.26 %, RMSE 5.40 kg m⁻² h⁻¹.
- HUE: MAPE 25.24 %, RMSE 12.62 percentage points.

The experimental feed velocity and membrane length lie outside the training domain, so this comparison tests trend transferability rather than quantitative accuracy.

## Repository structure

```text
.
├── data/
│   ├── ETMD_CFD_Dataset.xlsx            # CFD datasets: sheets "Lab Scale" and "Large Scale"
│   └── external_validation/
│       └── Zuo_et_al_experimental_data.xlsx
├── lab_scale/                           # Laboratory-scale ML pipeline
│   ├── run_all.py                       # Runs steps 01-07 in order
│   ├── 01_Preprocessing/                # Train/test split, 38 engineered features, CV folds
│   └── 02_RF/  03_XGB/  04_LightGBM/  05_CatBoost/  06_ERT/  07_ANN/
├── large_scale/                         # Same pipeline for the large-scale module
├── statistical_model/                   # Second-order polynomial regression + ANOVA baseline
├── ml_performance/                      # Parity plots and model-comparison figures
├── synergistic_effects/                 # 3-D response surfaces of parameter interactions
├── optimization/
│   ├── surrogate_models.py              # Loads the selected model for each response
│   ├── run_optimization.py              # DE + NSGA-II + NSGA-III, Pareto front, best compromise
│   └── plot_optimization_results.py     # Pareto-front and comparison figures
├── external_validation/                 # Comparison with published experiments
├── predict.py                           # Predict J, HUE, R and Tm with the trained models
├── examples/                            # Example input files for predict.py
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/<your-username>/ETMD-ML-Optimization.git
cd ETMD-ML-Optimization
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run every command from the repository root. Each step writes its outputs next to its script (`results/` and `Figures/` folders). Steps 1 and 2 must run first because all later steps use the trained models.

| Step | Command |
|---|---|
| 1. Preprocessing and model training (laboratory) | `python lab_scale/run_all.py` |
| 2. Preprocessing and model training (large) | `python large_scale/run_all.py` |
| 3. Polynomial regression / ANOVA baseline | `python statistical_model/run_statistical_model.py`<br>`python statistical_model/generate_figures.py` |
| 4. Model-performance figures | `python ml_performance/generate_all.py`<br>`python ml_performance/generate_S7S8S9.py` |
| 5. Synergistic-effect surfaces | `python synergistic_effects/generate_surfaces.py` |
| 6. Multi-objective optimization | `python optimization/run_optimization.py` |
| 7. Optimization figures | `python optimization/plot_optimization_results.py` |
| 8. External comparison | `python external_validation/validate_external.py` |

Notes:

- The train/test split, cross-validation folds, and model seeds are fixed, so the pipeline is reproducible.
- `run_optimization.py` evaluates three salinities per scale and can take several hours on a laptop. Completed scenarios are skipped when it is re-run.
- Figures are saved as PNG and editable SVG.

### Predicting new operating points

After steps 1 and 2:

```bash
# single operating point
python predict.py --scale lab   --S 50  --V 0.0167 --P 45 --L 5
python predict.py --scale large --S 110 --V 0.02   --P 50 --L 50

# batch prediction from a CSV with columns S, V, P, L
python predict.py --scale lab --csv examples/lab_scale_input.csv --out predictions.csv
```

Training ranges: laboratory scale *S* 0–100 g/L, *V* 0.0083–0.3333 m/s, *P* 10–60 kW/m², *L* 1–5 cm; large scale *S* 0–250 g/L, *V* 0.01–0.05 m/s, *P* 10–50 kW/m², *L* 50–150 cm. The script prints a warning for inputs outside these ranges.

## Data

`data/ETMD_CFD_Dataset.xlsx` contains the CFD simulation results used for training. There is one sheet per module (106 cases each), with the four operating inputs and the four responses (*J*, HUE, *R*, *T*<sub>m</sub>).

`data/external_validation/` contains experimental ETMD measurements from Zuo et al., which are used only for the transferability comparison. Please cite the original publication if you use them.

## Acknowledgement

This material is based upon work supported by the National Science Foundation under grant number 2218070.

## Contact

- Ngoc T. Bui: ngoctbui21@ou.edu
- Yaser M. Banad: bana@ou.edu

The University of Oklahoma, Norman, OK, USA.

## License

Released under the [MIT License](LICENSE).

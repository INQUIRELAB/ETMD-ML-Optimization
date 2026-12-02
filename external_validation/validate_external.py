"""
External Validation: Use trained Lab Scale ML models to predict Flux and HUE
for experimental data from an independent paper, then compare with measured values.
"""

import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB_MODELS_DIR = os.path.join(PROJECT_ROOT, 'lab_scale', '05_CatBoost', 'results', 'models')

# All 6 model directories (correct folder names)
MODEL_DIRS = {
    'RF': os.path.join(PROJECT_ROOT, 'lab_scale', '02_RF', 'results', 'models'),
    'XGBoost': os.path.join(PROJECT_ROOT, 'lab_scale', '03_XGB', 'results', 'models'),
    'LightGBM': os.path.join(PROJECT_ROOT, 'lab_scale', '04_LightGBM', 'results', 'models'),
    'CatBoost': os.path.join(PROJECT_ROOT, 'lab_scale', '05_CatBoost', 'results', 'models'),
    'ERT': os.path.join(PROJECT_ROOT, 'lab_scale', '06_ERT', 'results', 'models'),
}


def build_38_features(X_raw):
    S, V, P, M = X_raw[:, 0], X_raw[:, 1], X_raw[:, 2], X_raw[:, 3]
    return np.column_stack([
        S, V, P, M,
        S**2, V**2, P**2, M**2,
        S**3, V**3, P**3, M**3,
        S*V, S*P, S*M, V*P, V*M, P*M,
        S/(V+1e-6), S/(P+1e-6), S/(M+1e-6),
        V/(S+1e-6), V/(P+1e-6), V/(M+1e-6),
        P/(S+1e-6), P/(V+1e-6), P/(M+1e-6),
        M/(S+1e-6), M/(V+1e-6), M/(P+1e-6),
        np.sqrt(np.abs(S)), np.sqrt(np.abs(V)), np.sqrt(np.abs(P)), np.sqrt(np.abs(M)),
        np.log1p(np.abs(S)), np.log1p(np.abs(V)), np.log1p(np.abs(P)), np.log1p(np.abs(M))
    ])


def load_model(model_dir, target_name):
    model = joblib.load(os.path.join(model_dir, f'{target_name}_model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, f'{target_name}_scaler.pkl'))
    indices = np.load(os.path.join(model_dir, f'{target_name}_selected_indices.npy'))
    return model, scaler, indices


def predict_target(model_dir, target_name, X_38):
    model, scaler, indices = load_model(model_dir, target_name)
    X_sel = X_38[:, indices]
    X_scaled = scaler.transform(X_sel)
    return model.predict(X_scaled)


# ─────────────────────────────────────────────────────────────
# Load external validation data
# ─────────────────────────────────────────────────────────────
excel_path = os.path.join(PROJECT_ROOT, 'data', 'external_validation',
                          'Zuo_et_al_experimental_data.xlsx')
df_raw = pd.read_excel(excel_path, sheet_name='Validation Data', header=None)

# The actual data starts at row 3 (0-indexed), with headers at row 2
headers = [str(h).strip() for h in df_raw.iloc[2].values]
data = df_raw.iloc[3:].reset_index(drop=True)
data.columns = headers

# Extract inputs and outputs
salinity = pd.to_numeric(data['Salinity (g/L)'], errors='coerce').values
mem_length = pd.to_numeric(data['Membrane Length'], errors='coerce').values  # in cm
velocity = pd.to_numeric(data['Velocity (m/s)'], errors='coerce').values
power = pd.to_numeric(data['Power density (kW/m\u00b2)'], errors='coerce').values
exp_flux = pd.to_numeric(data['Experimental flux (kg/m\u00b2\u00b7h)'], errors='coerce').values
exp_hue = pd.to_numeric(data['Experimental HUE (%)'], errors='coerce').values

n_samples = len(salinity)

print("=" * 70)
print("EXTERNAL VALIDATION — Lab Scale Models on Independent Experimental Data")
print("=" * 70)
print(f"\nSource: External paper (41565_2020_777)")
print(f"Number of data points: {n_samples}")
print(f"\nInput conditions:")
print(f"  Salinity:        {salinity[0]} g/L (constant)")
print(f"  Membrane Length: {mem_length[0]} cm (constant)")
print(f"  Velocity:        {velocity[0]} m/s (constant)")
print(f"  Power density:   {power[0]} to {power[-1]} kW/m\u00b2 (varied)")

print(f"\nTraining data ranges (Lab Scale):")
print(f"  Salinity:        0 – 100 g/L")
print(f"  Membrane Length: 1 – 5 cm")
print(f"  Velocity:        0.0083 – 0.333 m/s")
print(f"  Power density:   10 – 60 kW/m\u00b2")

print(f"\n*** EXTRAPOLATION WARNINGS ***")
print(f"  Membrane Length = {mem_length[0]} cm → OUTSIDE training range (max 5 cm)")
if power.min() < 10:
    print(f"  Power = {power[power < 10]} kW/m\u00b2 → OUTSIDE training range (min 10 kW/m\u00b2)")

# ─────────────────────────────────────────────────────────────
# Build input matrix: [Salinity, Velocity, Power, Membrane Length]
# ─────────────────────────────────────────────────────────────
X_raw = np.column_stack([salinity, velocity, power, mem_length])
X_38 = build_38_features(X_raw)

# ─────────────────────────────────────────────────────────────
# Predict with all available models
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PREDICTIONS vs EXPERIMENTAL")
print("=" * 70)

results_flux = {}
results_hue = {}

for model_name, model_dir in MODEL_DIRS.items():
    if not os.path.exists(model_dir):
        print(f"  [SKIP] {model_name} — directory not found")
        continue
    try:
        pred_flux = predict_target(model_dir, 'Flux', X_38)
        results_flux[model_name] = pred_flux
    except Exception as e:
        print(f"  [ERROR] {model_name} Flux: {e}")
        results_flux[model_name] = np.full(n_samples, np.nan)

    try:
        pred_hue = predict_target(model_dir, 'HUE', X_38)
        results_hue[model_name] = pred_hue
    except Exception as e:
        print(f"  [ERROR] {model_name} HUE: {e}")
        results_hue[model_name] = np.full(n_samples, np.nan)

# Also try LightGBM for HUE (best model for lab HUE)
# Already included above

# ─────────────────────────────────────────────────────────────
# Print results table — FLUX
# ─────────────────────────────────────────────────────────────
print("\n\n" + "-" * 70)
print("FLUX PREDICTIONS (kg/m\u00b2\u00b7h)")
print("-" * 70)
header = f"{'Power':>8} | {'Exp.':>8}"
for m in results_flux:
    header += f" | {m:>8}"
print(header)
print("-" * len(header))

for i in range(n_samples):
    row = f"{power[i]:>8.1f} | {exp_flux[i]:>8.2f}"
    for m in results_flux:
        row += f" | {results_flux[m][i]:>8.2f}"
    print(row)

# ─────────────────────────────────────────────────────────────
# Print results table — HUE
# ─────────────────────────────────────────────────────────────
print("\n\n" + "-" * 70)
print("HUE PREDICTIONS (%)")
print("-" * 70)
header = f"{'Power':>8} | {'Exp.':>8}"
for m in results_hue:
    header += f" | {m:>8}"
print(header)
print("-" * len(header))

for i in range(n_samples):
    row = f"{power[i]:>8.1f} | {exp_hue[i]:>8.2f}"
    for m in results_hue:
        row += f" | {results_hue[m][i]:>8.2f}"
    print(row)

# ─────────────────────────────────────────────────────────────
# Error metrics
# ─────────────────────────────────────────────────────────────
print("\n\n" + "=" * 70)
print("ERROR METRICS")
print("=" * 70)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# For flux - only use points within training range (P >= 10)
mask_in_range = power >= 10
print(f"\n--- FLUX (all {n_samples} points, including extrapolated P<10) ---")
print(f"{'Model':<12} | {'R²':>8} | {'MAE':>8} | {'RMSE':>8} | {'MAPE(%)':>8}")
print("-" * 56)
for m in results_flux:
    pred = results_flux[m]
    r2 = r2_score(exp_flux, pred)
    mae = mean_absolute_error(exp_flux, pred)
    rmse = np.sqrt(mean_squared_error(exp_flux, pred))
    mape = np.mean(np.abs((exp_flux - pred) / exp_flux)) * 100
    print(f"{m:<12} | {r2:>8.4f} | {mae:>8.3f} | {rmse:>8.3f} | {mape:>8.1f}")

print(f"\n--- FLUX (only P >= 10 kW/m², {mask_in_range.sum()} points within training power range) ---")
print(f"{'Model':<12} | {'R²':>8} | {'MAE':>8} | {'RMSE':>8} | {'MAPE(%)':>8}")
print("-" * 56)
for m in results_flux:
    pred = results_flux[m][mask_in_range]
    exp = exp_flux[mask_in_range]
    r2 = r2_score(exp, pred)
    mae = mean_absolute_error(exp, pred)
    rmse = np.sqrt(mean_squared_error(exp, pred))
    mape = np.mean(np.abs((exp - pred) / exp)) * 100
    print(f"{m:<12} | {r2:>8.4f} | {mae:>8.3f} | {rmse:>8.3f} | {mape:>8.1f}")

print(f"\n--- HUE (all {n_samples} points) ---")
print(f"{'Model':<12} | {'R²':>8} | {'MAE':>8} | {'RMSE':>8} | {'MAPE(%)':>8}")
print("-" * 56)
for m in results_hue:
    pred = results_hue[m]
    r2 = r2_score(exp_hue, pred)
    mae = mean_absolute_error(exp_hue, pred)
    rmse = np.sqrt(mean_squared_error(exp_hue, pred))
    mape = np.mean(np.abs((exp_hue - pred) / exp_hue)) * 100
    print(f"{m:<12} | {r2:>8.4f} | {mae:>8.3f} | {rmse:>8.3f} | {mape:>8.1f}")

print(f"\n--- HUE (only P >= 10 kW/m², {mask_in_range.sum()} points) ---")
print(f"{'Model':<12} | {'R²':>8} | {'MAE':>8} | {'RMSE':>8} | {'MAPE(%)':>8}")
print("-" * 56)
for m in results_hue:
    pred = results_hue[m][mask_in_range]
    exp = exp_hue[mask_in_range]
    r2 = r2_score(exp, pred)
    mae = mean_absolute_error(exp, pred)
    rmse = np.sqrt(mean_squared_error(exp, pred))
    mape = np.mean(np.abs((exp - pred) / exp)) * 100
    print(f"{m:<12} | {r2:>8.4f} | {mae:>8.3f} | {rmse:>8.3f} | {mape:>8.1f}")

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)
print("""
Key considerations for interpreting these results:

1. MEMBRANE LENGTH EXTRAPOLATION: The external data uses L = 8 cm, but our
   lab scale models were trained on L = 1-5 cm only. This means ALL predictions
   involve extrapolation beyond the training envelope for membrane length.

2. POWER DENSITY EXTRAPOLATION: Two data points (P = 1 and P = 5 kW/m²) are
   below the training minimum of 10 kW/m². These predictions are unreliable.

3. DIFFERENT EXPERIMENTAL SETUP: The external data comes from a different
   research group with potentially different membrane properties, module
   geometry, and operating conditions beyond what our 4-input model captures.

4. EXPECTED PERFORMANCE: Given the significant extrapolation (60% beyond
   training range for membrane length), even moderate correlation (R² > 0.7)
   would indicate that the models have learned generalizable physics rather
   than just memorizing training patterns.
""")

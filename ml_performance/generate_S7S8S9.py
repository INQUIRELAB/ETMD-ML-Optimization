"""
Figures S7-S9 Equivalent (CORRECTED)
====================================
Based on reference paper structure:
  (a) Scatter: actual data points, response vs one parameter, colored by another
      parameter that has FEW discrete levels
  (b) Heatmap: MODEL PREDICTIONS at discrete parameter combinations
      (2 parameters vary, other 2 fixed at median)

Lab Scale discrete parameters:
  - Salinity: 8 levels (0, 10, 35, 40, 60, 70, 75, 100)
  - Membrane Length: 6 levels (1, 1.5, 2, 3, 4, 5)
  Best for heatmap: Salinity (pick 4) x Membrane Length (pick 4-5)

Large Scale discrete parameters:
  - Velocity: 5 levels (0.01, 0.02, 0.03, 0.04, 0.05) <-- cleanest
  - Membrane Length: 11 levels (50-150)
  Best for heatmap: Velocity (5) x Membrane Length (pick 4-5)
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import warnings
warnings.filterwarnings('ignore')

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 14
rcParams['axes.titlesize'] = 16
rcParams['axes.labelsize'] = 15
rcParams['xtick.labelsize'] = 13
rcParams['ytick.labelsize'] = 13
rcParams['legend.fontsize'] = 12
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'
rcParams['axes.linewidth'] = 1.2
rcParams['svg.fonttype'] = 'none'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'Figures')
os.makedirs(FIG_DIR, exist_ok=True)
PROJECT_ROOT = os.path.dirname(OUT_DIR)

TARGETS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
TARGET_UNITS = ['kg/m\u00b2\u00b7h', '%', '%', '\u00b0C']
TARGET_SHORT = ['Flux', 'HUE', 'Recovery', 'Temp']


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f'{name}.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(FIG_DIR, f'{name}.svg'), format='svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] {name}')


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
        np.log1p(np.abs(S)), np.log1p(np.abs(V)), np.log1p(np.abs(P)), np.log1p(np.abs(M)),
    ])


def load_model(base_dir, target_name):
    models_dir = os.path.join(base_dir, '05_CatBoost', 'results', 'models')
    model = joblib.load(os.path.join(models_dir, f'{target_name}_model.pkl'))
    scaler = joblib.load(os.path.join(models_dir, f'{target_name}_scaler.pkl'))
    indices = np.load(os.path.join(models_dir, f'{target_name}_selected_indices.npy'))
    return model, scaler, indices


def predict_grid(model, scaler, indices, median_vals, row_param_idx, row_levels,
                 col_param_idx, col_levels):
    """Predict on a discrete grid of two parameters."""
    n_rows = len(row_levels)
    n_cols = len(col_levels)
    Z = np.zeros((n_rows, n_cols))
    for ri, rv in enumerate(row_levels):
        for ci, cv in enumerate(col_levels):
            point = median_vals.copy()
            point[row_param_idx] = rv
            point[col_param_idx] = cv
            X_38 = build_38_features(point.reshape(1, -1))
            X_sel = X_38[:, indices]
            X_sc = scaler.transform(X_sel)
            Z[ri, ci] = model.predict(X_sc)[0]
    return Z


# =============================================================================
# LAB SCALE
# =============================================================================
print('=' * 60)
print('LAB SCALE')
print('=' * 60)

EXCEL_FILE = os.path.join(PROJECT_ROOT, 'data', 'ETMD_CFD_Dataset.xlsx')
LAB_DIR = os.path.join(PROJECT_ROOT, 'lab_scale')

df_lab = pd.read_excel(EXCEL_FILE, sheet_name='Lab Scale', skiprows=[1])
df_lab.columns = df_lab.columns.str.strip()
df_lab = df_lab[[c for c in df_lab.columns if 'Unnamed' not in c]]

# Rename columns
lab_col_map = {}
for c in df_lab.columns:
    cl = c.lower()
    if 'salinity' in cl:
        lab_col_map[c] = 'Salinity'
    elif 'velocity' in cl:
        lab_col_map[c] = 'Velocity'
    elif 'power' in cl:
        lab_col_map[c] = 'Power'
    elif 'membrane length' in cl:
        lab_col_map[c] = 'Membrane Length'
    elif c in TARGETS:
        lab_col_map[c] = c
df_lab = df_lab.rename(columns=lab_col_map)
INPUT_COLS = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
df_lab = df_lab[INPUT_COLS + TARGETS].apply(pd.to_numeric, errors='coerce').dropna()

# Lab Scale discrete levels:
# Salinity: 8 levels (0, 10, 35, 40, 60, 70, 75, 100)
# Membrane Length: 6 levels (1, 1.5, 2, 3, 4, 5)
LAB_SALINITY = np.sort(df_lab['Salinity'].unique())
LAB_MEMLENGTH = np.sort(df_lab['Membrane Length'].unique())

# For heatmap: use Salinity (select 4 representative) x Membrane Length (select 4)
LAB_HEATMAP_ROWS = [0, 35, 70, 100]  # Salinity levels for rows
LAB_HEATMAP_COLS = [1.0, 2.0, 3.0, 5.0]  # Membrane Length for columns

medians_lab = df_lab[INPUT_COLS].median().values

for t_idx, (target, unit, ts) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_SHORT)):
    print(f'\n  {ts}:')
    model, scaler, indices = load_model(LAB_DIR, target)

    # --- PART (a): Scatter of actual data ---
    # Response vs Power (continuous), colored by Membrane Length (6 discrete levels)
    fig, ax = plt.subplots(figsize=(9, 6.5))

    colors = ['#1565C0', '#D32F2F', '#2E7D32', '#FF6F00', '#6A1B9A', '#00838F']
    markers = ['o', 's', '^', 'D', 'v', 'P']

    for i, ml_val in enumerate(LAB_MEMLENGTH):
        mask = df_lab['Membrane Length'] == ml_val
        if mask.sum() == 0:
            continue
        x_data = df_lab.loc[mask, 'Power'].values
        y_data = df_lab.loc[mask, target].values
        ax.scatter(x_data, y_data, c=colors[i % len(colors)],
                   marker=markers[i % len(markers)], s=60, alpha=0.8,
                   edgecolors='black', linewidth=0.3,
                   label=f'L = {ml_val}', zorder=3)

    ax.set_xlabel('Power (W)', fontsize=15, fontweight='bold')
    ax.set_ylabel(f'{ts} ({unit})', fontsize=15, fontweight='bold')
    ax.set_title(f'{ts} vs Power, grouped by Membrane Length (Lab Scale)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, title='Membrane Length (m)', title_fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, f'FigS_scatter_Lab_{ts}')

    # --- PART (b): Discrete heatmap ---
    # Rows = Salinity, Columns = Membrane Length
    # Other params (Velocity, Power) fixed at median
    Z = predict_grid(model, scaler, indices, medians_lab,
                     0, LAB_HEATMAP_ROWS,  # Salinity (param index 0)
                     3, LAB_HEATMAP_COLS)   # Membrane Length (param index 3)

    n_rows, n_cols = Z.shape
    fig, ax = plt.subplots(figsize=(n_cols * 2.2 + 1, n_rows * 1.8 + 1))
    im = ax.imshow(Z, cmap='RdBu_r', aspect='auto', interpolation='nearest')
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(f'{ts} ({unit})', fontsize=13, fontweight='bold')

    for ri in range(n_rows):
        for ci in range(n_cols):
            val = Z[ri, ci]
            text_color = 'white' if abs(val - Z.mean()) > Z.std() * 0.7 else 'black'
            ax.text(ci, ri, f'{val:.2f}', ha='center', va='center',
                    fontsize=15, fontweight='bold', color=text_color)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f'{v:.1f}' for v in LAB_HEATMAP_COLS], fontsize=13)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f'{int(v)}' for v in LAB_HEATMAP_ROWS], fontsize=13)
    ax.set_xlabel('Membrane Length (m)', fontsize=15, fontweight='bold')
    ax.set_ylabel('Salinity (g/L)', fontsize=15, fontweight='bold')
    ax.set_title(f'Heatmap of {ts} for Salinity \u00d7 Membrane Length\n'
                 f'(CatBoost prediction, V and P at median, Lab Scale)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    save_fig(fig, f'FigS_heatmap_Lab_{ts}')


# =============================================================================
# LARGE SCALE
# =============================================================================
print('\n' + '=' * 60)
print('LARGE SCALE')
print('=' * 60)

LARGE_DIR = os.path.join(PROJECT_ROOT, 'large_scale')

df_large = pd.read_excel(EXCEL_FILE, sheet_name='Large Scale ', skiprows=[1])
df_large.columns = df_large.columns.str.strip()
df_large = df_large[[c for c in df_large.columns if 'Unnamed' not in c]]

large_col_map = {}
found = set()
for c in df_large.columns:
    cl = c.lower()
    if 'salinity' in cl and 'Salinity' not in found:
        large_col_map[c] = 'Salinity'
        found.add('Salinity')
    elif 'velocity' in cl and 'Velocity' not in found:
        large_col_map[c] = 'Velocity'
        found.add('Velocity')
    elif 'power' in cl and 'Power' not in found:
        large_col_map[c] = 'Power'
        found.add('Power')
    elif 'membrane length' in cl and 'Membrane Length' not in found:
        large_col_map[c] = 'Membrane Length'
        found.add('Membrane Length')
    elif c in TARGETS and c not in found:
        large_col_map[c] = c
        found.add(c)
df_large = df_large.rename(columns=large_col_map)
df_large = df_large[INPUT_COLS + TARGETS].apply(pd.to_numeric, errors='coerce').dropna()

# Large Scale discrete levels:
# Velocity: 5 levels (0.01, 0.02, 0.03, 0.04, 0.05) <-- cleanest
# Membrane Length: 11 levels (50-150)
LARGE_VELOCITY = np.sort(df_large['Velocity'].unique())  # [0.01, 0.02, 0.03, 0.04, 0.05]
LARGE_MEMLENGTH = np.sort(df_large['Membrane Length'].unique())

# For heatmap: Velocity (5) x Membrane Length (pick 5)
LARGE_HEATMAP_ROWS = LARGE_VELOCITY.tolist()  # All 5 velocity levels
LARGE_HEATMAP_COLS = [50.0, 80.0, 100.0, 120.0, 150.0]  # 5 length levels

medians_large = df_large[INPUT_COLS].median().values

for t_idx, (target, unit, ts) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_SHORT)):
    print(f'\n  {ts}:')
    model, scaler, indices = load_model(LARGE_DIR, target)

    # --- PART (a): Scatter of actual data ---
    # Response vs Power (continuous), colored by Velocity (5 discrete levels)
    fig, ax = plt.subplots(figsize=(9, 6.5))

    colors = ['#1565C0', '#D32F2F', '#2E7D32', '#FF6F00', '#6A1B9A']
    markers = ['o', 's', '^', 'D', 'v']

    for i, v_val in enumerate(LARGE_VELOCITY):
        mask = df_large['Velocity'] == v_val
        if mask.sum() == 0:
            continue
        x_data = df_large.loc[mask, 'Power'].values
        y_data = df_large.loc[mask, target].values
        ax.scatter(x_data, y_data, c=colors[i], marker=markers[i],
                   s=60, alpha=0.8, edgecolors='black', linewidth=0.3,
                   label=f'V = {v_val}', zorder=3)

    ax.set_xlabel('Power (W)', fontsize=15, fontweight='bold')
    ax.set_ylabel(f'{ts} ({unit})', fontsize=15, fontweight='bold')
    ax.set_title(f'{ts} vs Power, grouped by Velocity (Large Scale)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, title='Velocity (m/s)', title_fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, f'FigS_scatter_Large_{ts}')

    # --- PART (b): Discrete heatmap ---
    # Rows = Velocity (5), Columns = Membrane Length (5)
    # Other params (Salinity, Power) fixed at median
    Z = predict_grid(model, scaler, indices, medians_large,
                     1, LARGE_HEATMAP_ROWS,  # Velocity (param index 1)
                     3, LARGE_HEATMAP_COLS)   # Membrane Length (param index 3)

    n_rows, n_cols = Z.shape
    fig, ax = plt.subplots(figsize=(n_cols * 2.2 + 1, n_rows * 1.5 + 1))
    im = ax.imshow(Z, cmap='RdBu_r', aspect='auto', interpolation='nearest')
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(f'{ts} ({unit})', fontsize=13, fontweight='bold')

    for ri in range(n_rows):
        for ci in range(n_cols):
            val = Z[ri, ci]
            text_color = 'white' if abs(val - Z.mean()) > Z.std() * 0.7 else 'black'
            ax.text(ci, ri, f'{val:.2f}', ha='center', va='center',
                    fontsize=14, fontweight='bold', color=text_color)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f'{int(v)}' for v in LARGE_HEATMAP_COLS], fontsize=13)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f'{v:.2f}' for v in LARGE_HEATMAP_ROWS], fontsize=13)
    ax.set_xlabel('Membrane Length (cm)', fontsize=15, fontweight='bold')
    ax.set_ylabel('Velocity (m/s)', fontsize=15, fontweight='bold')
    ax.set_title(f'Heatmap of {ts} for Velocity \u00d7 Membrane Length\n'
                 f'(CatBoost prediction, S and P at median, Large Scale)',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    save_fig(fig, f'FigS_heatmap_Large_{ts}')


print(f'\n{"="*60}')
print('DONE - S7/S8/S9 equivalent figures generated')
print(f'{"="*60}')

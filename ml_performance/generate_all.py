"""
ML Performance Figures - Corrected Version
==========================================
Figure 4 equivalent: 8 subplots (4 responses x 2 phases: CV + Test)
  ALL models in the SAME subplot with different colors.
  Given as 8 SEPARATE figures for combining.

Figures S7-S9 equivalent: Discrete heatmaps + scatter plots
  (a) Response vs one parameter, grouped by another parameter
  (b) Discrete heatmap at specific parameter levels with values in cells

All figures: Times New Roman, large fonts, PNG + SVG (editable text)
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import warnings
warnings.filterwarnings('ignore')

# === STYLE ===
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 14
rcParams['axes.titlesize'] = 16
rcParams['axes.labelsize'] = 15
rcParams['xtick.labelsize'] = 13
rcParams['ytick.labelsize'] = 13
rcParams['legend.fontsize'] = 11
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'
rcParams['axes.linewidth'] = 1.2
rcParams['svg.fonttype'] = 'none'

# === PATHS ===
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'Figures')
os.makedirs(FIG_DIR, exist_ok=True)

PROJECT_ROOT = os.path.dirname(OUT_DIR)
LAB_DIR = os.path.join(PROJECT_ROOT, 'lab_scale')
LARGE_DIR = os.path.join(PROJECT_ROOT, 'large_scale')

TARGETS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
TARGET_UNITS = ['kg/m\u00b2\u00b7h', '%', '%', '\u00b0C']
TARGET_LABELS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
MODELS = ['02_RF', '03_XGB', '04_LightGBM', '05_CatBoost', '06_ERT', '07_ANN']
MODEL_LABELS = ['RF', 'XGB', 'LGBM', 'CAT', 'ERT', 'ANN']

# Model colors (distinct, like reference paper's black/red/green/blue but for 6 models)
MODEL_COLORS = ['#000000', '#D32F2F', '#2E7D32', '#1565C0', '#FF6F00', '#6A1B9A']
MODEL_MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f'{name}.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(FIG_DIR, f'{name}.svg'), format='svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] {name}')


def load_predictions(base_dir, model_folder, target_name, phase='test'):
    """Load saved predictions from CSV (already computed, NO re-running)."""
    fname = f'{target_name}_{phase}_predictions.csv'
    path = os.path.join(base_dir, model_folder, 'results', 'predictions', fname)
    if os.path.exists(path):
        df = pd.read_csv(path)
        return df['True'].values, df['Predicted'].values
    return None, None


# =============================================================================
# FIGURE 4 EQUIVALENT: 8 separate subplots
# Each subplot: one response, one phase (CV or Test)
# ALL models plotted in same subplot with different colors
# =============================================================================
print('=' * 60)
print('FIGURE 4: Parity plots (all models in each subplot)')
print('=' * 60)

for scale_name, base_dir in [('Lab', LAB_DIR), ('Large', LARGE_DIR)]:
    print(f'\n--- {scale_name} Scale ---')

    for t_idx, (target, unit, label) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_LABELS)):
        for phase, phase_label in [('cv', 'Training (CV)'), ('test', 'Testing')]:

            fig, ax = plt.subplots(figsize=(7, 7))
            all_true_vals = []
            all_pred_vals = []

            for m_idx, (mfolder, mlabel, mcolor, mmarker) in enumerate(
                    zip(MODELS, MODEL_LABELS, MODEL_COLORS, MODEL_MARKERS)):

                true_vals, pred_vals = load_predictions(base_dir, mfolder, target, phase)
                if true_vals is None:
                    continue

                r2 = r2_score(true_vals, pred_vals)
                ax.scatter(true_vals, pred_vals, c=mcolor, s=40, alpha=0.8,
                           marker=mmarker, edgecolors=mcolor, linewidth=0.5,
                           label=f'{mlabel}, R\u00b2={r2:.3f}', zorder=3)
                all_true_vals.extend(true_vals)
                all_pred_vals.extend(pred_vals)

            if all_true_vals:
                all_v = np.array(all_true_vals + all_pred_vals)
                vmin, vmax = all_v.min(), all_v.max()
                margin = (vmax - vmin) * 0.05
                ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin],
                        'k-', linewidth=1.2, alpha=0.6, zorder=1)
                ax.set_xlim(vmin - margin, vmax + margin)
                ax.set_ylim(vmin - margin, vmax + margin)

            ax.set_xlabel(f'Experimental {label} ({unit})', fontsize=15, fontweight='bold')
            ax.set_ylabel(f'Predicted {label} ({unit})', fontsize=15, fontweight='bold')
            ax.set_title(f'{phase_label}', fontsize=16, fontweight='bold')
            ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
            ax.set_aspect('equal', adjustable='box')
            ax.grid(alpha=0.2, linewidth=0.5)
            fig.tight_layout()
            save_fig(fig, f'Fig4_{scale_name}_{label.replace(" ", "_").replace(".", "")}_{phase}')


# =============================================================================
# FIGURES S7-S9 EQUIVALENT
# (a) Scatter: response vs one parameter, grouped by another
# (b) Discrete heatmap with values in cells
# Uses actual DATA POINTS (not re-running models)
# =============================================================================
print('\n' + '=' * 60)
print('FIGURES S7-S9: Scatter plots + Discrete heatmaps')
print('=' * 60)

EXCEL_FILE = os.path.join(PROJECT_ROOT, 'data', 'ETMD_CFD_Dataset.xlsx')
INPUT_NAMES_RAW = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
INPUT_SHORT = ['S', 'V', 'P', 'L']


def load_data(scale_name):
    """Load the original experimental data."""
    sheet = 'Lab Scale' if scale_name == 'Lab' else 'Large Scale '
    try:
        df = pd.read_excel(EXCEL_FILE, sheet_name=sheet, skiprows=[1])
    except:
        df = pd.read_excel(EXCEL_FILE, sheet_name=sheet.strip(), skiprows=[1])
    df.columns = df.columns.str.strip()
    df = df.dropna(axis=1, how='all')
    df = df[[c for c in df.columns if 'Unnamed' not in c]]

    # Find and rename columns by partial matching
    needed_cols = {
        'Salinity': ['salinity'],
        'Velocity': ['velocity'],
        'Power': ['power'],
        'Membrane Length': ['membrane length'],
        'Flux': ['flux'],
        'HUE': ['hue'],
        'Recovery': ['recovery'],
        'Membrane Surface Temp.': ['membrane surface temp'],
    }
    rename_map = {}
    for target_name, patterns in needed_cols.items():
        for col in df.columns:
            col_lower = col.lower()
            for pat in patterns:
                if pat in col_lower:
                    rename_map[col] = target_name
                    break
            if target_name in rename_map.values():
                if col in rename_map and rename_map[col] == target_name:
                    break

    df = df.rename(columns=rename_map)
    keep_cols = [c for c in INPUT_NAMES_RAW + TARGETS if c in df.columns]
    df = df[keep_cols].apply(pd.to_numeric, errors='coerce').dropna()
    return df


def build_38_features(X_raw):
    """Generate all 38 engineered features."""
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


def load_best_model(base_dir, target_name, scale_name):
    """Load best model (CatBoost) with its scaler and indices."""
    model_folder = '05_CatBoost'
    models_dir = os.path.join(base_dir, model_folder, 'results', 'models')

    model = joblib.load(os.path.join(models_dir, f'{target_name}_model.pkl'))
    scaler = joblib.load(os.path.join(models_dir, f'{target_name}_scaler.pkl'))
    indices = np.load(os.path.join(models_dir, f'{target_name}_selected_indices.npy'))
    return model, scaler, indices


def predict_at_points(model, scaler, indices, X_raw_points):
    """Predict using best model at specific raw input points."""
    X_38 = build_38_features(X_raw_points)
    X_sel = X_38[:, indices]
    X_sc = scaler.transform(X_sel)
    return model.predict(X_sc)


for scale_name, base_dir in [('Lab', LAB_DIR), ('Large', LARGE_DIR)]:
    print(f'\n--- {scale_name} Scale ---')
    df = load_data(scale_name)
    if df.empty:
        print('  Could not load data, skipping')
        continue

    X_raw = df[INPUT_NAMES_RAW].values

    # Determine discrete levels for each parameter (use unique values or quartiles)
    param_levels = {}
    for i, pname in enumerate(INPUT_NAMES_RAW):
        unique_vals = np.sort(df[pname].unique())
        if len(unique_vals) <= 6:
            param_levels[i] = unique_vals
        else:
            param_levels[i] = np.quantile(df[pname], [0.25, 0.5, 0.75])

    for t_idx, (target, unit, label) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_LABELS)):
        print(f'  {label}:')

        try:
            model, scaler, indices = load_best_model(base_dir, target, scale_name)
        except Exception as e:
            print(f'    Could not load model: {e}')
            continue

        # --- Part (a): Scatter plot of response vs one parameter, grouped by another ---
        # Choose: Response vs Power, grouped by Salinity levels
        x_param_idx = 2  # Power
        group_param_idx = 0  # Salinity

        group_vals = param_levels[group_param_idx]
        if len(group_vals) > 4:
            group_vals = np.quantile(df[INPUT_NAMES_RAW[group_param_idx]], [0.25, 0.75])

        fig, ax = plt.subplots(figsize=(8, 6))
        colors_group = ['#1565C0', '#D32F2F', '#2E7D32', '#FF6F00']
        markers_group = ['o', 'x', 's', '^']

        # Group data by nearest group level
        for g_idx, g_val in enumerate(group_vals):
            tolerance = (df[INPUT_NAMES_RAW[group_param_idx]].max() -
                         df[INPUT_NAMES_RAW[group_param_idx]].min()) * 0.15
            mask = np.abs(df[INPUT_NAMES_RAW[group_param_idx]].values - g_val) < tolerance
            if mask.sum() == 0:
                continue
            x_vals = df[INPUT_NAMES_RAW[x_param_idx]].values[mask]
            y_vals = df[target].values[mask]
            ax.scatter(x_vals, y_vals, c=colors_group[g_idx % len(colors_group)],
                       marker=markers_group[g_idx % len(markers_group)], s=60,
                       alpha=0.8, label=f'{INPUT_SHORT[group_param_idx]} = {g_val:.2f}',
                       zorder=3)

        ax.set_xlabel(f'{INPUT_NAMES_RAW[x_param_idx]}', fontsize=15, fontweight='bold')
        ax.set_ylabel(f'{label} ({unit})', fontsize=15, fontweight='bold')
        ax.set_title(f'{label} vs {INPUT_SHORT[x_param_idx]}, grouped by {INPUT_SHORT[group_param_idx]} '
                     f'({scale_name} Scale)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=12, loc='best')
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save_fig(fig, f'FigS_scatter_{scale_name}_{label.replace(" ", "_").replace(".", "")}')

        # --- Part (b): Discrete heatmap ---
        # Choose two parameters for the grid
        row_param_idx = 0  # Salinity (rows)
        col_param_idx = 2  # Power (columns)

        row_levels = param_levels[row_param_idx]
        col_levels = param_levels[col_param_idx]

        if len(row_levels) > 5:
            row_levels = np.quantile(df[INPUT_NAMES_RAW[row_param_idx]], [0.25, 0.75])
        if len(col_levels) > 5:
            col_levels = np.quantile(df[INPUT_NAMES_RAW[col_param_idx]], [0.25, 0.5, 0.75])

        # Build prediction grid
        median_vals = np.median(X_raw, axis=0)
        n_rows = len(row_levels)
        n_cols = len(col_levels)
        Z = np.zeros((n_rows, n_cols))

        for ri, rv in enumerate(row_levels):
            for ci, cv in enumerate(col_levels):
                point = median_vals.copy()
                point[row_param_idx] = rv
                point[col_param_idx] = cv
                Z[ri, ci] = predict_at_points(model, scaler, indices,
                                              point.reshape(1, -1))[0]

        fig, ax = plt.subplots(figsize=(max(6, n_cols * 2), max(4, n_rows * 2)))

        im = ax.imshow(Z, cmap='RdBu_r', aspect='auto', interpolation='nearest')
        cbar = plt.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label(f'{label} ({unit})', fontsize=13, fontweight='bold')

        # Annotate cells with values
        for ri in range(n_rows):
            for ci in range(n_cols):
                val = Z[ri, ci]
                text_color = 'white' if abs(val - Z.mean()) > Z.std() * 0.5 else 'black'
                ax.text(ci, ri, f'{val:.2f}', ha='center', va='center',
                        fontsize=14, fontweight='bold', color=text_color)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([f'{v:.2f}' for v in col_levels], fontsize=12)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([f'{v:.2f}' for v in row_levels], fontsize=12)
        ax.set_xlabel(f'{INPUT_NAMES_RAW[col_param_idx]}', fontsize=15, fontweight='bold')
        ax.set_ylabel(f'{INPUT_NAMES_RAW[row_param_idx]}', fontsize=15, fontweight='bold')
        ax.set_title(f'Heatmap of {label} for {INPUT_SHORT[row_param_idx]} and '
                     f'{INPUT_SHORT[col_param_idx]} ({scale_name} Scale)',
                     fontsize=14, fontweight='bold')
        fig.tight_layout()
        save_fig(fig, f'FigS_heatmap_{scale_name}_{label.replace(" ", "_").replace(".", "")}_{INPUT_SHORT[row_param_idx]}v{INPUT_SHORT[col_param_idx]}')

        # Second heatmap: Velocity vs Membrane Length
        row_param_idx2 = 1  # Velocity
        col_param_idx2 = 3  # Membrane Length

        row_levels2 = param_levels[row_param_idx2]
        col_levels2 = param_levels[col_param_idx2]
        if len(row_levels2) > 5:
            row_levels2 = np.quantile(df[INPUT_NAMES_RAW[row_param_idx2]], [0.25, 0.75])
        if len(col_levels2) > 5:
            col_levels2 = np.quantile(df[INPUT_NAMES_RAW[col_param_idx2]], [0.25, 0.5, 0.75])

        n_rows2 = len(row_levels2)
        n_cols2 = len(col_levels2)
        Z2 = np.zeros((n_rows2, n_cols2))

        for ri, rv in enumerate(row_levels2):
            for ci, cv in enumerate(col_levels2):
                point = median_vals.copy()
                point[row_param_idx2] = rv
                point[col_param_idx2] = cv
                Z2[ri, ci] = predict_at_points(model, scaler, indices,
                                               point.reshape(1, -1))[0]

        fig, ax = plt.subplots(figsize=(max(6, n_cols2 * 2), max(4, n_rows2 * 2)))
        im = ax.imshow(Z2, cmap='RdBu_r', aspect='auto', interpolation='nearest')
        cbar = plt.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label(f'{label} ({unit})', fontsize=13, fontweight='bold')

        for ri in range(n_rows2):
            for ci in range(n_cols2):
                val = Z2[ri, ci]
                text_color = 'white' if abs(val - Z2.mean()) > Z2.std() * 0.5 else 'black'
                ax.text(ci, ri, f'{val:.2f}', ha='center', va='center',
                        fontsize=14, fontweight='bold', color=text_color)

        ax.set_xticks(range(n_cols2))
        ax.set_xticklabels([f'{v:.2f}' for v in col_levels2], fontsize=12)
        ax.set_yticks(range(n_rows2))
        ax.set_yticklabels([f'{v:.2f}' for v in row_levels2], fontsize=12)
        ax.set_xlabel(f'{INPUT_NAMES_RAW[col_param_idx2]}', fontsize=15, fontweight='bold')
        ax.set_ylabel(f'{INPUT_NAMES_RAW[row_param_idx2]}', fontsize=15, fontweight='bold')
        ax.set_title(f'Heatmap of {label} for {INPUT_SHORT[row_param_idx2]} and '
                     f'{INPUT_SHORT[col_param_idx2]} ({scale_name} Scale)',
                     fontsize=14, fontweight='bold')
        fig.tight_layout()
        save_fig(fig, f'FigS_heatmap_{scale_name}_{label.replace(" ", "_").replace(".", "")}_{INPUT_SHORT[row_param_idx2]}v{INPUT_SHORT[col_param_idx2]}')


# =============================================================================
# ALSO: Ranking heatmap (Table S3 visual) — useful compact figure
# =============================================================================
print('\n' + '=' * 60)
print('RANKING HEATMAP (Table S3 equivalent)')
print('=' * 60)

# Pre-computed Test R2 values from saved results
LAB_TEST_R2 = {
    'Flux':     [0.833, 0.893, 0.752, 0.949, 0.892, 0.939],
    'HUE':      [0.951, 0.973, 0.982, 0.940, 0.936, 0.599],
    'Recovery': [0.923, 0.904, 0.906, 0.897, 0.916, 0.893],
    'Temp':     [0.933, 0.903, 0.887, 0.972, 0.945, 0.638],
}
LARGE_TEST_R2 = {
    'Flux':     [0.974, 0.988, 0.985, 0.987, 0.968, 0.998],
    'HUE':      [0.935, 0.969, 0.908, 0.968, 0.964, 0.980],
    'Recovery': [0.882, 0.905, 0.894, 0.944, 0.916, 0.948],
    'Temp':     [0.977, 0.987, 0.986, 0.980, 0.992, 0.996],
}
TARGETS_SHORT = ['Flux', 'HUE', 'Recovery', 'Temp']

for scale_name, test_data in [('Lab', LAB_TEST_R2), ('Large', LARGE_TEST_R2)]:
    rank_matrix = np.zeros((len(MODEL_LABELS), len(TARGETS_SHORT)))
    r2_matrix = np.zeros((len(MODEL_LABELS), len(TARGETS_SHORT)))

    for t_idx, target in enumerate(TARGETS_SHORT):
        vals = test_data[target]
        r2_matrix[:, t_idx] = vals
        sorted_idx = np.argsort(vals)[::-1]
        for rank, idx in enumerate(sorted_idx):
            rank_matrix[idx, t_idx] = rank + 1

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(rank_matrix, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=6)

    for i in range(len(MODEL_LABELS)):
        for j in range(len(TARGETS_SHORT)):
            r = int(rank_matrix[i, j])
            v = r2_matrix[i, j]
            ax.text(j, i, f'#{r}\n({v:.3f})', ha='center', va='center',
                    fontsize=12, fontweight='bold',
                    color='white' if r >= 4 else 'black')

    ax.set_xticks(range(len(TARGETS_SHORT)))
    ax.set_xticklabels(TARGETS_SHORT, fontsize=14, fontweight='bold')
    ax.set_yticks(range(len(MODEL_LABELS)))
    ax.set_yticklabels(MODEL_LABELS, fontsize=14, fontweight='bold')
    ax.set_title(f'Model Ranking \u2014 Test R\u00b2 ({scale_name} Scale)',
                 fontsize=16, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('Rank (1=best, 6=worst)', fontsize=12)
    fig.tight_layout()
    save_fig(fig, f'TableS3_Ranking_{scale_name}')


print(f'\n{"="*60}')
print('DONE')
print(f'{"="*60}')

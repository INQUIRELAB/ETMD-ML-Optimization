"""
Section 3.4: General trends - v4
Fixed values:
  Lab:   S=90 g/L, V=0.01 m/s, P=40 kW/m2, L=4 cm
  Large: S=110 g/L, V=0.02 m/s, P=40 kW/m2, L=100 cm

Bottom (floor) of 3D plots is light gray for visual separation.
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LightSource
import warnings
warnings.filterwarnings('ignore')

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 18
rcParams['axes.titlesize'] = 22
rcParams['axes.labelsize'] = 18
rcParams['xtick.labelsize'] = 15
rcParams['ytick.labelsize'] = 15
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'
rcParams['svg.fonttype'] = 'none'
rcParams['figure.facecolor'] = 'white'
rcParams['axes.facecolor'] = 'white'
rcParams['savefig.facecolor'] = 'white'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'Figures')
os.makedirs(FIG_DIR, exist_ok=True)
PROJECT_ROOT = os.path.dirname(OUT_DIR)

TARGETS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
TARGET_UNITS = ['kg/m\u00b2\u00b7h', '%', '%', '\u00b0C']
TARGET_SHORT = ['Flux', 'HUE', 'Recovery', 'Temp']

INPUT_NAMES = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
INPUT_SHORT = ['S', 'V', 'P', 'L']
INPUT_UNITS = ['g/L', 'm/s', 'kW/m\u00b2', 'cm']

PAIRS = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
PAIR_SHORT = ['SxV', 'SxP', 'SxL', 'VxP', 'VxL', 'PxL']

FIXED_LAB = {
    'Salinity': 90.0,
    'Velocity': 0.01,
    'Power': 40.0,
    'Membrane Length': 4.0,
}
FIXED_LARGE = {
    'Salinity': 110.0,
    'Velocity': 0.02,
    'Power': 40.0,
    'Membrane Length': 100.0,
}

N_GRID = 150
SMOOTH_SIGMA = 2.5


def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f'{name}.png'), dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(os.path.join(FIG_DIR, f'{name}.svg'), format='svg', bbox_inches='tight',
                facecolor='white', edgecolor='none')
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


def predict_surface(model, scaler, indices, fixed_vals, pair, x_range, y_range, n_grid=150):
    i, j = pair
    xi = np.linspace(x_range[0], x_range[1], n_grid)
    xj = np.linspace(y_range[0], y_range[1], n_grid)
    Xi, Xj = np.meshgrid(xi, xj)

    n_points = n_grid * n_grid
    X_grid = np.tile(fixed_vals, (n_points, 1))
    X_grid[:, i] = Xi.ravel()
    X_grid[:, j] = Xj.ravel()

    X_38 = build_38_features(X_grid)
    X_sel = X_38[:, indices]
    X_sc = scaler.transform(X_sel)
    Z = model.predict(X_sc).reshape(n_grid, n_grid)
    Z = gaussian_filter(Z, sigma=SMOOTH_SIGMA)
    return Xi, Xj, Z


def plot_3d_surface(Xi, Xj, Z, xlabel, ylabel, zlabel, title, fixed_text, cmap='inferno'):
    fig = plt.figure(figsize=(9, 7.5), facecolor='white')
    ax = fig.add_subplot(111, projection='3d', facecolor='white')

    # Bottom pane (Z-floor) is light gray, side panes white
    ax.xaxis.pane.fill = True
    ax.yaxis.pane.fill = True
    ax.zaxis.pane.fill = True
    ax.xaxis.pane.set_facecolor('#E8E8E8')  # bottom plane - light gray
    ax.yaxis.pane.set_facecolor('white')
    ax.zaxis.pane.set_facecolor('white')
    ax.xaxis.pane.set_edgecolor('#BBBBBB')
    ax.yaxis.pane.set_edgecolor('#CCCCCC')
    ax.zaxis.pane.set_edgecolor('#CCCCCC')
    ax.grid(True, alpha=0.25, linewidth=0.4, color='#AAAAAA')

    surf = ax.plot_surface(Xi, Xj, Z, cmap=cmap, edgecolor='none', alpha=0.95,
                           antialiased=True, rcount=200, ccount=200,
                           shade=True, lightsource=LightSource(azdeg=315, altdeg=45))

    ax.set_xlabel(xlabel, fontsize=18, fontweight='bold', labelpad=14)
    ax.set_ylabel(ylabel, fontsize=18, fontweight='bold', labelpad=14)
    ax.set_zlabel(zlabel, fontsize=18, fontweight='bold', labelpad=12)

    ax.tick_params(axis='x', labelsize=14, pad=5)
    ax.tick_params(axis='y', labelsize=14, pad=5)
    ax.tick_params(axis='z', labelsize=14, pad=5)

    cbar = fig.colorbar(surf, ax=ax, shrink=0.62, pad=0.09, aspect=18)
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label(zlabel, fontsize=16, fontweight='bold')

    ax.text2D(0.02, 0.96, fixed_text, transform=ax.transAxes,
              fontsize=14, verticalalignment='top', fontfamily='serif',
              bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                       edgecolor='#888888', alpha=0.92, linewidth=0.8))

    ax.view_init(elev=28, azim=225)
    fig.tight_layout()
    return fig


EXCEL_FILE = os.path.join(PROJECT_ROOT, 'data', 'ETMD_CFD_Dataset.xlsx')

for scale_name, base_dir, sheet_name, fixed_dict in [
    ('Lab', os.path.join(PROJECT_ROOT, 'lab_scale'), 'Lab Scale', FIXED_LAB),
    ('Large', os.path.join(PROJECT_ROOT, 'large_scale'), 'Large Scale ', FIXED_LARGE),
]:
    print(f'\n{"="*60}')
    print(f'  {scale_name.upper()} SCALE')
    print(f'{"="*60}')

    try:
        df = pd.read_excel(EXCEL_FILE, sheet_name=sheet_name, skiprows=[1])
    except:
        df = pd.read_excel(EXCEL_FILE, sheet_name=sheet_name.strip(), skiprows=[1])
    df.columns = df.columns.str.strip()

    col_map = {}
    found = set()
    for c in df.columns:
        cl = c.lower()
        if 'salinity' in cl and 'Salinity' not in found:
            col_map[c] = 'Salinity'; found.add('Salinity')
        elif 'velocity' in cl and 'Velocity' not in found:
            col_map[c] = 'Velocity'; found.add('Velocity')
        elif 'power' in cl and 'Power' not in found:
            col_map[c] = 'Power'; found.add('Power')
        elif 'membrane length' in cl and 'Membrane Length' not in found:
            col_map[c] = 'Membrane Length'; found.add('Membrane Length')
    df = df.rename(columns=col_map)
    for inp in INPUT_NAMES:
        df[inp] = pd.to_numeric(df[inp], errors='coerce')
    df = df.dropna(subset=INPUT_NAMES)

    ranges = {}
    for i, inp in enumerate(INPUT_NAMES):
        vals = df[inp].values
        ranges[i] = (vals.min(), vals.max())

    fixed_arr = np.array([fixed_dict[inp] for inp in INPUT_NAMES])
    print(f'  Fixed: S={fixed_arr[0]} g/L, V={fixed_arr[1]} m/s, P={fixed_arr[2]} kW/m\u00b2, L={fixed_arr[3]} cm')

    for t_idx, (target, unit, ts) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_SHORT)):
        print(f'\n  --- {ts} ---')
        model, scaler, indices = load_model(base_dir, target)

        for p_idx, ((pi, pj), ps) in enumerate(zip(PAIRS, PAIR_SHORT)):
            fixed_params = []
            for k in range(4):
                if k != pi and k != pj:
                    if INPUT_NAMES[k] == 'Velocity':
                        fixed_params.append(f'{INPUT_SHORT[k]} = {fixed_arr[k]:.2f} {INPUT_UNITS[k]}')
                    elif INPUT_NAMES[k] == 'Salinity':
                        fixed_params.append(f'{INPUT_SHORT[k]} = {fixed_arr[k]:.0f} {INPUT_UNITS[k]}')
                    else:
                        fixed_params.append(f'{INPUT_SHORT[k]} = {fixed_arr[k]:.0f} {INPUT_UNITS[k]}')
            fixed_text = '\n'.join(fixed_params)

            Xi, Xj, Z = predict_surface(model, scaler, indices, fixed_arr,
                                        (pi, pj), ranges[pi], ranges[pj], n_grid=N_GRID)

            xlabel = f'{INPUT_NAMES[pi]} ({INPUT_UNITS[pi]})'
            ylabel = f'{INPUT_NAMES[pj]} ({INPUT_UNITS[pj]})'
            zlabel = f'{ts} ({unit})'
            fig = plot_3d_surface(Xi, Xj, Z, xlabel, ylabel, zlabel, ts, fixed_text)
            save_fig(fig, f'Fig5_{scale_name}_{ts}_{ps}')

# Combined panels
print(f'\n{"="*60}')
print('COMBINED PANELS')
print(f'{"="*60}')

for scale_name, base_dir, sheet_name, fixed_dict in [
    ('Lab', os.path.join(PROJECT_ROOT, 'lab_scale'), 'Lab Scale', FIXED_LAB),
    ('Large', os.path.join(PROJECT_ROOT, 'large_scale'), 'Large Scale ', FIXED_LARGE),
]:
    print(f'\n  {scale_name} Scale...')
    try:
        df = pd.read_excel(EXCEL_FILE, sheet_name=sheet_name, skiprows=[1])
    except:
        df = pd.read_excel(EXCEL_FILE, sheet_name=sheet_name.strip(), skiprows=[1])
    df.columns = df.columns.str.strip()
    col_map = {}
    found = set()
    for c in df.columns:
        cl = c.lower()
        if 'salinity' in cl and 'Salinity' not in found:
            col_map[c] = 'Salinity'; found.add('Salinity')
        elif 'velocity' in cl and 'Velocity' not in found:
            col_map[c] = 'Velocity'; found.add('Velocity')
        elif 'power' in cl and 'Power' not in found:
            col_map[c] = 'Power'; found.add('Power')
        elif 'membrane length' in cl and 'Membrane Length' not in found:
            col_map[c] = 'Membrane Length'; found.add('Membrane Length')
    df = df.rename(columns=col_map)
    for inp in INPUT_NAMES:
        df[inp] = pd.to_numeric(df[inp], errors='coerce')
    df = df.dropna(subset=INPUT_NAMES)
    ranges = {}
    for i, inp in enumerate(INPUT_NAMES):
        vals = df[inp].values
        ranges[i] = (vals.min(), vals.max())
    fixed_arr = np.array([fixed_dict[inp] for inp in INPUT_NAMES])

    # Main: 4 pairs
    fig = plt.figure(figsize=(28, 30), facecolor='white')
    subplot_idx = 1
    row_labels = ['(a)', '(b)', '(c)', '(d)']
    for p_idx, ((pi, pj), ps) in enumerate(zip(PAIRS[:4], PAIR_SHORT[:4])):
        for t_idx, (target, unit, ts) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_SHORT)):
            model, scaler, indices = load_model(base_dir, target)
            Xi, Xj, Z = predict_surface(model, scaler, indices, fixed_arr,
                                        (pi, pj), ranges[pi], ranges[pj], n_grid=80)
            ax = fig.add_subplot(4, 4, subplot_idx, projection='3d', facecolor='white')
            ax.xaxis.pane.set_facecolor('#E8E8E8')
            ax.yaxis.pane.set_facecolor('white')
            ax.zaxis.pane.set_facecolor('white')
            ax.xaxis.pane.set_edgecolor('#BBBBBB')
            ax.yaxis.pane.set_edgecolor('#CCCCCC')
            ax.zaxis.pane.set_edgecolor('#CCCCCC')
            ax.grid(True, alpha=0.2, linewidth=0.3)
            surf = ax.plot_surface(Xi, Xj, Z, cmap='inferno', edgecolor='none',
                                   alpha=0.95, rcount=150, ccount=150, shade=True,
                                   lightsource=LightSource(azdeg=315, altdeg=45))
            ax.set_xlabel(f'{INPUT_SHORT[pi]} ({INPUT_UNITS[pi]})', fontsize=13, labelpad=8)
            ax.set_ylabel(f'{INPUT_SHORT[pj]} ({INPUT_UNITS[pj]})', fontsize=13, labelpad=8)
            ax.set_zlabel(f'{ts}', fontsize=13, labelpad=5)
            ax.tick_params(labelsize=10)
            if t_idx == 0:
                ax.set_title(f'{row_labels[p_idx]}  {ts}', fontsize=15, fontweight='bold')
            else:
                ax.set_title(f'{ts}', fontsize=15, fontweight='bold')
            fixed_params = []
            for k in range(4):
                if k != pi and k != pj:
                    if INPUT_NAMES[k] == 'Velocity':
                        fixed_params.append(f'{INPUT_SHORT[k]}={fixed_arr[k]:.2f}')
                    else:
                        fixed_params.append(f'{INPUT_SHORT[k]}={fixed_arr[k]:.0f}')
            ax.text2D(0.02, 0.94, ', '.join(fixed_params), transform=ax.transAxes,
                      fontsize=10, bbox=dict(facecolor='white', alpha=0.88, pad=2,
                                           edgecolor='#999999', linewidth=0.5))
            ax.view_init(elev=28, azim=225)
            subplot_idx += 1
    fig.suptitle(f'Surface Contour Plots \u2014 {scale_name} Scale (CatBoost Surrogate)',
                 fontsize=20, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, f'Fig5_Combined_{scale_name}_main')

    # Supplementary: 2 pairs
    fig = plt.figure(figsize=(28, 16), facecolor='white')
    subplot_idx = 1
    row_labels_s = ['(e)', '(f)']
    for p_idx, ((pi, pj), ps) in enumerate(zip(PAIRS[4:], PAIR_SHORT[4:])):
        for t_idx, (target, unit, ts) in enumerate(zip(TARGETS, TARGET_UNITS, TARGET_SHORT)):
            model, scaler, indices = load_model(base_dir, target)
            Xi, Xj, Z = predict_surface(model, scaler, indices, fixed_arr,
                                        (pi, pj), ranges[pi], ranges[pj], n_grid=80)
            ax = fig.add_subplot(2, 4, subplot_idx, projection='3d', facecolor='white')
            ax.xaxis.pane.set_facecolor('#E8E8E8')
            ax.yaxis.pane.set_facecolor('white')
            ax.zaxis.pane.set_facecolor('white')
            ax.xaxis.pane.set_edgecolor('#BBBBBB')
            ax.yaxis.pane.set_edgecolor('#CCCCCC')
            ax.zaxis.pane.set_edgecolor('#CCCCCC')
            ax.grid(True, alpha=0.2, linewidth=0.3)
            surf = ax.plot_surface(Xi, Xj, Z, cmap='inferno', edgecolor='none',
                                   alpha=0.95, rcount=150, ccount=150, shade=True,
                                   lightsource=LightSource(azdeg=315, altdeg=45))
            ax.set_xlabel(f'{INPUT_SHORT[pi]} ({INPUT_UNITS[pi]})', fontsize=13, labelpad=8)
            ax.set_ylabel(f'{INPUT_SHORT[pj]} ({INPUT_UNITS[pj]})', fontsize=13, labelpad=8)
            ax.set_zlabel(f'{ts}', fontsize=13, labelpad=5)
            ax.tick_params(labelsize=10)
            if t_idx == 0:
                ax.set_title(f'{row_labels_s[p_idx]}  {ts}', fontsize=15, fontweight='bold')
            else:
                ax.set_title(f'{ts}', fontsize=15, fontweight='bold')
            fixed_params = []
            for k in range(4):
                if k != pi and k != pj:
                    if INPUT_NAMES[k] == 'Velocity':
                        fixed_params.append(f'{INPUT_SHORT[k]}={fixed_arr[k]:.2f}')
                    else:
                        fixed_params.append(f'{INPUT_SHORT[k]}={fixed_arr[k]:.0f}')
            ax.text2D(0.02, 0.94, ', '.join(fixed_params), transform=ax.transAxes,
                      fontsize=10, bbox=dict(facecolor='white', alpha=0.88, pad=2,
                                           edgecolor='#999999', linewidth=0.5))
            ax.view_init(elev=28, azim=225)
            subplot_idx += 1
    fig.suptitle(f'Surface Contour Plots (Supplementary) \u2014 {scale_name} Scale',
                 fontsize=20, fontweight='bold', y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, f'FigS10_Combined_{scale_name}_supp')

print(f'\n{"="*60}')
print('DONE - v4')
print(f'  Lab:   S=90 g/L, V=0.01 m/s, P=40 kW/m\u00b2, L=4 cm')
print(f'  Large: S=110 g/L, V=0.02 m/s, P=40 kW/m\u00b2, L=100 cm')
print(f'{"="*60}')

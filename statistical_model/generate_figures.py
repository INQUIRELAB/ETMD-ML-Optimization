"""
Publication-Quality Figures for Statistical Model (14-term Polynomial Regression)
Equivalent to Fig. 3 in Nassar et al. (2025) - Predicted vs Experimental plots

All figures: Times New Roman, large fonts, PNG (300 DPI) + SVG (editable text)
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.api as sm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# === STYLE (same as Prediction_Results_Publication) ===
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 14
rcParams['axes.titlesize'] = 16
rcParams['axes.labelsize'] = 14
rcParams['xtick.labelsize'] = 12
rcParams['ytick.labelsize'] = 12
rcParams['legend.fontsize'] = 11
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'
rcParams['axes.linewidth'] = 1.2
rcParams['xtick.major.width'] = 1.0
rcParams['ytick.major.width'] = 1.0
rcParams['lines.linewidth'] = 1.5
rcParams['svg.fonttype'] = 'none'  # Keep text editable in SVG

# === PATHS ===
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'Figures')
os.makedirs(FIG_DIR, exist_ok=True)

PROJECT_ROOT = os.path.dirname(OUT_DIR)
EXCEL_FILE = os.path.join(PROJECT_ROOT, 'data', 'ETMD_CFD_Dataset.xlsx')

INPUTS = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
INPUT_CODES = ['S', 'V', 'P', 'L']
TARGETS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
TARGET_SHORT = ['Flux', 'HUE', 'Recovery', 'Temp']
TARGET_UNITS = ['kg/m²·h', '%', '%', '°C']


def save_fig(fig, name):
    png_path = os.path.join(FIG_DIR, f'{name}.png')
    svg_path = os.path.join(FIG_DIR, f'{name}.svg')
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] {name}.png + .svg')


def load_data(sheet_name):
    df = pd.read_excel(EXCEL_FILE, sheet_name=sheet_name, skiprows=[1])
    df.columns = df.columns.str.strip()
    df = df.dropna(axis=1, how='all')
    df = df[[c for c in df.columns if 'Unnamed' not in c]]
    if 'Velocity' not in df.columns:
        for col in df.columns:
            if 'Velocity' in col or 'velocity' in col:
                df = df.rename(columns={col: 'Velocity'})
                break
    needed = INPUTS + TARGETS
    df = df[needed].dropna()
    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    return df


def fit_polynomial_model(df, random_state):
    """Fit 2nd-order polynomial and return predictions + stats."""
    X = df[INPUTS].values
    n = len(X)

    X_train, X_test, idx_train, idx_test = train_test_split(
        X, np.arange(n), test_size=0.15, random_state=random_state, shuffle=True
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_sc)
    X_test_poly = poly.transform(X_test_sc)

    X_full_sc = scaler.transform(X)
    X_full_poly = poly.transform(X_full_sc)

    feature_names = poly.get_feature_names_out(INPUT_CODES)

    results = {}
    for target in TARGETS:
        y = df[target].values
        y_train = y[idx_train]
        y_test = y[idx_test]

        lr = LinearRegression()
        lr.fit(X_train_poly, y_train)
        y_train_pred = lr.predict(X_train_poly)
        y_test_pred = lr.predict(X_test_poly)

        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        # Full model ANOVA
        X_sm = sm.add_constant(X_full_poly)
        ols = sm.OLS(y, X_sm).fit()
        coefs = ols.params[1:]
        pvalues = ols.pvalues[1:]
        fvalues = ols.tvalues[1:] ** 2

        results[target] = {
            'y_train': y_train,
            'y_train_pred': y_train_pred,
            'y_test': y_test,
            'y_test_pred': y_test_pred,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'coefs': coefs,
            'pvalues': pvalues,
            'fvalues': fvalues,
            'feature_names': feature_names,
            'full_r2': ols.rsquared,
            'adj_r2': ols.rsquared_adj,
        }

    return results


# === LOAD DATA AND FIT ===
print('Loading and fitting models...')
df_lab = load_data('Lab Scale')
df_large = load_data('Large Scale ')

lab_results = fit_polynomial_model(df_lab, random_state=100)
large_results = fit_polynomial_model(df_large, random_state=42)
print('  Models fitted.\n')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: PARITY PLOTS — LAB SCALE (like Fig. 3 in reference paper)
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 1: Parity plots — Lab Scale (2x2)')

fig, axes = plt.subplots(2, 2, figsize=(12, 12))
axes = axes.flatten()

for i, (target, ts, unit) in enumerate(zip(TARGETS, TARGET_SHORT, TARGET_UNITS)):
    ax = axes[i]
    r = lab_results[target]

    ax.scatter(r['y_train'], r['y_train_pred'], c='#1565C0', s=50, alpha=0.75,
               edgecolors='#0D47A1', linewidth=0.5, marker='o',
               label=f'Training, R²={r["train_r2"]:.3f}', zorder=3)
    ax.scatter(r['y_test'], r['y_test_pred'], c='#FF6F00', s=70, alpha=0.9,
               edgecolors='#E65100', linewidth=0.6, marker='D',
               label=f'Testing, R²={r["test_r2"]:.3f}', zorder=4)

    all_vals = np.concatenate([r['y_train'], r['y_test'], r['y_train_pred'], r['y_test_pred']])
    vmin, vmax = all_vals.min(), all_vals.max()
    margin = (vmax - vmin) * 0.05
    ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin],
            'k-', linewidth=1.5, alpha=0.8, zorder=2)

    ax.set_xlim(vmin - margin, vmax + margin)
    ax.set_ylim(vmin - margin, vmax + margin)
    ax.set_xlabel(f'Experimental {ts} ({unit})', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'Predicted {ts} ({unit})', fontsize=13, fontweight='bold')
    ax.set_title(f'({chr(97+i)}) {ts}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
    ax.grid(alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

fig.suptitle('Predicted vs Experimental — Statistical Model (Lab Scale)',
             fontsize=16, fontweight='bold', y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
save_fig(fig, 'StatFig1_Parity_LabScale')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: PARITY PLOTS — LARGE SCALE
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 2: Parity plots — Large Scale (2x2)')

fig, axes = plt.subplots(2, 2, figsize=(12, 12))
axes = axes.flatten()

for i, (target, ts, unit) in enumerate(zip(TARGETS, TARGET_SHORT, TARGET_UNITS)):
    ax = axes[i]
    r = large_results[target]

    ax.scatter(r['y_train'], r['y_train_pred'], c='#1565C0', s=50, alpha=0.75,
               edgecolors='#0D47A1', linewidth=0.5, marker='o',
               label=f'Training, R²={r["train_r2"]:.3f}', zorder=3)
    ax.scatter(r['y_test'], r['y_test_pred'], c='#FF6F00', s=70, alpha=0.9,
               edgecolors='#E65100', linewidth=0.6, marker='D',
               label=f'Testing, R²={r["test_r2"]:.3f}', zorder=4)

    all_vals = np.concatenate([r['y_train'], r['y_test'], r['y_train_pred'], r['y_test_pred']])
    vmin, vmax = all_vals.min(), all_vals.max()
    margin = (vmax - vmin) * 0.05
    ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin],
            'k-', linewidth=1.5, alpha=0.8, zorder=2)

    ax.set_xlim(vmin - margin, vmax + margin)
    ax.set_ylim(vmin - margin, vmax + margin)
    ax.set_xlabel(f'Experimental {ts} ({unit})', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'Predicted {ts} ({unit})', fontsize=13, fontweight='bold')
    ax.set_title(f'({chr(97+i)}) {ts}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper left', framealpha=0.9)
    ax.grid(alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

fig.suptitle('Predicted vs Experimental — Statistical Model (Large Scale)',
             fontsize=16, fontweight='bold', y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
save_fig(fig, 'StatFig2_Parity_LargeScale')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURES 3-6: INDIVIDUAL PARITY PLOTS (separate, for combining manually)
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Figs 3-10: Individual parity plots')

for scale_name, results, rs_label in [('Lab', lab_results, 'Lab Scale'), ('Large', large_results, 'Large Scale')]:
    for i, (target, ts, unit) in enumerate(zip(TARGETS, TARGET_SHORT, TARGET_UNITS)):
        fig, ax = plt.subplots(figsize=(7, 7))
        r = results[target]

        ax.scatter(r['y_train'], r['y_train_pred'], c='#1565C0', s=60, alpha=0.75,
                   edgecolors='#0D47A1', linewidth=0.5, marker='o',
                   label=f'Training, R²={r["train_r2"]:.3f}', zorder=3)
        ax.scatter(r['y_test'], r['y_test_pred'], c='#FF6F00', s=70, alpha=0.9,
                   edgecolors='#E65100', linewidth=0.6, marker='D',
                   label=f'Testing, R²={r["test_r2"]:.3f}', zorder=4)

        all_vals = np.concatenate([r['y_train'], r['y_test'], r['y_train_pred'], r['y_test_pred']])
        vmin, vmax = all_vals.min(), all_vals.max()
        margin = (vmax - vmin) * 0.05
        ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin],
                'k-', linewidth=1.5, alpha=0.8, zorder=2)

        ax.set_xlim(vmin - margin, vmax + margin)
        ax.set_ylim(vmin - margin, vmax + margin)
        ax.set_xlabel(f'Experimental {ts} ({unit})', fontsize=14, fontweight='bold')
        ax.set_ylabel(f'Predicted {ts} ({unit})', fontsize=14, fontweight='bold')
        ax.set_title(f'{ts} — {rs_label}', fontsize=15, fontweight='bold')
        ax.legend(fontsize=12, loc='upper left', framealpha=0.9)
        ax.grid(alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
        fig.tight_layout()
        save_fig(fig, f'StatFig_Parity_{scale_name}_{ts}')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 11: ANOVA SIGNIFICANCE HEATMAP — LAB SCALE
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 11: ANOVA Significance Heatmap — Lab Scale')

# Get coded feature names
poly_temp = PolynomialFeatures(degree=2, include_bias=False)
poly_temp.fit(np.zeros((1, 4)))
raw_names = poly_temp.get_feature_names_out(INPUT_CODES)
coded_names = []
for name in raw_names:
    name = name.strip()
    if ' ' in name:
        parts = name.split()
        coded_names.append('×'.join(parts))
    else:
        coded_names.append(name.replace('^', '²').replace('2', '²') if '^' in name else name)

# Fix: manually create clean names
clean_names = ['S', 'V', 'P', 'L', 'S²', 'V²', 'P²', 'L²',
               'S×V', 'S×P', 'S×L', 'V×P', 'V×L', 'P×L']

fig, ax = plt.subplots(figsize=(8, 8))

# Build matrix of -log10(p-value) for Lab Scale
pval_matrix = np.zeros((14, 4))
for j, target in enumerate(TARGETS):
    for i in range(14):
        pv = lab_results[target]['pvalues'][i]
        pval_matrix[i, j] = -np.log10(max(pv, 1e-100))

im = ax.imshow(pval_matrix, cmap='YlOrRd', aspect='auto', interpolation='nearest')

ax.set_xticks(range(4))
ax.set_xticklabels(TARGET_SHORT, fontsize=13, fontweight='bold')
ax.set_yticks(range(14))
ax.set_yticklabels(clean_names, fontsize=12)
ax.set_title('ANOVA Significance (−log₁₀ P-value) — Lab Scale', fontsize=15, fontweight='bold')

# Add significance level lines
ax.axvline(x=-0.5, color='black', linewidth=0.5)
ax.axvline(x=3.5, color='black', linewidth=0.5)

# Annotate with significance stars
for i in range(14):
    for j in range(4):
        pv = lab_results[TARGETS[j]]['pvalues'][i]
        if pv < 0.001:
            txt = '***'
        elif pv < 0.01:
            txt = '**'
        elif pv < 0.05:
            txt = '*'
        else:
            txt = ''
        color = 'white' if pval_matrix[i, j] > 10 else 'black'
        ax.text(j, i, txt, ha='center', va='center', fontsize=11, fontweight='bold', color=color)

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('−log₁₀(P-value)', fontsize=12, fontweight='bold')
# Mark significance threshold
threshold_line = -np.log10(0.05)
cbar.ax.axhline(y=threshold_line, color='blue', linewidth=2, linestyle='--')
cbar.ax.text(0.5, threshold_line, ' P=0.05', fontsize=9, color='blue',
             transform=cbar.ax.get_yaxis_transform(), va='bottom')

fig.tight_layout()
save_fig(fig, 'StatFig11_ANOVA_Heatmap_Lab')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 12: ANOVA SIGNIFICANCE HEATMAP — LARGE SCALE
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 12: ANOVA Significance Heatmap — Large Scale')

fig, ax = plt.subplots(figsize=(8, 8))

pval_matrix_large = np.zeros((14, 4))
for j, target in enumerate(TARGETS):
    for i in range(14):
        pv = large_results[target]['pvalues'][i]
        pval_matrix_large[i, j] = -np.log10(max(pv, 1e-100))

im = ax.imshow(pval_matrix_large, cmap='YlOrRd', aspect='auto', interpolation='nearest')

ax.set_xticks(range(4))
ax.set_xticklabels(TARGET_SHORT, fontsize=13, fontweight='bold')
ax.set_yticks(range(14))
ax.set_yticklabels(clean_names, fontsize=12)
ax.set_title('ANOVA Significance (−log₁₀ P-value) — Large Scale', fontsize=15, fontweight='bold')

for i in range(14):
    for j in range(4):
        pv = large_results[TARGETS[j]]['pvalues'][i]
        if pv < 0.001:
            txt = '***'
        elif pv < 0.01:
            txt = '**'
        elif pv < 0.05:
            txt = '*'
        else:
            txt = ''
        color = 'white' if pval_matrix_large[i, j] > 10 else 'black'
        ax.text(j, i, txt, ha='center', va='center', fontsize=11, fontweight='bold', color=color)

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('−log₁₀(P-value)', fontsize=12, fontweight='bold')
threshold_line = -np.log10(0.05)
cbar.ax.axhline(y=threshold_line, color='blue', linewidth=2, linestyle='--')
cbar.ax.text(0.5, threshold_line, ' P=0.05', fontsize=9, color='blue',
             transform=cbar.ax.get_yaxis_transform(), va='bottom')

fig.tight_layout()
save_fig(fig, 'StatFig12_ANOVA_Heatmap_Large')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 13: F-VALUE BAR CHART (Top terms, Lab Scale)
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 13: F-value bar charts — Lab Scale')

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

colors_bar = ['#1976D2', '#D32F2F', '#388E3C', '#F57C00', '#7B1FA2',
              '#00838F', '#C62828', '#2E7D32', '#E65100', '#4527A0',
              '#006064', '#BF360C', '#1B5E20', '#FF6F00']

for i, (target, ts) in enumerate(zip(TARGETS, TARGET_SHORT)):
    ax = axes[i]
    r = lab_results[target]
    fvals = r['fvalues']
    pvals = r['pvalues']

    sorted_idx = np.argsort(fvals)[::-1][:10]
    top_names = [clean_names[k] for k in sorted_idx]
    top_fvals = [fvals[k] for k in sorted_idx]
    top_pvals = [pvals[k] for k in sorted_idx]

    bar_colors = ['#1976D2' if pv < 0.05 else '#BDBDBD' for pv in top_pvals]
    bars = ax.barh(range(len(top_names)), top_fvals, color=bar_colors,
                   edgecolor='black', linewidth=0.6)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel('F-value', fontsize=13, fontweight='bold')
    ax.set_title(f'{ts}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    for k, (bar, pv) in enumerate(zip(bars, top_pvals)):
        sig = '***' if pv < 0.001 else '**' if pv < 0.01 else '*' if pv < 0.05 else 'ns'
        ax.text(bar.get_width() + max(top_fvals)*0.01, bar.get_y() + bar.get_height()/2,
                sig, va='center', fontsize=10, fontweight='bold')

fig.suptitle('Top 10 Most Significant Terms (F-value) — Lab Scale',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.96])
save_fig(fig, 'StatFig13_Fvalue_Top10_Lab')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 14: F-VALUE BAR CHART (Top terms, Large Scale)
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 14: F-value bar charts — Large Scale')

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for i, (target, ts) in enumerate(zip(TARGETS, TARGET_SHORT)):
    ax = axes[i]
    r = large_results[target]
    fvals = r['fvalues']
    pvals = r['pvalues']

    sorted_idx = np.argsort(fvals)[::-1][:10]
    top_names = [clean_names[k] for k in sorted_idx]
    top_fvals = [fvals[k] for k in sorted_idx]
    top_pvals = [pvals[k] for k in sorted_idx]

    bar_colors = ['#1976D2' if pv < 0.05 else '#BDBDBD' for pv in top_pvals]
    bars = ax.barh(range(len(top_names)), top_fvals, color=bar_colors,
                   edgecolor='black', linewidth=0.6)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel('F-value', fontsize=13, fontweight='bold')
    ax.set_title(f'{ts}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    for k, (bar, pv) in enumerate(zip(bars, top_pvals)):
        sig = '***' if pv < 0.001 else '**' if pv < 0.01 else '*' if pv < 0.05 else 'ns'
        ax.text(bar.get_width() + max(top_fvals)*0.01, bar.get_y() + bar.get_height()/2,
                sig, va='center', fontsize=10, fontweight='bold')

fig.suptitle('Top 10 Most Significant Terms (F-value) — Large Scale',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.96])
save_fig(fig, 'StatFig14_Fvalue_Top10_Large')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 15: COEFFICIENT MAGNITUDE COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 15: Coefficient magnitude — Lab Scale')

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for i, (target, ts) in enumerate(zip(TARGETS, TARGET_SHORT)):
    ax = axes[i]
    r = lab_results[target]
    coefs = r['coefs']
    pvals = r['pvalues']

    colors_coef = ['#1976D2' if c > 0 else '#D32F2F' for c in coefs]
    alphas = [1.0 if pv < 0.05 else 0.3 for pv in pvals]

    bars = ax.barh(range(14), coefs, color=colors_coef, edgecolor='black', linewidth=0.4)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax.set_yticks(range(14))
    ax.set_yticklabels(clean_names, fontsize=11)
    ax.invert_yaxis()
    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('Standardized Coefficient', fontsize=13, fontweight='bold')
    ax.set_title(f'{ts}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

legend_elements = [mpatches.Patch(facecolor='#1976D2', label='Positive (increases response)'),
                   mpatches.Patch(facecolor='#D32F2F', label='Negative (decreases response)'),
                   mpatches.Patch(facecolor='gray', alpha=0.3, label='Not significant (P>0.05)')]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=12,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle('Regression Coefficients — Lab Scale (Standardized Inputs)',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0.03, 1, 0.96])
save_fig(fig, 'StatFig15_Coefficients_Lab')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 16: COEFFICIENT MAGNITUDE — LARGE SCALE
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 16: Coefficient magnitude — Large Scale')

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for i, (target, ts) in enumerate(zip(TARGETS, TARGET_SHORT)):
    ax = axes[i]
    r = large_results[target]
    coefs = r['coefs']
    pvals = r['pvalues']

    colors_coef = ['#1976D2' if c > 0 else '#D32F2F' for c in coefs]
    alphas = [1.0 if pv < 0.05 else 0.3 for pv in pvals]

    bars = ax.barh(range(14), coefs, color=colors_coef, edgecolor='black', linewidth=0.4)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax.set_yticks(range(14))
    ax.set_yticklabels(clean_names, fontsize=11)
    ax.invert_yaxis()
    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('Standardized Coefficient', fontsize=13, fontweight='bold')
    ax.set_title(f'{ts}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

legend_elements = [mpatches.Patch(facecolor='#1976D2', label='Positive (increases response)'),
                   mpatches.Patch(facecolor='#D32F2F', label='Negative (decreases response)'),
                   mpatches.Patch(facecolor='gray', alpha=0.3, label='Not significant (P>0.05)')]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=12,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle('Regression Coefficients — Large Scale (Standardized Inputs)',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0.03, 1, 0.96])
save_fig(fig, 'StatFig16_Coefficients_Large')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 17: RESIDUAL PLOTS — LAB SCALE
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 17: Residual plots — Lab Scale')

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, (target, ts, unit) in enumerate(zip(TARGETS, TARGET_SHORT, TARGET_UNITS)):
    ax = axes[i]
    r = lab_results[target]

    residuals_train = r['y_train'] - r['y_train_pred']
    residuals_test = r['y_test'] - r['y_test_pred']

    ax.scatter(r['y_train_pred'], residuals_train, c='#1565C0', s=40, alpha=0.7,
               edgecolors='#0D47A1', linewidth=0.3, marker='o', label='Training', zorder=3)
    ax.scatter(r['y_test_pred'], residuals_test, c='#FF6F00', s=55, alpha=0.9,
               edgecolors='#E65100', linewidth=0.3, marker='D', label='Testing', zorder=4)
    ax.axhline(y=0, color='black', linewidth=1.2, linestyle='--', alpha=0.7)

    ax.set_xlabel(f'Predicted {ts} ({unit})', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Residual ({unit})', fontsize=12, fontweight='bold')
    ax.set_title(f'({chr(97+i)}) {ts}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(alpha=0.3)

fig.suptitle('Residual Plots — Statistical Model (Lab Scale)',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.96])
save_fig(fig, 'StatFig17_Residuals_Lab')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 18: RESIDUAL PLOTS — LARGE SCALE
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 18: Residual plots — Large Scale')

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, (target, ts, unit) in enumerate(zip(TARGETS, TARGET_SHORT, TARGET_UNITS)):
    ax = axes[i]
    r = large_results[target]

    residuals_train = r['y_train'] - r['y_train_pred']
    residuals_test = r['y_test'] - r['y_test_pred']

    ax.scatter(r['y_train_pred'], residuals_train, c='#1565C0', s=40, alpha=0.7,
               edgecolors='#0D47A1', linewidth=0.3, marker='o', label='Training', zorder=3)
    ax.scatter(r['y_test_pred'], residuals_test, c='#FF6F00', s=55, alpha=0.9,
               edgecolors='#E65100', linewidth=0.3, marker='D', label='Testing', zorder=4)
    ax.axhline(y=0, color='black', linewidth=1.2, linestyle='--', alpha=0.7)

    ax.set_xlabel(f'Predicted {ts} ({unit})', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Residual ({unit})', fontsize=12, fontweight='bold')
    ax.set_title(f'({chr(97+i)}) {ts}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.grid(alpha=0.3)

fig.suptitle('Residual Plots — Statistical Model (Large Scale)',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.96])
save_fig(fig, 'StatFig18_Residuals_Large')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 19: R² COMPARISON — STATISTICAL MODEL vs ML (Grouped Bar)
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 19: R² Comparison — Statistical Model vs ML')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

best_ml_lab = [0.9495, 0.9816, 0.9231, 0.9719]
best_ml_large = [0.9975, 0.9801, 0.9485, 0.9956]
stat_lab = [lab_results[t]['test_r2'] for t in TARGETS]
stat_large = [large_results[t]['test_r2'] for t in TARGETS]

x = np.arange(4)
width = 0.35

for ax_idx, (scale, stat_vals, ml_vals) in enumerate([
    ('Lab Scale', stat_lab, best_ml_lab),
    ('Large Scale', stat_large, best_ml_large)
]):
    ax = axes[ax_idx]
    bars1 = ax.bar(x - width/2, stat_vals, width, label='Polynomial Regression',
                   color='#FF8F00', edgecolor='black', linewidth=0.8, alpha=0.85)
    bars2 = ax.bar(x + width/2, ml_vals, width, label='Best ML Model',
                   color='#1565C0', edgecolor='black', linewidth=0.8, alpha=0.85)

    ax.set_xlabel('Response Variable', fontsize=13, fontweight='bold')
    ax.set_ylabel('Test R²', fontsize=13, fontweight='bold')
    ax.set_title(f'{scale}', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(TARGET_SHORT, fontsize=12)
    ax.set_ylim(0.5, 1.08)
    ax.axhline(y=0.9, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(axis='y', alpha=0.3)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center',
                    va='bottom', fontsize=9, fontweight='bold')

fig.suptitle('Test R² Comparison: Statistical Model vs Best ML Model',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'StatFig19_R2_Comparison_StatVsML')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 20: COMBINED ANOVA HEATMAP (Lab vs Large side-by-side)
# ═══════════════════════════════════════════════════════════════════════════════
print('[GENERATING] Fig 20: Combined ANOVA Heatmap (Lab vs Large)')

fig, axes = plt.subplots(1, 2, figsize=(14, 8))

for ax_idx, (scale_label, results) in enumerate([('Lab Scale', lab_results), ('Large Scale', large_results)]):
    ax = axes[ax_idx]

    fval_matrix = np.zeros((14, 4))
    for j, target in enumerate(TARGETS):
        for i in range(14):
            fval_matrix[i, j] = np.log10(max(results[target]['fvalues'][i], 0.01))

    im = ax.imshow(fval_matrix, cmap='viridis', aspect='auto', interpolation='nearest')
    ax.set_xticks(range(4))
    ax.set_xticklabels(TARGET_SHORT, fontsize=12, fontweight='bold')
    ax.set_yticks(range(14))
    ax.set_yticklabels(clean_names, fontsize=11)
    ax.set_title(f'{scale_label}', fontsize=14, fontweight='bold')

    for i in range(14):
        for j in range(4):
            pv = results[TARGETS[j]]['pvalues'][i]
            if pv < 0.001:
                txt = '***'
            elif pv < 0.01:
                txt = '**'
            elif pv < 0.05:
                txt = '*'
            else:
                txt = ''
            color = 'white' if fval_matrix[i, j] > 1.5 else 'black'
            ax.text(j, i, txt, ha='center', va='center', fontsize=10,
                    fontweight='bold', color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('log₁₀(F-value)', fontsize=11, fontweight='bold')

fig.suptitle('ANOVA F-value Comparison: Lab Scale vs Large Scale',
             fontsize=16, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, 'StatFig20_ANOVA_Combined_Heatmap')


print(f'\n{"="*60}')
print(f'  ALL FIGURES GENERATED SUCCESSFULLY')
print(f'  Location: {FIG_DIR}')
print(f'{"="*60}')

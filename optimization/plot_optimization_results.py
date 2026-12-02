"""
Generate publication-quality Pareto front figures for the optimization section.
Two panels: Lab Scale and Large Scale, each showing 3 salinity scenarios overlaid.
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 16
rcParams['axes.titlesize'] = 18
rcParams['axes.labelsize'] = 18
rcParams['xtick.labelsize'] = 14
rcParams['ytick.labelsize'] = 14
rcParams['legend.fontsize'] = 13
rcParams['figure.dpi'] = 300
rcParams['savefig.dpi'] = 300
rcParams['savefig.bbox'] = 'tight'
rcParams['svg.fonttype'] = 'none'
rcParams['figure.facecolor'] = 'white'
rcParams['savefig.facecolor'] = 'white'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, 'Figures')
os.makedirs(FIG_DIR, exist_ok=True)

OPT_DIR = os.path.join(OUT_DIR, 'results')

COLORS = {'50': '#2196F3', '110': '#FF9800', '200': '#E91E63'}
MARKERS = {'50': 'o', '110': 's', '200': '^'}


def load_pareto(scale, salinity):
    if scale == 'lab':
        path = os.path.join(OPT_DIR, 'lab_scale', f'Lab_S{salinity}', 'pareto_front.csv')
    else:
        path = os.path.join(OPT_DIR, 'large_scale', f'Large_S{salinity}', 'pareto_front.csv')
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def load_best_compromise(scale, salinity):
    """Extract best compromise from results_summary.txt"""
    if scale == 'lab':
        path = os.path.join(OPT_DIR, 'lab_scale', f'Lab_S{salinity}', 'results_summary.txt')
    else:
        path = os.path.join(OPT_DIR, 'large_scale', f'Large_S{salinity}', 'results_summary.txt')
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    flux, hue = None, None
    for line in lines:
        if 'Predicted Flux' in line:
            flux = float(line.split(':')[1].strip().split()[0])
        if 'Predicted HUE' in line:
            hue = float(line.split(':')[1].strip().split()[0])
    return flux, hue


def load_best_operating_point(scale, salinity):
    """Velocity and power of the best compromise from results_summary.txt"""
    if scale == 'lab':
        path = os.path.join(OPT_DIR, 'lab_scale', f'Lab_S{salinity}', 'results_summary.txt')
    else:
        path = os.path.join(OPT_DIR, 'large_scale', f'Large_S{salinity}', 'results_summary.txt')
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('BEST COMPROMISE'))
    vel, power = None, None
    for line in lines[start:]:
        if line.strip().startswith('Velocity') and vel is None:
            vel = float(line.split(':')[1].strip().split()[0])
        if line.strip().startswith('Power') and power is None:
            power = float(line.split(':')[1].strip().split()[0])
    return vel, power


def load_paper_bar_data():
    """Best-compromise Flux and HUE for the 5 paper scenarios (Optimization_3)."""
    paper_scenarios = [
        ('lab', '50', 'Lab\nS=50'),
        ('lab', '110', 'Lab\nS=110'),
        ('large', '50', 'Large\nS=50'),
        ('large', '110', 'Large\nS=110'),
        ('large', '200', 'Large\nS=200'),
    ]
    labels, flux_vals, hue_vals, colors_bar = [], [], [], []
    for scale, sal, label in paper_scenarios:
        flux, hue = load_best_compromise(scale, sal)
        labels.append(label)
        flux_vals.append(flux)
        hue_vals.append(hue)
        colors_bar.append(COLORS[sal])
    return labels, flux_vals, hue_vals, colors_bar


def plot_pareto_panel(ax, scale, title):
    for sal in ['50', '110', '200']:
        df = load_pareto(scale, sal)
        flux_col = [c for c in df.columns if 'Flux' in c or 'flux' in c][0]
        hue_col = [c for c in df.columns if 'HUE' in c or 'hue' in c][0]

        flux_vals = df[flux_col].values
        hue_vals = df[hue_col].values

        unique_pts = {}
        for f, h in zip(flux_vals, hue_vals):
            key = (round(f, 3), round(h, 3))
            unique_pts[key] = (f, h)
        pts = list(unique_pts.values())
        pts.sort(key=lambda x: x[0])
        flux_u = [p[0] for p in pts]
        hue_u = [p[1] for p in pts]

        ax.scatter(flux_u, hue_u, c=COLORS[sal], marker=MARKERS[sal],
                   s=50, alpha=0.7, edgecolors='black', linewidths=0.3,
                   label=f'S = {sal} g/L', zorder=3)

        best_flux, best_hue = load_best_compromise(scale, sal)
        if best_flux and best_hue:
            ax.scatter(best_flux, best_hue, c=COLORS[sal], marker='*',
                       s=300, edgecolors='black', linewidths=1.0, zorder=5)

    ax.set_xlabel('Permeate Flux (kg m$^{-2}$ h$^{-1}$)', fontsize=18, fontweight='bold')
    ax.set_ylabel('HUE (%)', fontsize=18, fontweight='bold')
    ax.set_title(title, fontsize=20, fontweight='bold', pad=12)
    ax.legend(loc='best', framealpha=0.9, edgecolor='#888888')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)


# Figure 1: Separate panels for Lab and Large Scale
fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor='white')

plot_pareto_panel(axes[0], 'lab', 'Lab Scale')
plot_pareto_panel(axes[1], 'large', 'Large Scale')

fig.tight_layout(w_pad=3)

fname_base = 'Fig_Pareto_Fronts_Combined'
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.png'), dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.svg'), format='svg', bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'  [OK] {fname_base} (combined)')


# Figure 2: Individual Lab Scale Pareto
fig, ax = plt.subplots(1, 1, figsize=(9, 7), facecolor='white')
plot_pareto_panel(ax, 'lab', 'Lab Scale — Pareto Fronts')
fig.tight_layout()
fname_base = 'Fig_Pareto_Lab'
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.png'), dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.svg'), format='svg', bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'  [OK] {fname_base}')


# Figure 3: Individual Large Scale Pareto
fig, ax = plt.subplots(1, 1, figsize=(9, 7), facecolor='white')
plot_pareto_panel(ax, 'large', 'Large Scale — Pareto Fronts')
fig.tight_layout()
fname_base = 'Fig_Pareto_Large'
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.png'), dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.svg'), format='svg', bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'  [OK] {fname_base}')


# Figure 4: Bar chart — 5 paper scenarios (best compromise, Optimization_3)
fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor='white')

scenarios, flux_vals, hue_vals, colors_bar = load_paper_bar_data()

x = np.arange(len(scenarios))
width = 0.6

bars1 = axes[0].bar(x, flux_vals, width, color=colors_bar, edgecolor='black', linewidth=0.7)
axes[0].set_ylabel('Permeate Flux (kg m$^{-2}$ h$^{-1}$)', fontsize=16, fontweight='bold')
axes[0].set_title('Optimal Flux', fontsize=18, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(scenarios, fontsize=12)
axes[0].grid(True, axis='y', alpha=0.3)
axes[0].set_axisbelow(True)
for bar, val in zip(bars1, flux_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

bars2 = axes[1].bar(x, hue_vals, width, color=colors_bar, edgecolor='black', linewidth=0.7)
axes[1].set_ylabel('HUE (%)', fontsize=16, fontweight='bold')
axes[1].set_title('Optimal HUE', fontsize=18, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(scenarios, fontsize=12)
axes[1].grid(True, axis='y', alpha=0.3)
axes[1].set_axisbelow(True)
for bar, val in zip(bars2, hue_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

fig.tight_layout(w_pad=3)
fname_base = 'Fig_Optimal_Comparison_Bars'
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.png'), dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.svg'), format='svg', bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'  [OK] {fname_base}  (5 paper scenarios)')
print(f'       Flux:  {[round(v, 2) for v in flux_vals]}')
print(f'       HUE:   {[round(v, 2) for v in hue_vals]}')


# Figure 5: Operating conditions comparison (V vs P scatter for best compromise)
fig, ax = plt.subplots(1, 1, figsize=(9, 7), facecolor='white')

lab_data = [(*load_best_operating_point('lab', s), f'Lab S={s}', COLORS[s], MARKERS[s])
            for s in ['50', '110', '200']]
large_data = [(*load_best_operating_point('large', s), f'Large S={s}', COLORS[s], MARKERS[s])
              for s in ['50', '110', '200']]

for v, p, lbl, col, mk in lab_data:
    ax.scatter(v, p, c=col, marker=mk, s=200, edgecolors='black',
               linewidths=1.2, label=lbl, zorder=5)
for v, p, lbl, col, mk in large_data:
    ax.scatter(v, p, c=col, marker=mk, s=200, edgecolors='black',
               linewidths=1.2, label=lbl, zorder=5, facecolors='none')

ax.axhline(50, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
ax.set_xlabel('Feed Velocity (m/s)', fontsize=18, fontweight='bold')
ax.set_ylabel('Power Density (kW m$^{-2}$)', fontsize=18, fontweight='bold')
ax.set_title('Optimal Operating Points', fontsize=20, fontweight='bold', pad=12)
ax.legend(loc='best', framealpha=0.9, edgecolor='#888888', fontsize=12,
          title='Filled = Lab, Open = Large', title_fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()
fname_base = 'Fig_Operating_Points'
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.png'), dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(os.path.join(FIG_DIR, f'{fname_base}.svg'), format='svg', bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'  [OK] {fname_base}')


print('\n' + '='*60)
print('ALL FIGURES GENERATED SUCCESSFULLY')
print(f'Output folder: {FIG_DIR}')
print('='*60)

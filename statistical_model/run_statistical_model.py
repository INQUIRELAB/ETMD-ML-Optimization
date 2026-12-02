"""
Statistical Model: Polynomial Regression + ANOVA
Equivalent to Section 3.2 in the reference paper (Nassar et al., 2025)
Runs on both Lab Scale and Large Scale datasets.
Produces ANOVA tables matching Table 3 & Table 4 format from reference paper.
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(OUT_DIR)
EXCEL_FILE = os.path.join(PROJECT_ROOT, 'data', 'ETMD_CFD_Dataset.xlsx')

INPUTS = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
INPUT_CODES = ['S', 'V', 'P', 'L']
TARGETS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
TARGET_SHORT = ['Flux', 'HUE', 'Recovery', 'Temp']

RESULTS = {}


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


def get_coded_feature_names():
    """Generate feature names in coded form like reference paper: S, V, P, L, S^2, SV, SP, etc."""
    names_linear = INPUT_CODES[:]
    names_quad = [f'{c}^2' for c in INPUT_CODES]
    names_interact = []
    for i in range(len(INPUT_CODES)):
        for j in range(i+1, len(INPUT_CODES)):
            names_interact.append(f'{INPUT_CODES[i]}{INPUT_CODES[j]}')
    return names_linear, names_quad, names_interact


def run_polynomial_anova(df, scale_name, random_state, degree=2):
    print(f'\n{"="*70}')
    print(f'  STATISTICAL MODEL - {scale_name}')
    print(f'{"="*70}')

    X = df[INPUTS].values
    n_samples = len(X)

    # Split: 85% train, 15% test (same as ML pipeline)
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, np.arange(n_samples), test_size=0.15, random_state=random_state, shuffle=True
    )

    # Standardize
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # Polynomial features
    poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=False)
    X_train_poly = poly.fit_transform(X_train_sc)
    X_test_poly = poly.transform(X_test_sc)

    # Full dataset for ANOVA
    X_full_sc = scaler.transform(X)
    X_full_poly = poly.transform(X_full_sc)

    sklearn_names = poly.get_feature_names_out(INPUT_CODES)

    # Map sklearn feature names to clean coded names
    coded_names = []
    for name in sklearn_names:
        name = name.strip()
        if '^2' in name:
            coded_names.append(name)
        elif ' ' in name:
            parts = name.split()
            coded_names.append(''.join(parts))
        else:
            coded_names.append(name)

    # Define ordered list matching reference paper format
    names_linear, names_quad, names_interact = get_coded_feature_names()
    ordered_names = names_linear + names_quad + names_interact

    # Create mapping from ordered name -> index in polynomial features
    name_to_idx = {}
    for i, cn in enumerate(coded_names):
        name_to_idx[cn] = i

    print(f'  Samples: {n_samples} (Train: {len(X_train)}, Test: {len(X_test)})')
    print(f'  Polynomial features: {len(coded_names)}')

    # 10-fold cross-validation for validation R^2 (like the reference paper)
    kf = KFold(n_splits=10, shuffle=True, random_state=random_state)

    results_scale = {
        'n_samples': n_samples,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'scaler_means': scaler.mean_,
        'scaler_stds': scaler.scale_,
        'ordered_names': ordered_names,
    }

    for target in TARGETS:
        y = df[target].values
        y_train = y[idx_train]
        y_test = y[idx_test]

        # Fit on training set
        lr = LinearRegression()
        lr.fit(X_train_poly, y_train)

        y_train_pred = lr.predict(X_train_poly)
        y_test_pred = lr.predict(X_test_poly)

        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)

        # 10-fold CV on full data for "validation" metric
        cv_r2s = []
        cv_mses = []
        for train_idx, val_idx in kf.split(X_full_poly):
            lr_cv = LinearRegression()
            lr_cv.fit(X_full_poly[train_idx], y[train_idx])
            y_cv_pred = lr_cv.predict(X_full_poly[val_idx])
            cv_r2s.append(r2_score(y[val_idx], y_cv_pred))
            cv_mses.append(mean_squared_error(y[val_idx], y_cv_pred))
        val_r2 = np.mean(cv_r2s)
        val_mse = np.mean(cv_mses)

        # ANOVA via OLS on full dataset
        X_sm = sm.add_constant(X_full_poly)
        ols_model = sm.OLS(y, X_sm).fit()

        # Extract per-term statistics
        # params[0] = intercept, params[1:] = polynomial terms
        coefs = ols_model.params[1:]
        tvalues = ols_model.tvalues[1:]
        pvalues = ols_model.pvalues[1:]
        fvalues = tvalues ** 2  # F = t^2 for individual term significance

        # Build term results in ordered format
        term_results = {}
        for oname in ordered_names:
            if oname in name_to_idx:
                idx = name_to_idx[oname]
                term_results[oname] = {
                    'coef': coefs[idx],
                    'f_value': fvalues[idx],
                    'p_value': pvalues[idx],
                }
            else:
                term_results[oname] = {'coef': 0, 'f_value': 0, 'p_value': 1.0}

        # Build equation with only significant terms
        sig_terms = []
        for oname in ordered_names:
            tr = term_results[oname]
            if tr['p_value'] < 0.05:
                sig_terms.append((oname, tr['coef']))

        results_scale[target] = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'val_r2': val_r2,
            'train_mse': train_mse,
            'test_mse': test_mse,
            'val_mse': val_mse,
            'intercept': lr.intercept_,
            'term_results': term_results,
            'significant_terms': sig_terms,
            'model_f': ols_model.fvalue,
            'model_f_pvalue': ols_model.f_pvalue,
            'full_r2': ols_model.rsquared,
            'adj_r2': ols_model.rsquared_adj,
        }

        print(f'  {target}: Train R2={train_r2:.4f}, Test R2={test_r2:.4f}, Val R2={val_r2:.4f}')

    RESULTS[scale_name] = results_scale
    return results_scale


def write_report():
    report_path = os.path.join(OUT_DIR, 'STATISTICAL_MODEL_RESULTS.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('=' * 80 + '\n')
        f.write('  STATISTICAL MODEL: SECOND-ORDER POLYNOMIAL REGRESSION + ANOVA\n')
        f.write('  (Equivalent to Section 3.2 & Tables 3-4 in Nassar et al., 2025)\n')
        f.write('=' * 80 + '\n\n')
        f.write('Input parameters:\n')
        f.write('  S = Salinity (g/L)\n')
        f.write('  V = Feed Velocity (m/s)\n')
        f.write('  P = Power (W)\n')
        f.write('  L = Membrane Length (m)\n\n')
        f.write('Response variables:\n')
        f.write('  Flux = Permeate Flux (kg/m2.h)\n')
        f.write('  HUE  = Heat Utilization Efficiency (%)\n')
        f.write('  Recovery = Water Recovery (%)\n')
        f.write('  Temp = Membrane Surface Temperature (C)\n\n')

        for scale_name, res in RESULTS.items():
            f.write('\n' + '=' * 80 + '\n')
            f.write(f'  {scale_name.upper()} DATA\n')
            f.write(f'  (N={res["n_samples"]}, Train={res["n_train"]}, Test={res["n_test"]})\n')
            f.write('=' * 80 + '\n')

            # ===== TABLE 3 EQUIVALENT: ANOVA RESULTS =====
            f.write('\n')
            f.write('-' * 80 + '\n')
            f.write(f'TABLE: ANOVA results for polynomial regression ({scale_name})\n')
            f.write(f'Using Salinity (S), Velocity (V), Power (P), and Membrane Length (L)\n')
            f.write(f'factorial design with Flux, HUE, Recovery, and Temp as responses.\n')
            f.write('-' * 80 + '\n\n')

            # Header
            f.write(f'{"Variable":<10}')
            for ts in TARGET_SHORT:
                f.write(f'  {"F-value":>8}  {"P-value":>8}')
            f.write('\n')
            f.write(f'{"":10}')
            for ts in TARGET_SHORT:
                f.write(f'  {"(" + ts + ")":>18}')
            f.write('\n')
            f.write('-' * 80 + '\n')

            ordered_names = res['ordered_names']
            for oname in ordered_names:
                f.write(f'{oname:<10}')
                for target in TARGETS:
                    tr = res[target]['term_results'][oname]
                    fv = tr['f_value']
                    pv = tr['p_value']
                    pv_str = f'{pv:.3f}' if pv >= 0.001 else f'{pv:.1e}'
                    f.write(f'  {fv:>8.3f}  {pv_str:>8}')
                f.write('\n')

            f.write('-' * 80 + '\n')
            f.write('Note: P < 0.05 indicates statistical significance.\n')
            f.write('      Larger F-value = stronger influence on the response.\n\n')

            # Significance summary
            f.write(f'Significant terms summary (P < 0.05):\n')
            for target, ts in zip(TARGETS, TARGET_SHORT):
                sig_names = [oname for oname in ordered_names
                             if res[target]['term_results'][oname]['p_value'] < 0.05]
                f.write(f'  {ts}: {", ".join(sig_names)}\n')
            f.write('\n')

            # ===== TABLE 4 EQUIVALENT: GOODNESS OF FIT =====
            f.write('-' * 80 + '\n')
            f.write(f'TABLE: Goodness of fit of the statistical model ({scale_name})\n')
            f.write('-' * 80 + '\n\n')

            f.write(f'{"":12}')
            for ts in TARGET_SHORT:
                f.write(f'  {"R2":>7}  {"MSE":>8}')
            f.write('\n')
            f.write(f'{"":12}')
            for ts in TARGET_SHORT:
                f.write(f'  {"(" + ts + ")":>16}')
            f.write('\n')
            f.write('-' * 80 + '\n')

            # Training row
            f.write(f'{"Training":<12}')
            for target in TARGETS:
                r = res[target]
                f.write(f'  {r["train_r2"]:>7.3f}  {r["train_mse"]:>8.4f}')
            f.write('\n')

            # Testing row
            f.write(f'{"Testing":<12}')
            for target in TARGETS:
                r = res[target]
                f.write(f'  {r["test_r2"]:>7.3f}  {r["test_mse"]:>8.4f}')
            f.write('\n')

            # Validation row (10-fold CV)
            f.write(f'{"Validation*":<12}')
            for target in TARGETS:
                r = res[target]
                f.write(f'  {r["val_r2"]:>7.3f}  {r["val_mse"]:>8.4f}')
            f.write('\n')

            f.write('-' * 80 + '\n')
            f.write('* 10-fold cross validation.\n\n')

            # ===== REGRESSION EQUATIONS =====
            f.write('-' * 80 + '\n')
            f.write(f'REGRESSION EQUATIONS ({scale_name})\n')
            f.write(f'(Simplified: only significant terms with P < 0.05 retained)\n')
            f.write(f'(Inputs are in standardized form)\n')
            f.write('-' * 80 + '\n\n')

            for target, ts in zip(TARGETS, TARGET_SHORT):
                r = res[target]
                intercept = r['intercept']
                eq = f'{ts} = {intercept:.3f}'
                for oname, coef in r['significant_terms']:
                    sign = '+' if coef >= 0 else '-'
                    eq += f' {sign} {abs(coef):.3f}{oname}'
                f.write(f'{eq}\n\n')

            f.write('\n')

        # ===== COMBINED COMPARISON TABLE =====
        f.write('=' * 80 + '\n')
        f.write('  COMBINED TABLE: ANOVA COMPARISON (Lab Scale vs Large Scale)\n')
        f.write('=' * 80 + '\n\n')
        f.write(f'{"Variable":<10}')
        for scale_name in RESULTS:
            for ts in TARGET_SHORT:
                f.write(f' {ts[:4]:>5}')
        f.write('\n')
        f.write(f'{"":10}')
        for scale_name in RESULTS:
            f.write(f' {"--- " + scale_name + " ---":^24}')
        f.write('\n')
        f.write(f'{"":10}')
        for scale_name in RESULTS:
            for ts in TARGET_SHORT:
                f.write(f' {"P":>5}')
        f.write('\n')
        f.write('-' * 80 + '\n')

        ordered_names = list(RESULTS.values())[0]['ordered_names']
        for oname in ordered_names:
            f.write(f'{oname:<10}')
            for scale_name, res in RESULTS.items():
                for target in TARGETS:
                    pv = res[target]['term_results'][oname]['p_value']
                    if pv < 0.001:
                        sym = '***'
                    elif pv < 0.01:
                        sym = '** '
                    elif pv < 0.05:
                        sym = '*  '
                    else:
                        sym = '   '
                    f.write(f' {sym:>5}')
            f.write('\n')
        f.write('-' * 80 + '\n')
        f.write('*** P<0.001, ** P<0.01, * P<0.05, blank = not significant\n\n')

        # ===== COMPARISON: STATISTICAL vs ML MODELS =====
        f.write('=' * 80 + '\n')
        f.write('  COMPARISON: STATISTICAL MODEL vs ML MODELS (Test R2)\n')
        f.write('=' * 80 + '\n\n')

        best_ml = {
            'Lab Scale': {
                'Flux': (0.9495, 'CatBoost'),
                'HUE': (0.9816, 'LightGBM'),
                'Recovery': (0.9231, 'RF'),
                'Membrane Surface Temp.': (0.9719, 'CatBoost'),
            },
            'Large Scale': {
                'Flux': (0.9975, 'ANN'),
                'HUE': (0.9801, 'ANN'),
                'Recovery': (0.9485, 'ANN'),
                'Membrane Surface Temp.': (0.9956, 'ANN'),
            }
        }

        f.write(f'{"Scale":<13} {"Response":<22} {"Stat.Model":>10} {"Best ML":>10} {"Model":>10}\n')
        f.write('-' * 80 + '\n')
        for scale_name, res in RESULTS.items():
            for target in TARGETS:
                pr_r2 = res[target]['test_r2']
                ml_r2, ml_name = best_ml[scale_name][target]
                f.write(f'{scale_name:<13} {target:<22} {pr_r2:>10.4f} {ml_r2:>10.4f} {ml_name:>10}\n')
            f.write('\n')
        f.write('-' * 80 + '\n\n')

        # ===== DETAILED ANOVA WITH F-VALUES (separate tables per response) =====
        f.write('=' * 80 + '\n')
        f.write('  DETAILED ANOVA TABLES (Per Response, Both Scales Side-by-Side)\n')
        f.write('=' * 80 + '\n\n')

        for target, ts in zip(TARGETS, TARGET_SHORT):
            f.write('-' * 80 + '\n')
            f.write(f'Response: {target}\n')
            f.write('-' * 80 + '\n')
            f.write(f'{"Variable":<10}')
            for scale_name in RESULTS:
                f.write(f'  {"F-value":>8}  {"P-value":>8}  {"Sig":>3}')
            f.write('\n')
            f.write(f'{"":10}')
            for scale_name in RESULTS:
                f.write(f'  {"--- " + scale_name + " ---":>22}')
            f.write('\n')
            f.write('-' * 80 + '\n')

            for oname in ordered_names:
                f.write(f'{oname:<10}')
                for scale_name, res in RESULTS.items():
                    tr = res[target]['term_results'][oname]
                    fv = tr['f_value']
                    pv = tr['p_value']
                    pv_str = f'{pv:.3f}' if pv >= 0.001 else f'{pv:.0e}'
                    if pv < 0.001:
                        sig = '***'
                    elif pv < 0.01:
                        sig = '** '
                    elif pv < 0.05:
                        sig = '*  '
                    else:
                        sig = '   '
                    f.write(f'  {fv:>8.2f}  {pv_str:>8}  {sig:>3}')
                f.write('\n')

            f.write('-' * 80 + '\n')
            f.write(f'Model statistics:\n')
            for scale_name, res in RESULTS.items():
                r = res[target]
                f.write(f'  {scale_name}: R2={r["full_r2"]:.4f}, ')
                f.write(f'Adj.R2={r["adj_r2"]:.4f}, ')
                f.write(f'F={r["model_f"]:.2f}, P(F)={r["model_f_pvalue"]:.2e}\n')
            f.write('\n')

        # ===== STANDARDIZATION PARAMETERS =====
        f.write('=' * 80 + '\n')
        f.write('  STANDARDIZATION PARAMETERS\n')
        f.write('  (To convert coded variables back to original units)\n')
        f.write('  X_coded = (X_original - Mean) / Std\n')
        f.write('=' * 80 + '\n\n')

        for scale_name, res in RESULTS.items():
            f.write(f'{scale_name}:\n')
            f.write(f'  {"Parameter":<20} {"Mean":>12} {"Std":>12}\n')
            f.write(f'  {"-"*44}\n')
            for i, inp in enumerate(INPUTS):
                f.write(f'  {inp:<20} {res["scaler_means"][i]:>12.4f} {res["scaler_stds"][i]:>12.4f}\n')
            f.write('\n')

    print(f'\n[SAVED] {report_path}')
    return report_path


if __name__ == '__main__':
    print('Loading Lab Scale data...')
    df_lab = load_data('Lab Scale')
    print(f'  Loaded {len(df_lab)} samples')

    print('Loading Large Scale data...')
    df_large = load_data('Large Scale ')
    print(f'  Loaded {len(df_large)} samples')

    run_polynomial_anova(df_lab, 'Lab Scale', random_state=100, degree=2)
    run_polynomial_anova(df_large, 'Large Scale', random_state=42, degree=2)

    write_report()
    print('\nDone.')

# -*- coding: utf-8 -*-
"""
ETMD Multi-Objective Optimization  —  Optimization_3
=====================================================
Objectives  : Maximize Flux  AND  Maximize HUE  (2 objectives)
Constraint 1: Membrane Surface Temp <= 80 C  (ALL scenarios)
Constraint 2: V > Flux * (L_m / h) / 3.6e6  (SELECTIVE — see below)
              where h = 2e-3 m (channel height)

KEY CHANGE vs Optimization_2:
  Velocity constraint (Constraint 2) is REMOVED for Salinity = 50 ppm
  in BOTH Lab Scale and Large Scale.
  It is KEPT for Salinity = 110 ppm and 200 ppm in both scales.

  Scenario    | Temp <= 80C | Vel. constraint
  ------------|-------------|----------------
  Lab   S=50  |     YES     |     NO
  Lab   S=110 |     YES     |     YES
  Lab   S=200 |     YES     |     YES
  Large S=50  |     YES     |     NO
  Large S=110 |     YES     |     YES
  Large S=200 |     YES     |     YES

All other settings identical to Optimization_2:
  - Lab Scale : Membrane Length FIXED at 5 m; only V and P optimized.
  - Large Scale: Membrane Length optimized over [50, 150] cm.
  - Lab Scale : S=200 is extrapolation (training max = 100 ppm).
  - Search effort: DE (25 weights, pop 20, 1500 iter)
                   NSGA-II / NSGA-III (2000 trials, pop 100)
  - Resume logic: already-completed scenarios are skipped on re-run.

Results saved in: optimization/results/{lab_scale|large_scale}/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import optuna
from optuna.samplers import NSGAIISampler, NSGAIIISampler
import os, sys, warnings, time, gc
from datetime import datetime

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surrogate_models import build_lab_scale_surrogate, build_large_scale_surrogate

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
H_CHANNEL = 2e-3   # channel height [m]

# ─────────────────────────────────────────────────────────────────────────────
# SCENARIOS
# ─────────────────────────────────────────────────────────────────────────────
#
# 'vel_constraint': True  → apply  V > Flux*(L/h)/3.6e6  as a hard constraint
# 'vel_constraint': False → skip   this constraint entirely for this scenario
#
# Lab Scale  : Membrane Length FIXED at 5 m → only V and P are optimized.
#              'bounds'       = [(V_lo, V_hi), (P_lo, P_hi)]
#              'fixed_length' = 5.0 (metres)
#
# Large Scale: Membrane Length VARIABLE [50, 150] cm → V, P, M optimized.
#              'bounds'       = [(V_lo, V_hi), (P_lo, P_hi), (M_lo, M_hi)]
#              'fixed_length' = None
#
# l_scale_factor: converts stored M to metres for the vel. constraint
#   Lab Scale   → 1.0   (L already in metres)
#   Large Scale → 0.01  (L stored in cm; multiply by 0.01 to get metres)

LAB_SCENARIOS = [
    {
        'name'           : 'Lab_S50',
        'title'          : 'Lab Scale | Salinity = 50 ppm',
        'dataset'        : 'Lab Scale',
        'salinity'       : 50.0,
        'bounds'         : [(0.0083, 0.05), (10.0, 50.0)],
        'fixed_length'   : 5.0,
        'var_names'      : ['Velocity (m/s)', 'Power (kW/m2)'],
        'constraint_temp': 80.0,
        'l_scale_factor' : 1.0,
        'vel_constraint' : False,   # ← REMOVED for S=50
    },
    {
        'name'           : 'Lab_S110',
        'title'          : 'Lab Scale | Salinity = 110 ppm',
        'dataset'        : 'Lab Scale',
        'salinity'       : 110.0,
        'bounds'         : [(0.0083, 0.05), (10.0, 50.0)],
        'fixed_length'   : 5.0,
        'var_names'      : ['Velocity (m/s)', 'Power (kW/m2)'],
        'constraint_temp': 80.0,
        'l_scale_factor' : 1.0,
        'vel_constraint' : True,    # ← KEPT
    },
    {
        'name'           : 'Lab_S200',
        'title'          : 'Lab Scale | Salinity = 200 ppm',
        'dataset'        : 'Lab Scale',
        'salinity'       : 200.0,   # *** EXTRAPOLATION: training max = 100 ppm ***
        'bounds'         : [(0.0083, 0.05), (10.0, 50.0)],
        'fixed_length'   : 5.0,
        'var_names'      : ['Velocity (m/s)', 'Power (kW/m2)'],
        'constraint_temp': 80.0,
        'l_scale_factor' : 1.0,
        'vel_constraint' : True,    # ← KEPT
    },
]

LARGE_SCENARIOS = [
    {
        'name'           : 'Large_S50',
        'title'          : 'Large Scale | Salinity = 50 ppm',
        'dataset'        : 'Large Scale',
        'salinity'       : 50.0,
        'bounds'         : [(0.01, 0.05), (10.0, 50.0), (50.0, 150.0)],
        'fixed_length'   : None,
        'var_names'      : ['Velocity (m/s)', 'Power (kW/m2)', 'Membrane Length (cm)'],
        'constraint_temp': 80.0,
        'l_scale_factor' : 0.01,
        'vel_constraint' : False,   # ← REMOVED for S=50
    },
    {
        'name'           : 'Large_S110',
        'title'          : 'Large Scale | Salinity = 110 ppm',
        'dataset'        : 'Large Scale',
        'salinity'       : 110.0,
        'bounds'         : [(0.01, 0.05), (10.0, 50.0), (50.0, 150.0)],
        'fixed_length'   : None,
        'var_names'      : ['Velocity (m/s)', 'Power (kW/m2)', 'Membrane Length (cm)'],
        'constraint_temp': 80.0,
        'l_scale_factor' : 0.01,
        'vel_constraint' : True,    # ← KEPT
    },
    {
        'name'           : 'Large_S200',
        'title'          : 'Large Scale | Salinity = 200 ppm',
        'dataset'        : 'Large Scale',
        'salinity'       : 200.0,
        'bounds'         : [(0.01, 0.05), (10.0, 50.0), (50.0, 150.0)],
        'fixed_length'   : None,
        'var_names'      : ['Velocity (m/s)', 'Power (kW/m2)', 'Membrane Length (cm)'],
        'constraint_temp': 80.0,
        'l_scale_factor' : 0.01,
        'vel_constraint' : True,    # ← KEPT
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRAINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def vel_min_required(flux_pred, L, l_scale_factor):
    """V_min = Flux * (L_m / h) / 3.6e6   [m/s]"""
    return flux_pred * (L * l_scale_factor / H_CHANNEL) / 3.6e6


def all_constraints_ok(V, preds, L, l_scale_factor, constraint_temp,
                       vel_constraint=True):
    """
    Returns True only if all active constraints are satisfied.
    vel_constraint=False → skip the velocity mass-balance check.
    """
    if preds['Membrane Surface Temp.'] > constraint_temp:
        return False
    if vel_constraint and V < vel_min_required(preds['Flux'], L, l_scale_factor):
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS: unpack decision vector (handles fixed vs free length)
# ─────────────────────────────────────────────────────────────────────────────

def _unpack(x, fixed_length):
    """Return (v, p, m) from optimizer vector x."""
    if fixed_length is not None:
        return float(x[0]), float(x[1]), float(fixed_length)
    return float(x[0]), float(x[1]), float(x[2])


# ─────────────────────────────────────────────────────────────────────────────
# NORMALIZATION & PARETO
# ─────────────────────────────────────────────────────────────────────────────

def norm(val, lo, hi):
    if hi == lo:
        return 0.5
    return (val - lo) / (hi - lo)


def estimate_obj_ranges(surrogate, salinity, bounds, l_scale_factor,
                        constraint_temp, fixed_length=None,
                        vel_constraint=True, n_samples=2000, seed=0):
    """
    Three-pass robust sampling to estimate feasible Flux and HUE ranges.
    Pass 1: all active constraints (temp + optional vel).
    Pass 2: temperature only.
    Pass 3: unconstrained.
    """
    first_err = [None]
    n_err     = [0]

    def _safe(v, p, m):
        try:
            return surrogate.predict(salinity, v, p, m)
        except Exception as e:
            n_err[0] += 1
            if first_err[0] is None:
                first_err[0] = e
            return None

    flux_v, hue_v = [], []

    # Pass 1 – fully constrained (respects vel_constraint flag)
    rng = np.random.default_rng(seed)
    for _ in range(n_samples):
        v = rng.uniform(*bounds[0])
        p = rng.uniform(*bounds[1])
        m = fixed_length if fixed_length is not None else rng.uniform(*bounds[2])
        pr = _safe(v, p, m)
        if pr is not None and all_constraints_ok(
                v, pr, m, l_scale_factor, constraint_temp, vel_constraint):
            flux_v.append(pr['Flux'])
            hue_v.append(pr['HUE'])

    # Pass 2 – temperature constraint only (drop vel check)
    if not flux_v:
        rng2 = np.random.default_rng(seed + 1)
        for _ in range(n_samples):
            v = rng2.uniform(*bounds[0])
            p = rng2.uniform(*bounds[1])
            m = fixed_length if fixed_length is not None else rng2.uniform(*bounds[2])
            pr = _safe(v, p, m)
            if pr is not None and pr['Membrane Surface Temp.'] <= constraint_temp:
                flux_v.append(pr['Flux'])
                hue_v.append(pr['HUE'])

    # Pass 3 – no constraints
    if not flux_v:
        rng3 = np.random.default_rng(seed + 2)
        for _ in range(n_samples):
            v = rng3.uniform(*bounds[0])
            p = rng3.uniform(*bounds[1])
            m = fixed_length if fixed_length is not None else rng3.uniform(*bounds[2])
            pr = _safe(v, p, m)
            if pr is not None:
                flux_v.append(pr['Flux'])
                hue_v.append(pr['HUE'])

    if not flux_v:
        if first_err[0]:
            print(f"      [WARN] Surrogate errors ({n_err[0]}); first: {first_err[0]}")
        print("      [WARN] Using fallback ranges.")
        return {'Flux': (0.1, 40.0), 'HUE': (0.1, 55.0)}

    return {
        'Flux': (min(flux_v), max(flux_v)),
        'HUE' : (min(hue_v),  max(hue_v)),
    }


def dominates_2obj(a, b):
    return (a['Flux'] >= b['Flux'] and a['HUE'] >= b['HUE'] and
            (a['Flux'] > b['Flux'] or a['HUE'] > b['HUE']))


def get_pareto_front(solutions):
    if not solutions:
        return []
    pareto = []
    for s in solutions:
        if not any(dominates_2obj(o, s) for o in solutions if o is not s):
            pareto.append(s)
    return pareto


def best_compromise(pareto, ranges):
    if not pareto:
        return None
    best, best_score = None, -np.inf
    fl_r, hu_r = ranges['Flux'], ranges['HUE']
    for s in pareto:
        score = (norm(s['Flux'], *fl_r) + norm(s['HUE'], *hu_r)) / 2.0
        if score > best_score:
            best_score = score
            best = s
    return best


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE-OBJECTIVE MAXIMUM
# ─────────────────────────────────────────────────────────────────────────────

def max_single(surrogate, salinity, bounds, obj_key, l_scale_factor,
               constraint_temp, fixed_length=None, vel_constraint=True, seed=42):
    """Maximize one objective subject to all active constraints via DE."""

    def _obj(x):
        v, p, m = _unpack(x, fixed_length)
        try:
            pr    = surrogate.predict(salinity, v, p, m)
            v_req = vel_min_required(pr['Flux'], m, l_scale_factor)
            pen   = 0.0
            if pr['Membrane Surface Temp.'] > constraint_temp:
                pen += 1e4 * (pr['Membrane Surface Temp.'] - constraint_temp)
            if vel_constraint and v < v_req:
                pen += 1e8 * (v_req - v)
            if pen > 0:
                return 1e6 + pen
            return -pr[obj_key]
        except Exception:
            return 1e6

    res = differential_evolution(_obj, bounds, seed=seed, maxiter=1500,
                                 popsize=20, tol=1e-8, polish=True, disp=False)
    if res.fun < 1e5:
        v, p, m = _unpack(res.x, fixed_length)
        pr = surrogate.predict(salinity, v, p, m)
        return {
            'Velocity': v, 'Power': p, 'Membrane Length': m,
            'Flux': pr['Flux'], 'HUE': pr['HUE'],
            'Temp': pr['Membrane Surface Temp.'],
            'V_required': vel_min_required(pr['Flux'], m, l_scale_factor),
        }
    return None


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1 — WEIGHTED-SUM DIFFERENTIAL EVOLUTION
# ─────────────────────────────────────────────────────────────────────────────

def run_weighted_de(surrogate, salinity, bounds, ranges, constraint_temp,
                    l_scale_factor, fixed_length=None, vel_constraint=True,
                    n_weights=25, seed=42):
    """25 uniformly spaced weight combos. DE: popsize=20, maxiter=1500."""
    weights = np.linspace(0.0, 1.0, n_weights)
    fl_r, hu_r = ranges['Flux'], ranges['HUE']
    solutions = []

    for wf in weights:
        wh = 1.0 - wf

        def _obj(x, wf=wf, wh=wh):
            v, p, m = _unpack(x, fixed_length)
            try:
                pr    = surrogate.predict(salinity, v, p, m)
                flux  = pr['Flux']
                v_req = vel_min_required(flux, m, l_scale_factor)
                pen   = 0.0
                if pr['Membrane Surface Temp.'] > constraint_temp:
                    pen += 1e4 * (pr['Membrane Surface Temp.'] - constraint_temp)
                if vel_constraint and v < v_req:
                    pen += 1e8 * (v_req - v)
                if pen > 0:
                    return 1e6 + pen
                return -(wf * norm(flux, *fl_r) + wh * norm(pr['HUE'], *hu_r))
            except Exception:
                return 1e6

        try:
            res = differential_evolution(
                _obj, bounds, seed=seed,
                maxiter=1500, popsize=20, tol=1e-8,
                mutation=(0.5, 1.5), recombination=0.7,
                polish=True, disp=False
            )
            if res.fun < 1e5:
                v, p, m = _unpack(res.x, fixed_length)
                pr = surrogate.predict(salinity, v, p, m)
                if all_constraints_ok(v, pr, m, l_scale_factor,
                                      constraint_temp, vel_constraint):
                    solutions.append({
                        'Velocity': v, 'Power': p, 'Membrane Length': m,
                        'Flux': pr['Flux'], 'HUE': pr['HUE'],
                        'Temp': pr['Membrane Surface Temp.'],
                        'V_required': vel_min_required(pr['Flux'], m, l_scale_factor),
                        'Method': 'Weighted-DE',
                        'w_Flux': round(wf, 3),
                    })
        except Exception:
            pass

    return get_pareto_front(solutions)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED OPTUNA OBJECTIVE
# ─────────────────────────────────────────────────────────────────────────────

def _make_optuna_objective(surrogate, salinity, bounds, constraint_temp,
                           l_scale_factor, fixed_length=None,
                           vel_constraint=True):
    v_lo, v_hi = bounds[0]
    p_lo, p_hi = bounds[1]

    def _objective(trial):
        v = trial.suggest_float('V', v_lo, v_hi)
        p = trial.suggest_float('P', p_lo, p_hi)

        if fixed_length is not None:
            m = fixed_length
        else:
            m_lo, m_hi = bounds[2]
            m = trial.suggest_float('M', m_lo, m_hi)

        try:
            pr    = surrogate.predict(salinity, v, p, m)
            flux  = pr['Flux']
            v_req = vel_min_required(flux, m, l_scale_factor)

            trial.set_user_attr('v',     v)
            trial.set_user_attr('p',     p)
            trial.set_user_attr('m',     m)
            trial.set_user_attr('flux',  flux)
            trial.set_user_attr('hue',   pr['HUE'])
            trial.set_user_attr('temp',  pr['Membrane Surface Temp.'])
            trial.set_user_attr('v_req', v_req)

            temp_ok = pr['Membrane Surface Temp.'] <= constraint_temp
            vel_ok  = (not vel_constraint) or (v >= v_req)
            trial.set_user_attr('feasible', temp_ok and vel_ok)

            pen_t = max(0.0, pr['Membrane Surface Temp.'] - constraint_temp) * 5.0
            pen_v = max(0.0, v_req - v) * 1e5 if vel_constraint else 0.0

            if pen_t > 0 or pen_v > 0:
                return -(pen_t + pen_v), -(pen_t + pen_v)
            return flux, pr['HUE']

        except Exception:
            trial.set_user_attr('feasible', False)
            return float('-inf'), float('-inf')

    return _objective


def _extract_pareto_from_study(study):
    solutions = []
    for trial in study.best_trials:
        if trial.user_attrs.get('feasible', False):
            solutions.append({
                'Velocity':        trial.user_attrs['v'],
                'Power':           trial.user_attrs['p'],
                'Membrane Length': trial.user_attrs['m'],
                'Flux':            trial.user_attrs['flux'],
                'HUE':             trial.user_attrs['hue'],
                'Temp':            trial.user_attrs['temp'],
                'V_required':      trial.user_attrs.get('v_req', 0),
            })
    for trial in study.trials:
        if (trial.user_attrs.get('feasible', False) and
                trial.state.name == 'COMPLETE'):
            sol = {
                'Velocity':        trial.user_attrs.get('v', 0),
                'Power':           trial.user_attrs.get('p', 0),
                'Membrane Length': trial.user_attrs.get('m', 0),
                'Flux':            trial.user_attrs.get('flux', -999),
                'HUE':             trial.user_attrs.get('hue', -999),
                'Temp':            trial.user_attrs.get('temp', 999),
                'V_required':      trial.user_attrs.get('v_req', 0),
            }
            if sol not in solutions:
                solutions.append(sol)
    return get_pareto_front(solutions)


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2 — NSGA-II
# ─────────────────────────────────────────────────────────────────────────────

def run_nsga2(surrogate, salinity, bounds, constraint_temp,
              l_scale_factor, fixed_length=None, vel_constraint=True,
              n_trials=2000, seed=42):
    """NSGA-II: 2000 trials, population 100."""
    objective = _make_optuna_objective(
        surrogate, salinity, bounds, constraint_temp, l_scale_factor,
        fixed_length, vel_constraint)
    study = optuna.create_study(
        directions=['maximize', 'maximize'],
        sampler=NSGAIISampler(seed=seed, population_size=100)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    pareto = _extract_pareto_from_study(study)
    del study
    gc.collect()
    for s in pareto:
        s['Method'] = 'NSGA-II'
    return pareto


# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3 — NSGA-III
# ─────────────────────────────────────────────────────────────────────────────

def run_nsga3(surrogate, salinity, bounds, constraint_temp,
              l_scale_factor, fixed_length=None, vel_constraint=True,
              n_trials=2000, seed=42):
    """NSGA-III: 2000 trials, population 100."""
    objective = _make_optuna_objective(
        surrogate, salinity, bounds, constraint_temp, l_scale_factor,
        fixed_length, vel_constraint)
    study = optuna.create_study(
        directions=['maximize', 'maximize'],
        sampler=NSGAIIISampler(seed=seed, population_size=100)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    pareto = _extract_pareto_from_study(study)
    del study
    gc.collect()
    for s in pareto:
        s['Method'] = 'NSGA-III'
    return pareto


# ─────────────────────────────────────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def save_results(scenario, pareto, bc, ind_max, ranges, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    sep  = '=' * 72
    sep2 = '-' * 60
    fl   = scenario.get('fixed_length')
    vc   = scenario.get('vel_constraint', True)

    if pareto:
        df = pd.DataFrame(pareto).sort_values('Flux', ascending=False)
        df.to_csv(os.path.join(output_dir, 'pareto_front.csv'),
                  index=False, float_format='%.7f')

    with open(os.path.join(output_dir, 'results_summary.txt'),
              'w', encoding='utf-8', errors='replace') as f:
        f.write(f"{sep}\nOPTIMIZATION RESULTS - Optimization_3\n")
        f.write(f"Scenario : {scenario['title']}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{sep}\n\n")

        f.write("PROBLEM DEFINITION\n" + sep2 + "\n")
        f.write(f"  Fixed:    Salinity = {scenario['salinity']} ppm\n")
        if scenario['salinity'] == 200.0 and scenario['dataset'] == 'Lab Scale':
            f.write("  *** WARNING: S=200 is outside Lab Scale training range (max 100 ppm).\n")
            f.write("  *** Surrogate predictions at this salinity are extrapolated.\n")
        f.write(f"  Maximize: Flux, HUE  (2 objectives)\n")
        f.write(f"  Constraint 1: Membrane Surface Temp <= {scenario['constraint_temp']} C\n")
        if vc:
            f.write(f"  Constraint 2: V > Flux*(L_m/h)/3.6e6  (h={H_CHANNEL} m)  [ACTIVE]\n")
        else:
            f.write(f"  Constraint 2: V > Flux*(L_m/h)/3.6e6  [NOT APPLIED for S=50]\n")
        f.write(f"  L scale factor: {scenario['l_scale_factor']}\n")
        f.write("  Decision variables:\n")
        for name, bnd in zip(scenario['var_names'], scenario['bounds']):
            f.write(f"    {name:30s}: [{bnd[0]}, {bnd[1]}]\n")
        if fl is not None:
            f.write(f"    {'Membrane Length (m)':30s}: FIXED = {fl} m\n")

        f.write(f"\n\nOBJECTIVE RANGES (feasible space sampling)\n{sep2}\n")
        for k, (lo, hi) in ranges.items():
            f.write(f"  {k:10s}: [{lo:.4f}, {hi:.4f}]\n")

        f.write(f"\n\nINDIVIDUAL OBJECTIVE MAXIMA\n{sep2}\n")
        for obj_key, sol in ind_max.items():
            if sol is None:
                f.write(f"  Max {obj_key}: No feasible solution found\n")
            else:
                f.write(f"  Maximize {obj_key}:\n")
                f.write(f"    V={sol['Velocity']:.5f}  P={sol['Power']:.2f}  "
                        f"M={sol['Membrane Length']:.3f}\n")
                f.write(f"    Flux={sol['Flux']:.4f}  HUE={sol['HUE']:.4f}  "
                        f"Temp={sol['Temp']:.2f}C  "
                        f"V_required={sol.get('V_required', 0):.6f}\n\n")

        f.write(f"\nBEST COMPROMISE (equal weight: 50% Flux, 50% HUE)\n{sep2}\n")
        if bc is None:
            f.write("  No feasible solution found.\n")
        else:
            v_req = bc.get('V_required', 0)
            v_ok_str = ('OK' if bc['Velocity'] >= v_req else 'VIOLATED') if vc else 'N/A (not applied)'
            f.write(f"  Velocity         : {bc['Velocity']:.6f} m/s\n")
            f.write(f"  Power            : {bc['Power']:.4f} kW/m2\n")
            f.write(f"  Membrane Length  : {bc['Membrane Length']:.4f}"
                    f"{'  (FIXED)' if fl is not None else ''}\n")
            f.write(f"  Predicted Flux   : {bc['Flux']:.5f}\n")
            f.write(f"  Predicted HUE    : {bc['HUE']:.5f}\n")
            f.write(f"  Mem Surface Temp : {bc['Temp']:.3f} C  "
                    f"[<= {scenario['constraint_temp']} C]\n")
            f.write(f"  V_required       : {v_req:.6f} m/s  [{v_ok_str}]\n")

        f.write(f"\n\nFULL PARETO FRONT  ({len(pareto)} solutions)\n{sep2}\n")
        if pareto:
            hdr = (f"  {'#':>3}  {'Velocity':>10}  {'Power':>7}  "
                   f"{'Mem.Len':>8}  {'Flux':>8}  {'HUE':>8}  "
                   f"{'Temp':>7}  {'V_req':>9}  Method")
            f.write(hdr + "\n  " + "-" * len(hdr) + "\n")
            for i, s in enumerate(
                    sorted(pareto, key=lambda x: x['Flux'], reverse=True), 1):
                marker = " <-- BEST COMPROMISE" if s is bc else ""
                f.write(
                    f"  {i:>3}  {s['Velocity']:>10.5f}  {s['Power']:>7.2f}  "
                    f"{s['Membrane Length']:>8.3f}  {s['Flux']:>8.4f}  "
                    f"{s['HUE']:>8.4f}  {s['Temp']:>7.2f}  "
                    f"{s.get('V_required', 0):>9.6f}  {s.get('Method', '?')}{marker}\n")


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def create_plots(scenario, pareto, bc, ind_max, output_dir):
    if not pareto:
        return
    os.makedirs(output_dir, exist_ok=True)
    fl = scenario.get('fixed_length')
    vc = scenario.get('vel_constraint', True)

    method_colors = {'Weighted-DE': '#3498db', 'NSGA-II': '#10B981',
                     'NSGA-III': '#F59E0B'}

    # ── Plot 1: Pareto Front (Flux vs HUE) ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    for method, color in method_colors.items():
        pts = [s for s in pareto if s.get('Method') == method]
        if pts:
            ax.scatter([s['Flux'] for s in pts], [s['HUE'] for s in pts],
                       color=color, s=65, alpha=0.8, label=method, zorder=3)
    if ind_max.get('Flux'):
        m = ind_max['Flux']
        ax.scatter([m['Flux']], [m['HUE']], color='#f87171',
                   s=120, marker='^', zorder=5, label='Max Flux only')
    if ind_max.get('HUE'):
        m = ind_max['HUE']
        ax.scatter([m['Flux']], [m['HUE']], color='#a78bfa',
                   s=120, marker='v', zorder=5, label='Max HUE only')
    if bc:
        ax.scatter([bc['Flux']], [bc['HUE']], color='#fbbf24',
                   s=200, marker='*', zorder=6, label='Best Compromise')
        ax.annotate(
            f"V={bc['Velocity']:.4f}\nP={bc['Power']:.1f}\nM={bc['Membrane Length']:.2f}",
            xy=(bc['Flux'], bc['HUE']),
            xytext=(10, -30), textcoords='offset points',
            color='#fbbf24', fontsize=8,
            arrowprops=dict(arrowstyle='->', color='#fbbf24', lw=1.2))
    vc_note   = "" if vc else "  [No vel. constraint]"
    fixed_note = f"  [L = {fl} m fixed]" if fl is not None else ""
    ax.set_xlabel('Flux (kg/m2/h)', fontweight='bold', fontsize=11)
    ax.set_ylabel('HUE (%)',        fontweight='bold', fontsize=11)
    ax.set_title(
        f'Pareto Front: Flux vs HUE\n{scenario["title"]}{fixed_note}{vc_note}',
        fontsize=10, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, '01_pareto_flux_hue.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ── Plot 2: Velocity constraint check ───────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    v_vals  = [s['Velocity']          for s in pareto]
    vr_vals = [s.get('V_required', 0) for s in pareto]
    ax2.scatter(range(len(pareto)), v_vals,  color='#38bdf8', s=60,
                label='Actual Velocity', zorder=3)
    ax2.scatter(range(len(pareto)), vr_vals, color='#fb923c', s=60,
                marker='D', label='V_required (min)', zorder=3)
    for i, (v, vr) in enumerate(zip(v_vals, vr_vals)):
        ax2.plot([i, i], [min(v, vr), max(v, vr)],
                 color='#334155', lw=0.8, zorder=1)
    if not vc:
        ax2.set_title(
            f'Velocity Info (constraint NOT applied)\n{scenario["title"]}',
            fontweight='bold')
    else:
        ax2.set_title(
            f'Velocity Constraint Satisfaction\n{scenario["title"]}',
            fontweight='bold')
    ax2.set_xlabel('Pareto Solution Index', fontweight='bold')
    ax2.set_ylabel('Velocity (m/s)',        fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, '02_velocity_constraint.png'),
                 dpi=200, bbox_inches='tight')
    plt.close(fig2)

    # ── Plot 3: Best Compromise bar chart ────────────────────────────────────
    if bc:
        fig3, axes3 = plt.subplots(1, 2, figsize=(9, 4))
        for ax3, (key, color) in zip(axes3,
                                     [('Flux', '#38bdf8'), ('HUE', '#10B981')]):
            ax3.bar([key], [bc[key]], color=color, alpha=0.85, width=0.4)
            ax3.text(0, bc[key] * 1.01, f'{bc[key]:.4f}',
                     ha='center', va='bottom', fontweight='bold', fontsize=13)
            ax3.set_ylim(0, bc[key] * 1.15)
            ax3.grid(axis='y', alpha=0.3)
            ax3.set_ylabel('Predicted Value', fontweight='bold')
        m_note = (f"M={bc['Membrane Length']:.2f} (fixed)"
                  if fl is not None else f"M={bc['Membrane Length']:.3f}")
        fig3.suptitle(
            f'Best Compromise - {scenario["title"]}\n'
            f'V={bc["Velocity"]:.5f} | P={bc["Power"]:.2f} | '
            f'{m_note} | Temp={bc["Temp"]:.1f}C',
            fontsize=10, fontweight='bold')
        fig3.tight_layout()
        fig3.savefig(os.path.join(output_dir, '03_best_compromise.png'),
                     dpi=200, bbox_inches='tight')
        plt.close(fig3)

    # ── Plot 4: Operating conditions ─────────────────────────────────────────
    if fl is not None:
        fig4, axes4 = plt.subplots(1, 2, figsize=(12, 5))
        sc1 = axes4[0].scatter(
            [s['Velocity'] for s in pareto],
            [s['Power']    for s in pareto],
            c=[s['Flux']   for s in pareto],
            cmap='plasma', s=80, alpha=0.9)
        plt.colorbar(sc1, ax=axes4[0], label='Flux')
        axes4[0].set_xlabel('Velocity (m/s)', fontweight='bold')
        axes4[0].set_ylabel('Power (kW/m2)',  fontweight='bold')
        axes4[0].set_title('Pareto: V vs P (color=Flux)', fontweight='bold')
        if bc:
            axes4[0].scatter([bc['Velocity']], [bc['Power']],
                             color='yellow', s=180, marker='*', zorder=5)
        sc2 = axes4[1].scatter(
            [s['Velocity'] for s in pareto],
            [s['Power']    for s in pareto],
            c=[s['HUE']    for s in pareto],
            cmap='viridis', s=80, alpha=0.9)
        plt.colorbar(sc2, ax=axes4[1], label='HUE (%)')
        axes4[1].set_xlabel('Velocity (m/s)', fontweight='bold')
        axes4[1].set_ylabel('Power (kW/m2)',  fontweight='bold')
        axes4[1].set_title('Pareto: V vs P (color=HUE)', fontweight='bold')
        if bc:
            axes4[1].scatter([bc['Velocity']], [bc['Power']],
                             color='yellow', s=180, marker='*', zorder=5)
    else:
        fig4, axes4 = plt.subplots(1, 2, figsize=(12, 5))
        sc1 = axes4[0].scatter(
            [s['Velocity']        for s in pareto],
            [s['Membrane Length'] for s in pareto],
            c=[s['Flux']          for s in pareto],
            cmap='plasma', s=70, alpha=0.9)
        plt.colorbar(sc1, ax=axes4[0], label='Flux')
        axes4[0].set_xlabel('Velocity (m/s)',  fontweight='bold')
        axes4[0].set_ylabel('Membrane Length', fontweight='bold')
        axes4[0].set_title('Pareto: V vs M (color=Flux)', fontweight='bold')
        if bc:
            axes4[0].scatter([bc['Velocity']], [bc['Membrane Length']],
                             color='yellow', s=180, marker='*', zorder=5)
        sc2 = axes4[1].scatter(
            [s['Power']           for s in pareto],
            [s['Membrane Length'] for s in pareto],
            c=[s['HUE']           for s in pareto],
            cmap='viridis', s=70, alpha=0.9)
        plt.colorbar(sc2, ax=axes4[1], label='HUE (%)')
        axes4[1].set_xlabel('Power (kW/m2)',   fontweight='bold')
        axes4[1].set_ylabel('Membrane Length', fontweight='bold')
        axes4[1].set_title('Pareto: P vs M (color=HUE)', fontweight='bold')
        if bc:
            axes4[1].scatter([bc['Power']], [bc['Membrane Length']],
                             color='yellow', s=180, marker='*', zorder=5)

    fig4.suptitle(scenario['title'], fontweight='bold')
    fig4.tight_layout()
    fig4.savefig(os.path.join(output_dir, '04_operating_conditions.png'),
                 dpi=200, bbox_inches='tight')
    plt.close(fig4)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SCENARIO PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_scenario(scenario, surrogate, output_base):
    print(f"\n{'-'*62}")
    print(f"  {scenario['title']}")
    print(f"{'-'*62}")
    fl = scenario.get('fixed_length')
    vc = scenario.get('vel_constraint', True)

    if fl is not None:
        print(f"  Membrane Length: FIXED at {fl} m  (only V and P optimized)")
    if not vc:
        print("  NOTE: Velocity constraint (V > Flux*L/h/3.6e6) is NOT applied "
              "for this scenario (S=50 ppm).")
    if scenario.get('salinity') == 200.0 and scenario.get('dataset') == 'Lab Scale':
        print("  *** WARNING: S=200 ppm is outside Lab Scale training range "
              "(max 100 ppm).")
        print("  *** Results are based on surrogate extrapolation. Use with caution.")

    out_dir = os.path.join(output_base, scenario['name'])

    # ── RESUME: skip if already completed ────────────────────────────────────
    done_flag = os.path.join(out_dir, 'results_summary.txt')
    if os.path.isfile(done_flag):
        print(f"  [SKIP] Already completed — results exist in {out_dir}")
        csv_path = os.path.join(out_dir, 'pareto_front.csv')
        if os.path.isfile(csv_path):
            df    = pd.read_csv(csv_path)
            pareto = df.to_dict('records')
            if pareto:
                bc_row = pareto[0]
                bc = {
                    'Velocity':        bc_row.get('Velocity', 0),
                    'Power':           bc_row.get('Power', 0),
                    'Membrane Length': bc_row.get('Membrane Length', fl or 5.0),
                    'Flux':            bc_row.get('Flux', 0),
                    'HUE':             bc_row.get('HUE', 0),
                    'Temp':            bc_row.get('Temp', 0),
                    'V_required':      bc_row.get('V_required', 0),
                }
                return pareto, bc
        return [], None

    os.makedirs(out_dir, exist_ok=True)

    S      = scenario['salinity']
    bounds = scenario['bounds']
    c_temp = scenario['constraint_temp']
    l_sf   = scenario['l_scale_factor']

    print("  [1/6] Estimating feasible objective ranges (2000 samples)...")
    ranges = estimate_obj_ranges(surrogate, S, bounds, l_sf, c_temp,
                                 fixed_length=fl, vel_constraint=vc,
                                 n_samples=2000)
    print(f"        Flux [{ranges['Flux'][0]:.3f}, {ranges['Flux'][1]:.3f}]  "
          f"HUE [{ranges['HUE'][0]:.3f}, {ranges['HUE'][1]:.3f}]")

    print("  [2/6] Individual objective maxima...")
    ind_max = {}
    for obj in ['Flux', 'HUE']:
        sol = max_single(surrogate, S, bounds, obj, l_sf, c_temp,
                         fixed_length=fl, vel_constraint=vc)
        ind_max[obj] = sol
        if sol:
            print(f"        Max {obj:6s} = {sol[obj]:.4f}  "
                  f"(V={sol['Velocity']:.5f}, P={sol['Power']:.2f}, "
                  f"M={sol['Membrane Length']:.3f})")
        else:
            print(f"        Max {obj:6s}: no feasible solution")

    print("  [3/6] Weighted-Sum DE  (25 weights, popsize=20, maxiter=1500)...")
    t0 = time.time()
    pareto_de = run_weighted_de(surrogate, S, bounds, ranges, c_temp,
                                l_sf, fixed_length=fl, vel_constraint=vc,
                                n_weights=25)
    gc.collect()
    print(f"        Done in {time.time()-t0:.1f}s  |  {len(pareto_de)} Pareto pts")

    print("  [4/6] NSGA-II  (2000 trials, pop=100)...")
    t0 = time.time()
    pareto_n2 = run_nsga2(surrogate, S, bounds, c_temp, l_sf,
                          fixed_length=fl, vel_constraint=vc, n_trials=2000)
    gc.collect()
    print(f"        Done in {time.time()-t0:.1f}s  |  {len(pareto_n2)} Pareto pts")

    print("  [5/6] NSGA-III  (2000 trials, pop=100) [NEWER]...")
    t0 = time.time()
    pareto_n3 = run_nsga3(surrogate, S, bounds, c_temp, l_sf,
                          fixed_length=fl, vel_constraint=vc, n_trials=2000)
    gc.collect()
    print(f"        Done in {time.time()-t0:.1f}s  |  {len(pareto_n3)} Pareto pts")

    print("  [6/6] Combining & finalizing...")
    combined = get_pareto_front(pareto_de + pareto_n2 + pareto_n3)
    print(f"        Combined Pareto front: {len(combined)} solutions")

    bc = best_compromise(combined, ranges)
    if bc:
        v_req = vel_min_required(bc['Flux'], bc['Membrane Length'], l_sf)
        v_ok  = 'YES' if bc['Velocity'] >= v_req else 'INFO (not enforced)'
        print(f"\n  [BEST COMPROMISE]")
        print(f"    V={bc['Velocity']:.5f} m/s  P={bc['Power']:.2f}  "
              f"M={bc['Membrane Length']:.3f}")
        print(f"    Flux={bc['Flux']:.4f}  HUE={bc['HUE']:.4f}  "
              f"Temp={bc['Temp']:.2f}C")
        if vc:
            print(f"    V_required={v_req:.6f}  V_ok={v_ok}")
        else:
            print(f"    V_required={v_req:.6f}  (vel. constraint not applied for S=50)")
    else:
        print("  [WARN] No feasible solution found.")

    save_results(scenario, combined, bc, ind_max, ranges, out_dir)
    create_plots(scenario, combined, bc, ind_max, out_dir)
    print(f"  Saved -> {out_dir}")
    return combined, bc


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    print("\n" + "=" * 70)
    print("  ETMD MULTI-OBJECTIVE OPTIMIZATION  -  Optimization_3")
    print("  Objectives:  Maximize Flux  AND  Maximize HUE")
    print("  Constraint 1 (ALL): Membrane Surface Temp <= 80 C")
    print("  Constraint 2 (SELECTIVE): V > Flux*(L_m/h)/3.6e6  (h=2mm)")
    print("    Applied to: Lab S=110, Lab S=200, Large S=110, Large S=200")
    print("    REMOVED for: Lab S=50, Large S=50")
    print("  Lab Scale : Membrane Length FIXED = 5 m")
    print("  Methods: Weighted-Sum DE | NSGA-II | NSGA-III")
    print("=" * 70)
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_rows = []

    # ── LAB SCALE ────────────────────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("  LAB SCALE  (3 scenarios: S=50 [no vel.cst], S=110, S=200)")
    print("  Surrogates: Flux=CatBoost | HUE=LightGBM | Temp=CatBoost")
    print("=" * 70)
    try:
        lab_surr = build_lab_scale_surrogate(project_root)
        print("  [OK] Lab Scale surrogate loaded")
        lab_surr.check_training_ranges(
            os.path.join(project_root, 'lab_scale', '01_Preprocessing'))

        lab_out  = os.path.join(script_dir, 'results', 'lab_scale')
        lab_rows = []
        for sc in LAB_SCENARIOS:
            gc.collect()
            pareto, bc = run_scenario(sc, lab_surr, lab_out)
            if bc:
                lab_rows.append({
                    'Scenario'        : sc['title'],
                    'Salinity'        : sc['salinity'],
                    'Velocity (m/s)'  : round(bc['Velocity'], 6),
                    'Power (kW/m2)'   : round(bc['Power'], 4),
                    'Mem. Length (m)' : f"{bc['Membrane Length']:.4f} (FIXED)",
                    'Flux'            : round(bc['Flux'], 5),
                    'HUE'             : round(bc['HUE'], 5),
                    'Mem Temp (C)'    : round(bc['Temp'], 3),
                    'V_required'      : round(
                        vel_min_required(bc['Flux'], bc['Membrane Length'],
                                         sc['l_scale_factor']), 7),
                    'Pareto pts'      : len(pareto),
                    'Vel.Constraint'  : 'YES' if sc['vel_constraint'] else 'NO',
                    'Extrapolated'    : 'YES' if sc['salinity'] == 200.0 else 'NO',
                })
        if lab_rows:
            df = pd.DataFrame(lab_rows)
            df.to_csv(os.path.join(lab_out, 'ALL_SCENARIOS_SUMMARY.csv'), index=False)
            print("\n  --- LAB SCALE SUMMARY ---")
            print(df.to_string(index=False))
            all_rows.extend(lab_rows)
    except Exception as e:
        print(f"  [ERROR] Lab Scale: {e}")
        import traceback; traceback.print_exc()

    # ── LARGE SCALE ───────────────────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("  LARGE SCALE  (3 scenarios: S=50 [no vel.cst], S=110, S=200)")
    print("  Surrogate: ANN ensemble (all objectives)")
    print("=" * 70)
    try:
        large_surr = build_large_scale_surrogate(project_root)
        print("  [OK] Large Scale surrogate loaded")
        large_surr.check_training_ranges(
            os.path.join(project_root, 'large_scale', '01_Preprocessing'))

        large_out  = os.path.join(script_dir, 'results', 'large_scale')
        large_rows = []
        for sc in LARGE_SCENARIOS:
            gc.collect()
            pareto, bc = run_scenario(sc, large_surr, large_out)
            if bc:
                large_rows.append({
                    'Scenario'        : sc['title'],
                    'Salinity'        : sc['salinity'],
                    'Velocity (m/s)'  : round(bc['Velocity'], 6),
                    'Power (kW/m2)'   : round(bc['Power'], 4),
                    'Mem. Length(cm)' : round(bc['Membrane Length'], 4),
                    'Flux'            : round(bc['Flux'], 5),
                    'HUE'             : round(bc['HUE'], 5),
                    'Mem Temp (C)'    : round(bc['Temp'], 3),
                    'V_required'      : round(
                        vel_min_required(bc['Flux'], bc['Membrane Length'],
                                         sc['l_scale_factor']), 7),
                    'Pareto pts'      : len(pareto),
                    'Vel.Constraint'  : 'YES' if sc['vel_constraint'] else 'NO',
                })
        if large_rows:
            df = pd.DataFrame(large_rows)
            df.to_csv(os.path.join(large_out, 'ALL_SCENARIOS_SUMMARY.csv'), index=False)
            print("\n  --- LARGE SCALE SUMMARY ---")
            print(df.to_string(index=False))
            all_rows.extend(large_rows)
    except Exception as e:
        print(f"  [ERROR] Large Scale: {e}")
        import traceback; traceback.print_exc()

    # ── GLOBAL SUMMARY ────────────────────────────────────────────────────────
    if all_rows:
        pd.DataFrame(all_rows).to_csv(
            os.path.join(script_dir, 'results', 'GLOBAL_SUMMARY.csv'),
            index=False)

    print("\n\n" + "=" * 70)
    print("  OPTIMIZATION COMPLETE")
    print(f"  End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  Results: optimization/results/")
    print("=" * 70)


if __name__ == '__main__':
    main()

"""
Surrogate Model Wrapper for ETMD Multi-Objective Optimization
=============================================================
Loads pre-trained ML models and provides a unified prediction interface.

Feature generation order (38 features) exactly matches training:
  [0-3]   Original:    Salinity, Velocity, Power, Membrane Length
  [4-7]   Squared:     S², V², P², M²
  [8-11]  Cubed:       S³, V³, P³, M³
  [12-17] Products:    S×V, S×P, S×M, V×P, V×M, P×M
  [18-29] Ratios:      S/V, S/P, S/M, V/S, V/P, V/M, P/S, P/V, P/M, M/S, M/V, M/P
  [30-33] Square root: √S, √V, √P, √M
  [34-37] Logarithm:   log(1+S), log(1+V), log(1+P), log(1+M)

Models used per dataset (selected by 10-fold CV):
  Lab Scale:   Flux=CatBoost, HUE=LightGBM, Recovery=RF, MemTemp=CatBoost
  Large Scale: All objectives = ANN ensemble
"""

import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

TARGETS = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_features(S, V, P, M):
    """
    Generate all 38 engineered features from the 4 raw inputs.
    Order MUST match exactly what was used during training.

    Parameters
    ----------
    S : Salinity
    V : Velocity
    P : Power
    M : Membrane Length

    Returns
    -------
    np.ndarray of shape (38,)
    """
    eps = 1e-6
    feats = [
        # --- Original (indices 0-3) ---
        S, V, P, M,
        # --- Squared (indices 4-7) ---
        S**2, V**2, P**2, M**2,
        # --- Cubed (indices 8-11) ---
        S**3, V**3, P**3, M**3,
        # --- Products, upper triangle (indices 12-17) ---
        S*V, S*P, S*M,   # pairs with S
        V*P, V*M,         # pairs with V (after S)
        P*M,              # pair  with P (after V)
        # --- Ratios (indices 18-29) ---
        # S as numerator (skip S÷S)
        S/(V+eps), S/(P+eps), S/(M+eps),
        # V as numerator
        V/(S+eps), V/(P+eps), V/(M+eps),
        # P as numerator
        P/(S+eps), P/(V+eps), P/(M+eps),
        # M as numerator
        M/(S+eps), M/(V+eps), M/(P+eps),
        # --- Square root (indices 30-33) ---
        np.sqrt(abs(S)), np.sqrt(abs(V)), np.sqrt(abs(P)), np.sqrt(abs(M)),
        # --- Logarithm (indices 34-37) ---
        np.log1p(abs(S)), np.log1p(abs(V)), np.log1p(abs(P)), np.log1p(abs(M)),
    ]
    return np.array(feats, dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# SURROGATE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class Surrogate:
    """
    Unified surrogate model for all 4 objectives.
    Wraps pre-trained models, scalers, and SHAP-selected feature indices.
    """

    def __init__(self, name=''):
        self.name    = name
        self.models  = {}   # obj -> model (or list of models for ANN ensemble)
        self.scalers = {}   # obj -> RobustScaler
        self.indices = {}   # obj -> array of selected feature indices
        self.types   = {}   # obj -> 'single' | 'ann'
        self._loaded = []

    def load_objective(self, obj, model_dir, model_type='single'):
        """
        Load model, scaler, and feature indices for one objective.

        Parameters
        ----------
        obj        : objective name, e.g. 'Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.'
        model_dir  : directory containing {obj}_model.pkl etc.
        model_type : 'single' for RF/XGB/LGBM/CAT/ERT, 'ann' for ANN ensemble (5 models)
        """
        scaler_path  = os.path.join(model_dir, f"{obj}_scaler.pkl")
        indices_path = os.path.join(model_dir, f"{obj}_selected_indices.npy")

        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")
        if not os.path.exists(indices_path):
            raise FileNotFoundError(f"Indices not found: {indices_path}")

        self.scalers[obj] = joblib.load(scaler_path)
        self.indices[obj] = np.load(indices_path)
        self.types[obj]   = model_type

        if model_type == 'ann':
            models = []
            for i in range(5):
                path = os.path.join(model_dir, f"{obj}_model_{i}.pkl")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"ANN model not found: {path}")
                models.append(joblib.load(path))
            self.models[obj] = models
        else:
            path = os.path.join(model_dir, f"{obj}_model.pkl")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model not found: {path}")
            self.models[obj] = joblib.load(path)

        self._loaded.append(obj)

    def predict(self, S, V, P, M):
        """
        Predict all loaded objectives for given input (S, V, P, M).

        Returns
        -------
        dict: {obj_name: float}
        """
        feats = generate_features(S, V, P, M).reshape(1, -1)
        result = {}

        for obj in self._loaded:
            idx     = self.indices[obj]
            x_sel   = feats[:, idx]
            x_sc    = self.scalers[obj].transform(x_sel)

            if self.types[obj] == 'ann':
                val = float(np.mean([m.predict(x_sc)[0] for m in self.models[obj]]))
            else:
                val = float(self.models[obj].predict(x_sc)[0])

            result[obj] = val

        return result

    def check_training_ranges(self, preproc_dir):
        """
        Load training data and print actual input ranges.
        Useful to warn about potential extrapolation in optimization.
        """
        x_path = os.path.join(preproc_dir, 'X_trainval.npy')
        if not os.path.exists(x_path):
            print("    [WARN] Could not find X_trainval.npy to check ranges")
            return None

        X = np.load(x_path)
        names = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
        ranges = {}
        print(f"\n    Training data input ranges ({self.name}):")
        for i, n in enumerate(names):
            lo, hi = X[:, i].min(), X[:, i].max()
            ranges[n] = (lo, hi)
            print(f"      {n:20s}: [{lo:.5f}, {hi:.5f}]")

        y_path = os.path.join(preproc_dir, 'y_trainval.npy')
        if os.path.exists(y_path):
            Y = np.load(y_path)
            obj_names = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
            print(f"    Training data objective ranges:")
            for i, n in enumerate(obj_names):
                lo, hi = Y[:, i].min(), Y[:, i].max()
                print(f"      {n:30s}: [{lo:.4f}, {hi:.4f}]")

        return ranges


# ─────────────────────────────────────────────────────────────────────────────
# FACTORY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_lab_scale_surrogate(project_root):
    """
    Build surrogate for Lab Scale data using best model per objective:
      Flux     → CatBoost
      HUE      → LightGBM
      Recovery → RF      
      MemTemp  → CatBoost  [used as constraint]
    """
    base = os.path.join(project_root, 'lab_scale')

    surr = Surrogate(name='Lab Scale')
    surr.load_objective('Flux',
        os.path.join(base, '05_CatBoost', 'results', 'models'), 'single')
    surr.load_objective('HUE',
        os.path.join(base, '04_LightGBM', 'results', 'models'), 'single')
    surr.load_objective('Recovery',
        os.path.join(base, '02_RF', 'results', 'models'), 'single')
    surr.load_objective('Membrane Surface Temp.',
        os.path.join(base, '05_CatBoost', 'results', 'models'), 'single')

    return surr


def build_large_scale_surrogate(project_root):
    """
    Build surrogate for Large Scale data using ANN ensemble for all objectives:
      Flux              → ANN
      HUE               → ANN
      Recovery          → ANN
      Membrane Surface Temp. → ANN  [used as constraint]
    """
    base    = os.path.join(project_root, 'large_scale')
    ann_dir = os.path.join(base, '07_ANN', 'results', 'models')

    surr = Surrogate(name='Large Scale')
    for obj in TARGETS:
        surr.load_objective(obj, ann_dir, 'ann')

    return surr

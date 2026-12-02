"""
ANN (MLP Ensemble) Training with SHAP-Selected Features
New Reviewed Data - Uses Velocity instead of Feed Flowrate.

Uses XGBoost SHAP-selected feature indices (must run 03_XGB first).
Trains ensemble of 5 MLPRegressor models per objective.
Techniques: L2 regularization, early stopping, adaptive LR, ensemble averaging.

IMPORTANT: Run 03_XGB/train_xgb.py BEFORE this script.
"""

import numpy as np
import pandas as pd
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300


class ANNTrainer:

    def __init__(self,
                 data_dir='../01_Preprocessing',
                 shap_dir='../03_XGB/results',
                 output_dir='results'):
        self.data_dir = data_dir
        self.shap_dir = shap_dir
        self.output_dir = output_dir
        self.X_trainval = None
        self.y_trainval = None
        self.X_test = None
        self.y_test = None
        self.fold_data = None
        self.feature_names = None
        self.target_names = None
        self.selected_features = {}
        self.results = {}
        self.ensemble_models = {}
        self.scalers = {}

    def load_data(self):
        print("=" * 80)
        print("LOADING DATA")
        print("=" * 80)
        self.X_trainval = np.load(f'{self.data_dir}/X_trainval.npy')
        self.X_test = np.load(f'{self.data_dir}/X_test.npy')
        self.y_trainval = np.load(f'{self.data_dir}/y_trainval.npy')
        self.y_test = np.load(f'{self.data_dir}/y_test.npy')
        self.feature_names = np.load(f'{self.data_dir}/feature_names.npy', allow_pickle=True)
        self.target_names = np.load(f'{self.data_dir}/target_names.npy', allow_pickle=True)
        with open(f'{self.data_dir}/cv_fold_indices.json', 'r') as f:
            self.fold_data = json.load(f)
        print(f"[OK] X_trainval: {self.X_trainval.shape}")
        print(f"[OK] X_test:     {self.X_test.shape}")
        print(f"[OK] CV folds:   {self.fold_data['n_folds']}")

    def load_shap_features(self):
        print("\n" + "=" * 80)
        print("LOADING SHAP-SELECTED FEATURES FROM XGBOOST")
        print("=" * 80)
        for obj in self.target_names:
            idx_path = f'{self.shap_dir}/models/{obj}_selected_indices.npy'
            if not os.path.exists(idx_path):
                raise FileNotFoundError(
                    f"SHAP indices not found: {idx_path}\n"
                    "Please run 03_XGB/train_xgb.py first."
                )
            indices = np.load(idx_path)
            self.selected_features[obj] = indices
            print(f"[{obj}] Loaded {len(indices)} SHAP-selected features")
        print(f"\n[OK] Using XGBoost SHAP features for dimension reduction")

    def calculate_metrics(self, y_true, y_pred):
        return {
            'R2': float(r2_score(y_true, y_pred)),
            'MAE': float(mean_absolute_error(y_true, y_pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred)))
        }

    def _create_ann_model(self, random_state=42):
        return MLPRegressor(
            hidden_layer_sizes=(32, 16, 8),
            activation='relu',
            solver='adam',
            alpha=0.01,
            batch_size=16,
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            random_state=random_state,
            verbose=False
        )

    def train_ensemble(self, objective_idx, objective_name, n_models=5):
        print(f"\n{'=' * 80}")
        print(f"TRAINING ANN ENSEMBLE: {objective_name.upper()}")
        print(f"{'=' * 80}")

        y_tv = self.y_trainval[:, objective_idx]
        y_te = self.y_test[:, objective_idx]

        selected_indices = self.selected_features[objective_name]
        X_tv_sel = self.X_trainval[:, selected_indices]
        X_te_sel = self.X_test[:, selected_indices]

        print(f"[INFO] {len(selected_indices)} SHAP-selected features")
        print(f"[INFO] Ensemble of {n_models} MLP models")
        print(f"[INFO] Architecture: {len(selected_indices)} -> 32 -> 16 -> 8 -> 1")
        print(f"[INFO] Techniques: L2 reg (alpha=0.01), Early stopping, Adaptive LR, Adam")

        scaler = RobustScaler()
        X_tv_sc = scaler.fit_transform(X_tv_sel)
        X_te_sc = scaler.transform(X_te_sel)
        self.scalers[objective_name] = scaler

        # Train ensemble members
        ensemble = []
        random_seeds = [42, 123, 456, 789, 1234]
        for i in range(n_models):
            print(f"\n  [Model {i+1}/{n_models}] Training (seed={random_seeds[i]})...")
            model = self._create_ann_model(random_state=random_seeds[i])
            model.fit(X_tv_sc, y_tv)
            # Quick check on last fold
            vi = self.fold_data['folds'][9]['val_idx']
            val_r2 = r2_score(y_tv[vi], model.predict(X_tv_sc[vi]))
            print(f"    Val R2: {val_r2:.4f} | Iterations: {model.n_iter_}")
            ensemble.append(model)

        self.ensemble_models[objective_name] = ensemble

        # 10-fold CV evaluation
        print(f"\n[EVALUATING ENSEMBLE - 10-FOLD CV]")
        cv_preds = np.zeros(len(y_tv))
        fold_scores = []
        for fi in self.fold_data['folds']:
            vi = fi['val_idx']
            X_vf = X_tv_sc[vi]
            y_vf = y_tv[vi]
            preds = np.mean([m.predict(X_vf) for m in ensemble], axis=0)
            cv_preds[vi] = preds
            fold_scores.append(r2_score(y_vf, preds))

        cv_m = self.calculate_metrics(y_tv, cv_preds)
        print(f"  CV R2:   {cv_m['R2']:.4f} (folds avg: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f})")

        # Test
        test_preds = np.mean([m.predict(X_te_sc) for m in ensemble], axis=0)
        test_m = self.calculate_metrics(y_te, test_preds)
        print(f"  Test R2: {test_m['R2']:.4f} | MAE: {test_m['MAE']:.4f} | RMSE: {test_m['RMSE']:.4f}")

        self.results[objective_name] = {
            'cv_predictions': cv_preds,
            'test_predictions': test_preds,
            'cv_metrics': cv_m,
            'test_metrics': test_m,
            'fold_scores': fold_scores,
            'n_features': int(len(selected_indices)),
            'n_models': n_models
        }

    def save_results(self):
        print(f"\n{'=' * 80}\nSAVING RESULTS\n{'=' * 80}")
        dirs = {k: f'{self.output_dir}/{k}' for k in ['models', 'predictions', 'metrics']}
        for d in [self.output_dir] + list(dirs.values()):
            os.makedirs(d, exist_ok=True)

        log = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'algorithm': 'ANN Ensemble',
            'data_source': self.data_dir,
            'shap_source': self.shap_dir,
            'n_samples_trainval': int(len(self.X_trainval)),
            'n_samples_test': int(len(self.X_test)),
            'cv_folds': self.fold_data['n_folds'],
            'objectives': {}
        }

        for obj in self.target_names:
            for i, m in enumerate(self.ensemble_models[obj]):
                joblib.dump(m, f"{dirs['models']}/{obj}_model_{i}.pkl")
            joblib.dump(self.scalers[obj], f"{dirs['models']}/{obj}_scaler.pkl")
            np.save(f"{dirs['models']}/{obj}_selected_indices.npy",
                    self.selected_features[obj])

            r = self.results[obj]
            obj_idx = list(self.target_names).index(obj)
            pd.DataFrame({
                'True': self.y_trainval[:, obj_idx],
                'Predicted': r['cv_predictions']
            }).to_csv(f"{dirs['predictions']}/{obj}_cv_predictions.csv", index=False)
            pd.DataFrame({
                'True': self.y_test[:, obj_idx],
                'Predicted': r['test_predictions']
            }).to_csv(f"{dirs['predictions']}/{obj}_test_predictions.csv", index=False)
            pd.DataFrame({
                'Fold': range(1, self.fold_data['n_folds'] + 1),
                'R2': r['fold_scores']
            }).to_csv(f"{dirs['metrics']}/{obj}_fold_metrics.csv", index=False)

            log['objectives'][obj] = {
                'n_features': r['n_features'],
                'n_models_ensemble': r['n_models'],
                'cv_metrics': r['cv_metrics'],
                'test_metrics': r['test_metrics']
            }

        with open(f'{self.output_dir}/training_log.json', 'w') as f:
            json.dump(log, f, indent=2)
        print(f"[OK] All results saved to '{self.output_dir}/'")

    def create_visualizations(self):
        print(f"\n{'=' * 80}\nCREATING VISUALIZATIONS\n{'=' * 80}")
        figs_dir = f'{self.output_dir}/figures'
        os.makedirs(figs_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 4, figsize=(18, 9))
        for idx, obj in enumerate(self.target_names):
            obj_idx = list(self.target_names).index(obj)
            r = self.results[obj]

            # CV
            ax = axes[0, idx]
            y_true_cv = self.y_trainval[:, obj_idx]
            y_pred_cv = r['cv_predictions']
            ax.scatter(y_true_cv, y_pred_cv, alpha=0.6, s=40,
                       edgecolors='black', linewidth=0.5, color='purple')
            mn, mx = min(y_true_cv.min(), y_pred_cv.min()), max(y_true_cv.max(), y_pred_cv.max())
            ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect')
            ax.set_title(f'{obj}\nCV R2={r["cv_metrics"]["R2"]:.3f}', fontsize=11, fontweight='bold')
            ax.set_xlabel('True'); ax.set_ylabel('Predicted')
            ax.legend(fontsize=8); ax.grid(alpha=0.3)

            # Test
            ax = axes[1, idx]
            y_true_te = self.y_test[:, obj_idx]
            y_pred_te = r['test_predictions']
            ax.scatter(y_true_te, y_pred_te, alpha=0.6, s=40,
                       edgecolors='black', linewidth=0.5, color='orange')
            mn, mx = min(y_true_te.min(), y_pred_te.min()), max(y_true_te.max(), y_pred_te.max())
            ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect')
            ax.set_title(f'{obj}\nTest R2={r["test_metrics"]["R2"]:.3f}', fontsize=11, fontweight='bold')
            ax.set_xlabel('True'); ax.set_ylabel('Predicted')
            ax.legend(fontsize=8); ax.grid(alpha=0.3)

        axes[0, 0].text(-0.15, 0.5, 'Cross-Validation',
                        transform=axes[0, 0].transAxes,
                        fontsize=12, fontweight='bold', rotation=90, va='center')
        axes[1, 0].text(-0.15, 0.5, 'Test Set',
                        transform=axes[1, 0].transAxes,
                        fontsize=12, fontweight='bold', rotation=90, va='center')

        plt.suptitle('ANN Ensemble Predictions', fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(f'{figs_dir}/predictions_scatter.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OK] Visualizations saved to '{figs_dir}/'")

    def run_complete_pipeline(self, n_models=5):
        print("\n" + "=" * 80)
        print("ANN (MLP) ENSEMBLE TRAINING")
        print("New Reviewed Data | Velocity replaces Feed Flowrate")
        print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

        self.load_data()
        self.load_shap_features()

        for idx, obj in enumerate(self.target_names):
            self.train_ensemble(idx, obj, n_models=n_models)

        self.save_results()
        self.create_visualizations()

        print("\n" + "=" * 80)
        print("FINAL SUMMARY - ANN ENSEMBLE")
        print("=" * 80)
        print(f"\n{'Objective':<30} | {'Features':>8} | {'Models':>6} | {'CV R2':>6} | {'Test R2':>7}")
        print("-" * 70)
        for obj in self.target_names:
            r = self.results[obj]
            print(f"{obj:<30} | {r['n_features']:>8d} | {r['n_models']:>6d} | "
                  f"{r['cv_metrics']['R2']:>6.3f} | {r['test_metrics']['R2']:>7.3f}")
        avg = np.mean([self.results[o]['test_metrics']['R2'] for o in self.target_names])
        print(f"\n  Average Test R2: {avg:.4f}")
        print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    trainer = ANNTrainer(
        data_dir=os.path.join(script_dir, '../01_Preprocessing'),
        shap_dir=os.path.join(script_dir, '../03_XGB/results'),
        output_dir=os.path.join(script_dir, 'results')
    )
    trainer.run_complete_pipeline(n_models=5)

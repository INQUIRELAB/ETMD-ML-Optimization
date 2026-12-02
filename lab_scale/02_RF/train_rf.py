"""
SHAP-Based Feature Selection and Random Forest Training
New Reviewed Data - Uses Velocity instead of Feed Flowrate.

Pipeline:
1. Train RF with ALL 38 candidate features -> compute SHAP values
2. Select features at 90% cumulative SHAP importance
3. Retrain RF with selected features -> 10-fold CV + test evaluation
4. Save models, predictions, metrics, visualizations
"""

import numpy as np
import pandas as pd
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import shap
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300


class SHAPBasedRFTrainer:

    def __init__(self, data_dir='../01_Preprocessing', output_dir='results'):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.X_trainval = None
        self.y_trainval = None
        self.X_test = None
        self.y_test = None
        self.fold_data = None
        self.feature_names = None
        self.target_names = None
        self.all_features_results = {}
        self.selected_features_results = {}
        self.selected_features = {}
        self.shap_values = {}
        self.models = {}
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
        print(f"[OK] Features:   {len(self.feature_names)}")
        print(f"[OK] Targets:    {list(self.target_names)}")
        print(f"[OK] CV folds:   {self.fold_data['n_folds']}")

    def calculate_metrics(self, y_true, y_pred):
        return {
            'R2': float(r2_score(y_true, y_pred)),
            'MAE': float(mean_absolute_error(y_true, y_pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred)))
        }

    def _make_model(self):
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            n_jobs=-1,
            random_state=42
        )

    def train_with_all_features(self, objective_idx, objective_name):
        print(f"\n{'=' * 80}")
        print(f"PHASE 1: {objective_name.upper()} - ALL {len(self.feature_names)} FEATURES")
        print(f"{'=' * 80}")

        y_tv = self.y_trainval[:, objective_idx]
        y_te = self.y_test[:, objective_idx]

        scaler = RobustScaler()
        X_tv_sc = scaler.fit_transform(self.X_trainval)

        model = RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=5,
            min_samples_leaf=2, max_features='sqrt', n_jobs=-1,
            random_state=42, oob_score=True
        )
        model.fit(X_tv_sc, y_tv)
        print(f"   [OK] Trained | OOB: {model.oob_score_:.4f}")

        # 10-fold CV
        fold_scores = []
        for fi in self.fold_data['folds']:
            ti, vi = np.array(fi['train_idx']), np.array(fi['val_idx'])
            sc = RobustScaler()
            Xtr = sc.fit_transform(self.X_trainval[ti])
            Xvl = sc.transform(self.X_trainval[vi])
            m = self._make_model()
            m.fit(Xtr, y_tv[ti])
            fold_scores.append(r2_score(y_tv[vi], m.predict(Xvl)))

        cv_mean, cv_std = float(np.mean(fold_scores)), float(np.std(fold_scores))
        print(f"   [OK] CV R2: {cv_mean:.4f} +/- {cv_std:.4f}")

        # Test metrics
        X_te_sc = scaler.transform(self.X_test)
        test_m = self.calculate_metrics(y_te, model.predict(X_te_sc))
        print(f"   [OK] Test R2: {test_m['R2']:.4f}")

        # SHAP
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_tv_sc)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'SHAP_Importance': mean_abs
        }).sort_values('SHAP_Importance', ascending=False)

        print(f"\n   Top 10 features:")
        for _, row in importance_df.head(10).iterrows():
            print(f"      {row['Feature']}: {row['SHAP_Importance']:.4f}")

        self.shap_values[objective_name] = {
            'values': shap_vals,
            'importance_df': importance_df,
            'mean_abs_shap': mean_abs
        }
        self.all_features_results[objective_name] = {
            'cv_r2_mean': cv_mean, 'cv_r2_std': cv_std,
            'test_r2': test_m['R2'], 'test_mae': test_m['MAE'],
            'test_rmse': test_m['RMSE'],
            'n_features': int(len(self.feature_names)),
            'oob_score': float(model.oob_score_)
        }
        return importance_df

    def select_features_by_shap(self, objective_name, threshold=0.90):
        print(f"\n{'=' * 80}")
        print(f"PHASE 2: SELECTING FEATURES FOR {objective_name.upper()} (threshold={threshold*100:.0f}%)")
        print(f"{'=' * 80}")

        imp_df = self.shap_values[objective_name]['importance_df'].copy()
        total = imp_df['SHAP_Importance'].sum()
        imp_df['Cumulative_Pct'] = imp_df['SHAP_Importance'].cumsum() / total

        selected = imp_df[imp_df['Cumulative_Pct'] <= threshold]
        if len(selected) < len(imp_df):
            selected = imp_df.iloc[:len(selected) + 1]
        if len(selected) < 4:
            selected = imp_df.head(4)

        names = selected['Feature'].tolist()
        indices = [list(self.feature_names).index(f) for f in names]
        actual_pct = float(selected['SHAP_Importance'].sum() / total)

        print(f"   [OK] Selected {len(names)} features (from {len(self.feature_names)})")
        print(f"   [OK] Captured importance: {actual_pct * 100:.1f}%")
        for i, (_, row) in enumerate(selected.iterrows(), 1):
            print(f"   {i:2d}. {row['Feature']}: {row['SHAP_Importance']:.4f}")

        self.selected_features[objective_name] = {
            'names': names, 'indices': indices,
            'n_selected': len(names),
            'n_dropped': int(len(self.feature_names)) - len(names),
            'cumulative_pct': actual_pct,
            'importance_df': selected
        }
        return names, indices

    def train_with_selected_features(self, objective_idx, objective_name):
        print(f"\n{'=' * 80}")
        print(f"PHASE 3: {objective_name.upper()} - SELECTED FEATURES")
        print(f"{'=' * 80}")

        idx = self.selected_features[objective_name]['indices']
        X_tv_sel = self.X_trainval[:, idx]
        X_te_sel = self.X_test[:, idx]
        y_tv = self.y_trainval[:, objective_idx]
        y_te = self.y_test[:, objective_idx]

        print(f"   [OK] {len(idx)} features | Sample-to-feature ratio: {len(y_tv)/len(idx):.1f}:1")

        # 10-fold CV
        fold_scores, fold_preds, fold_true = [], [], []
        for fi in self.fold_data['folds']:
            ti, vi = np.array(fi['train_idx']), np.array(fi['val_idx'])
            sc = RobustScaler()
            Xtr = sc.fit_transform(X_tv_sel[ti])
            Xvl = sc.transform(X_tv_sel[vi])
            m = self._make_model()
            m.fit(Xtr, y_tv[ti])
            pred = m.predict(Xvl)
            fold_scores.append(r2_score(y_tv[vi], pred))
            fold_preds.extend(pred.tolist())
            fold_true.extend(y_tv[vi].tolist())

        cv_mean, cv_std = float(np.mean(fold_scores)), float(np.std(fold_scores))
        for i, s in enumerate(fold_scores, 1):
            print(f"   Fold {i:2d}: R2 = {s:.4f}")
        print(f"   [OK] CV R2: {cv_mean:.4f} +/- {cv_std:.4f}")

        # Final model
        scaler_final = RobustScaler()
        X_tv_sc = scaler_final.fit_transform(X_tv_sel)
        final_model = RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=5,
            min_samples_leaf=2, max_features='sqrt', n_jobs=-1,
            random_state=42, oob_score=True
        )
        final_model.fit(X_tv_sc, y_tv)
        print(f"   [OK] Final model OOB: {final_model.oob_score_:.4f}")

        # Test
        test_m = self.calculate_metrics(y_te, final_model.predict(scaler_final.transform(X_te_sel)))
        print(f"   [OK] Test R2: {test_m['R2']:.4f} | MAE: {test_m['MAE']:.4f} | RMSE: {test_m['RMSE']:.4f}")

        self.selected_features_results[objective_name] = {
            'cv_r2_mean': cv_mean, 'cv_r2_std': cv_std,
            'cv_fold_scores': fold_scores,
            'test_r2': test_m['R2'], 'test_mae': test_m['MAE'], 'test_rmse': test_m['RMSE'],
            'n_features': len(idx),
            'oob_score': float(final_model.oob_score_),
            'cv_predictions': fold_preds, 'cv_true': fold_true,
            'test_predictions': final_model.predict(scaler_final.transform(X_te_sel)).tolist(),
            'test_true': y_te.tolist()
        }
        self.models[objective_name] = final_model
        self.scalers[objective_name] = scaler_final
        return cv_mean, test_m['R2']

    def save_all_results(self):
        print(f"\n{'=' * 80}\nSAVING ALL RESULTS\n{'=' * 80}")
        dirs = {
            'models': f'{self.output_dir}/models',
            'predictions': f'{self.output_dir}/predictions',
            'metrics': f'{self.output_dir}/metrics',
            'shap': f'{self.output_dir}/shap',
            'figures': f'{self.output_dir}/figures'
        }
        for d in [self.output_dir] + list(dirs.values()):
            os.makedirs(d, exist_ok=True)

        for obj in self.target_names:
            joblib.dump(self.models[obj], f"{dirs['models']}/{obj}_model.pkl")
            joblib.dump(self.scalers[obj], f"{dirs['models']}/{obj}_scaler.pkl")
            np.save(f"{dirs['models']}/{obj}_selected_indices.npy",
                    self.selected_features[obj]['indices'])
            r = self.selected_features_results[obj]
            pd.DataFrame({'True': r['cv_true'], 'Predicted': r['cv_predictions']}).to_csv(
                f"{dirs['predictions']}/{obj}_cv_predictions.csv", index=False)
            pd.DataFrame({'True': r['test_true'], 'Predicted': r['test_predictions']}).to_csv(
                f"{dirs['predictions']}/{obj}_test_predictions.csv", index=False)
            pd.DataFrame({'Fold': range(1, 11), 'R2': r['cv_fold_scores']}).to_csv(
                f"{dirs['metrics']}/{obj}_fold_metrics.csv", index=False)
            self.shap_values[obj]['importance_df'].to_csv(
                f"{dirs['shap']}/{obj}_shap_importance.csv", index=False)
            pd.DataFrame({'Feature': self.selected_features[obj]['names'],
                          'Index': self.selected_features[obj]['indices']}).to_csv(
                f"{dirs['shap']}/{obj}_selected_features.csv", index=False)

        log = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'algorithm': 'Random Forest',
            'data_source': self.data_dir,
            'n_samples_trainval': int(len(self.X_trainval)),
            'n_samples_test': int(len(self.X_test)),
            'n_candidate_features': int(len(self.feature_names)),
            'cv_folds': self.fold_data['n_folds'],
            'objectives': {}
        }
        for obj in self.target_names:
            log['objectives'][obj] = {
                'n_features_all': int(self.all_features_results[obj]['n_features']),
                'n_features_selected': int(self.selected_features_results[obj]['n_features']),
                'cv_metrics_all': {
                    'R2': self.all_features_results[obj]['cv_r2_mean'],
                    'MAE': self.all_features_results[obj].get('test_mae', 0.0),
                    'RMSE': self.all_features_results[obj].get('test_rmse', 0.0)
                },
                'test_metrics_all': {
                    'R2': self.all_features_results[obj]['test_r2'],
                    'MAE': self.all_features_results[obj]['test_mae'],
                    'RMSE': self.all_features_results[obj]['test_rmse']
                },
                'cv_metrics_selected': {
                    'R2': self.selected_features_results[obj]['cv_r2_mean'],
                    'MAE': self.selected_features_results[obj]['test_mae'],
                    'RMSE': self.selected_features_results[obj]['test_rmse']
                },
                'test_metrics_selected': {
                    'R2': self.selected_features_results[obj]['test_r2'],
                    'MAE': self.selected_features_results[obj]['test_mae'],
                    'RMSE': self.selected_features_results[obj]['test_rmse']
                },
                'selected_features': self.selected_features[obj]['names']
            }
        with open(f'{self.output_dir}/training_log.json', 'w') as f:
            json.dump(log, f, indent=2)
        print(f"[OK] All results saved to '{self.output_dir}/'")

    def create_visualizations(self):
        print(f"\n{'=' * 80}\nCREATING VISUALIZATIONS\n{'=' * 80}")
        figs_dir = f'{self.output_dir}/figures'
        os.makedirs(figs_dir, exist_ok=True)

        # SHAP importance bars per objective
        for obj in self.target_names:
            fig, ax = plt.subplots(figsize=(10, 8))
            imp = self.shap_values[obj]['importance_df'].head(15)
            y_pos = np.arange(len(imp))
            ax.barh(y_pos, imp['SHAP_Importance'], color='#3498db', alpha=0.8)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(imp['Feature'])
            ax.invert_yaxis()
            ax.set_xlabel('Mean |SHAP Value|', fontweight='bold')
            n_sel = self.selected_features[obj]['n_selected']
            pct = self.selected_features[obj]['cumulative_pct']
            ax.axhline(y=n_sel - 0.5, color='red', linestyle='--', linewidth=2,
                       label=f'Cutoff ({n_sel} features, {pct * 100:.0f}%)')
            ax.legend(loc='lower right')
            ax.set_title(f'RF | {obj}\nSHAP Feature Importance (Top 15)', fontweight='bold', fontsize=13)
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{figs_dir}/{obj}_shap_importance.png', dpi=300, bbox_inches='tight')
            plt.close()

        # Prediction scatter plots
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for idx, obj in enumerate(self.target_names):
            r = self.selected_features_results[obj]
            for row, (true, pred, label, r2) in enumerate([
                (r['cv_true'], r['cv_predictions'], 'CV', r['cv_r2_mean']),
                (r['test_true'], r['test_predictions'], 'Test', r['test_r2'])
            ]):
                ax = axes[row, idx]
                color = '#3498db' if row == 0 else '#e74c3c'
                ax.scatter(true, pred, alpha=0.6, s=40, color=color)
                mn, mx = min(min(true), min(pred)), max(max(true), max(pred))
                ax.plot([mn, mx], [mn, mx], 'r--', lw=2)
                ax.set_xlabel('True', fontweight='bold')
                ax.set_ylabel('Predicted', fontweight='bold')
                ax.set_title(f'{obj}\n{label} R2={r2:.3f}', fontweight='bold')
                ax.grid(True, alpha=0.3)
        plt.suptitle('RF - Predictions (SHAP-Selected Features)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{figs_dir}/predictions_scatter.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Feature selection heatmap
        fig, ax = plt.subplots(figsize=(14, 10))
        mat = np.zeros((len(self.feature_names), len(self.target_names)))
        for j, obj in enumerate(self.target_names):
            for i in self.selected_features[obj]['indices']:
                mat[i, j] = 1
        sns.heatmap(mat, cmap='YlGn', xticklabels=self.target_names,
                    yticklabels=self.feature_names, cbar_kws={'label': 'Selected'}, ax=ax)
        ax.set_title('Feature Selection Matrix (Green = Selected)', fontweight='bold', fontsize=13)
        plt.tight_layout()
        plt.savefig(f'{figs_dir}/feature_selection_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[OK] Visualizations saved to '{figs_dir}/'")

    def run_complete_pipeline(self):
        print("\n" + "=" * 80)
        print("SHAP-BASED FEATURE SELECTION AND RANDOM FOREST TRAINING")
        print("New Reviewed Data | Velocity replaces Feed Flowrate")
        print("=" * 80)
        self.load_data()
        for idx, obj in enumerate(self.target_names):
            self.train_with_all_features(idx, obj)
            self.select_features_by_shap(obj, threshold=0.90)
            self.train_with_selected_features(idx, obj)
        self.save_all_results()
        self.create_visualizations()
        print("\n" + "=" * 80)
        print("FINAL SUMMARY - RANDOM FOREST")
        print("=" * 80)
        print(f"\n{'Objective':<30} | {'Features':>8} | {'CV R2':>6} | {'Test R2':>7}")
        print("-" * 60)
        for obj in self.target_names:
            r = self.selected_features_results[obj]
            print(f"{obj:<30} | {r['n_features']:>8d} | {r['cv_r2_mean']:>6.3f} | {r['test_r2']:>7.3f}")
        avg = np.mean([self.selected_features_results[o]['test_r2'] for o in self.target_names])
        print(f"\n  Average Test R2: {avg:.4f}")
        print("=" * 80)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    trainer = SHAPBasedRFTrainer(
        data_dir=os.path.join(script_dir, '../01_Preprocessing'),
        output_dir=os.path.join(script_dir, 'results')
    )
    trainer.run_complete_pipeline()

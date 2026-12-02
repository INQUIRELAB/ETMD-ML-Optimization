"""
Comprehensive Feature Engineering for SHAP-Based Feature Selection
Large Scale Data

Source: data/ETMD_CFD_Dataset.xlsx  |  Sheet: "Large Scale"

The "Large Scale" sheet contains:
  - Velocity [m/s] : already present as 'Velocity' column
  - Salinity, Power, Membrane Length as other input parameters
  - 106 samples total

Data splitting: random_state=42 (85% trainval / 15% test)
One small outlier accepted: Flux test min (1.384) slightly below train min (2.101).

Generates ALL 38 candidate features (same as Lab Scale / New_Reviewed_Data).
"""

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import KFold, train_test_split
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')


class ComprehensiveFeatureEngineer:
    """
    Creates comprehensive candidate features for SHAP-based selection.
    Large Scale sheet: Velocity column already present directly.
    """

    def __init__(self, data_path):
        self.data_path = data_path
        self.df_clean = None

        self.original_features = ['Salinity', 'Velocity', 'Power', 'Membrane Length']
        self.all_feature_names = []

        self.X_all = None
        self.y_all = None

        self.X_trainval = None
        self.y_trainval = None
        self.X_test = None
        self.y_test = None
        self.fold_data = None

        self.target_names = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']

    def load_and_clean_data(self):
        """Load and clean data from the 'Large Scale' sheet."""
        print("=" * 80)
        print("STEP 1: LOADING AND CLEANING DATA")
        print("=" * 80)
        print(f"  File:  {self.data_path}")
        print(f"  Sheet: Large Scale")

        # Read the 'Large Scale' sheet - skip the unit row (row index 1)
        df = pd.read_excel(self.data_path, sheet_name='Large Scale ', skiprows=[1])
        print("[OK] Loaded 'Large Scale' sheet, skipped unit row")

        # Strip all column names
        df.columns = [col.strip() for col in df.columns]

        # Drop fully empty columns
        df = df.dropna(axis=1, how='all')

        # Drop Unnamed columns with fewer than 5 values
        unnamed_cols = [col for col in df.columns if 'Unnamed' in str(col)]
        for col in unnamed_cols:
            if df[col].notna().sum() < 5:
                df = df.drop(columns=[col])

        # Keep only valid data rows (Runs column is numeric)
        if 'Runs' in df.columns:
            df = df[pd.to_numeric(df['Runs'], errors='coerce').notna()]
            df = df.reset_index(drop=True)

        # Convert all columns to numeric
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except Exception:
                pass

        # Verify Velocity column is present
        if 'Velocity' not in df.columns:
            raise ValueError(
                f"'Velocity' column not found in Large Scale sheet.\n"
                f"Available columns: {df.columns.tolist()}"
            )
        print(f"[OK] 'Velocity' column found directly in Large Scale sheet")

        # Select the 4 parameter columns and 4 objective columns
        obj_cols = ['Flux', 'HUE', 'Recovery', 'Membrane Surface Temp.']
        param_cols = ['Salinity', 'Velocity', 'Power', 'Membrane Length']

        for col in param_cols + obj_cols:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not found. Available: {df.columns.tolist()}")

        df = df[param_cols + obj_cols].copy()
        df = df.dropna()
        df = df.reset_index(drop=True)

        self.df_clean = df.copy()

        print(f"[OK] Data loaded: {df.shape[0]} samples")
        print(f"[OK] Input parameters: {self.original_features}")
        print(f"[OK] Targets: {self.target_names}")
        print(f"\nData ranges:")
        for col in self.original_features + self.target_names:
            print(f"  {col:35s}: [{df[col].min():.4f}, {df[col].max():.4f}]")

        return df

    def generate_all_candidate_features(self):
        """Generate ALL 38 candidate features (same as Lab Scale)"""
        print("\n" + "=" * 80)
        print("STEP 2: GENERATING ALL CANDIDATE FEATURES")
        print("=" * 80)

        df = self.df_clean.copy()
        features = pd.DataFrame()
        feature_names = []

        # Short names: S=Salinity, V=Velocity, P=Power, M=Membrane Length
        short_names = {'Salinity': 'S', 'Velocity': 'V',
                       'Power': 'P', 'Membrane Length': 'M'}

        # 1. Original features (4)
        print("\n1. Original features (4):")
        for col in self.original_features:
            features[col] = df[col]
            feature_names.append(col)
            print(f"   [OK] {col}")

        # 2. Polynomial features - Squared (4)
        print("\n2. Squared features (4):")
        for col in self.original_features:
            name = f"{short_names[col]}_squared"
            features[name] = df[col] ** 2
            feature_names.append(name)
            print(f"   [OK] {name} = {col}^2")

        # 3. Polynomial features - Cubed (4)
        print("\n3. Cubed features (4):")
        for col in self.original_features:
            name = f"{short_names[col]}_cubed"
            features[name] = df[col] ** 3
            feature_names.append(name)
            print(f"   [OK] {name} = {col}^3")

        # 4. Interaction features - Products (6)
        print("\n4. Interaction features - Products (6):")
        for i, col1 in enumerate(self.original_features):
            for col2 in self.original_features[i + 1:]:
                name = f"{short_names[col1]}_x_{short_names[col2]}"
                features[name] = df[col1] * df[col2]
                feature_names.append(name)
                print(f"   [OK] {name} = {col1} x {col2}")

        # 5. Ratio features (12)
        print("\n5. Ratio features (12):")
        for col1 in self.original_features:
            for col2 in self.original_features:
                if col1 != col2:
                    name = f"{short_names[col1]}_div_{short_names[col2]}"
                    features[name] = df[col1] / (df[col2] + 1e-6)
                    feature_names.append(name)
                    print(f"   [OK] {name} = {col1} / {col2}")

        # 6. Square root features (4)
        print("\n6. Square root features (4):")
        for col in self.original_features:
            name = f"{short_names[col]}_sqrt"
            features[name] = np.sqrt(np.abs(df[col]))
            feature_names.append(name)
            print(f"   [OK] {name} = sqrt({col})")

        # 7. Log features (4)
        print("\n7. Log features (4):")
        for col in self.original_features:
            name = f"{short_names[col]}_log"
            features[name] = np.log1p(np.abs(df[col]))
            feature_names.append(name)
            print(f"   [OK] {name} = log(1+{col})")

        self.all_feature_names = feature_names
        self.X_all = features.values
        self.y_all = df[self.target_names].values

        print("\n" + "-" * 80)
        print(f"[OK] TOTAL CANDIDATE FEATURES: {len(feature_names)}")
        print("-" * 80)
        print(f"  Original:     4 features (Salinity, Velocity, Power, Membrane Length)")
        print(f"  Squared:      4 features")
        print(f"  Cubed:        4 features")
        print(f"  Products:     6 features")
        print(f"  Ratios:      12 features")
        print(f"  Square root:  4 features")
        print(f"  Log:          4 features")
        print(f"  TOTAL:       {len(feature_names)} features")

        return features

    def create_cv_splits(self, test_size=0.15, n_folds=10, random_state=42):
        """Create train/test split and 10-fold CV indices"""
        print("\n" + "=" * 80)
        print("STEP 3: CREATING CV SPLITS")
        print("=" * 80)

        # Hold out test set
        self.X_trainval, self.X_test, self.y_trainval, self.y_test = train_test_split(
            self.X_all, self.y_all,
            test_size=test_size,
            random_state=random_state,
            shuffle=True
        )

        print(f"\n[OK] Test set held out (random_state={random_state}):")
        print(f"     Test:     {self.X_test.shape[0]} samples ({self.X_test.shape[0] / len(self.X_all) * 100:.1f}%)")
        print(f"     TrainVal: {self.X_trainval.shape[0]} samples ({self.X_trainval.shape[0] / len(self.X_all) * 100:.1f}%)")

        print(f"\n[INFO] Checking objective ranges (train vs test):")
        for i, t in enumerate(self.target_names):
            tr_min, tr_max = self.y_trainval[:, i].min(), self.y_trainval[:, i].max()
            te_min, te_max = self.y_test[:, i].min(), self.y_test[:, i].max()
            out = ""
            if te_min < tr_min:
                out += f" [minor outlier: test_min={te_min:.3f} < train_min={tr_min:.3f}]"
            if te_max > tr_max:
                out += f" [outlier: test_max={te_max:.3f} > train_max={tr_max:.3f}]"
            if not out:
                out = " [OK - within range]"
            print(f"  {t:30s}:{out}")

        # Create K-fold splits
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

        self.fold_data = {
            'n_folds': n_folds,
            'random_state': random_state,
            'folds': []
        }

        print(f"\n[OK] Creating {n_folds} folds from trainval set:")
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(self.X_trainval)):
            self.fold_data['folds'].append({
                'fold': fold_idx + 1,
                'train_idx': train_idx.tolist(),
                'val_idx': val_idx.tolist(),
                'train_size': len(train_idx),
                'val_size': len(val_idx)
            })
            print(f"     Fold {fold_idx + 1}: Train={len(train_idx)}, Val={len(val_idx)}")

        return self.X_trainval, self.X_test

    def save_all_data(self, output_dir='.'):
        """Save all data for future use"""
        print("\n" + "=" * 80)
        print("STEP 4: SAVING ALL DATA")
        print("=" * 80)

        os.makedirs(output_dir, exist_ok=True)

        print("\n1. Saving data arrays...")
        np.save(f'{output_dir}/X_trainval.npy', self.X_trainval)
        np.save(f'{output_dir}/X_test.npy', self.X_test)
        np.save(f'{output_dir}/y_trainval.npy', self.y_trainval)
        np.save(f'{output_dir}/y_test.npy', self.y_test)
        print(f"   [OK] X_trainval: {self.X_trainval.shape}")
        print(f"   [OK] X_test: {self.X_test.shape}")
        print(f"   [OK] y_trainval: {self.y_trainval.shape}")
        print(f"   [OK] y_test: {self.y_test.shape}")

        print("\n2. Saving feature names...")
        np.save(f'{output_dir}/feature_names.npy', self.all_feature_names)
        np.save(f'{output_dir}/target_names.npy', self.target_names)
        print(f"   [OK] {len(self.all_feature_names)} feature names saved")

        print("\n3. Saving original feature names...")
        np.save(f'{output_dir}/original_feature_names.npy', self.original_features)

        print("\n4. Saving fold indices...")
        with open(f'{output_dir}/cv_fold_indices.json', 'w') as f:
            json.dump(self.fold_data, f, indent=2)
        print(f"   [OK] {self.fold_data['n_folds']} fold indices saved")

        print("\n5. Saving preprocessing info...")
        info = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_file': os.path.basename(self.data_path),
            'sheet': 'Large Scale',
            'note': 'Large Scale data. Velocity (m/s) is a direct input column.',
            'total_samples': len(self.X_all),
            'trainval_samples': len(self.X_trainval),
            'test_samples': len(self.X_test),
            'total_features': len(self.all_feature_names),
            'original_features': self.original_features,
            'all_features': self.all_feature_names,
            'targets': self.target_names,
            'n_folds': self.fold_data['n_folds'],
            'random_state': self.fold_data['random_state'],
            'feature_categories': {
                'original': 4, 'squared': 4, 'cubed': 4,
                'products': 6, 'ratios': 12, 'sqrt': 4, 'log': 4,
                'total': len(self.all_feature_names)
            }
        }

        with open(f'{output_dir}/preprocessing_info.json', 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2)
        print(f"   [OK] Preprocessing info saved")

        print("\n" + "=" * 80)
        print("PREPROCESSING COMPLETE - SUMMARY")
        print("=" * 80)
        print(f"  Total samples:   {len(self.X_all)}")
        print(f"  TrainVal set:    {len(self.X_trainval)} samples")
        print(f"  Test set:        {len(self.X_test)} samples")
        print(f"  Features:        {len(self.all_feature_names)}")
        print(f"  Targets:         {len(self.target_names)}")
        print(f"  CV folds:        {self.fold_data['n_folds']}")
        print(f"  Random state:    {self.fold_data['random_state']}")
        print(f"  Output dir:      {output_dir}")

    def run_complete_pipeline(self, output_dir='.'):
        """Run complete preprocessing pipeline"""
        print("\n" + "=" * 80)
        print("FEATURE ENGINEERING PIPELINE - LARGE SCALE DATA")
        print("Sheet: Large Scale | Velocity is a direct input column")
        print("=" * 80)
        print(f"Data file: {self.data_path}")
        print(f"Sheet:     Large Scale")
        print(f"Split:     random_state=42  (85% trainval / 15% test)")
        print("=" * 80 + "\n")

        self.load_and_clean_data()
        self.generate_all_candidate_features()
        self.create_cv_splits(test_size=0.15, n_folds=10, random_state=42)
        self.save_all_data(output_dir=output_dir)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    data_path = os.path.join(project_root, 'data', 'ETMD_CFD_Dataset.xlsx')

    output_dir = script_dir

    engineer = ComprehensiveFeatureEngineer(data_path=data_path)
    engineer.run_complete_pipeline(output_dir=output_dir)


if __name__ == "__main__":
    main()

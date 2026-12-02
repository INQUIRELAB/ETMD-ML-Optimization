"""
Master Script - Run All ML Pipeline Steps
Large Scale Data

Execution order:
  Step 1: Preprocessing  (01_Preprocessing/feature_engineering.py)
  Step 2: Random Forest  (02_RF/train_rf.py)
  Step 3: XGBoost        (03_XGB/train_xgb.py)       <- also provides SHAP for ANN
  Step 4: LightGBM       (04_LightGBM/train_lgbm.py)
  Step 5: CatBoost       (05_CatBoost/train_catboost.py)
  Step 6: Extra Trees    (06_ERT/train_ert.py)
  Step 7: ANN            (07_ANN/train_ann.py)        <- requires Step 3 complete

Usage (from inside the large_scale folder):
    python run_all.py

Or run individual steps:
    python run_all.py --step 1        (only preprocessing)
    python run_all.py --step 3        (only XGBoost)
    python run_all.py --steps 1,2,3   (steps 1 through 3)
    python run_all.py --from 4        (from step 4 onwards)
"""

import subprocess
import sys
import os
import time
import argparse
from datetime import datetime

STEPS = {
    1: {'name': 'Preprocessing',  'script': '01_Preprocessing/feature_engineering.py'},
    2: {'name': 'Random Forest',  'script': '02_RF/train_rf.py'},
    3: {'name': 'XGBoost',        'script': '03_XGB/train_xgb.py'},
    4: {'name': 'LightGBM',       'script': '04_LightGBM/train_lgbm.py'},
    5: {'name': 'CatBoost',       'script': '05_CatBoost/train_catboost.py'},
    6: {'name': 'Extra Trees',    'script': '06_ERT/train_ert.py'},
    7: {'name': 'ANN Ensemble',   'script': '07_ANN/train_ann.py',
        'requires': [3], 'note': 'Needs XGBoost SHAP features (Step 3)'},
}


def parse_args():
    parser = argparse.ArgumentParser(description='Run ML pipeline for Large Scale Data')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--step', type=int, help='Run only this step number (1-7)')
    group.add_argument('--steps', type=str, help='Comma-separated step numbers, e.g. 1,2,3')
    group.add_argument('--from', dest='from_step', type=int,
                       help='Run from this step number onwards')
    return parser.parse_args()


def get_steps_to_run(args):
    if args.step:
        return [args.step]
    elif args.steps:
        return [int(s.strip()) for s in args.steps.split(',')]
    elif args.from_step:
        return list(range(args.from_step, 8))
    else:
        return list(range(1, 8))


def run_step(step_num, script_dir):
    step = STEPS[step_num]
    script_path = os.path.join(script_dir, step['script'])
    print(f"\n{'=' * 80}")
    print(f"STEP {step_num}: {step['name'].upper()}")
    if 'note' in step:
        print(f"  Note: {step['note']}")
    print(f"  Script: {step['script']}")
    print(f"  Start:  {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'=' * 80}")

    start = time.time()
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=False,
        text=True
    )
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n[OK] Step {step_num} completed in {elapsed:.1f}s")
        return True
    else:
        print(f"\n[FAIL] Step {step_num} FAILED after {elapsed:.1f}s (exit code {result.returncode})")
        return False


def main():
    args = parse_args()
    steps_to_run = get_steps_to_run(args)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    print("\n" + "=" * 80)
    print("ETMD ML PIPELINE - LARGE SCALE DATA")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print(f"\nSteps to run: {steps_to_run}")
    print("\nPipeline steps:")
    for s in range(1, 8):
        marker = ">>>" if s in steps_to_run else "   "
        note = f"  ({STEPS[s].get('note', '')})" if 'note' in STEPS[s] and s in steps_to_run else ''
        print(f"  {marker} Step {s}: {STEPS[s]['name']}{note}")

    results = {}
    total_start = time.time()

    for step_num in steps_to_run:
        if step_num not in STEPS:
            print(f"[WARN] Step {step_num} does not exist. Skipping.")
            continue

        deps = STEPS[step_num].get('requires', [])
        for dep in deps:
            if dep in steps_to_run and dep not in [s for s, ok in results.items() if ok]:
                print(f"[WARN] Step {step_num} requires Step {dep} to run first.")

        success = run_step(step_num, script_dir)
        results[step_num] = success

        if not success:
            print(f"\n[ERROR] Step {step_num} failed. Stopping pipeline.")
            print("Fix the error above and re-run from this step:")
            print(f"  python run_all.py --from {step_num}")
            break

    total_time = time.time() - total_start
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE - SUMMARY")
    print("=" * 80)
    print(f"\n{'Step':<6} {'Name':<20} {'Status':<10}")
    print("-" * 40)
    for s, ok in results.items():
        status = "[OK]  " if ok else "[FAIL]"
        print(f"  {s:<4} {STEPS[s]['name']:<20} {status}")
    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_ok = all(results.values())
    if all_ok and len(results) == 7:
        print("\n[ALL STEPS COMPLETED SUCCESSFULLY]")
        print("\nResults are saved in:")
        for s in range(2, 9):
            folder = STEPS[s]['script'].replace('/train_rf.py', '/results') \
                                       .replace('/train_xgb.py', '/results') \
                                       .replace('/train_lgbm.py', '/results') \
                                       .replace('/train_catboost.py', '/results') \
                                       .replace('/train_ert.py', '/results') \
                                       .replace('/train_ann.py', '/results') \
                                       .replace('/train_ensemble.py', '/results')
            print(f"  Step {s}: {folder}")
    print("=" * 80)

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

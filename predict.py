"""
Predict ETMD performance with the trained surrogate models.

Uses the model selected for each response by 10-fold CV (see the paper):
    Laboratory scale : Flux -> CatBoost, HUE -> LightGBM,
                       Recovery -> Random Forest, Tm -> CatBoost
    Large scale      : ANN ensemble (mean of 5 networks) for all responses

Examples
--------
    python predict.py --scale lab   --S 50 --V 0.0167 --P 45 --L 5
    python predict.py --scale large --S 110 --V 0.02 --P 50 --L 50
    python predict.py --scale lab   --csv examples/lab_scale_input.csv --out predictions.csv

Units: S [g/L], V [m/s], P [kW/m2], L [cm]
"""
import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["Flux", "HUE", "Recovery", "Membrane Surface Temp."]

SELECTED_MODELS = {
    "lab": {
        "Flux": ("lab_scale/05_CatBoost", 1),
        "HUE": ("lab_scale/04_LightGBM", 1),
        "Recovery": ("lab_scale/02_RF", 1),
        "Membrane Surface Temp.": ("lab_scale/05_CatBoost", 1),
    },
    "large": {t: ("large_scale/07_ANN", 5) for t in TARGETS},
}

TRAINING_RANGES = {
    "lab": {"S": (0, 100), "V": (0.0083, 0.3333), "P": (10, 60), "L": (1, 5)},
    "large": {"S": (0, 250), "V": (0.01, 0.05), "P": (10, 50), "L": (50, 150)},
}


def engineer_features(S, V, P, M):
    # Same 38-feature order as 01_Preprocessing/feature_engineering.py
    eps = 1e-6
    return np.array([
        S, V, P, M,
        S**2, V**2, P**2, M**2,
        S**3, V**3, P**3, M**3,
        S*V, S*P, S*M, V*P, V*M, P*M,
        S/(V+eps), S/(P+eps), S/(M+eps),
        V/(S+eps), V/(P+eps), V/(M+eps),
        P/(S+eps), P/(V+eps), P/(M+eps),
        M/(S+eps), M/(V+eps), M/(P+eps),
        np.sqrt(abs(S)), np.sqrt(abs(V)), np.sqrt(abs(P)), np.sqrt(abs(M)),
        np.log1p(abs(S)), np.log1p(abs(V)), np.log1p(abs(P)), np.log1p(abs(M)),
    ], dtype=float)


def load_surrogates(scale):
    surrogates = {}
    for target, (folder, n_members) in SELECTED_MODELS[scale].items():
        mdir = os.path.join(ROOT, folder, "results", "models")
        if n_members == 1:
            members = [joblib.load(os.path.join(mdir, f"{target}_model.pkl"))]
        else:
            members = [joblib.load(os.path.join(mdir, f"{target}_model_{i}.pkl"))
                       for i in range(n_members)]
        surrogates[target] = {
            "members": members,
            "scaler": joblib.load(os.path.join(mdir, f"{target}_scaler.pkl")),
            "indices": np.load(os.path.join(mdir, f"{target}_selected_indices.npy")),
        }
    return surrogates


def predict_point(surrogates, S, V, P, L):
    x = engineer_features(S, V, P, L).reshape(1, -1)
    out = {}
    for target, s in surrogates.items():
        xs = s["scaler"].transform(x[:, s["indices"]])
        out[target] = float(np.mean([m.predict(xs)[0] for m in s["members"]]))
    return out


def range_warnings(scale, S, V, P, L):
    msgs = []
    for name, val in zip("SVPL", (S, V, P, L)):
        lo, hi = TRAINING_RANGES[scale][name]
        if not lo <= val <= hi:
            msgs.append(f"{name}={val} outside training range [{lo}, {hi}]")
    return msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=["lab", "large"], required=True)
    ap.add_argument("--S", type=float, help="feed salinity [g/L]")
    ap.add_argument("--V", type=float, help="feed velocity [m/s]")
    ap.add_argument("--P", type=float, help="electrical power density [kW/m2]")
    ap.add_argument("--L", type=float, help="membrane length [cm]")
    ap.add_argument("--csv", help="CSV with columns S, V, P, L")
    ap.add_argument("--out", help="output CSV (batch mode)")
    args = ap.parse_args()

    surrogates = load_surrogates(args.scale)

    if args.csv:
        df = pd.read_csv(args.csv)
        missing = {"S", "V", "P", "L"} - set(df.columns)
        if missing:
            ap.error(f"input CSV is missing columns: {sorted(missing)}")
        preds = [predict_point(surrogates, r.S, r.V, r.P, r.L) for r in df.itertuples()]
        res = pd.concat([df, pd.DataFrame(preds)], axis=1)
        res = res.rename(columns={
            "Flux": "Flux_kg_m2_h", "HUE": "HUE_pct",
            "Recovery": "Recovery_pct", "Membrane Surface Temp.": "Tm_C"})
        if args.out:
            res.to_csv(args.out, index=False)
            print(f"Saved {len(res)} predictions to {args.out}")
        print(res.to_string(index=False))
        return

    if None in (args.S, args.V, args.P, args.L):
        ap.error("give --S --V --P --L, or --csv")

    for w in range_warnings(args.scale, args.S, args.V, args.P, args.L):
        print(f"warning: {w} (extrapolation)")
    p = predict_point(surrogates, args.S, args.V, args.P, args.L)
    print(f"Permeate flux J : {p['Flux']:.3f} kg m-2 h-1")
    print(f"HUE             : {p['HUE']:.3f} %")
    print(f"Feed recovery R : {p['Recovery']:.3f} %")
    print(f"Membrane temp Tm: {p['Membrane Surface Temp.']:.2f} C")


if __name__ == "__main__":
    main()

"""Stage 5: evaluate the champion ONCE on the quarantined test set."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params


def main():
    p = load_params()
    model = joblib.load(ROOT / p["paths"]["champion_path"])
    X = pd.read_csv(ROOT / p["features"]["X_test_path"])
    y = pd.read_csv(ROOT / p["features"]["y_test_path"]).iloc[:, 0]
    pred = model.predict(X)

    test_r2 = float(r2_score(y, pred))
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    mae = float(mean_absolute_error(y, pred))
    sel = json.loads((ROOT / p["paths"]["reports_dir"] / "model_selection.json").read_text())
    gap = float(sel["train_r2"] - test_r2)

    # error by segment (are we equally good for students / remote / manual / office?)
    test_raw = pd.read_csv(ROOT / p["data"]["test_path"])
    seg = {}
    for col in ("work_type", "mood"):
        grp = pd.DataFrame({"g": test_raw[col], "y": y, "p": pred}).groupby("g")
        seg[col] = {k: {"n": int(len(d)), "r2": float(r2_score(d.y, d.p)),
                        "mae": float(mean_absolute_error(d.y, d.p))} for k, d in grp}

    metrics = {"champion": sel["champion"], "test_r2": test_r2, "test_rmse": rmse, "test_mae": mae,
               "val_r2": sel["val_r2"], "train_r2": sel["train_r2"], "generalisation_gap": gap,
               "heuristic_fallback_used": sel["heuristic_fallback_used"]}
    rep = ROOT / p["paths"]["reports_dir"]
    (rep / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (rep / "evaluation_details.json").write_text(json.dumps({
        "residuals": {"mean": float((y - pred).mean()), "std": float((y - pred).std())},
        "segments": seg}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

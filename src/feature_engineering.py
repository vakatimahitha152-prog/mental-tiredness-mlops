"""Stage 3: derive features and separate X / y.
Scaling and encoding are deliberately NOT done here - they live inside the model
Pipeline so they are fitted on training folds only (no leakage)."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params, add_engineered_features, feature_columns


def main():
    p = load_params()
    target = p["base"]["target"]
    num, cat = feature_columns(p)
    for split in ("train", "test"):
        df = pd.read_csv(ROOT / p["data"][f"{split}_path"])
        X = add_engineered_features(df.drop(columns=[target]))[num + cat]
        y = df[[target]]
        X.to_csv(ROOT / p["features"][f"X_{split}_path"], index=False)
        y.to_csv(ROOT / p["features"][f"y_{split}_path"], index=False)
        print(f"{split}: X={X.shape} y={y.shape}")


if __name__ == "__main__":
    main()

"""Stage 1: load raw CSV, validate schema, basic cleaning."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params


def main():
    p = load_params()
    df = pd.read_csv(ROOT / p["data"]["raw_path"])

    required = set(p["features"]["numeric"]) | set(p["features"]["categorical"]) | {p["base"]["target"]}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    df = df[sorted(required, key=list(df.columns).index)]
    # standardise categorical text
    for c in p["features"]["categorical"]:
        df[c] = df[c].astype(str).str.strip()
    # drop rows with a missing target, report other nulls
    before = len(df)
    df = df.dropna(subset=[p["base"]["target"]])
    print(f"Dropped {before - len(df)} rows with missing target")
    print(f"Null cells remaining: {int(df.isna().sum().sum())} (imputed inside the model pipeline)")

    out = ROOT / p["data"]["ingested_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Ingested {df.shape} -> {out}")


if __name__ == "__main__":
    main()

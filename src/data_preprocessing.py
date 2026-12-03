"""Stage 2: deduplicate and make a target-stratified train/test split."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params


def main():
    p = load_params()
    df = pd.read_csv(ROOT / p["data"]["ingested_path"])
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {n0 - len(df)} duplicate rows")

    target = p["base"]["target"]
    # continuous target -> stratify on quantile bins so train/test have the same distribution
    bins = pd.qcut(df[target], q=p["data"]["stratify_bins"], labels=False, duplicates="drop")
    train, test = train_test_split(
        df, test_size=p["data"]["test_size"], random_state=p["base"]["random_state"], stratify=bins
    )
    for path, part in [(p["data"]["train_path"], train), (p["data"]["test_path"], test)]:
        out = ROOT / path
        out.parent.mkdir(parents=True, exist_ok=True)
        part.reset_index(drop=True).to_csv(out, index=False)
    print(f"train={train.shape} test={test.shape}")
    print(f"target mean  train={train[target].mean():.2f}  test={test[target].mean():.2f}")


if __name__ == "__main__":
    main()

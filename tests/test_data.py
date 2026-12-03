"""Data validation, schema and split checks (run after `dvc repro`)."""
import pandas as pd
import pytest
from src.utils import ROOT, load_params

P = load_params()


def _read(key):
    path = ROOT / P["data"][key]
    if not path.exists():
        pytest.skip(f"{path} missing - run `dvc repro` first")
    return pd.read_csv(path)


def test_raw_schema():
    df = _read("raw_path")
    expected = set(P["features"]["numeric"]) | set(P["features"]["categorical"]) | {P["base"]["target"]}
    assert expected <= set(df.columns)


def test_no_missing_target_and_valid_range():
    y = _read("ingested_path")[P["base"]["target"]]
    assert y.notna().all()
    assert y.between(0, 100).all()


def test_categorical_values_known():
    df = _read("ingested_path")
    assert set(df["mood"]) <= {"Happy", "Neutral", "Low"}
    assert set(df["work_type"]) <= {"Remote", "Office", "Manual", "Student"}
    assert set(df["work_environment"]) <= {"Quiet", "Moderate Noise", "Noisy"}


def test_split_sizes_and_no_overlap():
    tr, te = _read("train_path"), _read("test_path")
    assert abs(len(te) / (len(tr) + len(te)) - P["data"]["test_size"]) < 0.01
    key = P["features"]["numeric"][:6]
    merged = tr[key].merge(te[key], on=key, how="inner")
    assert len(merged) == 0, "train/test leakage detected"


def test_split_target_distributions_match():
    tr, te = _read("train_path"), _read("test_path")
    t = P["base"]["target"]
    assert abs(tr[t].mean() - te[t].mean()) < 1.0


def test_feature_matrix_columns():
    from src.utils import feature_columns
    num, cat = feature_columns(P)
    X = pd.read_csv(ROOT / P["features"]["X_train_path"]) if (ROOT / P["features"]["X_train_path"]).exists() \
        else pytest.skip("run `dvc repro` first")
    assert list(X.columns) == num + cat

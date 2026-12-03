"""Shared helpers: config loading and the single source of truth for feature engineering."""
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path: str | Path = ROOT / "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features. Used by the pipeline AND by app.py at inference time,
    so training and serving can never disagree."""
    out = df.copy()
    out["sleep_quality"] = out["sleep_hours"] * out["deep_sleep_pct"] / 100.0
    out["deep_work_ratio"] = out["deep_work_min"] / (out["screen_time_min"] + 1.0)
    out["load_x_complexity"] = out["workload_score"] * out["task_complexity_avg"]
    return out


ENGINEERED = ["sleep_quality", "deep_work_ratio", "load_x_complexity"]


def feature_columns(params: dict) -> tuple[list[str], list[str]]:
    """(numeric, categorical) columns of the model input, incl. engineered ones."""
    num = list(params["features"]["numeric"]) + ENGINEERED
    cat = list(params["features"]["categorical"])
    return num, cat

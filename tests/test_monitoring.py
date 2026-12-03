"""Inference logging, drift detection and alert generation."""
import pandas as pd
import pytest
from src import monitor_drift as md
from src.utils import ROOT, load_params

P = load_params()
BASE = ROOT / P["data"]["train_path"]
pytestmark = pytest.mark.skipif(not BASE.exists(), reason="run `dvc repro` first")


def test_log_prediction_schema(tmp_path):
    rec = md.make_sample_traffic(P, n=1).iloc[0].to_dict()
    path = tmp_path / "log.csv"
    md.log_prediction(rec, 21.5, P, path)
    md.log_prediction(rec, 22.5, P, path)
    df = pd.read_csv(path)
    assert list(df.columns) == md.log_columns(P) and len(df) == 2


def test_no_drift_on_healthy_traffic():
    base = pd.read_csv(BASE)
    res = md.detect_drift(base, md.make_sample_traffic(P, n=400, drift=False), P)
    assert not res["dataset_drift"]


def test_drift_detected_on_shifted_traffic():
    base = pd.read_csv(BASE)
    res = md.detect_drift(base, md.make_sample_traffic(P, n=400, drift=True), P)
    assert res["features"]["sleep_hours"]["drifted"]
    assert res["features"]["mood"]["drifted"]
    assert res["dataset_drift"], "simulated shift must exceed the alert threshold"


def test_alert_file_created_only_on_drift(tmp_path, monkeypatch):
    base = pd.read_csv(BASE)
    drifted = md.detect_drift(base, md.make_sample_traffic(P, n=400, drift=True), P)
    healthy = md.detect_drift(base, md.make_sample_traffic(P, n=400, drift=False), P)
    monkeypatch.setattr(md, "ROOT", tmp_path)  # write reports into a temp dir, not the repo
    md.write_reports(drifted, P)
    assert (tmp_path / "reports" / "drift_alert.md").exists()
    assert (tmp_path / "reports" / "drift_report.html").exists()
    md.write_reports(healthy, P)
    assert not (tmp_path / "reports" / "drift_alert.md").exists()

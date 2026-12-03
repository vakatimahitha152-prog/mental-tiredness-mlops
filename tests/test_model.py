"""Champion model loading, inference sanity and determinism."""
import joblib
import numpy as np
import pandas as pd
import pytest
from src.utils import ROOT, load_params

P = load_params()
MODEL = ROOT / P["paths"]["champion_path"]
XT = ROOT / P["features"]["X_test_path"]
pytestmark = pytest.mark.skipif(not (MODEL.exists() and XT.exists()), reason="run `dvc repro` first")


def _load():
    return joblib.load(MODEL), pd.read_csv(XT).head(50)


def test_predict_shape_and_finite():
    m, X = _load()
    pred = m.predict(X)
    assert pred.shape == (len(X),) and np.isfinite(pred).all()


def test_predictions_in_plausible_range():
    m, X = _load()
    pred = m.predict(X)
    assert pred.min() > -20 and pred.max() < 120


def test_deterministic():
    m, X = _load()
    np.testing.assert_allclose(m.predict(X), m.predict(X))


def test_handles_unseen_category():
    m, X = _load()
    X = X.copy()
    X.loc[X.index[0], "mood"] = "SomethingNew"
    assert np.isfinite(m.predict(X)).all()


def test_more_sleep_lowers_tiredness():
    """Domain sanity: all else equal, extra sleep should not increase predicted tiredness."""
    from src.utils import add_engineered_features, feature_columns
    m, _ = _load()
    num, cat = feature_columns(P)
    raw = pd.read_csv(ROOT / P["data"]["test_path"]).drop(columns=[P["base"]["target"]]).head(100)
    lo, hi = raw.copy(), raw.copy()
    lo["sleep_hours"], hi["sleep_hours"] = 5.0, 8.5
    p_lo = m.predict(add_engineered_features(lo)[num + cat])
    p_hi = m.predict(add_engineered_features(hi)[num + cat])
    assert p_hi.mean() < p_lo.mean()


def test_quality_metrics_file():
    import json
    path = ROOT / P["paths"]["reports_dir"] / "metrics.json"
    if not path.exists():
        pytest.skip("metrics.json missing")
    m = json.loads(path.read_text())
    assert m["test_r2"] >= P["evaluation"]["min_test_r2"]

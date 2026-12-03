"""Production monitoring: inference logging, statistical drift detection, alerting.

Numeric features   -> two-sample Kolmogorov-Smirnov test vs. training baseline
Categorical feats  -> chi-square goodness-of-fit vs. training proportions
Dataset drift      -> share of drifted features > dataset_drift_threshold

CLI:
  python src/monitor_drift.py                       # analyse real inference logs
  python src/monitor_drift.py --generate-sample-data   # healthy synthetic traffic
  python src/monitor_drift.py --simulate-drift         # shifted traffic -> triggers alert
  python src/monitor_drift.py --send-webhook           # also POST alert to $ALERT_WEBHOOK_URL
"""
import argparse
import html
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params, add_engineered_features, feature_columns

RAW_NUM_KEYS = "features.numeric"


def raw_columns(p: dict) -> list[str]:
    return list(p["features"]["numeric"]) + list(p["features"]["categorical"])


def log_columns(p: dict) -> list[str]:
    """Canonical schema of the inference log: timestamp + raw inputs + prediction."""
    return ["timestamp"] + raw_columns(p) + ["predicted_score"]


# ----------------------------------------------------------------------------- logging
def log_prediction(record: dict, prediction: float, p: dict | None = None, path: Path | None = None) -> None:
    p = p or load_params()
    path = Path(path) if path else ROOT / p["monitoring"]["log_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           **{c: record[c] for c in raw_columns(p)}, "predicted_score": round(float(prediction), 3)}
    pd.DataFrame([row], columns=log_columns(p)).to_csv(path, mode="a", index=False, header=not path.exists())


def load_logs(p: dict | None = None, path: Path | None = None) -> pd.DataFrame:
    p = p or load_params()
    path = Path(path) if path else ROOT / p["monitoring"]["log_path"]
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=log_columns(p))


# ----------------------------------------------------------------------------- drift tests
def detect_drift(baseline: pd.DataFrame, current: pd.DataFrame, p: dict | None = None) -> dict:
    p = p or load_params()
    alpha = p["monitoring"]["ks_alpha"]
    feats = {}
    for col in p["features"]["numeric"]:
        b, c = baseline[col].dropna(), current[col].dropna()
        stat, pval = stats.ks_2samp(b, c)
        feats[col] = {"type": "numeric", "test": "ks_2samp", "statistic": float(stat), "p_value": float(pval),
                      "drifted": bool(pval < alpha), "baseline_mean": float(b.mean()), "current_mean": float(c.mean())}
    for col in p["features"]["categorical"]:
        cats = sorted(set(baseline[col].unique()) | set(current[col].unique()))
        base_p = baseline[col].value_counts(normalize=True).reindex(cats).fillna(0) + 1e-6
        base_p = base_p / base_p.sum()
        obs = current[col].value_counts().reindex(cats).fillna(0)
        exp = base_p * obs.sum()
        stat, pval = stats.chisquare(obs, f_exp=exp)
        feats[col] = {"type": "categorical", "test": "chisquare", "statistic": float(stat), "p_value": float(pval),
                      "drifted": bool(pval < alpha),
                      "baseline_dist": {k: round(float(v), 4) for k, v in base_p.items()},
                      "current_dist": {k: round(float(v), 4) for k, v in (obs / obs.sum()).items()}}
    n_drift = sum(v["drifted"] for v in feats.values())
    share = n_drift / len(feats)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "n_baseline": int(len(baseline)), "n_current": int(len(current)), "alpha": alpha,
           "n_features": len(feats), "n_drifted": n_drift, "drift_share": share,
           "threshold": p["monitoring"]["dataset_drift_threshold"],
           "dataset_drift": bool(share > p["monitoring"]["dataset_drift_threshold"]), "features": feats}
    if "predicted_score" in current and current["predicted_score"].notna().any():
        out["prediction_mean_current"] = float(current["predicted_score"].mean())
    return out


# ----------------------------------------------------------------------------- reports
def write_reports(result: dict, p: dict | None = None) -> None:
    p = p or load_params()
    rep = ROOT / p["paths"]["reports_dir"]
    rep.mkdir(exist_ok=True)
    (rep / "drift_report.json").write_text(json.dumps(result, indent=2))

    rows = "".join(
        f"<tr class='{'bad' if v['drifted'] else 'ok'}'><td>{html.escape(k)}</td><td>{v['type']}</td>"
        f"<td>{v['test']}</td><td>{v['statistic']:.4f}</td><td>{v['p_value']:.4g}</td>"
        f"<td>{'DRIFT' if v['drifted'] else 'ok'}</td></tr>" for k, v in result["features"].items())
    verdict = "🚨 DATASET DRIFT DETECTED" if result["dataset_drift"] else "✅ Distribution healthy"
    (rep / "drift_report.html").write_text(f"""<!doctype html><html><head><meta charset='utf-8'>
<title>Drift report</title><style>body{{font-family:sans-serif;margin:2rem}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:6px 10px}}.bad{{background:#fde2e2}}.ok{{background:#e6f6ea}}</style></head><body>
<h1>{verdict}</h1><p>{result['n_drifted']}/{result['n_features']} features drifted
({result['drift_share']:.0%}, threshold {result['threshold']:.0%}) &middot; baseline n={result['n_baseline']},
current n={result['n_current']} &middot; {result['generated_at']}</p>
<table><tr><th>Feature</th><th>Type</th><th>Test</th><th>Statistic</th><th>p-value</th><th>Status</th></tr>{rows}</table>
</body></html>""")

    alert = rep / "drift_alert.md"
    if result["dataset_drift"]:
        drifted = [k for k, v in result["features"].items() if v["drifted"]]
        alert.write_text(
            f"# 🚨 Data drift alert\n\n- Generated: {result['generated_at']}\n"
            f"- Drifted features: **{result['n_drifted']}/{result['n_features']}** ({result['drift_share']:.0%}, "
            f"threshold {result['threshold']:.0%})\n- Rows analysed: {result['n_current']}\n\n"
            "| Feature | Test | Statistic | p-value |\n|---|---|---|---|\n" +
            "\n".join(f"| {k} | {result['features'][k]['test']} | {result['features'][k]['statistic']:.4f} | "
                      f"{result['features'][k]['p_value']:.3g} |" for k in drifted) +
            "\n\n**Recommended action:** review upstream data, collect fresh labels, retrain (`dvc repro --force`).\n")
    elif alert.exists():
        alert.unlink()  # stale alert from an earlier run


def send_webhook(result: dict) -> bool:
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url or not result["dataset_drift"]:
        return False
    msg = (f"🚨 Mental-tiredness model: data drift on {result['n_drifted']}/{result['n_features']} features "
           f"({result['drift_share']:.0%}).")
    req = urllib.request.Request(url, data=json.dumps({"text": msg, "content": msg}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
        return True
    except Exception as e:
        print(f"[warn] webhook failed: {e}")
        return False


# ----------------------------------------------------------------------------- sample traffic
def make_sample_traffic(p: dict, n: int = 300, drift: bool = False, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.read_csv(ROOT / p["data"]["train_path"]).drop(columns=[p["base"]["target"]])
    df = base.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    if drift:  # a plausible "everyone is overworked & under-slept" shift
        df["sleep_hours"] = (df["sleep_hours"] - 1.6).clip(3, 11)
        df["workload_score"] = (df["workload_score"] + 2.2).clip(1, 10)
        df["screen_time_min"] = df["screen_time_min"] * 1.4
        df["caffeine_mg"] = df["caffeine_mg"] + 90
        df["noise_level_db"] = df["noise_level_db"] + 8
        df["number_of_decisions_made"] = df["number_of_decisions_made"] + 12
        df["context_switch_count"] = df["context_switch_count"] + 3
        df["notifications_received"] = df["notifications_received"] + 10
        df["deep_work_min"] = (df["deep_work_min"] * 0.5).clip(lower=0)
        df["break_frequency"] = (df["break_frequency"] - 1).clip(lower=0)
        df["hydration_l"] = (df["hydration_l"] - 0.5).clip(lower=0.3)
        df["mood"] = rng.choice(["Low", "Neutral", "Happy"], size=n, p=[0.7, 0.2, 0.1])
        df["work_type"] = rng.choice(["Student", "Office", "Remote", "Manual"], size=n, p=[0.7, 0.1, 0.1, 0.1])
    return df


def write_sample_logs(p: dict, drift: bool) -> pd.DataFrame:
    df = make_sample_traffic(p, drift=drift)
    champ = ROOT / p["paths"]["champion_path"]
    if champ.exists():
        num, cat = feature_columns(p)
        df["predicted_score"] = joblib.load(champ).predict(add_engineered_features(df)[num + cat]).round(3)
    else:
        df["predicted_score"] = np.nan
    df.insert(0, "timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    path = ROOT / p["monitoring"]["log_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    df[log_columns(p)].to_csv(path, index=False)  # overwrite: sample data replaces earlier sample data
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-sample-data", action="store_true")
    ap.add_argument("--simulate-drift", action="store_true")
    ap.add_argument("--send-webhook", action="store_true")
    a = ap.parse_args()
    p = load_params()

    if a.generate_sample_data or a.simulate_drift:
        write_sample_logs(p, drift=a.simulate_drift)
    logs = load_logs(p)
    if len(logs) < p["monitoring"]["min_rows"]:
        print(f"Only {len(logs)} logged predictions (need {p['monitoring']['min_rows']}). "
              "Use the app, or run with --generate-sample-data.")
        return
    baseline = pd.read_csv(ROOT / p["data"]["train_path"])
    result = detect_drift(baseline, logs, p)
    write_reports(result, p)
    print(f"Drifted features: {result['n_drifted']}/{result['n_features']} ({result['drift_share']:.0%}) "
          f"-> dataset_drift={result['dataset_drift']}")
    if a.send_webhook:
        send_webhook(result)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"dataset_drift={str(result['dataset_drift']).lower()}\n")


if __name__ == "__main__":
    main()

"""Stage 4: multi-model Bayesian search (Optuna) + multi-criteria champion selection.

For each of 6 regressors:
  * Optuna TPE searches hyper-parameters, objective = CV validation R2 minus an overfitting penalty
  * the best config is re-evaluated with 5-fold CV (train R2 vs val R2 -> generalisation gap)
  * the final model is refit on the full training set and saved to models/<Name>.pkl
Champion rules (params.yaml -> selection):
  1. Hard filter     : gap = train R2 - val R2 must be < max_overfit_gap
  2. Tolerance band  : finalists are within r2_tolerance of the best validation R2
  3. Cost            : 0.4*size + 0.3*train_time + 0.3*latency (min-max normalised) -> lowest wins
"""
import io
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT, load_params, feature_columns

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------- #
# Model zoo: name -> (estimator factory, Optuna search-space function)
# --------------------------------------------------------------------------- #
def _ridge(t):
    return {"alpha": t.suggest_float("alpha", 1e-2, 1e3, log=True)}


def _knn(t):
    return {"n_neighbors": t.suggest_int("n_neighbors", 5, 60),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "p": t.suggest_int("p", 1, 2)}


def _dt(t):
    return {"max_depth": t.suggest_int("max_depth", 2, 10),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 150)}


def _rf(t):
    return {"n_estimators": t.suggest_int("n_estimators", 40, 120),
            "max_depth": t.suggest_int("max_depth", 3, 10),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 80),
            "max_features": t.suggest_float("max_features", 0.3, 1.0)}


def _gb(t):
    return {"n_estimators": t.suggest_int("n_estimators", 50, 250),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 4),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 80)}


def _hgb(t):
    return {"max_iter": t.suggest_int("max_iter", 50, 300),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 5),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 20, 200),
            "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10.0, log=True)}


def build_zoo(seed: int):
    return {
        "Ridge": (lambda **k: Ridge(**k), _ridge),
        "KNN": (lambda **k: KNeighborsRegressor(n_jobs=-1, **k), _knn),
        "DecisionTree": (lambda **k: DecisionTreeRegressor(random_state=seed, **k), _dt),
        "RandomForest": (lambda **k: RandomForestRegressor(random_state=seed, n_jobs=-1, **k), _rf),
        "GradientBoosting": (lambda **k: GradientBoostingRegressor(random_state=seed, **k), _gb),
        "HistGradientBoosting": (lambda **k: HistGradientBoostingRegressor(random_state=seed, **k), _hgb),
    }


def make_pipeline(estimator, num_cols, cat_cols) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])
    return Pipeline([("prep", pre), ("model", estimator)])


# --------------------------------------------------------------------------- #
def _mlflow_setup(cfg):
    if not cfg["enabled"]:
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg["tracking_uri"])
        mlflow.set_experiment(cfg["experiment_name"])
        return mlflow
    except Exception as e:  # tracking must never break training
        print(f"[warn] MLflow disabled: {e}")
        return None


def measure_latency_ms(pipe, X_row: pd.DataFrame, n: int = 50) -> float:
    pipe.predict(X_row)  # warm-up
    t0 = time.perf_counter()
    for _ in range(n):
        pipe.predict(X_row)
    return (time.perf_counter() - t0) / n * 1000


def model_size_mb(pipe) -> float:
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    return buf.getbuffer().nbytes / 1024 / 1024


def main():
    p = load_params()
    seed = p["base"]["random_state"]
    tr, sel = p["training"], p["selection"]
    num_cols, cat_cols = feature_columns(p)

    X = pd.read_csv(ROOT / p["features"]["X_train_path"])
    y = pd.read_csv(ROOT / p["features"]["y_train_path"]).iloc[:, 0]
    cv = KFold(n_splits=tr["cv_folds"], shuffle=True, random_state=seed)
    mlflow = _mlflow_setup(tr["mlflow"])
    models_dir = ROOT / p["paths"]["models_dir"]
    models_dir.mkdir(exist_ok=True)
    zoo = build_zoo(seed)

    def evaluate(name, params):
        pipe = make_pipeline(zoo[name][0](**params), num_cols, cat_cols)
        res = cross_validate(pipe, X, y, cv=cv, scoring=("r2", "neg_root_mean_squared_error"),
                             return_train_score=True)
        return {"val_r2": res["test_r2"].mean(), "train_r2": res["train_r2"].mean(),
                "val_rmse": -res["test_neg_root_mean_squared_error"].mean(),
                "val_r2_std": res["test_r2"].std()}

    rows = []
    for name in tr["models"]:
        print(f"\n=== {name}: {tr['n_trials']} Optuna trials ===")
        space = zoo[name][1]

        def objective(trial):
            params = space(trial)
            m = evaluate(name, params)
            gap = m["train_r2"] - m["val_r2"]
            score = m["val_r2"] - tr["overfit_penalty_weight"] * max(0.0, gap - sel["max_overfit_gap"])
            if mlflow:
                try:
                    with mlflow.start_run(run_name=f"{name}-trial{trial.number}"):
                        mlflow.set_tag("model", name)
                        mlflow.log_params(params)
                        mlflow.log_metrics({**m, "gap": gap, "objective": score})
                except Exception as e:
                    print(f"[warn] mlflow logging failed: {e}")
            return score

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=tr["n_trials"])
        best = study.best_params

        m = evaluate(name, best)
        pipe = make_pipeline(zoo[name][0](**best), num_cols, cat_cols)
        t0 = time.perf_counter()
        pipe.fit(X, y)
        train_time = time.perf_counter() - t0
        latency = measure_latency_ms(pipe, X.iloc[[0]])
        joblib.dump(pipe, models_dir / f"{name}.pkl")
        size = model_size_mb(pipe)
        row = {"model": name, "val_r2": m["val_r2"], "val_r2_std": m["val_r2_std"], "train_r2": m["train_r2"],
               "gap": m["train_r2"] - m["val_r2"], "val_rmse": m["val_rmse"], "train_time_s": train_time,
               "latency_ms": latency, "size_mb": size, "best_params": json.dumps(best)}
        rows.append(row)
        print(f"  val R2={row['val_r2']:.4f}  train R2={row['train_r2']:.4f}  gap={row['gap']:.4f}  "
              f"latency={latency:.2f}ms  size={size:.3f}MB")

    df = pd.DataFrame(rows)

    # ---------------- champion selection ----------------
    fallback = False
    eligible = df[df["gap"] < sel["max_overfit_gap"]]
    if eligible.empty:
        fallback = True
        print("[warn] No model passed the overfitting filter -> falling back to smallest gap")
        eligible = df.nsmallest(1, "gap")
    best_r2 = eligible["val_r2"].max()
    finalists = eligible[eligible["val_r2"] >= best_r2 - sel["r2_tolerance"]].copy()

    def norm(s):
        return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0.0

    w = sel["weights"]
    finalists["cost"] = (w["size"] * norm(finalists["size_mb"]) + w["train_time"] * norm(finalists["train_time_s"])
                         + w["latency"] * norm(finalists["latency_ms"]))
    champ = finalists.sort_values(["cost", "val_r2"], ascending=[True, False]).iloc[0]
    df["passed_overfit_filter"] = df["gap"] < sel["max_overfit_gap"]
    df["finalist"] = df["model"].isin(finalists["model"])
    df["cost"] = df["model"].map(finalists.set_index("model")["cost"])
    df["champion"] = df["model"] == champ["model"]

    shutil.copy(models_dir / f"{champ['model']}.pkl", ROOT / p["paths"]["champion_path"])

    reports = ROOT / p["paths"]["reports_dir"]
    reports.mkdir(exist_ok=True)
    df.drop(columns=["best_params"]).to_csv(reports / "model_comparison.csv", index=False)
    show = df.drop(columns=["best_params"]).round(4)
    header = "| " + " | ".join(show.columns) + " |\n|" + "---|" * len(show.columns) + "\n"
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in show.itertuples(index=False))
    (reports / "model_comparison.md").write_text("## Model comparison (5-fold CV on training set)\n\n" + header + body + "\n")
    selection = {
        "champion": champ["model"], "best_params": json.loads(df.loc[df.model == champ["model"], "best_params"].iloc[0]),
        "val_r2": float(champ["val_r2"]), "train_r2": float(champ["train_r2"]), "gap": float(champ["gap"]),
        "latency_ms": float(champ["latency_ms"]), "size_mb": float(champ["size_mb"]),
        "train_time_s": float(champ["train_time_s"]), "heuristic_fallback_used": fallback,
        "rules": {"max_overfit_gap": sel["max_overfit_gap"], "r2_tolerance": sel["r2_tolerance"], "cost_weights": w},
        "finalists": finalists["model"].tolist(),
    }
    (reports / "model_selection.json").write_text(json.dumps(selection, indent=2))

    if mlflow:
        try:
            with mlflow.start_run(run_name=f"CHAMPION-{champ['model']}"):
                mlflow.set_tag("role", "champion")
                mlflow.log_params({"champion": champ["model"], **selection["best_params"]})
                mlflow.log_metrics({"val_r2": selection["val_r2"], "gap": selection["gap"]})
                mlflow.log_artifact(str(reports / "model_selection.json"))
        except Exception as e:
            print(f"[warn] mlflow champion logging failed: {e}")

    print(f"\n🏆 Champion: {champ['model']}  (val R2={champ['val_r2']:.4f}, gap={champ['gap']:.4f})")


if __name__ == "__main__":
    main()

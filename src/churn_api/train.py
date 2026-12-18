"""Train, evaluate and save the churn model. Logs runs to MLflow when it's installed.

    python -m churn_api.train            (from the project root with src/ on PYTHONPATH, or after pip install -e .)
"""
import argparse
import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn_api import __version__
from churn_api.config import METADATA_PATH, MODEL_PATH, RAW_DATA, REFERENCE_PATH, SEED, THRESHOLD
from churn_api.data import CATEGORICAL, NUMERIC, TARGET, clean, prepare


def preprocessor(scale: bool) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), CATEGORICAL),
    ])


def candidates(pos_weight: float) -> dict:
    return {
        "logistic_regression": (Pipeline([("prep", preprocessor(True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]), {"C": 1.0}),
        "xgboost": (Pipeline([("prep", preprocessor(False)),
            ("clf", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                  colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                                  random_state=SEED, n_jobs=2))]),
            {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3}),
    }


def test_metrics(y, p) -> dict:
    pred = (p >= THRESHOLD).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def reference_stats(X: pd.DataFrame) -> dict:
    """Training distribution summary used by the drift check."""
    stats = {"numeric": {}, "categorical": {}}
    for c in NUMERIC:
        edges = np.unique(np.quantile(X[c], np.linspace(0, 1, 11)))
        counts, _ = np.histogram(X[c], bins=edges)
        stats["numeric"][c] = {"edges": edges.tolist(), "props": (counts / counts.sum()).tolist()}
    for c in CATEGORICAL:
        stats["categorical"][c] = X[c].value_counts(normalize=True).to_dict()
    return stats


def main(track: bool = True) -> dict:
    raw = pd.read_csv(RAW_DATA)
    y = clean(raw)[TARGET]
    X = prepare(raw)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    mlflow = None
    if track:
        try:
            import mlflow  # optional: pip install -r requirements-dev.txt
            mlflow.set_experiment("churn-model")
        except ImportError:
            mlflow = None

    results = {}
    for name, (pipe, params) in candidates((y_tr == 0).sum() / (y_tr == 1).sum()).items():
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        pipe.fit(X_tr, y_tr)
        m = test_metrics(y_te, pipe.predict_proba(X_te)[:, 1])
        results[name] = {"pipe": pipe, "cv_roc_auc": cv_auc.mean(), "test": m}
        print(f"{name:20s} CV ROC-AUC {cv_auc.mean():.3f} ± {cv_auc.std():.3f} | "
              f"test ROC-AUC {m['roc_auc']:.3f} PR-AUC {m['pr_auc']:.3f}")
        if mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, "threshold": THRESHOLD, **params})
                mlflow.log_metrics({"cv_roc_auc": cv_auc.mean(), "cv_roc_auc_std": cv_auc.std(),
                                    **{f"test_{k}": v for k, v in m.items()}})

    best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])
    best = results[best_name]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipe"], MODEL_PATH)
    metadata = {
        "model_name": best_name, "model_version": __version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "threshold": THRESHOLD, "train_rows": len(X_tr), "test_rows": len(X_te),
        "cv_roc_auc": round(best["cv_roc_auc"], 4), "test_metrics": {k: round(v, 4) for k, v in best["test"].items()},
        "features": NUMERIC + CATEGORICAL,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    REFERENCE_PATH.write_text(json.dumps(reference_stats(X_tr)))
    print(f"Saved {best_name} to {MODEL_PATH.name} (test ROC-AUC {best['test']['roc_auc']:.3f})")
    return metadata


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    main(track=not ap.parse_args().no_track)

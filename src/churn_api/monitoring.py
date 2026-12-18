"""Simple data-drift check: Population Stability Index (PSI) against the training data."""
import json

import numpy as np
import pandas as pd

from churn_api.config import REFERENCE_PATH
from churn_api.data import CATEGORICAL, NUMERIC

EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(X: pd.DataFrame, reference_path=REFERENCE_PATH) -> pd.DataFrame:
    """PSI per feature. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant drift."""
    ref = json.loads(reference_path.read_text())
    rows = []
    for c in NUMERIC:
        edges = np.array(ref["numeric"][c]["edges"])
        clipped = np.clip(X[c], edges[0], edges[-1])
        counts, _ = np.histogram(clipped, bins=edges)
        rows.append((c, psi(np.array(ref["numeric"][c]["props"]), counts / max(counts.sum(), 1))))
    for c in CATEGORICAL:
        cats = sorted(set(ref["categorical"][c]) | set(X[c].unique()))
        exp = np.array([ref["categorical"][c].get(k, 0) for k in cats])
        act = X[c].value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        rows.append((c, psi(exp, act)))
    df = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    df["status"] = pd.cut(df["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "drift"])
    return df.reset_index(drop=True)

"""Compare a CSV of new customers with the training data and print a PSI drift report.

    python scripts/check_drift.py path/to/new_customers.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churn_api.data import prepare  # noqa: E402
from churn_api.monitoring import drift_report  # noqa: E402

if __name__ == "__main__":
    report = drift_report(prepare(pd.read_csv(sys.argv[1])))
    print(report.to_string(index=False))
    sys.exit(1 if (report["status"] == "drift").any() else 0)

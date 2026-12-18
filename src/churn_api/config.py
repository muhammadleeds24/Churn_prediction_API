from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
REFERENCE_PATH = ROOT / "models" / "reference_stats.json"

SEED = 42
# Value-optimised threshold from Project 1 (offer cost 50, 30% save rate, 12 months of charges)
THRESHOLD = 0.34

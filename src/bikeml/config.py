"""Central configuration: paths, seeds, column names and task definitions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "train.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
SAMPLE_DIR = ROOT / "data" / "sample_inputs"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42
N_SPLITS = 5
TEST_FRACTION = 0.20            # chronological hold-out (last 20 % of the timeline)
HIGH_DEMAND_QUANTILE = 0.75     # "high demand" = hourly count >= 75th percentile of the DEVELOPMENT set

# Columns available at prediction time (calendar + weather forecast).
RAW_FEATURES = ["datetime", "season", "holiday", "workingday", "weather",
                "temp", "atemp", "humidity", "windspeed"]
LEAKY_COLUMNS = ["casual", "registered"]   # casual + registered == count  ->  target leakage
TARGET = "count"

SEASON_LABELS = {1: "Spring (Jan-Mar)", 2: "Summer (Apr-Jun)", 3: "Fall (Jul-Sep)", 4: "Winter (Oct-Dec)"}
WEATHER_LABELS = {1: "Clear / few clouds", 2: "Mist / cloudy", 3: "Light snow / rain", 4: "Heavy rain / snow"}

for _d in (DATA_PROCESSED, SAMPLE_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

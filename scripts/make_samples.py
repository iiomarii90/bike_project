"""Create sample CSV inputs for the demo / live-testing scenarios in data/sample_inputs/."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from bikeml.config import SAMPLE_DIR, RAW_FEATURES

test = pd.read_csv(ROOT / "data" / "processed" / "test.csv", parse_dates=["datetime"])
base = test.sample(40, random_state=7).sort_values("datetime")[RAW_FEATURES].reset_index(drop=True)
rng = np.random.RandomState(0)
base.to_csv(SAMPLE_DIR / "sample_valid.csv", index=False)
labelled = test.sample(40, random_state=7).sort_values("datetime"); labelled.to_csv(SAMPLE_DIR / "sample_valid_with_labels.csv", index=False)  # extra casual/registered/count are ignored
m = base.copy()
for c in ["temp", "humidity", "windspeed", "weather", "season"]:
    m.loc[rng.rand(len(m)) < .25, c] = np.nan
m.to_csv(SAMPLE_DIR / "sample_missing_values.csv", index=False)
u = base.copy(); u.loc[::4, "weather"] = 9; u.loc[1::5, "season"] = 7; u.loc[2::6, "holiday"] = 2; u.to_csv(SAMPLE_DIR / "sample_unknown_categories.csv", index=False)
b = base.astype(object).copy(); b.loc[0, "datetime"] = "not-a-date"; b.loc[1, "temp"] = "hot"; b.loc[2, "humidity"] = 250; b.loc[3, "windspeed"] = -5; b.loc[4, "datetime"] = None; b.to_csv(SAMPLE_DIR / "sample_invalid_inputs.csv", index=False)
e = base.copy(); e.loc[::5, "temp"] = [-20, 50, 48, -10, 45, 52, -25, 40][:len(e.loc[::5])]; e.loc[1::5, "windspeed"] = 95; e.loc[2::5, "humidity"] = 100; e.to_csv(SAMPLE_DIR / "sample_extreme_values.csv", index=False)
r = base[base.columns[::-1]]; r.to_csv(SAMPLE_DIR / "sample_reordered_columns.csv", index=False)
base.drop(columns=["windspeed"]).to_csv(SAMPLE_DIR / "sample_missing_required_column.csv", index=False)
print(sorted(p.name for p in SAMPLE_DIR.glob("*.csv")))

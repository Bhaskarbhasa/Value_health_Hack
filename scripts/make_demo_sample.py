"""Small committed sample (whole households from DEV only) used by the no-database demo mode and tests."""
import random
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
raw = pd.read_csv(ROOT / "data" / "records" / "dev.csv", dtype=str, keep_default_na=False)
tr = pd.read_csv(ROOT / "data" / "truth" / "truth_dev.csv", dtype=str, keep_default_na=False)
hh = sorted(tr.household_id.unique()); random.Random(11).shuffle(hh)
keep = set(tr[tr.household_id.isin(hh[:450])].record_id)
s = raw[raw.record_id.isin(keep) & raw.batch.isin(["base", "src5"])]
(ROOT / "data" / "sample").mkdir(parents=True, exist_ok=True)
s.to_csv(ROOT / "data" / "sample" / "demo_records.csv", index=False)
print(len(s), "demo records")

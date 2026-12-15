"""One command to reproduce everything:   python scripts/run_all.py [--with-db] [--final]

  generate -> split (seals test) -> level 1 -> train (train/dev only) -> dev evaluation
  -> incremental (5th source + late batch) on dev
  --with-db : load PostgreSQL + EXPLAIN plans (needs a reachable DATABASE_URL, e.g. `docker compose up -d db`)
  --final   : evaluate the SEALED test split once and write predictions/test_predictions.csv
"""
import argparse, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def run(*args):
    print("\n$ python", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-db", action="store_true"); ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    run("scripts/generate_data.py"); run("scripts/split_data.py")
    run("scripts/level1.py"); run("scripts/train.py")
    run("scripts/evaluate.py", "--split", "dev"); run("scripts/incremental_eval.py", "--split", "dev")
    run("scripts/make_demo_sample.py")
    if a.with_db:
        run("scripts/load_db.py", "--reset"); run("scripts/explain_plans.py")
    if a.final:
        run("scripts/evaluate.py", "--split", "test", "--confirm-final")
        run("scripts/incremental_eval.py", "--split", "test", "--confirm-final")
    print("\ndone. reports/ has the metrics; predictions/ has the prediction files.")

if __name__ == "__main__":
    main()

# Runbook

## First run (fresh clone)
```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python scripts/run_all.py                            # generate -> seal split -> level 1 -> train -> dev eval -> incremental
docker compose up -d db                              # PostgreSQL 16 (pg_trgm is in the stock image)
python scripts/run_all.py --with-db                  # ...plus load_db + EXPLAIN plans   (or: python scripts/load_db.py --reset)
uvicorn pm.api:app --app-dir src --port 8000
pytest                                               # unit + API smoke tests (no DB needed)
```
Everything is seeded: the same commands reproduce the same files. Runtime on a laptop: generate 15 s, normalise+features
~1 min, train ~2 min, DB load ~3 min.

No Docker? Any PostgreSQL 14+ with the `pg_trgm` extension works: create a database, point `DATABASE_URL` at it.
No PostgreSQL at all? `PM_STORE=memory uvicorn pm.api:app --app-dir src` serves from the committed demo sample.

## Evaluating the sealed test set (once, last)
```bash
python scripts/evaluate.py --split test --confirm-final
python scripts/incremental_eval.py --split test --confirm-final
```
Writes `predictions/test_predictions.csv` (`record_id,entity_id`) and `reports/eval_test.json`. The flag exists so test
cannot be touched while tuning. To re-score committed predictions without recomputing:
`python scripts/score_predictions.py --split test` (needs the regenerated truth file).

## Operations
| situation | action |
|---|---|
| `/health` returns `degraded` / API 503 | database unreachable: check `docker compose ps`, `DATABASE_URL`; the API recovers without restart once the DB is back |
| new source system | write its layout into `normalize.split_name_fields/parse_dob` branches, add a CHECK range migration like `db/migrations/002_*.sql`, retrain (`scripts/train.py`) |
| model change | `python scripts/train.py` writes `models/matcher.joblib` (version = `gbm-<hash>`); `record_entity.model_version` shows which model made each link, so affected links can be re-scored |
| wrong merge found | `POST /review/{id}/resolve {"resolution":"distinct"}` or SQL `SELECT unmerge_record(<record_id>)`; history is in `record_entity_history` |
| review backlog | `GET /review-queue` is ordered by uncertainty; thresholds `review_lo`/`link` live in the model artifact (`/version`) |
| need to inspect a decision | `SELECT * FROM record_entity_history WHERE record_id = ...` |
| backups | `pg_dump` of the five tables; `source_record` is append-only so it can be restored independently of the entity layer |

## Logging
Structured one-line logs to stdout (`LOG_LEVEL`): every request (`rid`, path, status, ms) and every link decision
(`record`, decision, entity, score, candidate count, review items). No patient fields are written to logs.

## Secrets
None in the repo. `.env` (git-ignored) holds `DATABASE_URL`; `.env.example` has local-dev defaults. docker-compose reads
`POSTGRES_PASSWORD` from the environment (defaults to a throwaway local value).

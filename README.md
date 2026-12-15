# Track E - Patient Record Matching (entity resolution)

> Deployed URL: _none (see "Deploy" - the Dockerfile and `PM_STORE=memory` mode are ready for Render/Railway/HF Spaces)_

Hospitals, labs and pharmacies keep separate patient lists. This system decides which records are the same person, gives each
real person one entity ID, and routes uncertain cases to a review queue **with a reason**. Synthetic data only.

**Headline (pairwise F1 on our own sealed test set, 40,000 records): see [Results](#results).**
The exact-match baseline, the transparent-rules baseline and the full pipeline are reported side by side, with precision and
recall separately.

## Quick start (one command each)
```bash
python -m venv .venv && . .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt && cp .env.example .env
python scripts/run_all.py                            # data -> sealed split -> Level 1 -> train -> dev eval -> 5th source + late batch
docker compose up -d db && python scripts/run_all.py --with-db      # PostgreSQL schema, load, EXPLAIN plans
uvicorn pm.api:app --app-dir src --port 8000         # API + UI at http://localhost:8000  (docs at /docs)
pytest                                               # tests (no database needed)
python scripts/run_all.py --final                    # sealed test evaluation: run ONCE, writes predictions/test_predictions.csv
python scripts/score_predictions.py --split test     # re-score the committed predictions file
```
More: [docs/runbook.md](docs/runbook.md). Docs index: [architecture](docs/architecture.md) · [data model](docs/data_model.md)
· [API](docs/api.md) · [evaluation & error analysis](docs/evaluation.md) · [query plans](docs/query_plans.md) ·
[runbook](docs/runbook.md) · [known limitations](docs/limitations.md) · [DATA.md](DATA.md) · [AI_USAGE.md](AI_USAGE.md).

## Approach
1. **Normalise** five source layouts into one canonical record (names incl. `LAST, FIRST`, Jr/Sr suffix, DOB in five
   formats, phone, address, partial insurance digits, e-mail), plus phonetic codes and nickname canonical forms.
2. **Block** with 10 complementary keys (union): phonetic surname+birth year, DOB+initial (also day/month-swapped), phone
   tail, insurance tail, phonetic name pair, address, unordered name pair+year, e-mail, surname+birth month/day.
   Never all-vs-all: on dev 184k candidate pairs instead of 200M (99.91% fewer) while keeping 97.0% of true pairs.
3. **Score** candidate pairs: Level 1 = transparent rule weights; Level 2 = LightGBM on ~55 similarity features (edit
   distance, Jaro-Winkler, soundex/metaphone/NYSIIS, nickname, swapped first/last, swapped day/month, name rarity,
   insurance *policy vs dependent code* to separate family members, address parts, missing = unknown).
4. **Group** with constrained greedy clustering (veto on confident non-matches + mean-link rule) instead of plain
   connected components, so one wrong edge cannot chain two people together.
5. **Review queue**: pairs in the uncertain band plus merges the constraints refused, each with reason codes
   (`TWIN_SUSPECT`, `SUFFIX_CONFLICT`, `DOB_DAY_MONTH_SWAPPED`, `INSURANCE_DEPENDENT_DIFFERS`, ...) and the model's top drivers.
6. **Serve** (FastAPI + PostgreSQL): `/match`, `/records` (online linking without re-running anything), `/entities`,
   `/review-queue`, `/review/{id}/resolve`, `/health`, `/version`.

## Results
**Sealed test set (40,000 records, seed-split, evaluated once):**

| method | precision | recall | F1 |
|---|---:|---:|---:|
| Baseline 1: exact first+last+DOB | 0.9989 | 0.3848 | **0.5556** |
| Baseline 2: Level-1 rules + connected components | 0.9557 | 0.8764 | **0.9144** |
| LightGBM + connected components | 0.9640 | 0.9885 | **0.9761** |
| **LightGBM + constrained clustering (final)** | 0.9926 | 0.9843 | **0.9884** |
| final + oracle reviewer on the review queue (upper bound) | 0.9960 | 0.9848 | **0.9904** |

Dev (tuning set, 20,014 records): final F1 0.9910 (baselines 0.5409 exact-match / 0.9246 rules).
Blocking: 287,176 candidate pairs instead of 799,980,000 (reduction 0.9996), pair completeness 0.968.
Fifth source + late batch (test): F1 0.9877 (4 sources) -> 0.9877 (+source 5) -> 0.9871 (late batch linked incrementally, 20.3 ms/record; full re-run 0.9884).
Review queue: 857 items on test (21 per 1,000 records), each with reason codes.
Error analysis and honest failure modes: [docs/evaluation.md](docs/evaluation.md). Reproduce: `python scripts/score_predictions.py --split test`.

## Data layer (PostgreSQL) - schema, indexes, plans
Five tables: immutable `source_record`, `entity`, `record_entity` (score + rule/model version; PK(record_id) = exactly one
entity per record), `record_entity_history` (merge/unmerge trail), `review_queue` (reasons required by CHECK).
Blocking indexes (B-tree composites on normalised keys, expression/partial indexes, `pg_trgm` GIN) each serve one query;
[docs/query_plans.md](docs/query_plans.md) has EXPLAIN ANALYZE before/after for every one on the 192k-row table.
Kickoff data-layer change (fifth source + e-mail field + lookup-by-email) is migration `002`, applied to the populated table.
Details and rationale: [docs/data_model.md](docs/data_model.md). Partitioning was judged unnecessary at this size and is not
implemented (reasoning there).

EXPLAIN ANALYZE summary (`Seq Scan` before the index, index scan after; 192k rows):

| query | plan before | ms before | plan after | ms after | speed-up |
|---|---|---:|---|---:|---:|
| sdxlast_year  (last_sdx, dob_year) | Seq Scan | 40.19 | Index | 0.03 | 1340x |
| dob_finit  (dob, first initial) | Seq Scan | 35.95 | Index | 0.01 | 2766x |
| phone7  (right(phone,7)) | Seq Scan | 48.30 | Index | 0.02 | 2195x |
| ins4  (right(insurance,4)) | Seq Scan | 46.56 | Index | 0.03 | 1369x |
| addr  (house_no, street_name) | Seq Scan | 40.04 | Index | 0.02 | 2355x |
| name_phon  (first_sdx, last_sdx) | Seq Scan | 39.27 | Index | 0.02 | 2067x |
| swapname_year  (LEAST/GREATEST sdx, year) | Seq Scan | 37.38 | Index | 0.02 | 2336x |
| last_md  (last_sdx, month, day) | Seq Scan | 42.21 | Index | 0.03 | 1362x |
| trigram fuzzy name  (name_norm % 'x') | Seq Scan | 291.51 | Index | 9.69 | 30x |
| email lookup (new query pattern, migration 002) | Seq Scan | 41.48 | Index | 0.01 | 2963x |
| FULL candidate query used by the API (UNION of all passes) | Seq Scan | 670.16 | Index | 10.42 | 64x |

## Repository map
```
scripts/  generate_data.py  split_data.py  level1.py  train.py  evaluate.py  incremental_eval.py  ablation_source5.py
          load_db.py  explain_plans.py  score_predictions.py  make_demo_sample.py  run_all.py
src/pm/   normalize blocking features rules model cluster review linker store api (+ static UI)
db/migrations/  001_schema.sql  002_fifth_source_email.sql  003_indexes.sql
tests/    normalisation, matching rules, clustering constraint, metric, API smoke      models/  trained matcher artifact
data/     split_manifest.json (committed), sample/ (committed); records/ truth/ are regenerated   predictions/  reports/  docs/
```

## Sealing the test set (how to verify)
`scripts/split_data.py` (seed in `data/split_manifest.json`) runs right after generation and before any training code exists
in the git history: commit the generator, split script and manifest first, then the modelling code. Training reads only
`train`/`dev`; thresholds were chosen on dev; `evaluate.py --split test` needs `--confirm-final`. Whole households are
assigned to a split, so no entity or lookalike group straddles it (no leakage).

## Who built what
| member | parts |
|---|---|
| Valeti Bhaskara Rao (@Bhaskarbhasa) | Data generator, sealed split, DATA.md, docs, README |
| Shruti Shri A (@Shrutishri1001) | Blocking, features, LightGBM model, clustering, evaluation, error analysis |
| Babyrani Waikhom (@babyrani4waikhom) | PostgreSQL schema/indexes/query plans, FastAPI, UI, tests, deployment |

## Deploy
`docker build -t pm . && docker run -p 8000:8000 -e PM_STORE=memory pm` serves the API from the committed demo sample with
no database. For a free-tier host: build from the `Dockerfile`, set `PM_STORE=memory` (or `DATABASE_URL` to a managed
PostgreSQL with `pg_trgm`) and `GIT_SHA`.

## Known limitations
Short list here, full list in [docs/limitations.md](docs/limitations.md): synthetic data is easier than real data
(independent noise, one source of lookalikes); blocking caps recall at ~97%; the identity-drift cohort (surname, address, phone
and insurer all change) is largely unrecoverable; the PostgreSQL store uses one connection behind a lock (fine for demo
scale, not for high concurrency); no partitioning.

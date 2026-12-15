# AI_USAGE.md

## Tools
* **Claude Code** (Anthropic CLI/IDE agent, model Claude Sonnet 5.5) wrote most of the first drafts of: the data generator,
  normaliser, blocking, features, clustering, linker, store, API, UI, tests and docs; it also ran the experiments.
* No other LLM/API is used at runtime. The pipeline has no external calls: LightGBM, rapidfuzz, jellyfish, PostgreSQL.

## How we directed it
Break the task by the three levels and the data-layer rules; ask for one component at a time with an acceptance check
(a metric, a test, a query plan); read the numbers before accepting a stage; keep the sealed test untouched
(`evaluate.py` refuses the test split without `--confirm-final`).

## Three places the agent was wrong, and how we caught it
1. **Data that was too easy.** The first generator produced records so clean that the transparent rule scorer alone reached
   pair F1 0.97 and the first ML model 0.995 - there was no room to show learning, and the spec warns that easy data scores
   lower. We caught it by looking at the *baseline* number before building more, and had the agent harden the generator
   (identity-drift and "messy" cohorts, grown children with their own address, insurance/policy changes, namesakes,
   sparse records, higher noise rates). Rules fell to 0.92, GBM + constrained clustering to 0.99: a visible, honest gap.
   The generator was changed *before* any test-set result existed.
2. **A silent feature bug and train/serve skew.** The agent's first `phone_freq` feature mapped the full 10-digit phone
   against a frequency table keyed by the last 7 digits, so it was always the default `1` (silently useless), and even
   when fixed it needed per-pool counts that cannot be known identically for one incoming API record. Caught on code
   review plus the feature-importance report (near-zero gain); the household-frequency features were removed rather than
   patched, which removed the train/serve skew entirely.
3. **Online linking was ~300 ms/record - slower than re-running everything.** The agent's incremental path worked
   (F1 0.9909 vs 0.9918 full re-run) but a profile showed rapidfuzz spawning a thread pool for each of ~16 tiny calls,
   LightGBM multithreading on 5-row inputs, and SHAP values computed for *every* candidate. Fix: single-threaded
   for small batches, SHAP only for the single best pair of the top 3 entities, and none during bulk evaluation
   -> ~25 ms/record. The claim "incremental avoids re-running everything" was only true after this was measured and fixed.
4. (bonus) **A test that asserted the wrong thing.** The agent wrote "twins must score < 0.9" against the *rule* scorer; the
   test failed because the Level-1 rules do not separate twins well (that is exactly what the learned model is for). We
   moved the twin / Jr-Sr tests to the trained model and recorded the rules' weakness in the evaluation as a baseline limit.
5. (bonus) The agent pinned `httpx==0.28` next to Starlette 0.36 whose `TestClient` is incompatible; the API smoke test
   caught it and the pin is `httpx==0.27.2`.

## What we verified ourselves
Every number in the docs is produced by a script in `scripts/` and stored in `reports/`; the docs were written after the
runs and checked against the code (endpoint list vs `/openapi.json`, schema vs `db/migrations`, thresholds vs the model
artifact shown by `/version`).

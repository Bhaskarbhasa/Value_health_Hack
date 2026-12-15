# Architecture

```
 raw source files (5 formats)                         new record (API / late batch)
        │                                                     │
        ▼                                                     ▼
 normalize.py ── per-source parsing: names, DOB, phone, address, insurance tail, e-mail,
        │         phonetic codes (soundex, metaphone, nysiis), nickname canon, Jr/Sr suffix
        ▼
 blocking.py ─── 10 blocking passes; union of candidate pairs (never all-vs-all)        store.py (Memory | PostgreSQL)
        │        batch: group-by keys, skip oversized blocks                              online: same keys, index-backed SQL
        ▼                                                                                  │
 features.py ─── ~55 pair features (edit distance, Jaro-Winkler, phonetics, nickname,      │
        │        swapped name parts / day-month, name rarity, insurance policy vs          │
        │        dependent code, address parts, missing-as-NaN)                           │
        ▼                                                                                  ▼
 model.py ────── LightGBM pair probability (+ transparent rules.py baseline)  ◄──── linker.py (one record → entities)
        ▼
 cluster.py ──── constrained greedy agglomeration → one entity id per record
        ▼
 review.py ───── uncertain pairs + refused merges → review queue with reasons
        ▼
 PostgreSQL: source_record (immutable) · entity · record_entity (score, decision, model version) · review_queue · history
        ▼
 api.py (FastAPI) + static UI: /match /records /entities /review-queue /review/{id}/resolve /health /version
```

## Why these choices
* **Blocking = union of several keys**, each failing on different noise (typo'd surname → phonetic keys; swapped DD/MM → a
  swapped-DOB key; wrong/missing DOB → phonetic name pair; changed address → DOB+initial; swapped name parts → unordered
  name pair). Per-pass recall is in `reports/level1_dev.json`. Oversized blocks (common names) are skipped per pass, not
  globally, because other passes still cover those records.
* **Pairwise classifier on hand-built similarity features, not a text embedding.** The evidence is structured (a DOB that
  differs by a swapped day/month, an insurance policy that matches while the dependent code differs) and the model must
  be explainable to reviewers. Gradient boosting handles NaN natively, so a missing phone is "unknown", never "mismatch".
* **Constrained clustering instead of connected components.** CC chains: one false 0.9 link between two big clusters
  merges both. We process edges by descending probability and refuse a merge when a known cross pair is a confident
  non-match (veto) or when the *mean* known cross-pair probability is below `avg`. Refused merges go to the review
  queue as `blocked_merge`. (Measured on dev: either constraint alone lifts F1 from 0.982 to ~0.991; together they add nothing measurable, so the veto (0.05) ships as a cheap safety net - see evaluation.)
* **Same policy online and in batch.** `Linker` uses the same blocking keys, features, model and link/veto/avg thresholds
  as the batch run, so incremental decisions are not a different system. It links to the best eligible entity,
  creates a new entity if none qualifies, and files a review item when a record bridges two entities
  (`possible_duplicate_entity`) or the best score sits in the review band.
* **Store: PostgreSQL.** Access patterns are equality/range lookups on normalised keys, fuzzy name lookup, transactional
  merge/unmerge with history and constraint enforcement ("a record belongs to exactly one entity"). That is relational
  work: B-tree + `pg_trgm` GIN, CHECK/UNIQUE/FK, triggers. A key-value store would not give the trigram search or
  constraints; a document store buys nothing because records are flat. `MemoryStore` implements the same interface
  for tests, the batch evaluation of the incremental path, and a database-free demo.
* **Review band.** `review_lo` (0.15) .. `link` (0.4 by default, chosen on dev) is the uncertain zone. The queue also contains
  merges blocked by constraints. Every item carries machine-generated reason codes (TWIN_SUSPECT, SUFFIX_CONFLICT,
  DOB_DAY_MONTH_SWAPPED, SAME_HOUSEHOLD_DIFFERENT_DOB, INSURANCE_DEPENDENT_DIFFERS, ...) plus the top model drivers.

## Module map
| module | job |
|---|---|
| `normalize.py`, `nicknames.py` | raw → canonical fields (total functions: never raise on bad data) |
| `blocking.py` | blocking keys and candidate pairs |
| `features.py` | pair features |
| `rules.py` | Level-1 transparent scorer (baseline) |
| `model.py` | LightGBM matcher artifact (model + name stats + thresholds + version) |
| `cluster.py` | connected components and constrained clustering |
| `review.py` | reason codes, batch review queue |
| `linker.py` | online linking of one record |
| `store.py` | `MemoryStore`, `PgStore` (parameterised SQL only) |
| `api.py`, `static/index.html` | service and UI |
| `metrics.py` | pairwise precision / recall / F1 from contingency counts |

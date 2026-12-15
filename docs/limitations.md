# Known limitations (honest account)

## Data / evaluation validity
* **Synthetic data is easier than real data.** Noise is injected independently per record (plus persistent aliases and a
  few hard cohorts). Real systems have *correlated* errors (a whole batch with swapped day/month; a lab that always
  truncates), shared phones/addresses beyond households, and many more name conventions. Treat absolute F1 as an upper
  bound; the baseline-vs-model gap and the error analysis are the meaningful signals.
* Train/dev/test come from one generator and one seed family: there is no distribution shift. The only shift test we ran is
  the held-out-source ablation (source 5 removed from training) in `docs/evaluation.md`.
* Nickname table (~100 names) is used both to *inject* and to *recognise* nicknames, so nickname recall is optimistic for
  nicknames outside the table.
* Dependent-code / policy-number structure of insurance IDs is our assumption.

## Matching
* **Blocking recall ~97% on dev** (pair completeness). Misses are mostly the identity-drift cohort (surname, address, phone
  and insurer all changed - often nothing is shared but first name and birth date) and records with a corrupted DOB *and*
  corrupted name. Those pairs are never compared, so no threshold can recover them; the cure is more blocking keys
  (embedding/ANN or a trigram key on first name + DOB-year window), at the price of more candidates.
* **Twins / same-household lookalikes** are separated mainly by the first name and the insurance dependent code. When
  both are missing or typo'd, twins can be merged, and a *missing* dependent code gives the model nothing to go on; those
  land in the review queue only when the score falls in the band, so a confident wrong merge is possible (see false-merge
  analysis).
* **Surname-change + move + new phone** (drift, ~10% of adults here) holds recall for that cohort at ~93% of pairs on test (92% dev) versus ~99% for plain records.
* Review thresholds are global. A per-source or per-field-completeness threshold (sparse lab records are
  intrinsically less certain) would give a better queue.
* Name handling assumes `First [M] Last`; multi-token given names and middle names written in full are split by
  heuristic (single-letter middle initial). Non-Latin scripts are stripped by accent folding, not transliterated.
* Incremental linking never *splits* an existing entity on its own (only a reviewer can, via `unmerge`), and it cannot
  pull two existing entities together except by proposing a `possible_duplicate_entity` review. Batch re-runs can.

## Engineering
* `PgStore` holds one connection behind a lock: fine for a demo, not for concurrent production traffic (use a pool).
* No auth/rate limiting on the API; review actions are unauthenticated. Logs avoid patient fields, but the API accepts
  and stores PHI-like fields - a real deployment needs access control and encryption at rest.
* Online candidate retrieval caps each blocking pass (`PASSES`), so extremely common keys are truncated to the
  most recent matches; batch skips oversized blocks instead. The two paths therefore differ slightly on very common names.
* Partitioning and pgvector were not implemented (stretch items); reasoning in `docs/data_model.md`.
* The EXPLAIN comparison disables parallel workers and uses one record's parameters; plans for rare/very common values differ.
* Deployed URL: none. Docker files are provided but were not executed in the authoring environment (no Docker
  available); the PostgreSQL path was exercised against a native PostgreSQL 19 instance instead, the compose file targets
  PostgreSQL 16 - the SQL uses nothing newer than 14.

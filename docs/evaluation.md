# Evaluation and error analysis

All numbers are produced by scripts in `scripts/` and stored in `reports/` (this file is rendered by `scripts/render_docs.py`).
Metric = **pairwise F1 over pairs of records placed in the same entity** (precision and recall separate).

## Protocol
* Split sealed before modelling (households, seed in `data/split_manifest.json`); see `DATA.md`.
* Train split: fit LightGBM + name-frequency table. **Dev**: early stopping, clustering thresholds (grid, `reports/dev_cluster_grid.csv`),
  review band, all error analysis that drove design. **Test**: evaluated once with frozen thresholds
  (link=0.4, veto=0.05, avg=0.0, review band [0.15, 0.4)) via `--confirm-final`.
* Selection rule for clustering thresholds (dev): best F1, but among configurations within 0.001 F1 of the best prefer one with a non-zero veto.

## Headline (sealed test set, 40,000 records, 799,980,000 possible pairs)
| method | precision | recall | F1 |
|---|---:|---:|---:|
| Baseline 1: exact first+last+DOB | 0.9989 | 0.3848 | **0.5556** |
| Baseline 2: Level-1 rules + connected components | 0.9557 | 0.8764 | **0.9144** |
| LightGBM + connected components | 0.9640 | 0.9885 | **0.9761** |
| **LightGBM + constrained clustering (final)** | 0.9926 | 0.9843 | **0.9884** |
| final + oracle reviewer on the review queue (upper bound) | 0.9960 | 0.9848 | **0.9904** |

Improvement of the final system over the exact-match baseline: F1 0.5556 -> 0.9884;
over the transparent-rules baseline: 0.9144 -> 0.9884 (+0.0741).
Dev (the set we tuned on) for comparison:

| method (dev, 20,014 records) | precision | recall | F1 |
|---|---:|---:|---:|
| Baseline 1: exact first+last+DOB | 1.0000 | 0.3707 | **0.5409** |
| Baseline 2: Level-1 rules + connected components | 0.9718 | 0.8818 | **0.9246** |
| LightGBM + connected components | 0.9758 | 0.9884 | **0.9821** |
| **LightGBM + constrained clustering (final)** | 0.9973 | 0.9848 | **0.9910** |
| final + oracle reviewer on the review queue (upper bound) | 0.9983 | 0.9861 | **0.9922** |

Dev and test agree to within ~0.003 F1, i.e. no sign that thresholds overfit dev. Both come from the same generator, so this is
a statement about the tuning procedure, not about real-world transfer (see `limitations.md`).

## Level 1 - blocking and rule scoring
| | dev | test |
|---|---:|---:|
| records | 20,014 | 40,000 |
| candidate pairs | 184,109 | 287,176 |
| all pairs | 200,270,091 | 799,980,000 |
| reduction ratio | 0.99908 | 0.99964 |
| pair completeness (true pairs that are candidates) | 0.9703 | 0.9681 |
| blocking time | 0.9s | 1.1s |

Per-pass share of true dev pairs found (union = pair completeness; no single pass is enough):

| pass | recall on true pairs |
|---|---:|
| sdxlast_year | 0.711 |
| dob_finit | 0.676 |
| dobswap_finit | 0.702 |
| phone7 | 0.271 |
| ins4 | 0.190 |
| name_phon | 0.649 |
| addr | 0.440 |
| swapname_year | 0.597 |
| email | 0.000 |
| lastcanon_dobmd | 0.664 |

Rule scorer on dev candidate pairs (pair-level, recall counted over ALL true pairs):
threshold 0.3: P=0.9869 R=0.8602 F1=0.9192, threshold 0.5: P=0.9898 R=0.8381 F1=0.9077, threshold 0.7: P=0.9947 R=0.8072 F1=0.8912, threshold 0.9: P=0.9980 R=0.7371 F1=0.8479.
The pair-level GBM at 0.5 on dev: P=0.9958 R=0.9607 F1=0.9779
(rules: P=0.9898 R=0.8381 F1=0.9077).

## Level 2 - what the model and the grouping add
* Learned model vs rules: the rules lose recall (surname typos + nicknames + swapped DOB together push them under threshold) and cannot
  separate twins; GBM top features by gain:

| feature | gain |
|---|---:|
| dob_ed | 4,470,125 |
| n_conflict | 2,200,918 |
| n_agree | 571,199 |
| full_jw | 393,508 |
| f_jw | 386,916 |
| f_lev | 312,338 |
| name_swap_sim | 279,548 |
| dob_year_diff | 235,340 |
| dob_swap | 218,515 |
| f_nick | 189,633 |

* **Grouping matters as much as the classifier.** Plain connected components over the *same* GBM scores give precision
  0.9640 on test (one wrong edge chains two people); constrained clustering
  gives 0.9926 at essentially unchanged recall. On dev the grid shows both constraints work: veto-only or
  mean-link-only reach F1 ~0.990-0.992 versus 0.982 for connected components; combining them adds nothing measurable
  (`reports/dev_cluster_grid.csv`), so the veto stays as a cheap safety net.
* Consistency: the output is a partition (one entity per record); merges the constraints refuse are listed as review items.

## New requirement: fifth source + late batch (kickoff)
Protocol (`scripts/incremental_eval.py`): A = sources 1-4 only; B = + source 5 (full re-run); C = B's entities, then the late batch linked
**one record at a time** by `Linker` (no re-run); D = full re-run on everything.

| stage | split | records | precision | recall | F1 | time |
|---|---|---:|---:|---:|---:|---:|
| A sources 1-4 | dev | 17,419 | 0.9965 | 0.9843 | 0.9903 | 7.7s |
| B + source 5, full re-run | dev | 18,802 | 0.9972 | 0.9845 | 0.9908 | 7.1s |
| C + late batch, incremental | dev | 20,014 | 0.9971 | 0.9830 | 0.9900 | 21.6s |
| D everything, full re-run | dev | 20,014 | 0.9973 | 0.9848 | 0.9910 | 6.1s |
| A sources 1-4 | test | 34,863 | 0.9917 | 0.9838 | 0.9877 | 8.6s |
| B + source 5, full re-run | test | 37,590 | 0.9917 | 0.9837 | 0.9877 | 10.2s |
| C + late batch, incremental | test | 40,000 | 0.9920 | 0.9822 | 0.9871 | 48.9s |
| D everything, full re-run | test | 40,000 | 0.9926 | 0.9843 | 0.9884 | 10.5s |

* Source 5 (different layout + e-mail) costs nothing: F1 0.9877 -> 0.9877 on test. Pairs involving a source-5
  record: recall 0.9805, precision 0.9919 (test).
* **Held-out-source check (dev):** a model trained with source 5 removed from training scores F1 0.9898 on source-5 pairs
  versus 0.9906 for the production model - the new format is absorbed by the normaliser, not by retraining, because features are
  source-agnostic. (Caveat: our noise model for source 5 is similar to the others; a truly different error profile would hurt more.)
* Late batch, incremental vs full re-run: test F1 0.9871 vs 0.9884; on pairs that involve a late record
  0.9830 vs 0.9888. Incremental cannot pull two *existing* entities together (it proposes a merge for review instead)
  and never splits one, which is where the ~0.006 gap on late pairs comes from.
  Cost: 20.3 ms per record online (2360 linked, 50 new entities,
  115 review items). **Honest note:** at this size a full re-run of 40k records takes only ~10s, so incremental
  is *not* faster for a 2.4k-record batch; its value is that entity IDs stay stable, the cost is independent of table size, and a single new record is
  answered in milliseconds (a full re-run scales with the whole table and renumbers entities).
* Data layer: the schema change was migration `002` on the populated table, with a partial index for the new by-e-mail query
  (`docs/data_model.md`, plans in `docs/query_plans.md`).

## Review queue
Test: 857 items (21.4 per 1,000 records): {'uncertain_pair': 434, 'blocked_merge': 423}. Every item has >=1 reason (DB `CHECK`).
* It captures 171 of 859 missed links (20%) but only 39 of 402 false-merge pairs (10%):
  **most false merges are confident ones the model is sure about**, so a score band cannot catch them. That is an honest weakness; see below.
* Oracle reviewer (queue items resolved by ground truth, then re-grouped): F1 0.9884 -> 0.9904 - a review budget of ~21/1000 records buys about +0.002 F1.

## Error analysis (test)
**Where false merges come from** (402 pairs; 117 are the same household):
by cohort none (69), messy (57), jr_sr (56), twin (54), namesake (42), moved_out (30), messy,twin (25), messy,namesake (19); by source pair S1-S3 (61), S1-S2 (51), S2-S3 (47), S1-S4 (41), S3-S4 (31), S1-S1 (30).
227 of 402 involve a lookalike cohort (twin, Jr/Sr, namesake). Why: twins and Jr/Sr share name, address, phone and
(for twins) DOB; what separates them is a first-name difference of a letter or two and the insurance dependent code, and both are often missing or typo'd
(insurance missing in 46-62% of records). Messy-cohort records (heavy typos) combined with a lookalike are the worst case.

**Where missed links come from** (859 pairs): by cohort none (318), drift (229), messy (57), moved_out (44), namesake (28), drift,moved_out (27), drift,messy (26), married_name,moved_out (20); by source pair S1-S4 (108), S3-S4 (90), S2-S3 (88), S1-S3 (86), S1-S2 (79), S2-S4 (77).
* 604 of 859 (70%) were **never candidates**: blocking (pair completeness 0.968) is the
  recall bottleneck, not the classifier.
* Field profile of missed pairs: surname differs 76%, DOB differs 42%, first name differs (not a nickname) 55%,
  phone missing/different 96%, address missing/different 93%, insurance missing/different 92%.
  Pairs that differ on nearly everything are identity-drift cases (surname, address, phone, insurer all changed): there is simply no shared evidence.

Recall by cohort (test):

| cohort (either record) | true pairs | recall |
|---|---:|---:|
| plain (no flag) | 36,953 | 0.9914 |
| moved_out | 4,504 | 0.9902 |
| namesake | 3,219 | 0.9913 |
| twin | 1,062 | 0.9896 |
| jr_sr | 612 | 0.9869 |
| married_name | 683 | 0.9736 |
| messy | 2,187 | 0.9739 |
| drift | 3,182 | 0.9280 |

Recall by source pair (test): lowest S4-S5 = 0.975, highest
S5-S5 = 1.000; the pharmacy source (S4: highest error multiplier, 28% missing address) is involved in the weakest pairs.

## What we would do next (ranked by expected gain)
1. More blocking keys / ANN retrieval for drift-type pairs (first name + DOB window; embedding retrieval) - recall bottleneck.
2. Dependent-code/age-gap-aware features and a "household" latent (group records by shared phone/address first, then resolve inside the household) to cut twin/Jr-Sr false merges.
3. Per-source and per-completeness review thresholds; today a single band misses confident false merges.
4. Train on mined hard negatives (family pairs) with higher weight; add calibration (isotonic on dev) so score bands mean the same thing across sources.

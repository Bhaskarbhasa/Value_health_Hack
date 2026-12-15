# API reference

Interactive OpenAPI docs: `GET /docs` (Swagger) and `GET /openapi.json`. A small UI is served at `/`.
Start: `uvicorn pm.api:app --app-dir src --port 8000` (see `docs/runbook.md`).
Errors are JSON: `422` validation (field-level detail), `404` unknown entity/review, `409` review already resolved,
`503` database unavailable (never a stack trace), `500 {"error":"internal_error","request_id":...}`. Every response has `X-Request-ID`.

## Ops
| endpoint | returns |
|---|---|
| `GET /health` | `{"status":"ok","store":"postgres","database":true}`; `503` + `degraded` if the DB ping fails |
| `GET /version` | `{"service_version","git_sha","model_version","rule_version","thresholds"}`; `git_sha` from env `GIT_SHA` or `git rev-parse` |

## Matching
### `POST /match?top=5`  (read-only)
Body = one raw record in the layout of its source (`source` 1-5 selects the parser):
```json
{"source": 4, "full_name": "Jon Smyth", "dob_raw": "04-Mar-1985", "sex_raw": "M",
 "phone_raw": "555-123-4567", "address_raw": "12 Maple St, Springfield, IL, 62704", "insurance_raw": "****345678"}
```
Response: normalised record, `decision_if_ingested` (`link_to_existing` | `create_new_entity`) and ranked entity matches:
```json
{"matches": [{"entity_id": 123, "score": 0.97, "mean_score": 0.95, "min_score": 0.91, "best_record_id": 456,
              "candidate_records": 3, "auto_link_eligible": true,
              "reasons": ["DOB_DAY_MONTH_SWAPPED: ...", "MODEL_DRIVERS: dob_ed(+3.1), f_nick(+1.2), ..."]}]}
```
`score` = best pair probability to any record of the entity; `auto_link_eligible` = score >= link threshold **and** the
entity's other candidate records do not contradict it (min >= veto, mean >= avg).

### `POST /records` (201)
Persists the record and links it: to the best eligible entity (`decision: "auto"`), or a new entity (`"new_entity"`).
Also creates review items (`review_items_created`) for uncertain near-matches and for records that bridge two entities.
Validation: a name is required; `source` 1-5; `record_date` YYYY-MM-DD (default today); field length limits.

## Entities and review
| endpoint | |
|---|---|
| `GET /entities/{id}` | all records linked to the entity (with score, decision and model version in PostgreSQL mode) |
| `GET /review-queue?status=pending&limit=50` | items, most uncertain first: `{review_id, record_id_a, record_id_b, score, reasons[], kind, status}` |
| `POST /review/{id}/resolve` `{"resolution":"match"\|"distinct"}` | `match` merges the two entities (`merge_entities`, one transaction, history rows written); `distinct` splits record b into its own entity if they were together (`unmerge_record`) |

`kind` is `uncertain_pair` (score in the review band), `blocked_merge` (clustering/linker refused a merge because of
conflicting evidence) or `possible_duplicate_entity` (a new record matches two entities).

## curl
```bash
curl -s localhost:8000/health
curl -s localhost:8000/version
curl -s -X POST 'localhost:8000/match?top=3' -H 'content-type: application/json' \
  -d '{"source":5,"full_name":"Maria Garcia","dob_raw":"May 9, 1971","phone_raw":"+15551234567"}'
curl -s localhost:8000/review-queue?limit=5
```

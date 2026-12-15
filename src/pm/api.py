"""FastAPI service: record in -> likely matches out, plus ingest/link, entity and review-queue endpoints.

Configuration (env): PM_STORE=postgres|memory, DATABASE_URL, PM_MODEL_PATH, GIT_SHA, LOG_LEVEL,
PM_DEMO_SAMPLE (memory mode seed file). See .env.example."""
from __future__ import annotations

import logging
import os
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from . import __version__
from .linker import Linker
from .model import Matcher
from .normalize import normalize_frame, normalize_record
from .pipeline import resolve
from .rules import RULE_VERSION
from .store import MemoryStore, PgStore

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("pm.api")
try:                                   # pick up .env for local runs; real env vars always win
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def git_sha() -> str:
    sha = os.environ.get("GIT_SHA")
    if sha and sha != "dev":
        return sha
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return sha or "unknown"


# ----------------------------------------------------------------------------- schemas
class RecordIn(BaseModel):
    """A raw patient record in the layout of one of the five source systems."""
    source: int = Field(5, ge=1, le=5, description="source system 1-5 (controls how dates/names are parsed)")
    full_name: str = Field("", max_length=200, description="'LAST, FIRST' (src 2) or 'First Last' (src 4/5)")
    first_name: str = Field("", max_length=100)
    last_name: str = Field("", max_length=100)
    dob_raw: str = Field("", max_length=40, description="date of birth as the source formats it")
    sex_raw: str = Field("", max_length=20)
    phone_raw: str = Field("", max_length=40)
    address_raw: str = Field("", max_length=200)
    city: str = Field("", max_length=80)
    state: str = Field("", max_length=20)
    zip: str = Field("", max_length=12)
    insurance_raw: str = Field("", max_length=40)
    email: str = Field("", max_length=120)
    record_date: str = Field("", max_length=10, description="YYYY-MM-DD; defaults to today")

    @model_validator(mode="after")
    def need_some_identity(self):
        if not (self.full_name.strip() or self.first_name.strip() or self.last_name.strip()):
            raise ValueError("provide a name (full_name, or first_name/last_name)")
        if self.record_date:
            try:
                pd.Timestamp(self.record_date)
            except Exception as e:  # noqa: BLE001
                raise ValueError("record_date must be YYYY-MM-DD") from e
        return self


class ResolveIn(BaseModel):
    resolution: Literal["match", "distinct"]


# ----------------------------------------------------------------------------- app
def build_store(matcher: Matcher):
    kind = os.environ.get("PM_STORE", "postgres").lower()
    if kind == "memory":
        store = MemoryStore()
        sample = Path(os.environ.get("PM_DEMO_SAMPLE", ROOT / "data" / "sample" / "demo_records.csv"))
        if sample.exists():
            raw = pd.read_csv(sample, dtype=str, keep_default_na=False)
            norm = normalize_frame(raw)
            labels, *_ = resolve(norm, matcher)
            ents = {}
            for i, (rec, nrm) in enumerate(zip(raw.to_dict("records"), norm.to_dict("records"))):
                e = ents.setdefault(int(labels[i]), store.new_entity())
                store.add_record(int(rec["record_id"]), rec, nrm, e, 1.0, "auto", matcher.version, rec.get("batch", "base"))
            log.info("memory store seeded with %d demo records", len(raw))
        return store, "memory"
    return PgStore(os.environ.get("DATABASE_URL", "postgresql://pm:pm@localhost:5432/pm")), "postgres"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    path = os.environ.get("PM_MODEL_PATH", str(ROOT / "models" / "matcher.joblib"))
    app.state.matcher = Matcher.load(path)
    app.state.store, app.state.store_kind = build_store(app.state.matcher)
    app.state.linker = Linker(app.state.store, app.state.matcher)
    app.state.sha = git_sha()
    log.info("ready: model=%s store=%s sha=%s", app.state.matcher.version, app.state.store_kind, app.state.sha)
    yield
    if hasattr(app.state.store, "close"):
        app.state.store.close()


app = FastAPI(title="Patient Record Matching", version=__version__, lifespan=lifespan,
              description="Entity resolution across clinic, lab and pharmacy patient lists. "
                          "Find likely matches for a record, link it to an entity, and work the review queue.")


@app.middleware("http")
async def request_log(request: Request, call_next):
    rid = uuid.uuid4().hex[:8]
    t = time.time()
    try:
        resp = await call_next(request)
    except Exception:  # noqa: BLE001
        log.exception("unhandled error rid=%s path=%s", rid, request.url.path)
        return JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
    resp.headers["X-Request-ID"] = rid
    log.info("rid=%s %s %s -> %s %.0fms", rid, request.method, request.url.path, resp.status_code, 1000 * (time.time() - t))
    return resp


def _db_guard(fn):
    """Turn database outages into a clear 503 instead of a stack trace."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            if e.__class__.__module__.startswith("psycopg"):
                log.error("database error: %s", e)
                raise HTTPException(503, "database unavailable or rejected the operation") from e
            raise
    return wrapper


def _match_json(m):
    return {"entity_id": m.entity_id, "score": round(m.score, 4), "mean_score": round(m.mean_score, 4), "min_score": round(m.min_score, 4),
            "best_record_id": m.best_record_id, "candidate_records": m.n_candidates, "auto_link_eligible": m.eligible, "reasons": m.reasons}


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health", tags=["ops"])
def health(request: Request):
    store = request.app.state.store
    ok = True
    if request.app.state.store_kind == "postgres":
        try:
            with store._lock:
                store.conn.execute("SELECT 1")
                store.conn.rollback()
        except Exception:  # noqa: BLE001
            ok = False
    return JSONResponse({"status": "ok" if ok else "degraded", "store": request.app.state.store_kind, "database": ok},
                        status_code=200 if ok else 503)


@app.get("/version", tags=["ops"])
def version(request: Request):
    m = request.app.state.matcher
    return {"service_version": __version__, "git_sha": request.app.state.sha, "model_version": m.version,
            "rule_version": RULE_VERSION, "thresholds": m.thresholds}


@app.post("/match", tags=["matching"])
@_db_guard
def match(rec: RecordIn, request: Request, top: int = Query(5, ge=1, le=25)):
    """Likely matches for a record, best first. Read-only: nothing is stored."""
    norm = normalize_record(rec.model_dump())
    lk: Linker = request.app.state.linker
    ms = lk.match(norm, top=top)
    th = request.app.state.matcher.thresholds
    would = "link_to_existing" if any(m.eligible for m in ms) else "create_new_entity"
    return {"normalized": {k: norm[k] for k in ("first", "middle", "last", "suffix", "dob", "gender", "phone", "street", "zip", "ins_digits", "email")},
            "decision_if_ingested": would, "matches": [_match_json(m) for m in ms],
            "thresholds": {"link": th["link"], "review_lo": th["review_lo"]}, "model_version": request.app.state.matcher.version}


@app.post("/records", tags=["matching"], status_code=201)
@_db_guard
def ingest(rec: RecordIn, request: Request):
    """Add a record and link it to an existing entity (or create one). Uncertain cases are queued for review."""
    raw = rec.model_dump()
    if not raw["record_date"]:
        raw["record_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    lk: Linker = request.app.state.linker
    res = lk.link(raw, batch="live")
    return {"record_id": res.record_id, "entity_id": res.entity_id, "decision": res.decision, "score": round(res.score, 4),
            "model_version": res.model_version, "candidates_considered": res.n_candidates,
            "review_items_created": [{"with_record_id": r["b"], "kind": r["kind"], "score": round(r["score"], 4), "reasons": r["reasons"]} for r in res.reviews]}


@app.get("/entities/{entity_id}", tags=["entities"])
@_db_guard
def entity(entity_id: int, request: Request):
    rows = request.app.state.store.get_entity(entity_id)
    if not rows:
        raise HTTPException(404, f"entity {entity_id} not found")
    return {"entity_id": entity_id, "records": rows}


@app.get("/review-queue", tags=["review"])
@_db_guard
def review_queue(request: Request, status: Literal["pending", "confirmed_match", "confirmed_distinct", "all"] = "pending",
                 limit: int = Query(50, ge=1, le=500)):
    """Uncertain pairs and refused merges, each with human-readable reasons."""
    items = request.app.state.store.list_reviews(status, limit)
    return {"count": len(items), "items": items}


@app.post("/review/{review_id}/resolve", tags=["review"])
@_db_guard
def resolve_review(review_id: int, body: ResolveIn, request: Request):
    """Reviewer decision: 'match' merges the two entities, 'distinct' keeps/splits them (one transaction, history kept)."""
    try:
        return request.app.state.store.resolve_review(review_id, body.resolution)
    except KeyError:
        raise HTTPException(404, f"review {review_id} not found")
    except ValueError as e:
        raise HTTPException(409, str(e))

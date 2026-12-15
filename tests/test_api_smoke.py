"""API smoke test (no database: PM_STORE=memory with the committed demo sample)."""
import os
from pathlib import Path

import pytest

os.environ["PM_STORE"] = "memory"
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "matcher.joblib").exists(), reason="model artifact missing")


@pytest.fixture(scope="module")
def client():
    from pm.api import app
    with TestClient(app) as c:
        yield c


def test_health_and_version(client):
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    v = client.get("/version").json()
    assert v["model_version"].startswith("gbm-") and v["git_sha"]


def test_openapi_documented(client):
    spec = client.get("/openapi.json").json()
    assert {"/match", "/records", "/review-queue", "/health", "/version"} <= set(spec["paths"])


def test_validation_errors_are_clear_422(client):
    r = client.post("/match", json={"source": 9, "full_name": "x"})
    assert r.status_code == 422
    r = client.post("/match", json={"source": 2, "dob_raw": "1990-01-01"})          # no name at all
    assert r.status_code == 422
    assert client.post("/match", json={"full_name": "A B", "record_date": "not-a-date"}).status_code == 422


def test_match_finds_existing_patient_through_noise(client):
    import pandas as pd
    demo = pd.read_csv(ROOT / "data" / "sample" / "demo_records.csv", dtype=str, keep_default_na=False)
    row = demo[(demo.source == "1") & (demo.phone_raw != "") & (demo.dob_raw != "")].iloc[0].to_dict()
    probe = {k: row[k] for k in ("source", "first_name", "last_name", "dob_raw", "sex_raw", "phone_raw", "address_raw", "city", "zip", "insurance_raw")}
    probe["first_name"] = probe["first_name"][:-1] or probe["first_name"]          # drop a letter: typo
    j = client.post("/match", json={**probe, "source": int(probe["source"])}).json()
    assert j["matches"], "expected at least one candidate entity"
    assert j["matches"][0]["score"] > 0.5 and j["decision_if_ingested"] == "link_to_existing"


def test_ingest_unknown_creates_entity_then_second_copy_links(client):
    rec = {"source": 5, "full_name": "Zephaniah Quillfeather", "dob_raw": "June 9, 1971", "sex_raw": "male",
           "phone_raw": "+15559876543", "address_raw": "4 Nowhere Lane", "zip": "00001", "email": "zq@example.com"}
    a = client.post("/records", json=rec)
    assert a.status_code == 201 and a.json()["decision"] == "new_entity"
    b = client.post("/records", json={**rec, "full_name": "Zephania Quillfeather", "phone_raw": ""})
    assert b.json()["decision"] == "auto" and b.json()["entity_id"] == a.json()["entity_id"]
    ent = client.get(f"/entities/{a.json()['entity_id']}").json()
    assert len(ent["records"]) == 2


def test_unknown_entity_404_and_review_queue_shape(client):
    assert client.get("/entities/999999999").status_code == 404
    q = client.get("/review-queue").json()
    assert "items" in q
    for it in q["items"]:
        assert it["reasons"]

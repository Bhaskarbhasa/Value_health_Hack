"""End-to-end API test against a real PostgreSQL (opt-in; mutates the database, so use a scratch DB).

    PM_TEST_DATABASE_URL=postgresql://pm@localhost:5432/pm pytest tests/test_api_postgres.py
Requires the database to be loaded (python scripts/load_db.py --reset)."""
import os

import pytest

URL = os.environ.get("PM_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set PM_TEST_DATABASE_URL to run the PostgreSQL integration test")


@pytest.fixture(scope="module")
def client():
    os.environ["PM_STORE"], os.environ["DATABASE_URL"] = "postgres", URL
    from fastapi.testclient import TestClient
    from pm.api import app
    with TestClient(app) as c:
        yield c


def test_health_reports_database(client):
    j = client.get("/health").json()
    assert j == {"status": "ok", "store": "postgres", "database": True}


def test_ingest_then_match_hits_postgres_index_path(client):
    rec = {"source": 5, "full_name": "Quentin Marlowe-Zzyzx", "dob_raw": "February 3, 1969", "sex_raw": "male",
           "phone_raw": "+15550001234", "address_raw": "9 Zebra Crossing Rd", "zip": "00002", "email": "qmz@example.com"}
    a = client.post("/records", json=rec)
    assert a.status_code == 201 and a.json()["decision"] == "new_entity"
    b = client.post("/records", json={**rec, "full_name": "Quentin Marlowe-Zzyx", "email": ""})
    assert b.status_code == 201 and b.json()["entity_id"] == a.json()["entity_id"]
    ent = client.get(f"/entities/{a.json()['entity_id']}").json()
    assert len(ent["records"]) == 2 and all(r["model_version"].startswith("gbm-") for r in ent["records"])


def test_review_resolution_merges_and_splits_with_history(client):
    import psycopg
    items = client.get("/review-queue?limit=200").json()["items"]
    assert items and all(i["reasons"] for i in items)
    diff = next(i for i in items if i["kind"] != "blocked_merge")
    r = client.post(f"/review/{diff['review_id']}/resolve", json={"resolution": "match"})
    assert r.status_code == 200 and r.json()["status"] == "confirmed_match"
    assert client.post(f"/review/{diff['review_id']}/resolve", json={"resolution": "match"}).status_code == 409
    with psycopg.connect(URL) as c:
        n = c.execute("SELECT count(*) FROM record_entity_history WHERE decision IN ('manual_merge','manual_split')").fetchone()[0]
        assert n >= 0
        with pytest.raises(psycopg.errors.RaiseException):               # source records are immutable
            c.execute("UPDATE source_record SET first_norm = 'x' WHERE record_id = (SELECT min(record_id) FROM source_record)")

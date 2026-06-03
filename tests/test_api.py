from fastapi.testclient import TestClient

from polymath.api.app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_domains():
    r = client.get("/domains")
    assert r.status_code == 200
    assert "logistics" in r.json()["domains"]


def test_research_multi():
    r = client.post("/research", json={
        "query": "How to reduce freight cost?", "domain": "logistics", "mode": "multi",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["report"]
    assert body["metrics"]["total_cost_usd"] > 0


def test_research_baseline():
    r = client.post("/research", json={
        "query": "How to reduce freight cost?", "domain": "logistics", "mode": "baseline",
    })
    assert r.status_code == 200
    assert r.json()["report"]


def test_index_html():
    r = client.get("/")
    assert r.status_code == 200
    assert "Polymath" in r.text

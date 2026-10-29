from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database import init_db

init_db()
client=TestClient(app)

def test_health():
    r=client.get("/api/v1/health")
    assert r.status_code==200
    assert r.json()["status"]=="ok"

def test_demo_step_and_latest():
    r=client.post("/api/v1/demo/step",json={"scenario":"imbalance"})
    assert r.status_code==200, r.text
    body=r.json()
    assert body["source"]=="demo"
    assert body["predicted_condition"]
    latest=client.get("/api/v1/sensors/latest")
    assert latest.status_code==200

def test_invalid_payload_is_rejected():
    r=client.post("/api/v1/sensors/readings",json={"source":"esp32","vibration_rms":-1})
    assert r.status_code==422

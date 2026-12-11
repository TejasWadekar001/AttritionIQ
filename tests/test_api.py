import io, pytest
from fastapi.testclient import TestClient
from app.main import app
from generate_data import generate

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c: yield c

def row(i=1):
    r = generate(n=5, seed=9).drop(columns="attrition").iloc[i].to_dict()
    return {"external_id": f"T{i}", **{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}}

def test_health(client): assert client.get("/health").json()["status"] == "ok"

def test_employee_lifecycle(client):
    e = client.post("/employees", json=row()).json()
    p = client.post(f"/employees/{e['id']}/predict").json(); assert 0 <= p["risk"] <= 1
    i = client.post("/interventions", json={"employee_id": e["id"], "action": "Reduce overtime"}).json()
    assert client.patch(f"/interventions/{i['id']}", json={"status": "done"}).json()["status"] == "done"
    assert client.get("/analytics/summary").json()["employees_scored"] >= 1
    assert client.delete(f"/employees/{e['id']}").status_code == 204

def test_validation_rejects_bad_input(client):
    bad = row(); bad["satisfaction"] = 9
    assert client.post("/employees", json=bad).status_code == 422

def test_bulk_csv(client):
    csv = generate(n=10, seed=5).drop(columns="attrition"); csv.insert(0, "external_id", [f"B{i}" for i in range(10)])
    r = client.post("/employees/bulk", files={"file": ("x.csv", csv.to_csv(index=False), "text/csv")}).json()
    assert r["imported"] == 10 and r["error_count"] == 0

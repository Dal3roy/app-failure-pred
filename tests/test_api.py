"""End-to-end tests: raw JSON in -> preprocessing -> model -> JSON out."""
import sys, pytest
sys.path.insert(0, "src")
import app as api


@pytest.fixture
def client():
    return api.app.test_client()

JOB = {"memory_GB": 16, "network_log10_MBps": 1.2, "local_IO_log10_MBps": -0.3, "NFS_IO_log10_MBps": -3.0}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_predict_single(client):
    r = client.post("/predict", json=JOB)
    p = r.get_json()["failure_probability"]
    assert r.status_code == 200 and 0 <= p <= 1


def test_predict_batch(client):
    r = client.post("/predict", json=[JOB, JOB])
    assert r.status_code == 200 and len(r.get_json()) == 2


def test_missing_and_bad_values_do_not_crash(client):
    dirty = {"memory_GB": -999, "network_log10_MBps": "n/a"}   # sentinel, text, missing keys
    r = client.post("/predict", json=dirty)
    assert r.status_code == 200 and 0 <= r.get_json()["failure_probability"] <= 1


def test_rejects_non_json(client):
    assert client.post("/predict", data="hello").status_code == 400


def test_deterministic(client):
    a = client.post("/predict", json=JOB).get_json()
    b = client.post("/predict", json=JOB).get_json()
    assert a == b


def test_new_model_integrates():
    """Automated check for an updated model: same inputs/outputs contract and quality floor."""
    import pandas as pd
    from sklearn.metrics import average_precision_score
    test = pd.read_csv("tests/fixtures/test.csv")
    p = api.MODEL.predict_proba(test[api.BUNDLE["features"]])[:, 1]
    assert average_precision_score(test["failed"], p) > 0.30      # chance is about 0.08
    from features import FEATURES
    assert sorted(api.BUNDLE["features"]) == sorted(FEATURES)
    r = api.app.test_client().post("/predict", json=JOB)
    assert set(r.get_json()) == {"failure_probability", "predicted_failure"}

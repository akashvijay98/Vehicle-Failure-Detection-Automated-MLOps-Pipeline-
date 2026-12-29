import io
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from vehicle_failure.model_files import read_model
from vehicle_failure.serving import api
from vehicle_failure.training.dataset import load

client = TestClient(api.app)


def test_schema(monkeypatch):
    backend = Mock()
    monkeypatch.setattr(api, "runtime", backend)
    for features in [{}, dict.fromkeys(api.COLUMNS), dict.fromkeys(api.COLUMNS, "na"),
                     dict(dict.fromkeys(api.COLUMNS, 1), extra=2)]:
        assert client.post("/predict", json={"features": features}).status_code == 422
    backend.assert_not_called()


def test_gateway(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_DIR", raising=False)
    monkeypatch.setenv("ENDPOINT_NAME", "aps-test")
    runtime = Mock()
    monkeypatch.setattr(api, "runtime", lambda: runtime)
    prediction = dict(label=1, score=0.3, threshold=0.2)
    runtime.invoke_endpoint.return_value = {"Body": io.BytesIO(json.dumps(prediction).encode())}
    record = {"features": dict.fromkeys(api.COLUMNS, 1)}
    assert client.post("/predict", json=record).json() == prediction
    assert runtime.invoke_endpoint.call_args.kwargs["EndpointName"] == "aps-test"


@pytest.mark.skipif(not Path("out/example.json").exists(), reason="Run python -m vehicle_failure.training.run_local first")
def test_real_model(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_DIR", "out/model")
    record = json.loads(Path("out/example.json").read_text())
    record["features"] = dict(reversed(record["features"].items()))
    result = client.post("/predict", json=record)
    assert result.status_code == 200
    model, meta = read_model(Path("out") / "model")
    X, _ = load(Path("out") / "test")
    assert result.json()["score"] == pytest.approx(model.predict_proba(X.iloc[:1])[0, 1])
    assert result.json()["threshold"] == meta["selected"]["threshold"]
    monkeypatch.setattr(api, "predictor", lambda folder: (model, meta["selected"]["threshold"]))
    with TestClient(api.container) as container:
        assert container.get("/ping").is_success
        assert container.post("/invocations", json=record).json() == result.json()

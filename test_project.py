import io
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import deploy
import ml

client = TestClient(api.app)


def test_threshold_handles_ties():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.3, 0.3, 0.6])
    threshold = ml.threshold_for(y, scores)
    assert threshold == 0.3
    assert ml.metrics(y, scores, threshold)["cost"] == 10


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


def test_unapproved():
    aws = Mock()
    aws.describe_model_package.return_value = {"ModelApprovalStatus": "PendingManualApproval"}
    with pytest.raises(ValueError):
        deploy.deploy(aws, "package", "name", "role")
    aws.create_model.assert_not_called()


@pytest.mark.skipif(not Path("out/example.json").exists(), reason="Run python ml.py local first")
def test_real_model(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_DIR", "out/model")
    record = json.loads(Path("out/example.json").read_text())
    record["features"] = dict(reversed(record["features"].items()))
    result = client.post("/predict", json=record)
    assert result.status_code == 200
    model, meta = ml.read_model(ml.OUT / "model")
    X, _ = ml.load(ml.OUT / "test")
    assert result.json()["score"] == pytest.approx(model.predict_proba(X.iloc[:1])[0, 1])
    assert result.json()["threshold"] == meta["selected"]["threshold"]
    monkeypatch.setattr(api, "predictor", lambda folder: (model, meta["selected"]["threshold"]))
    with TestClient(api.container) as container:
        assert container.get("/ping").is_success
        assert container.post("/invocations", json=record).json() == result.json()

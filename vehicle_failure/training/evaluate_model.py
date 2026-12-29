"""Score the saved model on the held-out test split and export an example request."""
import json

from vehicle_failure.model_files import read_model, save_json
from .dataset import SHA, load
from .metrics import metrics


def evaluate(test, folder, dest):
    model, meta = read_model(folder)
    X, y = load(test)
    scores = model.predict_proba(X)[:, 1]
    report = metrics(y, scores, meta["selected"]["threshold"])
    report.update(selected=meta["selected"], trials=meta["trials"],
                  always_negative_cost=int(500*y.sum()), source_sha256=SHA)
    save_json(dest / "evaluation.json", report)
    print(json.dumps(report, indent=2))
    save_json(dest / "example.json", {"features": json.loads(X.iloc[0].to_json())})

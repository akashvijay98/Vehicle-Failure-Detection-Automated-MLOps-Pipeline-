"""Read saved XGBoost models and write JSON metadata and reports."""
import json

from xgboost import XGBClassifier


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_model(folder):
    model = XGBClassifier(n_jobs=4)
    model.load_model(folder / "model.ubj")
    return model, json.loads((folder / "metadata.json").read_text())

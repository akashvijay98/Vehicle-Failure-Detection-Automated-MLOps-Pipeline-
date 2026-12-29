"""Tune XGBoost on the validation split and save the lowest-cost model."""
import json

from xgboost import XGBClassifier

from vehicle_failure.model_files import save_json
from .dataset import SHA, load
from .metrics import metrics, threshold_for


def train(folder, dest):
    X, y = load(folder / "train")
    val, truth = load(folder / "validation")
    ratio = float((y == 0).sum() / y.sum())
    dest.mkdir(parents=True, exist_ok=True)
    trials = []
    best = None
    for depth in (4, 7):
        for weight in (1., ratio**0.5, ratio):
            model = XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=depth,
                                  scale_pos_weight=weight, tree_method="hist", n_jobs=4,
                                  eval_metric="aucpr", early_stopping_rounds=30, random_state=42)
            model.fit(X, y, eval_set=[(val, truth)], verbose=False)
            scores = model.predict_proba(val)[:, 1]
            threshold = threshold_for(truth, scores)
            result = metrics(truth, scores, threshold)
            trial = dict(depth=depth, weight=weight, rounds=model.best_iteration+1,
                         threshold=threshold, **result)
            print(json.dumps(trial), flush=True)
            trials.append(trial)
            key = (result["cost"], -result["average_precision"])
            if best is None or key < best:
                best, winner = key, trial
                model.save_model(dest / "model.ubj")
    save_json(dest / "metadata.json", dict(features=list(X.columns), selected=winner,
                                      trials=trials, source_sha256=SHA))

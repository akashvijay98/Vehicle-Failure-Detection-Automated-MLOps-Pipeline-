"""Shared local and SageMaker jobs for Scania APS classification."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
SHA = "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"
DATA = Path("data/aps.zip")
OUT = Path("out")
PROC = Path("/opt/ml/processing")


def download():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        urlretrieve(URL, DATA)
    verify(DATA)
    return DATA


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected UCI archive. Check the source and checksum.")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def preprocess(path, dest):
    verify(path)
    with ZipFile(path) as archive:
        for name, rows, positives in [("training", 60000, 1000), ("test", 16000, 375)]:
            with archive.open(f"aps_failure_{name}_set.csv") as stream:
                frame = pd.read_csv(stream, skiprows=20, na_values=["na"])
            labels = frame.pop("class").map({"neg": 0, "pos": 1})
            if (frame.shape != (rows, 170) or labels.isna().any()
                    or labels.sum() != positives or np.isinf(frame.to_numpy()).any()):
                raise ValueError(f"Invalid {name} data")
            if name == "training":
                columns = frame.columns
                train, val = train_test_split(frame.index, stratify=labels,
                                              test_size=0.2, random_state=42)
                splits = {"train": train, "validation": val}
            else:
                if not frame.columns.equals(columns):
                    raise ValueError("Mismatched features")
                splits = {"test": frame.index}
            for split, idx in splits.items():
                folder = dest / split
                folder.mkdir(parents=True, exist_ok=True)
                np.savez(folder / "records.npz", X=frame.loc[idx].to_numpy("float32"),
                         y=labels.loc[idx].to_numpy(), columns=columns.to_numpy(str))


def load(folder):
    with np.load(folder / "records.npz") as data:
        return pd.DataFrame(data["X"], columns=data["columns"]), data["y"]


def threshold_for(y, scores):
    # Include the no-alert policy when it is representable.
    thresholds = np.unique(np.append(scores, 1.0))
    order = np.argsort(scores)
    below = np.searchsorted(scores[order], thresholds)
    missed = np.r_[0, np.cumsum(y[order])][below]
    false_alerts = len(y) - y.sum() - (below - missed)
    return float(thresholds[np.argmin(10 * false_alerts + 500 * missed)])


def metrics(y, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, cost=10*fp + 500*fn,
                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                average_precision=float(average_precision_score(y, scores)))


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
    save(dest / "metadata.json", dict(features=list(X.columns), selected=winner,
                                      trials=trials, source_sha256=SHA))


def read_model(folder):
    model = XGBClassifier(n_jobs=4)
    model.load_model(folder / "model.ubj")
    return model, json.loads((folder / "metadata.json").read_text())


def evaluate(test, folder, dest):
    model, meta = read_model(folder)
    X, y = load(test)
    scores = model.predict_proba(X)[:, 1]
    report = metrics(y, scores, meta["selected"]["threshold"])
    report.update(selected=meta["selected"], trials=meta["trials"],
                  always_negative_cost=int(500*y.sum()), source_sha256=SHA)
    save(dest / "evaluation.json", report)
    print(json.dumps(report, indent=2))
    save(dest / "example.json", {"features": json.loads(X.iloc[0].to_json())})


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["serve"]:
            import uvicorn
            uvicorn.run("api:container", host="0.0.0.0", port=8080)
        case ["local"]:
            preprocess(download(), OUT)
            train(OUT, OUT / "model")
            evaluate(OUT / "test", OUT / "model", OUT)
        case ["preprocess"]:
            preprocess(PROC / "raw/aps.zip", PROC)
        case ["train"]:
            train(Path("/opt/ml/input/data"), Path("/opt/ml/model"))
        case ["evaluate"]:
            folder = PROC / "extracted"
            with tarfile.open(PROC / "artifact/model.tar.gz") as archive:
                archive.extractall(folder, filter="data")
            evaluate(PROC / "test", folder, PROC / "report")
        case _:
            sys.exit("Usage: python ml.py local|preprocess|train|evaluate")

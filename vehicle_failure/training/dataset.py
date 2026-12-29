"""Download and verify the Scania archive, then prepare the three dataset splits."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
SHA = "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"
DATA = Path("data/aps.zip")


def download():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        urlretrieve(URL, DATA)
    verify(DATA)
    return DATA


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected UCI archive. Check the source and checksum.")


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

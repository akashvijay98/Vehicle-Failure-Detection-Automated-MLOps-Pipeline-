"""Docker installs this as /app/ml.py. Processing jobs also import PROC and train."""
from pathlib import Path
import sys
import tarfile

from vehicle_failure.training.dataset import preprocess
from vehicle_failure.training.evaluate_model import evaluate
from vehicle_failure.training.train_model import train

PROC = Path("/opt/ml/processing")


def main():
    match sys.argv[1:]:
        case ["serve"]:
            import uvicorn
            uvicorn.run("vehicle_failure.serving.api:container", host="0.0.0.0", port=8080)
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
            sys.exit("Usage: python /app/ml.py serve|preprocess|train|evaluate")


if __name__ == "__main__":
    main()

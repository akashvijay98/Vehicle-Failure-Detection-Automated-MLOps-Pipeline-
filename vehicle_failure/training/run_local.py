"""Run the full workflow locally from the repository root."""
from pathlib import Path

from .dataset import download, preprocess
from .train_model import train
from .evaluate_model import evaluate


def main():
    output = Path("out")
    model = output / "model"
    preprocess(download(), output)
    train(output, model)
    evaluate(output / "test", model, output)


if __name__ == "__main__":
    main()

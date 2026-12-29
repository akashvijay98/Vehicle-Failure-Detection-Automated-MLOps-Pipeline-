import numpy as np

from vehicle_failure.training.metrics import metrics, threshold_for


def test_threshold_handles_ties():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.3, 0.3, 0.6])
    threshold = threshold_for(y, scores)
    assert threshold == 0.3
    assert metrics(y, scores, threshold)["cost"] == 10

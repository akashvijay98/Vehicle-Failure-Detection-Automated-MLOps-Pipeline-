"""Choose an alert threshold and measure classification cost and accuracy."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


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

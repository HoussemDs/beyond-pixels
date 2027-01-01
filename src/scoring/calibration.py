"""Logistic calibration of the diffusion error-difference score into a disease probability."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _feature(scores):
    s = np.asarray(scores, dtype=float)
    return (s[:, 0] - s[:, 1]).reshape(-1, 1)


def fit_calibrator(scores_val, y_val):
    """Fit a standardized logistic model on validation error differences (positive means class 1)."""
    y = np.asarray(y_val).astype(int)
    if np.unique(y).size < 2:
        raise ValueError("calibration needs both classes in the validation split")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    clf.fit(_feature(scores_val), y)
    return clf


def apply_calibrator(clf, scores):
    """Return P(class 1) for each row of (N, 2) class scores."""
    return clf.predict_proba(_feature(scores))[:, 1]

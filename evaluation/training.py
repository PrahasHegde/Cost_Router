"""Fit and cross-validate the logistic models used for routing decisions."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_SAMPLES = 100
MIN_PER_CLASS = 20


class NotEnoughData(ValueError):
    pass


def _pipeline():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def cross_validate(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities. A group (article) is never split between
    training and test, because its questions share vocabulary and facts."""
    folds = GroupKFold(min(8, len(np.unique(groups))))
    probabilities = cross_val_predict(
        _pipeline(), x, y, groups=groups, cv=folds, method="predict_proba"
    )
    return probabilities[:, 1]


def fit(x: np.ndarray, y: np.ndarray, groups: np.ndarray, names: list[str]) -> dict:
    """Train on everything and return a JSON-serialisable model."""
    minority = int(min(y.sum(), len(y) - y.sum()))
    if len(y) < MIN_SAMPLES or minority < MIN_PER_CLASS:
        raise NotEnoughData(
            f"{len(y)} samples with {minority} in the smaller class; "
            f"at least {MIN_SAMPLES} and {MIN_PER_CLASS} are needed"
        )
    held_out = cross_validate(x, y, groups)
    scaler, regression = _pipeline().fit(x, y).steps
    scaler, regression = scaler[1], regression[1]
    return {
        "features": names,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": regression.coef_[0].tolist(),
        "intercept": float(regression.intercept_[0]),
        "samples": len(y),
        "positives": int(y.sum()),
        "cross_validated_auc": float(roc_auc_score(y, held_out)),
    }

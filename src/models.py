"""Classifiers, ensemble and evaluation helpers for the advanced model."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

# Weight of each member when probabilities are averaged. Naive Bayes probabilities are
# poorly calibrated, so it counts for less.
WEIGHTS = {"logreg": 2.0, "svm_calibrated": 2.0, "complement_nb": 1.0}
BASE_NAMES = list(WEIGHTS)


def base_classifiers():
    return {
        "logreg": LogisticRegression(C=20, max_iter=1000),
        "svm_calibrated": CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3),
        "complement_nb": ComplementNB(alpha=0.1),
    }


def blend(probs, members=BASE_NAMES):
    w = np.array([WEIGHTS[m] for m in members], dtype=float)
    return sum(wi * probs[m] for wi, m in zip(w, members)) / w.sum()


class AvgEnsemble(BaseEstimator, ClassifierMixin):
    """Weighted average of the member classifiers' spam probabilities.
    Pass a single member name to ship one model on its own."""

    def __init__(self, members=tuple(BASE_NAMES)):
        self.members = members

    def fit(self, X, y):
        base = base_classifiers()
        self.estimators_ = {m: base[m].fit(X, y) for m in self.members}
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        probs = {m: self.estimators_[m].predict_proba(X)[:, 1] for m in self.members}
        p = blend(probs, list(self.members))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def evaluate(y, p, threshold=0.5):
    """Metrics for spam probabilities p. FPR = share of real mail wrongly flagged as spam."""
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    out = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "fpr": fp / max(fp + tn, 1),
        "false_positives": fp,
        "false_negatives": fn,
    }
    if len(set(y.tolist())) == 2:
        out["roc_auc"] = roc_auc_score(y, p)
        out["pr_auc"] = average_precision_score(y, p)
    return {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def pick_threshold(y, p, max_fpr=0.005):
    """Lowest spam threshold whose false-positive rate stays within max_fpr (most spam caught
    while keeping wrongly flagged real mail rare)."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= max_fpr)[0]
    i = ok[-1]
    t = float(thr[i])
    return 1.0 if not np.isfinite(t) else t

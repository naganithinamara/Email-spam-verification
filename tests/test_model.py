import numpy as np
import pytest

from models import evaluate, pick_threshold
from spam_model import MODEL_PATH, classify, load_model, score_many

SPAM = ("Subject: Cheap meds, no prescription needed. Save up to 80% on popular medications. "
        "Order online today, free shipping. Click here to buy now: http://rx-discount-4u.example.com")
HAM = ("Subject: Q3 report review. Team, attached is the latest draft of the quarterly report. "
       "Can everyone send comments by Friday afternoon? Regards, David")


def test_evaluate_perfect_and_counts():
    y = np.array([0, 0, 1, 1])
    r = evaluate(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert r["accuracy"] == 1.0 and r["false_positives"] == 0 and r["roc_auc"] == 1.0


def test_pick_threshold_respects_false_positive_budget():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    p = np.r_[rng.beta(2, 8, 1000), rng.beta(8, 2, 1000)]
    t = pick_threshold(y, p, max_fpr=0.01)
    assert evaluate(y, p, t)["fpr"] <= 0.01


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first")
def test_trained_model_separates_obvious_cases():
    bundle = load_model()
    p = score_many(bundle, [SPAM, HAM])
    assert p[0] > p[1]
    assert classify(bundle, SPAM)["label"] == "spam"
    assert classify(bundle, HAM)["label"] == "ham"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first")
def test_explanation_lists_words():
    r = classify(load_model(), SPAM)
    assert r["explanation"]["spam"], "expected at least one spam-pushing word"
    assert 0.0 <= r["probability"] <= 1.0

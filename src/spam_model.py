"""Load the trained advanced model, score emails and explain the result.

Used by predict.py (command line), app.py (Streamlit) and the tests.
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MODEL_PATH = ROOT / "models" / "advanced_model.joblib"


class ModelUnavailable(Exception):
    """Raised with a plain-language message when the model cannot be loaded."""


def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise ModelUnavailable("Model file not found. Create it with:  python src/train_advanced.py")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle = joblib.load(path)
    except Exception as e:  # pickles break across scikit-learn versions
        raise ModelUnavailable(
            f"The saved model could not be loaded ({type(e).__name__}). It was most likely saved with a "
            "different scikit-learn version. Retrain it on your machine with:  python src/train_advanced.py")
    import sklearn
    saved = bundle.get("meta", {}).get("sklearn")
    bundle["version_warning"] = None if saved == sklearn.__version__ else (
        f"Model was trained with scikit-learn {saved}, you have {sklearn.__version__}. "
        "Results should be the same, but retrain with `python src/train_advanced.py` if anything looks off.")
    return bundle


def score_many(bundle, texts):
    """Spam probability for each text."""
    return bundle["pipeline"].predict_proba(list(texts))[:, 1]


def explain(bundle, text, k=8):
    """Words that pushed this email toward spam or toward ham (from the logistic-regression member).
    Only word features are explained; character and structural features also contribute to the score."""
    pipe = bundle["pipeline"]
    lr = pipe.named_steps["clf"].estimators_.get("logreg")
    if lr is None:
        return {"spam": [], "ham": []}
    word = pipe.named_steps["features"].transformer_list[0][1]
    if "_word_names" not in bundle:
        bundle["_word_names"] = np.array(word.get_feature_names_out())
    x = word.transform([text]).tocsr()
    coef = lr.coef_[0][: x.shape[1]]
    idx, w = x.indices, x.data * coef[x.indices]
    order = np.argsort(w)
    names = bundle["_word_names"]
    spam = [(names[idx[i]], float(w[i])) for i in order[::-1][:k] if w[i] > 0]
    ham = [(names[idx[i]], float(w[i])) for i in order[:k] if w[i] < 0]
    return {"spam": spam, "ham": ham}


def classify(bundle, text, threshold=None, k=8):
    p = float(score_many(bundle, [text])[0])
    thr = bundle["threshold"] if threshold is None else threshold
    return {"label": "spam" if p >= thr else "ham", "probability": p, "threshold": thr,
            "explanation": explain(bundle, text, k)}

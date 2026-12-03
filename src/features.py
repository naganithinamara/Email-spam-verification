"""Feature extraction for the advanced model: word TF-IDF + character TF-IDF + structural features.

Everything here is a module-level function or class so that the trained pipeline can be pickled
and loaded from any script that has src/ on its path.
"""
import math
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from preprocess import EMAIL_RE, HTML_RE, URL_RE, clean_text
from source_terms import TERMS

# Words that identify the source of the Enron-Spam corpus rather than spam. They are removed so the
# model cannot take the shortcut "mentions Enron, so it is normal mail".
EXTRA_MARKERS = ("enron", "ect", "hou", "ees", "ena", "vince", "kaminski", "louise", "daren", "sally")
MASKED = frozenset(TERMS) | frozenset(EXTRA_MARKERS)
_MASK_RE = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, MASKED), key=len, reverse=True)) + r")\b")

WORD_CHARS = 20000   # characters of each email used for word features
CHAR_CHARS = 1200    # characters used for character n-grams (keeps memory and time reasonable)

_WS = re.compile(r"\s+")

STAT_NAMES = [
    "log_length", "num_urls", "num_emails", "caps_ratio", "exclamations",
    "dollar_signs", "digit_ratio", "has_html", "log_word_count", "question_marks",
]


def word_prep(text):
    """Cleaning used for word features (URLs, emails and numbers become tokens)."""
    return _MASK_RE.sub(" ", clean_text(str(text)[:WORD_CHARS]))


def char_prep(text):
    """Light cleaning for character n-grams. Keeps digits and punctuation so that
    obfuscation such as 'fr33 m0ney' or 'V.I.A.G.R.A' stays visible."""
    return _WS.sub(" ", _MASK_RE.sub(" ", str(text)[:CHAR_CHARS].lower()))


class StatFeatures(BaseEstimator, TransformerMixin):
    """Hand-made structural features that words alone do not capture."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for t in X:
            t = str(t)
            n = max(len(t), 1)
            letters = sum(c.isalpha() for c in t)
            upper = sum(c.isupper() for c in t)
            digits = sum(c.isdigit() for c in t)
            rows.append([
                math.log1p(len(t)),
                math.log1p(len(URL_RE.findall(t))),
                math.log1p(len(EMAIL_RE.findall(t))),
                upper / max(letters, 1),
                math.log1p(t.count("!")),
                math.log1p(t.count("$")),
                digits / n,
                1.0 if HTML_RE.search(t) else 0.0,
                math.log1p(len(t.split())),
                math.log1p(t.count("?")),
            ])
        return np.asarray(rows, dtype=np.float32)


def build_features():
    """Word n-grams + character n-grams + structural features, stacked side by side."""
    word = TfidfVectorizer(preprocessor=word_prep, ngram_range=(1, 2), min_df=3, max_df=0.95,
                           max_features=60000, sublinear_tf=True, stop_words="english",
                           dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", preprocessor=char_prep, ngram_range=(3, 5),
                           min_df=5, max_features=80000, sublinear_tf=True, dtype=np.float32)
    stats = Pipeline([("raw", StatFeatures()), ("scale", MaxAbsScaler())])
    return FeatureUnion([("word", word), ("char", char), ("stats", stats)], n_jobs=2)


def shrink(features):
    """Drop the bulky 'stop_words_' attribute vectorizers keep after fitting, so the saved model is small."""
    for _, tr in features.transformer_list:
        if hasattr(tr, "stop_words_"):
            tr.stop_words_ = set()
    return features

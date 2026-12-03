import numpy as np

from features import STAT_NAMES, StatFeatures, char_prep, word_prep
from preprocess import clean_text


def test_clean_text_replaces_links_emails_numbers():
    out = clean_text("Visit https://evil.example.com or mail bob@site.org now, 100% free 2024")
    assert "urltoken" in out and "emailtoken" in out and "numtoken" in out
    assert "http" not in out and "@" not in out


def test_clean_text_strips_html_and_lowercases():
    assert clean_text("<b>HELLO</b> <i>World</i>") == "hello world"


def test_clean_text_handles_non_strings():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_word_prep_truncates_long_text():
    assert len(word_prep("a " * 50000)) <= 20000


def test_char_prep_keeps_digits_and_punctuation():
    out = char_prep("FR33 M0NEY!!!")
    assert out == "fr33 m0ney!!!"


def test_stat_features_shape_and_values():
    X = StatFeatures().transform(["FREE MONEY!!! Visit http://x.com $$$", "hello there"])
    assert X.shape == (2, len(STAT_NAMES))
    names = {n: i for i, n in enumerate(STAT_NAMES)}
    assert X[0, names["exclamations"]] > X[1, names["exclamations"]]
    assert X[0, names["caps_ratio"]] > X[1, names["caps_ratio"]]
    assert X[0, names["num_urls"]] > 0 and X[1, names["num_urls"]] == 0
    assert np.isfinite(X).all()


def test_source_words_are_masked_but_spam_signals_survive():
    out = word_prep("Vince from Enron says free money http://x.com")
    assert "enron" not in out and "vince" not in out
    assert "free" in out and "money" in out and "urltoken" in out
    assert "enron" not in char_prep("mail me at bob@enron.com")

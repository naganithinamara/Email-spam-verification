"""Export the trained linear SVM (TF-IDF + weights) to JSON so it can run in a browser.

Usage: python src/export_web.py
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent.parent


def main():
    model = joblib.load(ROOT / "models" / "linear_svm.joblib")
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    terms = tfidf.get_feature_names_out()
    payload = {
        "terms": terms.tolist(),
        "idf": [round(float(x), 4) for x in tfidf.idf_],
        "coef": [round(float(x), 4) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 4),
        "stop_words": sorted(ENGLISH_STOP_WORDS),
    }
    out = ROOT / "web"
    out.mkdir(exist_ok=True)
    (out / "model.json").write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Exported {len(terms)} terms -> {out / 'model.json'} "
          f"({(out / 'model.json').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

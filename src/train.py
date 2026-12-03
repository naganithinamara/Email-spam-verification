"""Train and compare spam classifiers on a labelled CSV.

Usage:
    python src/train.py --data data/emails.csv.gz --text-col text --label-col label

The label column may contain "spam"/"ham" or 1/0. Outputs go to models/ and reports/.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score, precision_score, recall_score,
                             accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent


def load_data(path, text_col, label_col):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df = df[[label_col, text_col]].dropna().drop_duplicates()
    labels = df[label_col].astype(str).str.strip().str.lower()
    df["y"] = labels.map({"spam": 1, "ham": 0, "1": 1, "0": 0})
    df = df.dropna(subset=["y"])
    df["y"] = df["y"].astype(int)
    df["clean"] = df[text_col].map(clean_text)
    return df[df["clean"].str.len() > 0]


def build_models():
    def tfidf():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95,
                               max_features=30000, sublinear_tf=True,
                               stop_words="english")
    return {
        "naive_bayes": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.1))]),
        "logistic_regression": Pipeline([("tfidf", tfidf()),
                                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "linear_svm": Pipeline([("tfidf", tfidf()),
                                ("clf", LinearSVC(class_weight="balanced"))]),
        "random_forest": Pipeline([("tfidf", tfidf()),
                                   ("clf", RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                                                  class_weight="balanced", random_state=42))]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "emails.csv.gz"))
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    df = load_data(args.data, args.text_col, args.label_col)
    print(f"Loaded {len(df)} emails | spam ratio: {df['y'].mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["y"], test_size=args.test_size, stratify=df["y"], random_state=42)

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)

    results, fitted = {}, {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
        }
        fitted[name] = (model, pred)
        joblib.dump(model, ROOT / "models" / f"{name}.joblib")
        print(f"{name:22s} " + " ".join(f"{k}={v:.4f}" for k, v in results[name].items()))

    # Pick best by F1 on spam class (precision/recall balance matters more than accuracy here)
    best = max(results, key=lambda n: results[n]["f1"])
    best_model, best_pred = fitted[best]
    print(f"\nBest model: {best}\n")
    print(classification_report(y_test, best_pred, target_names=["ham", "spam"], zero_division=0))

    joblib.dump(best_model, ROOT / "models" / "spam_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps({"best": best, "results": results}, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, display_labels=["ham", "spam"],
                                            ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix: {best}")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)

    # Top spam-indicating words (linear models only)
    clf = best_model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        vocab = best_model.named_steps["tfidf"].get_feature_names_out()
        coefs = clf.coef_[0]
        top = coefs.argsort()[-15:][::-1]
        print("Top spam indicators:", ", ".join(vocab[i] for i in top))


if __name__ == "__main__":
    main()

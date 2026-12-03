"""Advanced spam classifier: rigorous evaluation, ensemble model, tuned threshold.

What this script does
  1. Loads Enron-Spam, removes near-duplicate emails.
  2. 5-fold cross-validation of every model (mean +/- std, out-of-fold predictions).
  3. Ablation: how much do character n-grams and structural features add?
  4. Time-based test: train on the earlier 80% of each class, test on the later 20%.
  5. Picks the best model, tunes its threshold for a low false-positive rate, refits on all data.
  6. Out-of-domain test on SMS messages (never seen in training).
  7. Writes metrics, plots, an error analysis and the top features to reports/.

Usage
  python src/train_advanced.py            # full run (about 20-30 minutes on 2 CPU cores)
  python src/train_advanced.py --quick    # small smoke test (a couple of minutes)
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.ticker import PercentFormatter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from features import STAT_NAMES, build_features, shrink
from models import AvgEnsemble, BASE_NAMES, base_classifiers, blend, evaluate, pick_threshold
from preprocess import clean_text

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
BLUE, DARK, RED, GREY = "#1f4fd8", "#163a9e", "#c62828", "#8a96b0"
MODEL_NAMES = BASE_NAMES + ["ensemble"]
LABELS = {"logreg": "Logistic regression", "svm_calibrated": "Linear SVM (calibrated)",
          "complement_nb": "Complement NB", "ensemble": "Ensemble"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- data
def load_data(path, quick):
    df = pd.read_csv(path)
    df = df.dropna(subset=["label", "text"])
    df["y"] = df["label"].astype(str).str.lower().map({"spam": 1, "ham": 0})
    df = df.dropna(subset=["y"]).copy()
    df["y"] = df["y"].astype(int)
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].str.len() > 0]
    n0 = len(df)
    # Near-duplicate removal: emails whose first 300 cleaned characters match are treated as copies.
    df["key"] = df["clean"].str[:300]
    df = df.drop_duplicates(subset="key").drop(columns="key")
    stats = {"emails_before_dedup": int(n0), "emails_after_dedup": int(len(df)),
             "near_duplicates_removed": int(n0 - len(df))}
    if quick:
        df = df.sample(5000, random_state=0)
    return df.reset_index(drop=True), stats


# --------------------------------------------------------------------------- experiments
def fit_models(Xtr, ytr, Xte):
    probs = {}
    for name, clf in base_classifiers().items():
        clf.fit(Xtr, ytr)
        probs[name] = clf.predict_proba(Xte)[:, 1]
    probs["ensemble"] = blend(probs)
    return probs


def cross_validate(df, folds):
    texts, y = df["text"].values, df["y"].values
    skf = StratifiedKFold(folds, shuffle=True, random_state=42)
    oof = {n: np.zeros(len(df)) for n in MODEL_NAMES}
    rows, ablation = [], None
    for k, (tr, te) in enumerate(skf.split(texts, y)):
        t0 = time.time()
        fu = build_features()
        Xtr = fu.fit_transform(texts[tr]).tocsr()
        Xte = fu.transform(texts[te]).tocsr()
        probs = fit_models(Xtr, y[tr], Xte)
        for n, p in probs.items():
            oof[n][te] = p
            rows.append({"fold": k, "model": n, **evaluate(y[te], p)})
        if k == 0:
            nw = len(fu.transformer_list[0][1].vocabulary_)
            nc = len(fu.transformer_list[1][1].vocabulary_)
            ablation = run_ablation(Xtr, y[tr], Xte, y[te], nw, nc)
        best = max(rows[-4:], key=lambda r: r["pr_auc"])
        log(f"fold {k + 1}/{folds} done in {time.time() - t0:.0f}s | best this fold: {best['model']} "
            f"acc={best['accuracy']:.4f} pr_auc={best['pr_auc']:.4f}")
    return oof, pd.DataFrame(rows), ablation


def run_ablation(Xtr, ytr, Xte, yte, nw, nc):
    """Logistic regression on subsets of the feature blocks (fold 1 only)."""
    blocks = {
        "word n-grams only": slice(0, nw),
        "character n-grams only": slice(nw, nw + nc),
        "structural features only": slice(nw + nc, None),
        "word + character": slice(0, nw + nc),
        "all three": slice(0, None),
    }
    out = {}
    for name, sl in blocks.items():
        clf = LogisticRegression(C=20, max_iter=1000).fit(Xtr[:, sl], ytr)
        out[name] = evaluate(yte, clf.predict_proba(Xte[:, sl])[:, 1])
        log(f"  ablation {name:26s} acc={out[name]['accuracy']:.4f} pr_auc={out[name]['pr_auc']:.4f}")
    return out


def temporal_split(df):
    """Earlier 80% of each class for training, later 20% for testing.
    Splitting inside each class is needed because in Enron-Spam the two classes come from
    different years (see the 'date_confound' entry in the metrics)."""
    d = df.copy()
    d["dt"] = pd.to_datetime(d["date"], errors="coerce", utc=True)
    d = d.dropna(subset=["dt"])
    tr_idx, te_idx = [], []
    for _, g in d.groupby("y"):
        g = g.sort_values("dt")
        cut = int(len(g) * 0.8)
        tr_idx += g.index[:cut].tolist()
        te_idx += g.index[cut:].tolist()
    return d, np.array(tr_idx), np.array(te_idx)


def temporal_run(df):
    d, tr, te = temporal_split(df)
    fu = build_features()
    Xtr = fu.fit_transform(d.loc[tr, "text"].values).tocsr()
    Xte = fu.transform(d.loc[te, "text"].values).tocsr()
    probs = fit_models(Xtr, d.loc[tr, "y"].values, Xte)
    res = {n: evaluate(d.loc[te, "y"].values, p) for n, p in probs.items()}
    info = {"train_emails": int(len(tr)), "test_emails": int(len(te)),
            "test_spam_share": round(float(d.loc[te, "y"].mean()), 3)}
    for c, name in [(0, "ham"), (1, "spam")]:
        a, b = d.loc[tr][d.loc[tr, "y"] == c]["dt"], d.loc[te][d.loc[te, "y"] == c]["dt"]
        info[name] = {"train": f"{a.min().date()} to {a.max().date()}",
                      "test": f"{b.min().date()} to {b.max().date()}"}
    res["_info"] = info
    return res


ENRON_MARKERS = r"\b(?:enron|ect|hou|vince|kaminski)\b"


def source_confound(df, oof, thr):
    """How much does the model lean on Enron-specific words? Compare how real mail is treated
    when it mentions Enron markers and when it does not (out-of-fold predictions)."""
    has = df["text"].str.lower().str.contains(ENRON_MARKERS, regex=True).values
    y = df["y"].values
    flagged = oof >= thr
    out = {"markers": "enron, ect, hou, vince, kaminski",
           "ham_with_markers_share": round(float(has[y == 0].mean()), 3),
           "spam_with_markers_share": round(float(has[y == 1].mean()), 3)}
    for name, mask in [("ham_with_markers", (y == 0) & has), ("ham_without_markers", (y == 0) & ~has)]:
        out[name] = {"emails": int(mask.sum()),
                     "flagged_as_spam_share": round(float(flagged[mask].mean()) if mask.any() else 0.0, 4)}
    return out


def date_confound(df):
    d = df.copy()
    d["year"] = pd.to_datetime(d["date"], errors="coerce", utc=True).dt.year
    t = d.groupby("year")["y"].agg(["count", "mean"]).round(3)
    return {str(int(y)): {"emails": int(r["count"]), "spam_share": float(r["mean"])}
            for y, r in t.iterrows() if not np.isnan(y)}


# --------------------------------------------------------------------------- reports
def plot_curves(y, oof, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"logreg": GREY, "svm_calibrated": "#6f8de8", "complement_nb": "#b7c4ee", "ensemble": BLUE}
    for n in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(y, oof[n])
        pr, rc, _ = precision_recall_curve(y, oof[n])
        lw = 2.4 if n == "ensemble" else 1.4
        ax[0].plot(fpr, tpr, color=colors[n], lw=lw, label=LABELS[n])
        ax[1].plot(rc, pr, color=colors[n], lw=lw, label=LABELS[n])
    ax[0].set(xscale="symlog", xlim=(1e-4, 1), ylim=(0.9, 1.002), xlabel="False positive rate (log scale)",
              ylabel="Spam caught (recall)", title="ROC curve, out-of-fold")
    ax[1].set(xlim=(0.9, 1.0), ylim=(0.9, 1.002), xlabel="Recall", ylabel="Precision",
              title="Precision-recall curve, out-of-fold")
    for a in ax:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y, p, thr, path, title):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_predictions(y, (p >= thr).astype(int), display_labels=["ham", "spam"],
                                            ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_analysis(df, p, thr, path, n=40):
    d = df[["y", "text"]].copy()
    d["spam_probability"] = p
    d["snippet"] = d["text"].str.replace(r"\s+", " ", regex=True).str[:220]
    fp = d[(d.y == 0) & (d.spam_probability >= thr)].sort_values("spam_probability", ascending=False).head(n)
    fn = d[(d.y == 1) & (d.spam_probability < thr)].sort_values("spam_probability").head(n)
    out = pd.concat([fp.assign(error="false_positive (real mail flagged)"),
                     fn.assign(error="false_negative (spam missed)")])
    out[["error", "spam_probability", "snippet"]].round(4).to_csv(path, index=False)


def top_features(pipe, path, k=30):
    fu, clf = pipe.named_steps["features"], pipe.named_steps["clf"]
    lines = []
    lr = clf.estimators_.get("logreg")
    if lr is not None:
        word = fu.transformer_list[0][1]
        nw = len(word.vocabulary_)
        names = np.array(word.get_feature_names_out())
        coef = lr.coef_[0]
        order = np.argsort(coef[:nw])
        lines += ["Top spam words (logistic regression weight):"]
        lines += [f"  {names[i]:28s} {coef[i]:+.2f}" for i in order[::-1][:k]]
        lines += ["", "Top ham words:"]
        lines += [f"  {names[i]:28s} {coef[i]:+.2f}" for i in order[:k]]
        lines += ["", "Structural feature weights:"]
        s0 = len(coef) - len(STAT_NAMES)
        lines += [f"  {n:28s} {coef[s0 + j]:+.2f}" for j, n in enumerate(STAT_NAMES)]
    Path(path).write_text("\n".join(lines))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "emails.csv.gz"))
    ap.add_argument("--sms", default=str(ROOT / "data" / "sms.tsv"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-fpr", type=float, default=0.005,
                    help="largest share of real mail you accept being flagged as spam")
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    args = ap.parse_args()
    folds = 3 if args.quick else args.folds
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    R = ROOT / "reports"
    suffix = "_quick" if args.quick else ""

    df, dedup = load_data(args.data, args.quick)
    y = df["y"].values
    log(f"{len(df)} emails after near-duplicate removal ({dedup['near_duplicates_removed']} removed), "
        f"spam share {y.mean():.1%}")
    metrics = {"data": {**dedup, "emails_used": int(len(df)), "spam_share": round(float(y.mean()), 4)},
               "date_confound": date_confound(df), "sklearn_version": sklearn.__version__}

    log(f"--- {folds}-fold cross-validation")
    oof, cv, ablation = cross_validate(df, folds)
    summary = {}
    for n in MODEL_NAMES:
        g = cv[cv.model == n]
        summary[n] = {m: {"mean": round(float(g[m].mean()), 5), "std": round(float(g[m].std()), 5)}
                      for m in ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"]}
    metrics["cross_validation"] = summary
    metrics["ablation_fold1"] = ablation
    for n in MODEL_NAMES:
        s = summary[n]
        log(f"{LABELS[n]:26s} acc {s['accuracy']['mean']:.4f}+-{s['accuracy']['std']:.4f} "
            f"f1 {s['f1']['mean']:.4f} pr_auc {s['pr_auc']['mean']:.4f} fpr {s['fpr']['mean']:.4f}")

    # Prefer the ensemble unless another model beats it by more than that model's own fold-to-fold
    # spread; tiny differences between models are noise, not a reason to switch.
    top = max(MODEL_NAMES, key=lambda n: summary[n]["pr_auc"]["mean"])
    gap = summary[top]["pr_auc"]["mean"] - summary["ensemble"]["pr_auc"]["mean"]
    best = top if gap > summary[top]["pr_auc"]["std"] else "ensemble"
    members = tuple(BASE_NAMES) if best == "ensemble" else (best,)
    thr = pick_threshold(y, oof[best], args.max_fpr)
    metrics["selected_model"] = best
    metrics["threshold"] = {"value": round(thr, 4), "max_fpr_target": args.max_fpr,
                            "out_of_fold_at_threshold": evaluate(y, oof[best], thr),
                            "out_of_fold_at_0.5": evaluate(y, oof[best], 0.5)}
    log(f"selected {best}; threshold {thr:.3f} -> OOF {metrics['threshold']['out_of_fold_at_threshold']}")

    metrics["source_confound"] = source_confound(df, oof[best], thr)
    log("source confound:", metrics["source_confound"])
    plot_curves(y, oof, R / f"roc_pr{suffix}.png")
    plot_confusion(y, oof[best], thr, R / f"confusion_matrix_advanced{suffix}.png",
                   f"{LABELS[best]}, threshold {thr:.2f}\n(out-of-fold, all emails)")
    error_analysis(df, oof[best], thr, R / f"errors{suffix}.csv")

    log("--- time-based test")
    metrics["time_based_test"] = temporal_run(df)
    for n in MODEL_NAMES:
        r = metrics["time_based_test"][n]
        log(f"time-based {LABELS[n]:26s} acc {r['accuracy']:.4f} recall {r['recall']:.4f} fpr {r['fpr']:.4f}")

    log("--- final model on all data")
    fu = build_features()
    X = fu.fit_transform(df["text"].values).tocsr()
    clf = AvgEnsemble(members).fit(X, y)
    pipe = Pipeline([("features", shrink(fu)), ("clf", clf)])
    top_features(pipe, R / f"top_features{suffix}.txt")

    sms_path = Path(args.sms)
    if sms_path.exists():
        sms = pd.read_csv(sms_path, sep="\t", header=None, names=["label", "text"]).dropna()
        ys = (sms["label"].str.lower() == "spam").astype(int).values
        ps = pipe.predict_proba(sms["text"].values)[:, 1]
        metrics["out_of_domain_sms"] = {
            "messages": int(len(sms)), "spam_share": round(float(ys.mean()), 3),
            "at_threshold_0.5": evaluate(ys, ps, 0.5), "at_tuned_threshold": evaluate(ys, ps, thr),
            "note": "Model trained on emails only; SMS is a different kind of text."}
        log("SMS (out of domain):", metrics["out_of_domain_sms"]["at_threshold_0.5"])

    joblib.dump({"pipeline": pipe, "threshold": thr,
                 "meta": {"sklearn": sklearn.__version__, "selected_model": best,
                          "trained_on": int(len(df)), "cv": summary[best], "quick": args.quick}},
                ROOT / "models" / f"advanced_model{suffix}.joblib", compress=3)
    (R / f"metrics_advanced{suffix}.json").write_text(json.dumps(metrics, indent=2))
    log("done. Reports in", R)


if __name__ == "__main__":
    main()

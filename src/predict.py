"""Classify emails from the command line.

Examples
  python src/predict.py "Congratulations! You won a free prize, click here now"
  python src/predict.py --file email.txt
  python src/predict.py --csv inbox.csv --text-col body --out scored.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from spam_model import ModelUnavailable, classify, load_model, score_many


def main():
    ap = argparse.ArgumentParser(description="Spam classifier")
    ap.add_argument("text", nargs="?", help="email text to classify")
    ap.add_argument("--file", help="read the email from a text file")
    ap.add_argument("--csv", help="score every row of a CSV file")
    ap.add_argument("--text-col", default="text", help="text column name for --csv")
    ap.add_argument("--out", default="scored.csv", help="output file for --csv")
    ap.add_argument("--threshold", type=float, help="override the tuned threshold (0 to 1)")
    args = ap.parse_args()

    try:
        bundle = load_model()
    except ModelUnavailable as e:
        sys.exit(str(e))
    if bundle["version_warning"]:
        print("Note:", bundle["version_warning"], file=sys.stderr)
    thr = bundle["threshold"] if args.threshold is None else args.threshold

    if args.csv:
        df = pd.read_csv(args.csv)
        if args.text_col not in df.columns:
            sys.exit(f"Column '{args.text_col}' not found. Columns are: {', '.join(df.columns)}")
        p = score_many(bundle, df[args.text_col].fillna("").astype(str))
        df["spam_probability"] = p.round(4)
        df["prediction"] = ["spam" if x >= thr else "ham" for x in p]
        df.to_csv(args.out, index=False)
        print(f"Scored {len(df)} emails -> {args.out} ({(p >= thr).sum()} flagged as spam)")
        return

    if args.file:
        text = Path(args.file).read_text(errors="ignore")
    elif args.text:
        text = args.text
    else:
        text = sys.stdin.read()

    r = classify(bundle, text, thr)
    print(f"{r['label'].upper()}   spam probability {r['probability']:.1%}   (flagged as spam above {thr:.1%})")
    if r["explanation"]["spam"]:
        print("  pushing toward spam:", ", ".join(w for w, _ in r["explanation"]["spam"]))
    if r["explanation"]["ham"]:
        print("  pushing toward ham: ", ", ".join(w for w, _ in r["explanation"]["ham"]))


if __name__ == "__main__":
    main()

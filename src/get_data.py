"""Download the real datasets and save compressed copies in data/.

  data/emails.csv.gz  Enron-Spam, 33k real emails (label, text, date)
  data/sms.tsv        SMS Spam Collection, used only as an out-of-domain test set

The release zip already contains both files, so you only need this script to refresh them.
Usage:  python src/get_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ENRON_URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"
SMS_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
ROOT = Path(__file__).resolve().parent.parent


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)

    print("Downloading Enron-Spam ...")
    raw = urllib.request.urlopen(ENRON_URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        df = pd.read_csv(z.open(name))
    df["text"] = (df["Subject"].fillna("") + " . " + df["Message"].fillna("")).str.strip()
    df = df.rename(columns={"Spam/Ham": "label", "Date": "date"})[["label", "text", "date"]]
    df = df[df["text"].str.len() > 3].drop_duplicates(subset=["label", "text"])
    out = data / "emails.csv.gz"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {len(df)} emails to {out}")
    print(df["label"].value_counts().to_string())

    print("Downloading SMS Spam Collection ...")
    sms = urllib.request.urlopen(SMS_URL, timeout=60).read()
    (data / "sms.tsv").write_bytes(sms)
    print("Saved data/sms.tsv")


if __name__ == "__main__":
    main()

"""OPTIONAL: fine-tune DistilBERT on the same data and compare it with the classical model.

NOT TESTED in the environment this project was built in (Hugging Face is blocked there), so treat it as a
starting point. Run it on Google Colab with a GPU, or on any machine that can reach huggingface.co.

    pip install -r transformer/requirements.txt
    python transformer/finetune_distilbert.py --max-train 8000 --epochs 1

It uses the same cleaning, near-duplicate removal and random split seed as the main project, then prints
the same metrics so the two models can be compared.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments)

from models import evaluate
from preprocess import clean_text


class EmailDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(list(texts), truncation=True, max_length=max_len, padding=True)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "emails.csv.gz"))
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--max-train", type=int, default=8000, help="cap on training emails (keeps CPU/Colab runs short)")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["label", "text"])
    df["y"] = (df["label"].str.lower() == "spam").astype(int)
    df["key"] = df["text"].map(clean_text).str[:300]
    df = df.drop_duplicates("key")
    train, test = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)
    train = train.sample(min(args.max_train, len(train)), random_state=0)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    tr = EmailDataset(train["text"], train["y"], tok, args.max_len)
    te = EmailDataset(test["text"], test["y"], tok, args.max_len)

    trainer = Trainer(model=model, train_dataset=tr,
                      args=TrainingArguments(output_dir=str(ROOT / "models" / "distilbert"),
                                             num_train_epochs=args.epochs, per_device_train_batch_size=16,
                                             learning_rate=3e-5, save_strategy="no", report_to=[]))
    trainer.train()
    logits = trainer.predict(te).predictions
    p = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    print("DistilBERT on the held-out 20%:", evaluate(test["y"].values, p))
    trainer.save_model(str(ROOT / "models" / "distilbert"))
    tok.save_pretrained(str(ROOT / "models" / "distilbert"))


if __name__ == "__main__":
    main()

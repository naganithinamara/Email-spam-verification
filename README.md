# Email Spam Classifier (NLP), advanced version

An ensemble spam classifier trained on real Enron-Spam emails, with a careful evaluation instead of a
single accuracy number. Includes a Streamlit app, a command-line tool and a test suite.

## Quick start (Windows, macOS, Linux)

You need Python 3.9 or newer. Open a terminal in this folder, then:

```bash
pip install -r requirements.txt

# classify an email with the included trained model
python src/predict.py "Congratulations! You won a free prize, click here now"

# open the app in your browser
streamlit run app.py

# run the tests
python -m pytest -q tests
```

If Windows says `python` is not found, use `py` instead of `python`.
If loading the model fails with a version message, retrain it on your machine (the data is included):

```bash
python src/train_advanced.py        # about 4 minutes on a laptop
```

## What makes it advanced

| Area | What is done |
|---|---|
| Features | Word 1-2 grams, character 3-5 grams (catches `fr33 m0ney`), 10 structural features (links, capitals, digits, `!`, `$` ...) |
| Models | Logistic regression, calibrated linear SVM, Complement Naive Bayes, and a weighted probability ensemble |
| Evaluation | Near-duplicate removal, 5-fold cross-validation with mean and spread, ROC and precision-recall curves, ablation of feature groups |
| Harder tests | Time-based split (earlier 80% train, later 20% test, per class) | 97.3% accuracy, 97.7% spam caught, 3.1% real mail flagged |
| SMS messages (never seen, different kind of text) | ROC AUC 0.83, only 25% accuracy at the default cut-off |

Ablation (logistic regression, one fold): word features alone 99.06%, character features alone 98.94%,
words plus characters 98.89%, all three 99.15%. The differences are about one fold-to-fold spread (0.1
points), so any gain from the extra features is small. The ensemble mostly helps by lowering false alarms
compared with logistic regression.

## Limitations you should know about

1. **The model partly detects "Enron internal mail".** Before masking, the strongest ham words were `enron`,
   `vince`, `ect`, `houston`, `kaminski`; 56% of normal emails mention such words against 0.5% of spam.
   Masking them cost 0.2 points of accuracy but did not fix the problem: normal emails without those words are
   still wrongly flagged 0.98% of the time (1.04% before masking), against 0.11% for those with them. Topic
   words that remain (`houston`, `gas`, `energy`, `corp`) still point to Enron mail. Expect more false
   alarms on mail from other organisations. This cannot be measured properly without non-Enron normal mail.
2. **Era and source are mixed up with the label.** Almost all normal emails are dated 1999 to 2002 and almost all spam 2001 to 2005,
   so a plain "train on old, test on new" split is impossible and scores are likely higher than on today's mail.
3. **Label ambiguity.** Many of the listed false positives (`reports/errors.csv`) are promotions and newsletters
   that the dataset labels as normal mail.
4. **Email only.** On SMS messages it flags nearly everything as spam. Retrain before using it on other text.

The best next step is more varied, newer training data (for example SpamAssassin plus recent
phishing samples). These could not be downloaded in the environment this was built in.

## Project layout

```
spam_classifier/
├── app.py                     Streamlit app (check one email, check a CSV, see the report)
├── src/
│   ├── train_advanced.py      full evaluation + trains and saves the final model
│   ├── features.py            word, character and structural features, source-word masking
│   ├── find_source_terms.py   finds the Enron-specific words (writes source_terms.py)
│   ├── models.py              classifiers, ensemble, metrics, threshold tuning
│   ├── spam_model.py          loads the model, scores and explains emails
│   ├── predict.py             command-line predictor (single email or CSV)
│   ├── preprocess.py          text cleaning
│   ├── get_data.py            re-download the datasets (already included in data/)
│   └── train.py, export_web.py, build_web.py   simple baseline and its browser demo
├── data/                      emails.csv.gz (Enron-Spam), sms.tsv (out-of-domain test)
├── models/                    advanced_model.joblib (ships), baseline models
├── reports/                   metrics_advanced.json, roc_pr.png, confusion_matrix_advanced.png,
│                              errors.csv, top_features.txt
├── tests/                     pytest suite
├── transformer/               optional DistilBERT fine-tuning script (untested, see below)
└── web/index.html             static browser demo of the simple baseline model (open by double-click)
```

## Command-line options

```bash
python src/predict.py --file email.txt
python src/predict.py --csv inbox.csv --text-col body --out scored.csv
python src/predict.py "text" --threshold 0.5          # override the tuned threshold
python src/train_advanced.py --folds 10 --max-fpr 0.001   # stricter on false alarms
python src/train_advanced.py --quick                  # fast smoke test
```

## Optional: transformer model

`transformer/finetune_distilbert.py` fine-tunes DistilBERT on the same data and prints comparable metrics.
It was written but **not run** here (the build environment could not reach Hugging Face), so expect to
fix small issues. Use Google Colab with a GPU: `pip install -r transformer/requirements.txt`, then
`python transformer/finetune_distilbert.py`.

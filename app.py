"""Streamlit app for the spam classifier.   Run:  streamlit run app.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

from spam_model import ModelUnavailable, classify, load_model, score_many

st.set_page_config(page_title="Spam Filter", page_icon=None, layout="wide")

EXAMPLES = {
    "Pharmacy spam": "Subject: Cheap meds, no prescription needed\n\nSave up to 80% on popular medications. Order online today and get free shipping on every order over $99. No doctor visit, no waiting. Click here to buy now: http://rx-discount-4u.example.com\n\nTo unsubscribe from this list reply with REMOVE.",
    "Account scam": "Subject: Your account will be suspended\n\nDear customer, we noticed unusual activity on your account. Verify your details within 24 hours to avoid closure. Confirm your password and bank information here: http://secure-login.example.net/verify\n\nThank you for your immediate attention.",
    "Meeting note": "Subject: Gas nominations for Thursday\n\nHi Mark, I moved the pipeline scheduling meeting to 2:30 in conference room 14. Please bring the revised volume numbers for the Houston desk and the updated contract draft. Let me know if you cannot make it and I will send the notes afterward.\n\nThanks, Karen",
    "Project update": "Subject: Q3 report review\n\nTeam, attached is the latest draft of the quarterly report. Can everyone send comments on sections two and three by Friday afternoon? I will merge the edits over the weekend and circulate the final version on Monday morning.\n\nRegards, David",
}


@st.cache_resource(show_spinner="Loading model")
def get_model():
    return load_model()


st.title("Spam Filter")
st.caption("A word, character and structure based ensemble trained on real Enron emails.")

try:
    bundle = get_model()
except ModelUnavailable as e:
    st.error(str(e))
    st.stop()
if bundle["version_warning"]:
    st.warning(bundle["version_warning"])

default_thr = float(bundle["threshold"])
with st.sidebar:
    st.header("Settings")
    thr = st.slider("Flag as spam above", 0.01, 0.99, default_thr, 0.01,
                    help="Lower catches more spam but wrongly flags more real mail. "
                         "The default was tuned so about 0.5% of real mail is flagged.")
    st.caption(f"Tuned default: {default_thr:.2f}")

tab_one, tab_many, tab_report = st.tabs(["Check an email", "Check many emails", "How well it works"])

with tab_one:
    st.write("Try an example or paste your own email.")
    cols = st.columns(len(EXAMPLES))
    for col, (name, txt) in zip(cols, EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state["email_text"] = txt
    text = st.text_area("Email text", key="email_text", height=240,
                        placeholder="Paste the subject and body of an email here")
    if text.strip():
        r = classify(bundle, text, thr)
        left, right = st.columns([1, 2])
        with left:
            if r["label"] == "spam":
                st.error("SPAM")
            else:
                st.success("HAM (not spam)")
            st.metric("Spam probability", f"{r['probability']:.1%}")
            st.progress(min(max(r["probability"], 0.0), 1.0))
            st.caption(f"Flagged as spam above {thr:.0%}.")
        with right:
            a, b = st.columns(2)
            a.markdown("**Pushing toward spam**")
            a.dataframe(pd.DataFrame(r["explanation"]["spam"], columns=["word", "strength"]).round(2),
                        hide_index=True, width="stretch")
            b.markdown("**Pushing toward ham**")
            b.dataframe(pd.DataFrame(r["explanation"]["ham"], columns=["word", "strength"]).round(2),
                        hide_index=True, width="stretch")
            st.caption("Words such as urltoken and numtoken stand for any link or number. "
                       "Character and layout features also affect the score but are not listed.")

with tab_many:
    st.write("Upload a CSV with one email per row to score all of them.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        col = st.selectbox("Column that holds the email text", list(df.columns),
                           index=list(df.columns).index("text") if "text" in df.columns else 0)
        if st.button("Score emails", type="primary"):
            p = score_many(bundle, df[col].fillna("").astype(str))
            df["spam_probability"] = p.round(4)
            df["prediction"] = ["spam" if x >= thr else "ham" for x in p]
            st.write(f"{int((p >= thr).sum())} of {len(df)} emails flagged as spam.")
            st.dataframe(df, width="stretch")
            st.download_button("Download results", df.to_csv(index=False).encode("utf-8"),
                               "scored.csv", "text/csv")

with tab_report:
    mp = ROOT / "reports" / "metrics_advanced.json"
    if not mp.exists():
        st.info("Run python src/train_advanced.py to create the evaluation report.")
    else:
        m = json.loads(mp.read_text())
        d = m["data"]
        st.subheader("Cross-validation (5 folds)")
        st.caption(f"{d['emails_used']:,} emails after removing {d['near_duplicates_removed']:,} near-duplicates.")
        cv = pd.DataFrame({
            name: {k: f"{v['mean']:.4f} +/- {v['std']:.4f}" for k, v in vals.items()}
            for name, vals in m["cross_validation"].items()}).T
        st.dataframe(cv, width="stretch")
        st.subheader("Chosen threshold")
        t = m["threshold"]
        o = t["out_of_fold_at_threshold"]
        st.write(f"Selected model: **{m['selected_model']}**. Threshold {t['value']:.3f}. "
                 f"On out-of-fold predictions this catches {o['recall']:.1%} of spam and wrongly flags "
                 f"{o['fpr']:.2%} of real mail ({o['false_positives']} emails).")
        c1, c2 = st.columns(2)
        if (ROOT / "reports" / "roc_pr.png").exists():
            c1.image(str(ROOT / "reports" / "roc_pr.png"))
        if (ROOT / "reports" / "confusion_matrix_advanced.png").exists():
            c2.image(str(ROOT / "reports" / "confusion_matrix_advanced.png"))
        st.subheader("What the features add")
        st.dataframe(pd.DataFrame(m["ablation_fold1"]).T[["accuracy", "f1", "pr_auc"]], width="stretch")
        st.subheader("Harder tests")
        tb = m.get("time_based_test", {})
        if tb:
            info = tb["_info"]
            st.write(f"Time-based: trained on the earlier 80% of each class, tested on the later 20% "
                     f"(ham test period {info['ham']['test']}, spam test period {info['spam']['test']}).")
            st.dataframe(pd.DataFrame({k: v for k, v in tb.items() if k != "_info"}).T[
                ["accuracy", "recall", "fpr", "pr_auc"]], width="stretch")
        s = m.get("out_of_domain_sms")
        if s:
            r = s["at_threshold_0.5"]
            st.write(f"SMS messages (a different kind of text, never seen in training): "
                     f"ROC AUC {r['roc_auc']:.2f}, accuracy {r['accuracy']:.1%} at the default cut-off. "
                     "The model is built for email and should not be used on text messages without retraining.")
        st.subheader("Dataset caveat")
        st.write("In Enron-Spam almost all normal emails are dated 1999 to 2002 and almost all spam 2001 to 2005, so a model "
                 "can partly learn the era and source instead of spam itself. Scores on this dataset are "
                 "likely higher than on today's mail.")
        sc = m.get("source_confound")
        if sc:
            a, b = sc["ham_with_markers"], sc["ham_without_markers"]
            st.write(f"{sc['ham_with_markers_share']:.0%} of normal emails mention Enron-specific words "
                     f"({sc['markers']}) against {sc['spam_with_markers_share']:.1%} of spam. "
                     f"Normal emails that mention them are wrongly flagged {a['flagged_as_spam_share']:.2%} of the time "
                     f"({a['emails']:,} emails), but normal emails that do not are wrongly flagged "
                     f"{b['flagged_as_spam_share']:.2%} of the time ({b['emails']:,} emails). "
                     "A gap here means the model relies on company-specific words, so expect more false alarms "
                     "on mail from other organisations.")
        st.json(m["date_confound"], expanded=False)

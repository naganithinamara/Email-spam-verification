"""Text cleaning for email spam classification."""
import re

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HTML_RE = re.compile(r"<[^>]+>")
NUM_RE = re.compile(r"\d+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, replace URLs/emails/numbers with tokens, strip HTML and punctuation.

    Replacing URLs, emails and numbers with placeholder tokens keeps the
    useful signal ("this email had a link") without exploding the vocabulary.
    """
    if not isinstance(text, str):
        return ""
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = text.lower()
    text = NUM_RE.sub(" numtoken ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()

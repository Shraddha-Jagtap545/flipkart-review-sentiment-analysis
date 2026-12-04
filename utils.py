"""Shared text-cleaning helper used by both train.py and app.py."""
import re


def clean_text(text: str) -> str:
    """Lowercase, drop the scraped 'READ MORE' tag, keep letters only.

    Stop words are NOT removed on purpose: words like "not" and "no" carry
    sentiment ("not good" must not become "good").
    """
    text = str(text).lower()
    text = text.replace("read more", " ")
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

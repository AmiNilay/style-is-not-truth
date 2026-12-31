"""Text cleaning shared by training and the app.

The raw dataset leaks the answer: almost every real article contains "(Reuters)",
and many fake ones end with image credits. We strip those clues so a model has to
rely on the writing itself.
"""
import re

_PATTERNS = [
    # Dateline at the start, e.g. "WASHINGTON (Reuters) - "
    r"^.{0,120}?\(\s*reuters\s*\)\s*[-\u2013\u2014]?\s*",
    r"\(\s*reuters\s*\)",
    r"\breuters\b",
    r"\b21st century wire\b|\b21wire(\.tv)?\b",
    # Image credits and page furniture
    r"(featured\s+)?(image|photo)s?\s+(via|by|credit|courtesy)\b[^.\n]{0,80}\.?",
    r"\bfeatured image\b",
    r"\bread more\s*:?",
    # Links and social media handles
    r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+",
    r"\b[\w-]+\.com\b",
    r"@\w+",
    # Reuters style names the weekday in most stories
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def clean(text: str) -> str:
    text = str(text)
    for pattern in _COMPILED:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()

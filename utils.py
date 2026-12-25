import re


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove Reuters dateline leakage (e.g. "washington (reuters) - ")
    text = re.sub(r"^.*?\(reuters\)\s*[-–—]\s*", " ", text)
    text = re.sub(r"\breuters\b", " ", text)
    # Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
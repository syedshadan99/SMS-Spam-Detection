import re


def clean_simple(text: str) -> list[str]:
    if not text:
        return []
    lowered = text.lower()
    letters_only = re.sub(r"[^a-z\s]", " ", lowered)
    return letters_only.split()

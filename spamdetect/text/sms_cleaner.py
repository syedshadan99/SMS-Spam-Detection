import re

from spamdetect.data.privacy import anonymise

TOKEN_RE = re.compile(r"<(?:PHONE|URL|EMAIL|ID|NUM)>|[a-z]+|\$|£")


def clean_sms(text: str) -> list[str]:
    if not text:
        return []
    masked = anonymise(text)
    lowered = masked.lower()
    for tag in ("phone", "url", "email", "id"):
        lowered = lowered.replace(f"<{tag}>", f"<{tag.upper()}>")
    lowered = lowered.replace("$", " $ ").replace("£", " £ ")
    lowered = re.sub(r"\brs\.?(?=\d)", "rs ", lowered)
    parts = re.split(r"(<(?:PHONE|URL|EMAIL|ID)>)", lowered)
    normalized = []
    for part in parts:
        if part in ("<PHONE>", "<URL>", "<EMAIL>", "<ID>"):
            normalized.append(part)
        else:
            normalized.append(re.sub(r"\d+", " <NUM> ", part))
    joined = " ".join(normalized)
    return TOKEN_RE.findall(joined)

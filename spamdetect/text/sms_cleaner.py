import re
import unicodedata

from spamdetect.data.privacy import anonymise

TOKEN_RE = re.compile(r"<(?:PHONE|URL|EMAIL|ID|NAME|NUM)>|[^\W_]+(?:['’][^\W_]+)*|[$£€₨]", re.UNICODE)


def clean_sms(text: str) -> list[str]:
    if not text:
        return []
    text = str(text).replace("₨", " CURRENCYRUPEE ")
    normalized = unicodedata.normalize("NFKC", text)
    masked = anonymise(normalized)
    output = []
    for token in TOKEN_RE.findall(masked):
        upper = token.upper()
        if upper in {"<PHONE>", "<URL>", "<EMAIL>", "<ID>", "<NAME>", "<NUM>"}:
            output.append(upper)
        elif token.isdecimal():
            output.append("<NUM>")
        elif token.upper() == "CURRENCYRUPEE":
            output.append("₨")
        else:
            output.append(token.lower().replace("’", "'"))
    return output

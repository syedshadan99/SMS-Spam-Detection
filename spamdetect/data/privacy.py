import csv
import os
import re
import tempfile
from pathlib import Path

PLACEHOLDERS = {"phone": "<PHONE>", "url": "<URL>", "email": "<EMAIL>", "id": "<ID>"}
EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.-])")
URL_RE = re.compile(
    r"(?i)(?:https?://|www\.)[^\s<>]+|(?<![@\w])(?:[a-z0-9-]+\.)+(?:com|net|org|pk|ly|io|co|uk|info|biz|xyz)(?:/[^\s<>]*)?"
)
PHONE_RE = re.compile(
    r"(?<!\w)(?:(?:\+|00)\s?92[\s().-]*3\d{2}(?:[\s().-]*\d){7}|0\s?3\d{2}(?:[\s().-]*\d){7}|0\s?\d{2,3}(?:[\s().-]*\d){6,8}|\d{3}[ .-]\d{3}[ .-]\d{4})(?!\w)"
)
ID_RE = re.compile(
    r"(?i)(?<!\w)(?:PK\d{2}[A-Z0-9]{10,30}|\d{5}[- ]?\d{7}[- ]?\d|\d{9,})(?!\w)"
)
_PLACEHOLDER_RE = re.compile(r"<(?:PHONE|URL|EMAIL|ID|NAME|NUM)>")


def anonymise(text: str) -> str:
    if text is None:
        return ""
    value = str(text)
    held = []

    def protect(match):
        held.append(match.group(0))
        return f"\u0000{len(held) - 1}\u0000"

    value = _PLACEHOLDER_RE.sub(protect, value)
    value = EMAIL_RE.sub("<EMAIL>", value)
    value = URL_RE.sub("<URL>", value)
    value = PHONE_RE.sub("<PHONE>", value)
    value = ID_RE.sub("<ID>", value)
    for index, item in enumerate(held):
        value = value.replace(f"\u0000{index}\u0000", item)
    return value


def anonymise_file(in_path, out_path) -> None:
    src = Path(in_path)
    dst = Path(out_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input CSV not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with src.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames or []
            if "text" not in fieldnames:
                raise ValueError("Input CSV must contain a text column.")
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=dst.parent,
                prefix=f"{dst.name}.", suffix=".tmp", delete=False
            ) as output:
                temporary_path = Path(output.name)
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for row in reader:
                    if None in row:
                        raise ValueError("Input CSV contains malformed rows.")
                    row["text"] = anonymise(row.get("text"))
                    writer.writerow(row)
                output.flush()
                os.fsync(output.fileno())
        temporary_path.replace(dst)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

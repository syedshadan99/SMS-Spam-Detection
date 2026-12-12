import csv
import re
from pathlib import Path

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[a-zA-Z0-9-]+\.(?:com|net|org|pk|ly|io|co|uk|info|biz|xyz)(?:/\S*)?)"
)
PHONE_RE = re.compile(
    r"(?:\+\d[\d\s()-]{7,15}\d|\b03\d{2}[\s-]?\d{7}\b|\b0\d{2,3}[\s-]\d{6,8}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b)"
)
ID_RE = re.compile(
    r"(?:\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b|\b\d{5}-\d{7}-\d\b|\b\d{4}(?:[-\s]\d{4}){2,3}\b|\b\d{8,}\b)"
)


def anonymise(text: str) -> str:
    if not text:
        return ""
    cleaned = EMAIL_RE.sub("<EMAIL>", text)
    cleaned = URL_RE.sub("<URL>", cleaned)
    cleaned = PHONE_RE.sub("<PHONE>", cleaned)
    cleaned = ID_RE.sub("<ID>", cleaned)
    return cleaned


def anonymise_file(in_path, out_path) -> None:
    src = Path(in_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = []
        for row in reader:
            if "text" in row and row["text"] is not None:
                row["text"] = anonymise(row["text"])
            rows.append(row)
    with dst.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from pandas import DataFrame

from spamdetect.config import DATA_DIR

UCI_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
]


def _make_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def download_uci() -> Path:
    uci_dir = DATA_DIR / "raw" / "uci"
    uci_dir.mkdir(parents=True, exist_ok=True)
    target = uci_dir / "SMSSpamCollection"
    if target.exists():
        return target

    zip_path = uci_dir / "smsspamcollection.zip"
    last_error = None
    for url in UCI_URLS:
        try:
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(uci_dir)
            if target.exists():
                return target
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to download UCI dataset: {last_error}")


def load_uci() -> DataFrame:
    path = download_uci()
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.rstrip("\r\n")
            if "\t" not in stripped:
                continue
            label, text = stripped.split("\t", 1)
            rows.append({"label": label, "text": text})

    raw_df = pd.DataFrame(rows)
    raw_count = len(raw_df)
    raw_spam = int((raw_df["label"].str.strip().str.lower() == "spam").sum())
    raw_ham = int((raw_df["label"].str.strip().str.lower() == "ham").sum())

    df = raw_df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).apply(lambda s: " ".join(s.split()))
    df = df[df["label"].isin(["ham", "spam"])]
    df = df[df["text"].str.len() > 0]
    missing_or_invalid = raw_count - len(df)

    dup_count = int(df.duplicated(subset=["text"]).sum())
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    df["id"] = df["text"].apply(_make_id)
    df["source"] = "uci"
    df["language"] = "en"
    df = df[["id", "text", "label", "source", "language"]]

    clean_spam = int((df["label"] == "spam").sum())
    clean_ham = int((df["label"] == "ham").sum())
    print(f"UCI before cleaning: {raw_count} rows (ham={raw_ham}, spam={raw_spam})")
    print(f"Removed missing/invalid={missing_or_invalid}, duplicates={dup_count}")
    print(f"UCI after cleaning: {len(df)} rows (ham={clean_ham}, spam={clean_spam})")
    return df

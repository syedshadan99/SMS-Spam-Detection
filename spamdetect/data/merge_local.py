import pandas as pd
from pandas import DataFrame

from spamdetect.config import DATA_DIR

SHARED_COLS = ["id", "text", "label", "source", "language"]


def _load_csv(path, source_name: str) -> DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SHARED_COLS)
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=SHARED_COLS)
    df = df.copy()
    df["text"] = df["text"].astype(str).apply(lambda s: " ".join(s.split()))
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["source"] = source_name
    df["language"] = df["language"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
    return df[SHARED_COLS]


def load_local() -> DataFrame:
    return _load_csv(DATA_DIR / "local" / "local_messages.csv", "local")


def load_tricky() -> DataFrame:
    df = _load_csv(DATA_DIR / "local" / "tricky_messages.csv", "tricky")
    if not df.empty:
        df["label"] = "ham"
    return df

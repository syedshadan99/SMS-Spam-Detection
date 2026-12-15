import os
import re
import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
from pandas import DataFrame

from spamdetect.config import DATA_DIR
from spamdetect.data.load_uci import make_id, normalise_text
from spamdetect.data.privacy import anonymise

SHARED_COLS = ["id", "text", "label", "source", "language"]
SOURCES = {"local", "synthetic", "synthetic_test", "tricky"}
LANGUAGES = {"en", "roman_ur", "mixed"}
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _read_input(path: Path) -> DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Reviewed dataset not found: {path}")
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError("Reviewed dataset is not a valid UTF-8 CSV.") from exc
    if list(df.columns) != ["text", "label", "source", "language"]:
        raise ValueError("Reviewed input must have columns text,label,source,language in that order.")
    if df.empty:
        raise ValueError("Reviewed dataset contains no records.")
    return df


def _normalise_stored_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def _near_duplicate(left: str, right: str) -> bool:
    left_tokens = set(_TOKEN_RE.findall(normalise_text(left)))
    right_tokens = set(_TOKEN_RE.findall(normalise_text(right)))
    if not left_tokens or not right_tokens:
        return False
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens) >= 0.8


def _validate_and_prepare(df: DataFrame) -> DataFrame:
    prepared = df.copy()
    for column in ("text", "label", "source", "language"):
        prepared[column] = prepared[column].astype(str).str.strip()
        if prepared[column].eq("").any():
            raise ValueError(f"Reviewed dataset has blank values in {column}.")
    prepared["text"] = prepared["text"].map(_normalise_stored_text)
    if prepared["text"].map(lambda value: anonymise(value) != value).any():
        raise ValueError("Reviewed text changed under the privacy check; return affected records for renewed human review.")
    prepared["label"] = prepared["label"].str.lower()
    prepared["source"] = prepared["source"].str.lower()
    prepared["language"] = prepared["language"].str.lower()
    if not prepared["label"].isin({"ham", "spam"}).all():
        raise ValueError("Reviewed dataset contains invalid labels.")
    if not prepared["source"].isin(SOURCES).all():
        raise ValueError("Reviewed dataset contains an invalid source category.")
    if not prepared["language"].isin(LANGUAGES).all():
        raise ValueError("Reviewed dataset contains an invalid language category.")
    if prepared.loc[prepared["source"].eq("tricky"), "label"].ne("ham").any():
        raise ValueError("Every tricky record must be labelled ham.")
    prepared["identity"] = prepared["text"].map(normalise_text)
    conflicts = prepared.groupby("identity")["label"].nunique()
    if conflicts.gt(1).any():
        raise ValueError("Reviewed dataset contains conflicting labels for duplicate text identities.")
    language_conflicts = prepared.groupby("identity")["language"].nunique()
    if language_conflicts.gt(1).any():
        raise ValueError("Reviewed dataset contains conflicting language tags for duplicate text identities.")
    priority = {"synthetic": 0, "local": 1, "synthetic_test": 2, "tricky": 3}
    prepared["_source_order"] = prepared["source"].map(priority)
    prepared = prepared.sort_values("_source_order", kind="stable")
    prepared = prepared.drop(columns="_source_order")
    prepared = prepared.drop_duplicates("identity", keep="first").reset_index(drop=True)
    prepared["id"] = prepared["text"].map(make_id)
    if prepared["id"].duplicated().any():
        raise ValueError("Distinct messages produced a duplicate short ID.")
    return prepared


def _atomic_csv(df: DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f"{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            df[SHARED_COLS].to_csv(stream, index=False, lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def build_local_file(reviewed_path, out_local=None, out_tricky=None) -> tuple[DataFrame, DataFrame]:
    source_path = Path(reviewed_path)
    df = _validate_and_prepare(_read_input(source_path))
    if df["source"].eq("local").any() and not source_path.with_name("reviewed_sources.csv").is_file():
        raise FileNotFoundError("Verified public-source handoff reviewed_sources.csv is required for source=local records.")
    train = df[df["source"].eq("synthetic")].copy()
    evaluation = df[df["source"].isin({"local", "synthetic_test"})].copy()
    tricky = df[df["source"].eq("tricky")].copy()

    train_texts = train["text"].tolist()
    keep_eval = []
    eval_texts = []
    for _, row in evaluation.iterrows():
        if any(_near_duplicate(row["text"], text) for text in train_texts + eval_texts):
            continue
        keep_eval.append(row)
        eval_texts.append(row["text"])
    evaluation = DataFrame(keep_eval, columns=df.columns)

    keep_tricky = []
    tricky_texts = []
    for _, row in tricky.iterrows():
        if any(_near_duplicate(row["text"], text) for text in train_texts + eval_texts + tricky_texts):
            continue
        keep_tricky.append(row)
        tricky_texts.append(row["text"])
    tricky = DataFrame(keep_tricky, columns=df.columns)

    local = pd.concat([train, evaluation], ignore_index=True)
    local = local[SHARED_COLS].reset_index(drop=True)
    tricky = tricky[SHARED_COLS].reset_index(drop=True)
    if len(local) < 50:
        raise ValueError(f"At least 50 eligible local records are required; {len(local)} remain.")
    if not local.empty and not {"ham", "spam"}.issubset(set(local["label"])):
        raise ValueError("Combined local dataset must contain both ham and spam.")

    local_path = Path(out_local) if out_local is not None else DATA_DIR / "local" / "local_messages.csv"
    tricky_path = Path(out_tricky) if out_tricky is not None else DATA_DIR / "local" / "tricky_messages.csv"
    if local_path.resolve() == tricky_path.resolve():
        raise ValueError("Local and tricky outputs must use different paths.")
    _atomic_csv(local, local_path)
    _atomic_csv(tricky, tricky_path)
    return local, tricky


def _load_shared(path: Path, expected_sources: set[str], tricky: bool = False) -> DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Approved shared dataset not found: {path}")
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError("Shared dataset is not a valid UTF-8 CSV.") from exc
    if list(df.columns) != SHARED_COLS:
        raise ValueError("Shared dataset must have columns id,text,label,source,language in that order.")
    if df.empty:
        raise ValueError("Shared dataset contains no records.")
    for column in SHARED_COLS:
        if df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Shared dataset has blank values in {column}.")
    if not df["label"].isin({"ham", "spam"}).all():
        raise ValueError("Shared dataset contains invalid labels.")
    if not df["source"].isin(expected_sources).all():
        raise ValueError("Shared dataset contains an invalid source category.")
    if not df["language"].isin(LANGUAGES).all():
        raise ValueError("Shared dataset contains invalid language tags.")
    if not tricky and (len(df) < 50 or set(df["label"]) != {"ham", "spam"}):
        raise ValueError("Production local data requires at least 50 records and both labels.")
    if tricky and not df["label"].eq("ham").all():
        raise ValueError("Every tricky record must be labelled ham.")
    if df["id"].duplicated().any() or df["text"].map(normalise_text).duplicated().any():
        raise ValueError("Shared dataset contains duplicate IDs or normalized text.")
    if df["id"].tolist() != df["text"].map(make_id).tolist():
        raise ValueError("Shared dataset IDs do not match the current SHA-1 identity convention.")
    return df[SHARED_COLS].reset_index(drop=True)


def load_local() -> DataFrame:
    return _load_shared(
        DATA_DIR / "local" / "local_messages.csv",
        {"local", "synthetic", "synthetic_test"},
    )


def load_tricky() -> DataFrame:
    return _load_shared(DATA_DIR / "local" / "tricky_messages.csv", {"tricky"}, tricky=True)

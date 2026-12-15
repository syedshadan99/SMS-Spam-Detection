import json
import os
import re
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from spamdetect.config import DATA_DIR, MIN_HOLDOUT_PER_CLASS, RANDOM_SEED, SPLIT_RATIOS, TABLES_DIR
from spamdetect.data.load_uci import load_uci, make_id, normalise_text
from spamdetect.data.merge_local import load_local, load_tricky

SPLIT_COLS = ["id", "text", "label", "source", "language"]
SPLIT_KEYS = ("uci_train", "uci_val", "uci_test", "local_train", "local_holdout")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _near_duplicate(left: str, right: str) -> bool:
    left_tokens = set(_TOKEN_RE.findall(normalise_text(left)))
    right_tokens = set(_TOKEN_RE.findall(normalise_text(right)))
    return bool(left_tokens and right_tokens) and len(left_tokens & right_tokens) / len(left_tokens | right_tokens) >= 0.8


def _clean_dedup(df: pd.DataFrame) -> pd.DataFrame:
    if list(df.columns) != SPLIT_COLS:
        raise ValueError("Dataset must use the shared id,text,label,source,language schema.")
    cleaned = df.copy()
    for col in SPLIT_COLS:
        if cleaned[col].isna().any():
            raise ValueError(f"Dataset contains missing values in {col}.")
    cleaned["identity"] = cleaned["text"].astype(str).map(normalise_text)
    if cleaned["identity"].eq("").any():
        raise ValueError("Dataset contains blank message text.")
    if not cleaned["label"].isin({"ham", "spam"}).all():
        raise ValueError("Dataset contains invalid labels.")
    if cleaned["id"].astype(str).tolist() != cleaned["text"].astype(str).map(make_id).tolist():
        raise ValueError("Dataset contains IDs incompatible with the current SHA-1 convention.")
    label_conflicts = cleaned.groupby("identity")["label"].nunique()
    if label_conflicts.gt(1).any():
        raise ValueError("Dataset contains normalized messages with conflicting labels.")
    return cleaned.drop_duplicates("identity", keep="first").drop_duplicates("id", keep="first")[SPLIT_COLS].reset_index(drop=True)


def _check_no_overlap(groups: dict[str, pd.DataFrame]) -> None:
    names = list(groups)
    for i, name in enumerate(names):
        ids = set(groups[name]["id"].astype(str))
        identities = set(groups[name]["text"].astype(str).map(normalise_text))
        for other in names[i + 1 :]:
            if ids & set(groups[other]["id"].astype(str)):
                raise ValueError(f"Duplicate message IDs cross partitions: {name} and {other}.")
            if identities & set(groups[other]["text"].astype(str).map(normalise_text)):
                raise ValueError(f"Duplicate normalized messages cross partitions: {name} and {other}.")
            check_templates = {name, other}.issubset({"local_train", "local_holdout", "tricky"})
            if check_templates and any(
                _near_duplicate(left, right)
                for left in groups[name]["text"]
                for right in groups[other]["text"]
            ):
                raise ValueError(f"Near-duplicate template overlap detected between {name} and {other}.")


def make_splits(uci_df, local_df) -> dict:
    uci_original = uci_df.copy()
    local_original = local_df.copy()
    uci_clean = _clean_dedup(uci_df)
    local_clean = _clean_dedup(local_df)
    if not uci_clean["source"].eq("uci").all():
        raise ValueError("UCI input must contain only source=uci records.")
    if not local_clean["source"].isin({"local", "synthetic", "synthetic_test"}).all():
        raise ValueError("Local input contains an invalid source category.")

    train_ratio, val_ratio, test_ratio = SPLIT_RATIOS
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to one.")
    uci_train, uci_val, uci_test = _split_uci(uci_clean)
    local_train = local_clean[local_clean["source"].eq("synthetic")].copy()
    local_holdout = local_clean[local_clean["source"].isin({"local", "synthetic_test"})].copy()
    for label in ("ham", "spam"):
        available = int(local_holdout["label"].eq(label).sum())
        if available < MIN_HOLDOUT_PER_CLASS:
            raise ValueError(
                f"Local holdout requires at least {MIN_HOLDOUT_PER_CLASS} {label} records; "
                f"only {available} are available."
            )

    splits = {
        "uci_train": uci_train[SPLIT_COLS].reset_index(drop=True),
        "uci_val": uci_val[SPLIT_COLS].reset_index(drop=True),
        "uci_test": uci_test[SPLIT_COLS].reset_index(drop=True),
        "local_train": local_train[SPLIT_COLS].reset_index(drop=True),
        "local_holdout": local_holdout[SPLIT_COLS].reset_index(drop=True),
    }
    accounting = {}
    for name, original, cleaned in (("uci", uci_original, uci_clean), ("local", local_original, local_clean)):
        for stage, frame in (("original", original), ("cleaned", cleaned)):
            labels = frame["label"] if "label" in frame.columns else pd.Series(dtype=str)
            accounting[(name, stage)] = {
                "n_total": int(len(frame)),
                "n_ham": int(labels.eq("ham").sum()),
                "n_spam": int(labels.eq("spam").sum()),
            }
    splits["uci_train"].attrs["data_accounting"] = accounting
    if not splits["local_train"]["source"].eq("synthetic").all() and not splits["local_train"].empty:
        raise ValueError("Only source=synthetic records may enter local_train.")
    if not splits["local_holdout"]["source"].isin({"local", "synthetic_test"}).all():
        raise ValueError("Only local and synthetic_test records may enter local_holdout.")
    _check_no_overlap(splits)
    tricky = _clean_dedup(load_tricky())
    _check_no_overlap({**splits, "tricky": tricky})
    return splits


def _split_uci(uci_clean: pd.DataFrame):
    if set(uci_clean["label"]) != {"ham", "spam"}:
        raise ValueError("UCI data must contain both ham and spam before splitting.")
    train_ratio, val_ratio, test_ratio = SPLIT_RATIOS
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to one.")
    uci_train, uci_remainder = train_test_split(
        uci_clean, test_size=val_ratio + test_ratio, stratify=uci_clean["label"], random_state=RANDOM_SEED
    )
    uci_val, uci_test = train_test_split(
        uci_remainder, test_size=test_ratio / (val_ratio + test_ratio),
        stratify=uci_remainder["label"], random_state=RANDOM_SEED
    )
    return tuple(frame[SPLIT_COLS].reset_index(drop=True) for frame in (uci_train, uci_val, uci_test))


def _split_record(df: pd.DataFrame) -> dict:
    return {
        "ids": df["id"].astype(str).tolist(),
        "n_total": int(len(df)),
        "n_ham": int(df["label"].eq("ham").sum()),
        "n_spam": int(df["label"].eq("spam").sum()),
    }


def save_splits(splits: dict) -> None:
    if set(splits) != set(SPLIT_KEYS):
        raise ValueError("Splits must contain exactly the five architecture-defined partitions.")
    _check_no_overlap(splits)
    split_path = Path(DATA_DIR) / "splits" / "split_ids.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"random_seed": RANDOM_SEED, "identity": "sha1-12", "splits": {key: _split_record(splits[key]) for key in SPLIT_KEYS}}
    temporary = split_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(split_path)

    source_frames = pd.concat([splits["uci_train"], splits["uci_val"], splits["uci_test"], splits["local_train"], splits["local_holdout"]], ignore_index=True)
    rows = []
    accounting = splits["uci_train"].attrs.get("data_accounting", {})
    for (dataset, stage), counts in accounting.items():
        for label in ("ham", "spam"):
            rows.append({"section": "dataset", "name": dataset, "stage": stage, "label": label, "count": counts[f"n_{label}"]})
        rows.append({"section": "dataset", "name": dataset, "stage": stage, "label": "all", "count": counts["n_total"]})
    for source, group in source_frames.groupby("source", sort=True):
        for label in ("ham", "spam"):
            rows.append({"section": "source", "name": source, "stage": "cleaned", "label": label, "count": int(group["label"].eq(label).sum())})
    for split_name in SPLIT_KEYS:
        group = splits[split_name]
        for label in ("ham", "spam"):
            rows.append({"section": "split", "name": split_name, "stage": "split", "label": label, "count": int(group["label"].eq(label).sum())})
    summary = pd.DataFrame(rows, columns=["section", "name", "stage", "label", "count"])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = TABLES_DIR / "data_summary.csv"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=TABLES_DIR,
            prefix="data_summary.", suffix=".tmp", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            summary.to_csv(stream, index=False, lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(summary_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_splits(uci_only: bool = False) -> dict:
    uci_df = _clean_dedup(load_uci())
    if uci_only:
        uci_train, uci_val, uci_test = _split_uci(uci_df)
        empty = pd.DataFrame(columns=SPLIT_COLS)
        return {
            "uci_train": uci_train,
            "uci_val": uci_val,
            "uci_test": uci_test,
            "local_train": empty.copy(),
            "local_holdout": empty.copy(),
        }
    local_df = _clean_dedup(load_local())
    split_path = Path(DATA_DIR) / "splits" / "split_ids.json"
    if not split_path.exists():
        splits = make_splits(uci_df, local_df)
        save_splits(splits)
        return splits
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    if payload.get("identity") != "sha1-12" or payload.get("random_seed") != RANDOM_SEED:
        splits = make_splits(uci_df, local_df)
        print("Regenerating split IDs after the identity-policy migration.")
        save_splits(splits)
        return splits
    saved = payload.get("splits", {})
    if set(saved) != set(SPLIT_KEYS):
        raise ValueError("Saved split manifest has an invalid partition schema.")
    expected = make_splits(uci_df, local_df)
    if any(saved[key].get("ids") != expected[key]["id"].astype(str).tolist() for key in SPLIT_KEYS):
        raise ValueError("Saved split IDs do not match current source data; regenerate using approved inputs.")
    return expected

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from spamdetect.config import DATA_DIR, LOCAL_TEST_SIZE, RANDOM_SEED, SPLIT_RATIOS
from spamdetect.data.load_uci import load_uci
from spamdetect.data.merge_local import load_local

SPLIT_COLS = ["id", "text", "label", "source", "language"]


def _clean_dedup(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=SPLIT_COLS)
    cleaned = df.copy()
    cleaned["norm_text"] = cleaned["text"].astype(str).apply(lambda s: " ".join(s.lower().split()))
    cleaned = cleaned.drop_duplicates(subset=["norm_text"], keep="first")
    cleaned = cleaned.drop_duplicates(subset=["id"], keep="first")
    return cleaned[SPLIT_COLS].reset_index(drop=True)


def _can_stratify(y, test_size) -> bool:
    counts = pd.Series(y).value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        return False
    n_total = len(y)
    n_test = int(round(n_total * test_size)) if isinstance(test_size, float) else int(test_size)
    n_train = n_total - n_test
    return n_test >= len(counts) and n_train >= len(counts)


def make_splits(uci_df, local_df) -> dict:
    uci_clean = _clean_dedup(uci_df)
    local_clean = _clean_dedup(local_df)

    train_ratio, val_ratio, test_ratio = SPLIT_RATIOS
    temp_ratio = val_ratio + test_ratio
    strat_uci = uci_clean["label"] if _can_stratify(uci_clean["label"], temp_ratio) else None
    uci_train, uci_temp = train_test_split(
        uci_clean,
        test_size=temp_ratio,
        stratify=strat_uci,
        random_state=RANDOM_SEED,
    )

    val_share = val_ratio / temp_ratio
    strat_temp = uci_temp["label"] if _can_stratify(uci_temp["label"], 1.0 - val_share) else None
    uci_val, uci_test = train_test_split(
        uci_temp,
        test_size=1.0 - val_share,
        stratify=strat_temp,
        random_state=RANDOM_SEED,
    )

    if local_clean.empty:
        local_train = pd.DataFrame(columns=SPLIT_COLS)
        local_holdout = pd.DataFrame(columns=SPLIT_COLS)
    elif len(local_clean) <= LOCAL_TEST_SIZE:
        local_train = pd.DataFrame(columns=SPLIT_COLS)
        local_holdout = local_clean.copy()
    else:
        strat_local = (
            local_clean["label"]
            if _can_stratify(local_clean["label"], LOCAL_TEST_SIZE)
            else None
        )
        local_train, local_holdout = train_test_split(
            local_clean,
            test_size=LOCAL_TEST_SIZE,
            stratify=strat_local,
            random_state=RANDOM_SEED,
        )

    return {
        "uci_train": uci_train[SPLIT_COLS].reset_index(drop=True),
        "uci_val": uci_val[SPLIT_COLS].reset_index(drop=True),
        "uci_test": uci_test[SPLIT_COLS].reset_index(drop=True),
        "local_train": local_train[SPLIT_COLS].reset_index(drop=True),
        "local_holdout": local_holdout[SPLIT_COLS].reset_index(drop=True),
    }


def _split_summary(df: pd.DataFrame) -> dict:
    return {
        "ids": df["id"].astype(str).tolist(),
        "n_total": int(len(df)),
        "n_ham": int((df["label"] == "ham").sum()) if not df.empty else 0,
        "n_spam": int((df["label"] == "spam").sum()) if not df.empty else 0,
    }


def save_splits(splits: dict) -> None:
    splits_path = Path(DATA_DIR) / "splits" / "split_ids.json"
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "random_seed": RANDOM_SEED,
        "splits": {name: _split_summary(df) for name, df in splits.items()},
    }
    with open(splits_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _load_local_safe() -> pd.DataFrame:
    try:
        return load_local()
    except NotImplementedError:
        local_csv = Path(DATA_DIR) / "local" / "local_messages.csv"
        if local_csv.exists():
            return pd.read_csv(local_csv)
        return pd.DataFrame(columns=SPLIT_COLS)


def load_splits() -> dict:
    splits_path = Path(DATA_DIR) / "splits" / "split_ids.json"
    uci_df = _clean_dedup(load_uci())
    local_df = _clean_dedup(_load_local_safe())

    if not splits_path.exists():
        splits = make_splits(uci_df, local_df)
        save_splits(splits)
        return splits

    with open(splits_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if "splits" not in payload or not payload["splits"]:
        splits = make_splits(uci_df, local_df)
        save_splits(splits)
        return splits

    saved = payload["splits"]
    uci_indexed = uci_df.set_index("id", drop=False)
    local_indexed = local_df.set_index("id", drop=False)

    def _select(indexed_df: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
        if not ids or indexed_df.empty:
            return pd.DataFrame(columns=SPLIT_COLS)
        valid_ids = [item for item in ids if item in indexed_df.index]
        if not valid_ids:
            return pd.DataFrame(columns=SPLIT_COLS)
        return indexed_df.loc[valid_ids, SPLIT_COLS].reset_index(drop=True)

    return {
        "uci_train": _select(uci_indexed, saved["uci_train"]["ids"]),
        "uci_val": _select(uci_indexed, saved["uci_val"]["ids"]),
        "uci_test": _select(uci_indexed, saved["uci_test"]["ids"]),
        "local_train": _select(local_indexed, saved["local_train"]["ids"]),
        "local_holdout": _select(local_indexed, saved["local_holdout"]["ids"]),
    }

import hashlib
import os
import tempfile
import unicodedata
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from pandas import DataFrame

from spamdetect.config import DATA_DIR

UCI_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "http://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
]
OFFICIAL_INSTANCE_COUNT = 5574
DATASET_COLUMNS = ["id", "text", "label", "source", "language"]


def normalise_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text)).lower().split())


def make_id(text: str) -> str:
    return hashlib.sha1(normalise_text(text).encode("utf-8")).hexdigest()[:12]


_normalise_text = normalise_text
_identity_text = normalise_text
_make_id = make_id


def _parse_lines(raw_text: str) -> tuple[list[dict[str, str]], Counter[str]]:
    records = []
    counts = Counter()

    for line in raw_text.splitlines():
        if not line.strip():
            counts["blank_lines"] += 1
            continue

        counts["raw_records"] += 1
        if "\t" not in line:
            counts["malformed_lines"] += 1
            continue

        raw_label, raw_message = line.split("\t", 1)
        label = raw_label.strip().lower()
        message = " ".join(unicodedata.normalize("NFC", raw_message).split())

        if not label:
            counts["missing_labels"] += 1
            continue
        if label not in {"ham", "spam"}:
            counts["invalid_labels"] += 1
            continue
        if not message:
            counts["missing_texts"] += 1
            continue

        records.append({"text": message, "label": label})

    counts["parsed_records"] = len(records)
    return records, counts


def _read_utf8(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print("UCI raw dataset decoded with the architecture-approved Latin-1 fallback.")
        return path.read_text(encoding="latin-1")


def _usable_raw_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        records, _ = _parse_lines(_read_utf8(path))
    except (OSError, ValueError):
        return False
    return len(records) > 1 and {record["label"] for record in records} == {"ham", "spam"}


def _write_bytes_atomically(path: Path, content: bytes) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f"{path.name}.", suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _download_archive() -> bytes:
    for url in UCI_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise RuntimeError(f"HTTP status {status}")
                archive = response.read()
            if archive:
                return archive
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError):
            continue
    raise RuntimeError(
        "Unable to download the official UCI SMS Spam Collection from configured URLs; "
        "download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection "
        "and place SMSSpamCollection in data/raw/uci/."
    )


def download_uci() -> Path:
    uci_dir = DATA_DIR / "raw" / "uci"
    uci_dir.mkdir(parents=True, exist_ok=True)
    target = uci_dir / "SMSSpamCollection"

    if _usable_raw_file(target):
        return target

    archive = _download_archive()
    temporary_archive = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=uci_dir, prefix="uci-download-", suffix=".zip", delete=False
        ) as temporary_file:
            temporary_archive = Path(temporary_file.name)
            temporary_file.write(archive)

        with zipfile.ZipFile(temporary_archive, "r") as archive_file:
            members = [
                item
                for item in archive_file.infolist()
                if item.filename == "SMSSpamCollection" and not item.is_dir()
            ]
            if len(members) != 1:
                raise RuntimeError("The official UCI archive lacks one unambiguous SMSSpamCollection file.")
            raw_content = archive_file.read(members[0])
    except zipfile.BadZipFile as exc:
        raise RuntimeError("The official UCI download was not a valid ZIP archive.") from exc
    finally:
        if temporary_archive is not None:
            temporary_archive.unlink(missing_ok=True)

    try:
        decoded_content = raw_content.decode("utf-8")
    except UnicodeDecodeError:
        decoded_content = raw_content.decode("latin-1")
        print("UCI raw dataset decoded with the architecture-approved Latin-1 fallback.")

    records, _ = _parse_lines(decoded_content)
    if len(records) < 2 or {record["label"] for record in records} != {"ham", "spam"}:
        raise RuntimeError("The official UCI dataset file failed basic label and record integrity checks.")

    _write_bytes_atomically(target, raw_content)
    return target


def _write_clean_csv(df: DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f"{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            df.to_csv(temporary_file, index=False, lineterminator="\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_uci() -> DataFrame:
    raw_path = download_uci()
    raw_text = _read_utf8(raw_path)
    records, counts = _parse_lines(raw_text)

    initial_distribution = Counter(record["label"] for record in records)
    identities = defaultdict(list)
    for record in records:
        identities[normalise_text(record["text"])].append(record)

    conflicting_identities = {
        identity
        for identity, group in identities.items()
        if len({record["label"] for record in group}) > 1
    }
    conflict_records = sum(len(identities[identity]) for identity in conflicting_identities)
    duplicate_records = sum(
        len(group) - 1
        for identity, group in identities.items()
        if identity not in conflicting_identities
    )

    retained_records = []
    seen_identities = set()
    for record in records:
        identity = normalise_text(record["text"])
        if identity in conflicting_identities or identity in seen_identities:
            continue
        seen_identities.add(identity)
        retained_records.append(record)

    ids = [make_id(record["text"]) for record in retained_records]
    if len(ids) != len(set(ids)):
        raise ValueError("A short UCI message ID collision was detected; no clean CSV was written.")

    df = pd.DataFrame(
        {
            "id": ids,
            "text": [record["text"] for record in retained_records],
            "label": [record["label"] for record in retained_records],
            "source": ["uci"] * len(retained_records),
            "language": ["en"] * len(retained_records),
        },
        columns=DATASET_COLUMNS,
    )
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("The cleaned UCI dataset contains no valid records.")
    if df["id"].isna().any() or not df["id"].is_unique:
        raise ValueError("The cleaned UCI dataset contains missing or duplicate IDs.")
    if df["text"].isna().any() or df["text"].str.strip().eq("").any():
        raise ValueError("The cleaned UCI dataset contains missing or blank message text.")
    if not set(df["label"]).issubset({"ham", "spam"}):
        raise ValueError("The cleaned UCI dataset contains an invalid label.")
    if set(df["label"]) != {"ham", "spam"}:
        raise ValueError("The cleaned UCI dataset must contain both ham and spam records.")

    output_path = DATA_DIR / "processed" / "uci_clean.csv"
    _write_clean_csv(df, output_path)

    final_distribution = Counter(df["label"])
    removed_records = counts["raw_records"] - len(df)
    print(
        f"UCI official reported instances: {OFFICIAL_INSTANCE_COUNT}; "
        f"raw records observed: {counts['raw_records']}"
    )
    print(
        f"UCI parsed records: {counts['parsed_records']}; "
        f"malformed={counts['malformed_lines']}, missing_labels={counts['missing_labels']}, "
        f"missing_texts={counts['missing_texts']}, invalid_labels={counts['invalid_labels']}"
    )
    print(
        f"UCI before duplicate handling: {counts['parsed_records']} rows "
        f"(ham={initial_distribution['ham']}, spam={initial_distribution['spam']})"
    )
    print(
        f"UCI duplicate records removed={duplicate_records}; "
        f"conflicting-label groups={len(conflicting_identities)}, "
        f"affected records removed={conflict_records}"
    )
    print(
        f"UCI after cleaning: {len(df)} rows (ham={final_distribution['ham']}, "
        f"spam={final_distribution['spam']}); total removed={removed_records}"
    )
    if counts["raw_records"] != OFFICIAL_INSTANCE_COUNT:
        print("UCI observed raw record count differs from the official published instance count.")
    if not df.empty:
        ham_percent = final_distribution["ham"] * 100 / len(df)
        spam_percent = final_distribution["spam"] * 100 / len(df)
        print(f"UCI final class percentages: ham={ham_percent:.2f}%, spam={spam_percent:.2f}%")
    print(f"UCI clean CSV saved to: {output_path}")

    return df

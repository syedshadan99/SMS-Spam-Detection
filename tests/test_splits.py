import pandas as pd
import pytest

import spamdetect.data.splits as splits_mod
from spamdetect.data.load_uci import make_id


def _row(text: str, label: str, source: str) -> dict:
    return {"id": make_id(text), "text": text, "label": label, "source": source, "language": "en"}


def _make_sample_uci() -> pd.DataFrame:
    rows = []
    for label, count, token in (("ham", 80, "ordinary"), ("spam", 20, "offer")):
        for index in range(count):
            rows.append(_row(f"{token} campus unique{index} words", label, "uci"))
    rows.append(_row("  ORDINARY campus   unique0 words ", "ham", "uci"))
    return pd.DataFrame(rows)


def _make_sample_local() -> pd.DataFrame:
    rows = []
    for index in range(20):
        rows.append(_row(f"synthetic ham pattern alpha{index} extra", "ham", "synthetic"))
    for index in range(20):
        rows.append(_row(f"synthetic spam pattern beta{index} extra", "spam", "synthetic"))
    for index in range(6):
        rows.append(_row(f"verified web spam gamma{index} distinct", "spam", "local"))
        rows.append(_row(f"independent test ham delta{index} different", "ham", "synthetic_test"))
    return pd.DataFrame(rows)


def _make_tricky() -> pd.DataFrame:
    return pd.DataFrame([_row(f"tricky legitimate bank notice theta{i}", "ham", "tricky") for i in range(3)])


def test_make_splits_are_deterministic_and_source_separated(monkeypatch) -> None:
    monkeypatch.setattr(splits_mod, "load_tricky", _make_tricky)
    uci_df = _make_sample_uci()
    local_df = _make_sample_local()
    first = splits_mod.make_splits(uci_df, local_df)
    second = splits_mod.make_splits(uci_df, local_df)

    assert set(first) == {"uci_train", "uci_val", "uci_test", "local_train", "local_holdout"}
    for key in first:
        assert first[key]["id"].tolist() == second[key]["id"].tolist()
    assert [len(first[key]) for key in ("uci_train", "uci_val", "uci_test")] == [70, 15, 15]
    assert set(first["local_train"]["source"]) == {"synthetic"}
    assert set(first["local_holdout"]["source"]) == {"local", "synthetic_test"}
    assert first["local_holdout"]["label"].value_counts().to_dict() == {"spam": 6, "ham": 6}
    splits_mod._check_no_overlap({**first, "tricky": _make_tricky()})


def test_insufficient_local_holdout_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(splits_mod, "load_tricky", _make_tricky)
    local = _make_sample_local()
    local = local[~((local.source == "local") & (local.label == "spam"))]
    with pytest.raises(ValueError, match="holdout requires"):
        splits_mod.make_splits(_make_sample_uci(), local)


def test_save_and_load_splits_roundtrip(tmp_path, monkeypatch) -> None:
    uci_df = _make_sample_uci()
    local_df = _make_sample_local()
    monkeypatch.setattr(splits_mod, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(splits_mod, "TABLES_DIR", tmp_path / "tables")
    monkeypatch.setattr(splits_mod, "load_uci", lambda: uci_df)
    monkeypatch.setattr(splits_mod, "load_local", lambda: local_df)
    monkeypatch.setattr(splits_mod, "load_tricky", _make_tricky)

    expected = splits_mod.make_splits(uci_df, local_df)
    splits_mod.save_splits(expected)
    loaded = splits_mod.load_splits()
    for key in expected:
        assert loaded[key]["id"].tolist() == expected[key]["id"].tolist()
    assert (tmp_path / "tables" / "data_summary.csv").is_file()


def test_legacy_ids_are_rejected() -> None:
    data = _make_sample_uci()
    data.loc[0, "id"] = "old-sha256-id"
    with pytest.raises(ValueError, match="SHA-1"):
        splits_mod._clean_dedup(data)

import pandas as pd

import spamdetect.data.splits as splits_mod
from spamdetect.config import LOCAL_TEST_SIZE


def _make_sample_uci() -> pd.DataFrame:
    rows = []
    for i in range(80):
        rows.append(
            {
                "id": f"uh{i}",
                "text": f"normal uci message number {i}",
                "label": "ham",
                "source": "uci",
                "language": "en",
            }
        )
    for i in range(20):
        rows.append(
            {
                "id": f"us{i}",
                "text": f"spam uci prize number {i}",
                "label": "spam",
                "source": "uci",
                "language": "en",
            }
        )
    rows.append(
        {
            "id": "uh_dup",
            "text": "Normal   UCI message number 0",
            "label": "ham",
            "source": "uci",
            "language": "en",
        }
    )
    return pd.DataFrame(rows)


def _make_sample_local() -> pd.DataFrame:
    rows = []
    for i in range(15):
        rows.append(
            {
                "id": f"lh{i}",
                "text": f"local normal message {i}",
                "label": "ham",
                "source": "local",
                "language": "mixed",
            }
        )
    for i in range(15):
        rows.append(
            {
                "id": f"ls{i}",
                "text": f"local spam message {i}",
                "label": "spam",
                "source": "local",
                "language": "roman_ur",
            }
        )
    return pd.DataFrame(rows)


def test_make_splits_deterministic_no_overlap_and_both_classes() -> None:
    uci_df = _make_sample_uci()
    local_df = _make_sample_local()

    s1 = splits_mod.make_splits(uci_df, local_df)
    s2 = splits_mod.make_splits(uci_df, local_df)

    expected_keys = {"uci_train", "uci_val", "uci_test", "local_train", "local_holdout"}
    assert set(s1.keys()) == expected_keys

    for key in expected_keys:
        assert s1[key]["id"].tolist() == s2[key]["id"].tolist()
        assert set(s1[key]["label"]) == {"ham", "spam"}

    assert len(s1["uci_train"]) == 70
    assert len(s1["uci_val"]) == 15
    assert len(s1["uci_test"]) == 15
    assert len(s1["local_holdout"]) == LOCAL_TEST_SIZE
    assert len(s1["local_train"]) == 10

    uci_ids = [set(s1[k]["id"]) for k in ("uci_train", "uci_val", "uci_test")]
    assert len(uci_ids[0] & uci_ids[1]) == 0
    assert len(uci_ids[0] & uci_ids[2]) == 0
    assert len(uci_ids[1] & uci_ids[2]) == 0

    uci_texts = [set(s1[k]["text"].str.lower()) for k in ("uci_train", "uci_val", "uci_test")]
    assert len(uci_texts[0] & uci_texts[1]) == 0
    assert len(uci_texts[0] & uci_texts[2]) == 0
    assert len(uci_texts[1] & uci_texts[2]) == 0

    assert len(set(s1["local_train"]["id"]) & set(s1["local_holdout"]["id"])) == 0


def test_save_and_load_splits_roundtrip(tmp_path, monkeypatch) -> None:
    uci_df = _make_sample_uci()
    local_df = _make_sample_local()

    monkeypatch.setattr(splits_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(splits_mod, "load_uci", lambda: uci_df)
    monkeypatch.setattr(splits_mod, "load_local", lambda: local_df)

    expected = splits_mod.make_splits(uci_df, local_df)
    splits_mod.save_splits(expected)
    loaded = splits_mod.load_splits()

    for key in expected:
        assert loaded[key]["id"].tolist() == expected[key]["id"].tolist()

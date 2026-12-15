import io
import zipfile

import pandas as pd
import pytest

import spamdetect.data.load_uci as uci_module
import spamdetect.data.merge_local as merge_module
from spamdetect.data.load_uci import make_id, normalise_text
from spamdetect.models.imbalance import compute_class_weights, oversample


def test_shared_normalization_and_sha1_id() -> None:
    assert normalise_text("  HéLLo\t  World ") == "héllo world"
    assert make_id(" A  B ") == make_id("a b")
    assert len(make_id("stable identity")) == 12


def test_uci_parser_keeps_content_after_first_tab() -> None:
    records, counts = uci_module._parse_lines('ham\tComma, "quote"\tsecond field\nspam\tPrize offer\n')
    assert len(records) == 2
    assert records[0]["text"] == 'Comma, "quote" second field'
    assert counts["parsed_records"] == 2


def test_uci_cleaning_removes_duplicates_and_conflicts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(uci_module, "DATA_DIR", tmp_path)
    raw = tmp_path / "raw" / "uci" / "SMSSpamCollection"
    raw.parent.mkdir(parents=True)
    raw.write_text(
        'ham\tordinary campus message\n'
        'spam\tfree prize offer\n'
        'ham\tSame normalized identity\n'
        'ham\tSame   normalized identity\n'
        'spam\tconflicting text identity\n'
        'ham\tconflicting text identity\n'
        'bad\tinvalid label\n'
        'ham\t   \n',
        encoding="utf-8",
    )
    df = uci_module.load_uci()
    assert list(df.columns) == ["id", "text", "label", "source", "language"]
    assert len(df) == 3
    assert df["id"].is_unique
    assert set(df["label"]) == {"ham", "spam"}
    assert (df["source"] == "uci").all()
    assert (df["language"] == "en").all()
    assert (tmp_path / "processed" / "uci_clean.csv").is_file()


def test_uci_download_cache_and_bad_archive(tmp_path, monkeypatch) -> None:
    content = b"ham\tordinary message\nspam\tspam offer\n"
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("SMSSpamCollection", content)
    monkeypatch.setattr(uci_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(uci_module, "_download_archive", lambda: archive_buffer.getvalue())
    raw_path = uci_module.download_uci()
    assert raw_path.read_bytes() == content
    monkeypatch.setattr(uci_module, "_download_archive", lambda: (_ for _ in ()).throw(AssertionError()))
    assert uci_module.download_uci() == raw_path

    bad_root = tmp_path / "bad"
    monkeypatch.setattr(uci_module, "DATA_DIR", bad_root)
    monkeypatch.setattr(uci_module, "_download_archive", lambda: b"not a zip")
    with pytest.raises(RuntimeError, match="valid ZIP"):
        uci_module.download_uci()
    assert not (bad_root / "raw" / "uci" / "SMSSpamCollection").exists()


def _reviewed_rows() -> pd.DataFrame:
    rows = []
    for index in range(25):
        rows.append({"text": f"synthetictraining spam alpha tagspam{index}", "label": "spam", "source": "synthetic", "language": "en"})
        rows.append({"text": f"synthetictraining ham beta tagham{index}", "label": "ham", "source": "synthetic", "language": "mixed"})
    for index in range(6):
        rows.append({"text": f"verifiedweb spam gamma webunique{index}", "label": "spam", "source": "local", "language": "roman_ur"})
        rows.append({"text": f"independenttest ham delta runbunique{index}", "label": "ham", "source": "synthetic_test", "language": "en"})
        rows.append({"text": f"tricky ham suspicious epsilon trickyunique{index}", "label": "ham", "source": "tricky", "language": "mixed"})
    return pd.DataFrame(rows, columns=["text", "label", "source", "language"])


def test_reviewed_merge_outputs_and_loaders(tmp_path, monkeypatch) -> None:
    reviewed_path = tmp_path / "reviewed_messages.csv"
    _reviewed_rows().to_csv(reviewed_path, index=False, encoding="utf-8")
    (tmp_path / "reviewed_sources.csv").write_text("source evidence fixture\n", encoding="utf-8")
    monkeypatch.setattr(merge_module, "DATA_DIR", tmp_path / "data")
    local, tricky = merge_module.build_local_file(reviewed_path)
    assert list(local.columns) == ["id", "text", "label", "source", "language"]
    assert len(local) == 62
    assert set(local["source"]) == {"synthetic", "local", "synthetic_test"}
    assert set(tricky["source"]) == {"tricky"}
    assert tricky["label"].eq("ham").all()
    assert len(merge_module.load_local()) == 62
    assert len(merge_module.load_tricky()) == 6


def test_conflicting_reviewed_labels_do_not_overwrite_outputs(tmp_path) -> None:
    reviewed_path = tmp_path / "reviewed_messages.csv"
    pd.DataFrame(
        [
            {"text": "conflict identity text", "label": "ham", "source": "synthetic", "language": "en"},
            {"text": "conflict   identity text", "label": "spam", "source": "synthetic", "language": "en"},
        ]
    ).to_csv(reviewed_path, index=False, encoding="utf-8")
    local_path = tmp_path / "local.csv"
    tricky_path = tmp_path / "tricky.csv"
    local_path.write_text("previous local output", encoding="utf-8")
    tricky_path.write_text("previous tricky output", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting labels"):
        merge_module.build_local_file(reviewed_path, local_path, tricky_path)
    assert local_path.read_text(encoding="utf-8") == "previous local output"
    assert tricky_path.read_text(encoding="utf-8") == "previous tricky output"


def test_training_imbalance_helpers_are_deterministic() -> None:
    from scipy import sparse

    matrix = sparse.csr_matrix([[1, 0], [0, 1], [1, 1], [0, 2]])
    labels = [0, 0, 0, 1]
    first_X, first_y = oversample(matrix, labels, 42)
    second_X, second_y = oversample(matrix, labels, 42)
    assert first_X.shape[0] == 6
    assert (first_y == 0).sum() == (first_y == 1).sum() == 3
    assert (first_X != second_X).nnz == 0
    assert (first_y == second_y).all()
    assert compute_class_weights(labels) == {0: 2 / 3, 1: 2.0}

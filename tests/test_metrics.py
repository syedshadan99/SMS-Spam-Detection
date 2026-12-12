import pytest

from spamdetect.evaluation.metrics import compute_metrics


def test_metrics_known_example() -> None:
    y_true = [1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0, 0]
    result = compute_metrics(y_true, y_pred)
    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["tn"] == 3
    assert result["fn"] == 1
    assert result["n_ham"] == 4
    assert result["n_spam"] == 3
    assert result["confusion_matrix"] == [[3, 1], [1, 2]]
    assert result["accuracy"] == pytest.approx(5 / 7)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["fpr"] == pytest.approx(1 / 4)
    ham_f1 = 2 * (3 / 4) * (3 / 4) / (3 / 4 + 3 / 4)
    assert result["macro_f1"] == pytest.approx((2 / 3 + ham_f1) / 2)


def test_metrics_divide_by_zero() -> None:
    all_zero_pred = compute_metrics([1, 0], [0, 0])
    assert all_zero_pred["precision"] == 0.0
    assert all_zero_pred["recall"] == 0.0
    assert all_zero_pred["f1"] == 0.0
    assert all_zero_pred["fpr"] == 0.0

    empty = compute_metrics([], [])
    assert empty["accuracy"] == 0.0
    assert empty["precision"] == 0.0
    assert empty["recall"] == 0.0
    assert empty["f1"] == 0.0
    assert empty["macro_f1"] == 0.0
    assert empty["fpr"] == 0.0
    assert empty["confusion_matrix"] == [[0, 0], [0, 0]]

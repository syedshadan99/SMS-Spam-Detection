def _safe_div(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return num / den


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


def compute_metrics(y_true, y_pred) -> dict:
    try:
        true_values = list(y_true)
        predicted_values = list(y_pred)
    except TypeError as exc:
        raise ValueError("y_true and y_pred must be one-dimensional sequences.") from exc
    if len(true_values) != len(predicted_values):
        raise ValueError("y_true and y_pred must have equal lengths.")
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for yt, yp in zip(true_values, predicted_values):
        actual = int(yt)
        pred = int(yp)
        if actual not in (0, 1) or pred not in (0, 1):
            raise ValueError("Labels must be encoded as 0 (ham) or 1 (spam).")
        if actual == 1 and pred == 1:
            tp += 1
        elif actual == 0 and pred == 1:
            fp += 1
        elif actual == 0 and pred == 0:
            tn += 1
        elif actual == 1 and pred == 0:
            fn += 1
    n_ham = tn + fp
    n_spam = tp + fn
    total = n_ham + n_spam
    accuracy = _safe_div(tp + tn, total)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _f1(precision, recall)
    ham_precision = _safe_div(tn, tn + fn)
    ham_recall = _safe_div(tn, tn + fp)
    ham_f1 = _f1(ham_precision, ham_recall)
    macro_f1 = (f1 + ham_f1) / 2.0
    fpr = _safe_div(fp, fp + tn)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": macro_f1,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_ham": n_ham,
        "n_spam": n_spam,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }

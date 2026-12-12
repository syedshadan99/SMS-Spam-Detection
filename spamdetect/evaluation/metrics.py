def _safe_div(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return num / den


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


def compute_metrics(y_true, y_pred) -> dict:
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for yt, yp in zip(y_true, y_pred):
        actual = int(yt)
        pred = int(yp)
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

import numpy as np
from scipy import sparse
from spamdetect.models.baselines import predict_df


def explain_message(bundle: dict, text: str, top_k: int = 10) -> dict:
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]

    import pandas as pd

    X = vectorizer.transform([text])
    pred_values, score_values = predict_df(bundle, pd.DataFrame({"text": [text]}))
    pred = int(pred_values[0])
    label = "spam" if pred == 1 else "ham"
    spam_probability = float(score_values[0])

    if hasattr(model, "feature_log_prob_"):
        weights = np.asarray(model.feature_log_prob_[1] - model.feature_log_prob_[0], dtype=float)
        prior_log_odds = float(model.class_log_prior_[1] - model.class_log_prior_[0])
    elif hasattr(model, "coef_"):
        weights = np.asarray(model.coef_, dtype=float).ravel()
        prior_log_odds = float(np.asarray(model.intercept_).ravel()[0])
    else:
        raise ValueError("Unsupported model type for token explanation")

    inv_vocab = {idx: token for token, idx in vectorizer.vocabulary_.items()}
    row = X.tocsr()[0] if sparse.issparse(X) else sparse.csr_matrix(X)[0]

    spam_words = []
    ham_words = []
    for idx, val in zip(row.indices, row.data):
        col = int(idx)
        token = inv_vocab.get(col, str(col))
        contribution = float(val * weights[col])
        if contribution > 0:
            spam_words.append((token, contribution))
        elif contribution < 0:
            ham_words.append((token, abs(contribution)))

    spam_words.sort(key=lambda item: item[1], reverse=True)
    ham_words.sort(key=lambda item: item[1], reverse=True)

    if top_k is not None and top_k >= 0:
        spam_words = spam_words[:top_k]
        ham_words = ham_words[:top_k]

    return {
        "label": label,
        "spam_probability": spam_probability,
        "spam_words": spam_words,
        "ham_words": ham_words,
        "baseline_log_odds": prior_log_odds,
    }

import time

import pandas as pd

from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import save_table
from spamdetect.models.naive_bayes import MultinomialNaiveBayes
from spamdetect.text.vectorize import build_vectorizer


def _encode_labels(series) -> list[int]:
    return [1 if str(val).strip().lower() == "spam" else 0 for val in series]


def main() -> None:
    splits = load_splits()
    train_df = splits["uci_train"]
    val_df = splits["uci_val"]

    y_train = _encode_labels(train_df["label"])
    y_val = _encode_labels(val_df["label"])

    rows = []
    for cleaner in ["simple", "sms"]:
        for features in ["bow", "tfidf"]:
            start = time.perf_counter()
            vectorizer = build_vectorizer(features, cleaner)
            X_train = vectorizer.fit_transform(train_df["text"].tolist())
            X_val = vectorizer.transform(val_df["text"].tolist())

            model = MultinomialNaiveBayes(alpha=1.0)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            elapsed = time.perf_counter() - start

            m = compute_metrics(y_val, y_pred)
            rows.append(
                {
                    "experiment": "e5_bow_vs_tfidf",
                    "split": "uci_val",
                    "cleaner": cleaner,
                    "features": features,
                    "model": "scratch_nb",
                    "imbalance": "none",
                    "n_ham": m["n_ham"],
                    "n_spam": m["n_spam"],
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1": round(m["f1"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "seconds": round(elapsed, 4),
                    "vocab_size": len(vectorizer.vocabulary_),
                }
            )

    df = pd.DataFrame(rows)
    out_path = save_table(df, "e5_bow_vs_tfidf")
    print(df.to_string(index=False))
    print(f"Saved table to {out_path}")


if __name__ == "__main__":
    main()

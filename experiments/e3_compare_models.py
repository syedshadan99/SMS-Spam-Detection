import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import save_figure, save_table
from spamdetect.models.baselines import build_logreg, build_sklearn_nb
from spamdetect.models.naive_bayes import MultinomialNaiveBayes
from spamdetect.text.vectorize import build_vectorizer


def _encode_labels(series) -> list[int]:
    return [1 if str(val).strip().lower() == "spam" else 0 for val in series]


def _plot_comparison(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    models = df["model"].tolist()
    x = np.arange(len(models))
    width = 0.2

    ax.bar(x - 1.5 * width, df["precision"], width, label="Precision")
    ax.bar(x - 0.5 * width, df["recall"], width, label="Recall")
    ax.bar(x + 0.5 * width, df["f1"], width, label="Spam F1")
    ax.bar(x + 1.5 * width, df["macro_f1"], width, label="Macro F1")

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("E3: Model Comparison on UCI Validation (SMS Cleaner + TF-IDF)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def main() -> None:
    splits = load_splits()
    train_df = splits["uci_train"]
    val_df = splits["uci_val"]

    y_train = _encode_labels(train_df["label"])
    y_val = _encode_labels(val_df["label"])

    cleaner = "sms"
    features = "tfidf"
    vectorizer = build_vectorizer(features, cleaner)
    X_train = vectorizer.fit_transform(train_df["text"].tolist())
    X_val = vectorizer.transform(val_df["text"].tolist())

    models = [
        ("scratch_nb", MultinomialNaiveBayes(alpha=1.0)),
        ("sklearn_nb", build_sklearn_nb(alpha=1.0)),
        ("logreg", build_logreg(class_weight=None)),
    ]

    rows = []
    for model_name, model in models:
        start = time.perf_counter()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        elapsed = time.perf_counter() - start

        m = compute_metrics(y_val, y_pred)
        rows.append(
            {
                "experiment": "e3_compare_models",
                "split": "uci_val",
                "cleaner": cleaner,
                "features": features,
                "model": model_name,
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
            }
        )

    df = pd.DataFrame(rows)
    table_path = save_table(df, "e3_compare_models")
    fig = _plot_comparison(df)
    fig_path = save_figure(fig, "e3_compare_models")
    plt.close(fig)

    print(df.to_string(index=False))
    print(f"Saved table to {table_path}")
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()

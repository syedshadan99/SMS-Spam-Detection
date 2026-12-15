import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spamdetect.config import RANDOM_SEED
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import metrics_row, save_figure, save_table
from spamdetect.models.baselines import fit_pipeline, predict_df


def main() -> None:
    splits = load_splits(uci_only=True)
    train_df = splits["uci_train"]
    val_df = splits["uci_val"]
    y_true = val_df["label"].map({"ham": 0, "spam": 1}).to_numpy()
    rows = []
    for cleaner in ("simple", "sms"):
        for features in ("bow", "tfidf"):
            started = time.perf_counter()
            pipeline = fit_pipeline(train_df, cleaner, features, "scratch_nb", {"alpha": 1.0}, "none", RANDOM_SEED)
            prediction, _ = predict_df(pipeline, val_df)
            metrics = compute_metrics(y_true, prediction)
            row = metrics_row("e5_bow_vs_tfidf", "uci_val", cleaner, features, "scratch_nb", {"alpha": 1.0}, "none", metrics, time.perf_counter() - started)
            row["vocab_size"] = len(pipeline["vectorizer"].vocabulary_)
            rows.append(row)

    frame = pd.DataFrame(rows)
    save_table(frame, "e5_bow_vs_tfidf")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [f"{row.cleaner}\n{row.features}" for row in frame.itertuples()]
    ax.bar(labels, frame["f1"], label="Spam F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("E5: Cleaner and feature comparison on UCI validation")
    fig.tight_layout()
    save_figure(fig, "e5_bow_vs_tfidf")
    plt.close(fig)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()

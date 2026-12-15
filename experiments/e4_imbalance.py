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
    configs = (
        ("scratch_nb", "bow", "none"),
        ("scratch_nb", "bow", "oversample"),
        ("logreg", "tfidf", "none"),
        ("logreg", "tfidf", "class_weight"),
        ("logreg", "tfidf", "oversample"),
    )
    rows = []
    for model, features, imbalance in configs:
        params = {"alpha": 1.0} if model == "scratch_nb" else {"C": 1.0}
        started = time.perf_counter()
        pipeline = fit_pipeline(train_df, "sms", features, model, params, imbalance, RANDOM_SEED)
        prediction, _ = predict_df(pipeline, val_df)
        metrics = compute_metrics(y_true, prediction)
        rows.append(metrics_row("e4_imbalance", "uci_val", "sms", features, model, params, imbalance, metrics, time.perf_counter() - started))

    frame = pd.DataFrame(rows)
    save_table(frame, "e4_imbalance")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{row.model}\n{row.imbalance}" for row in frame.itertuples()]
    x = range(len(frame))
    ax.bar([i - 0.2 for i in x], frame["precision"], width=0.2, label="Precision")
    ax.bar(x, frame["recall"], width=0.2, label="Recall")
    ax.bar([i + 0.2 for i in x], frame["f1"], width=0.2, label="Spam F1")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("E4: Training-only imbalance treatments")
    fig.tight_layout()
    save_figure(fig, "e4_imbalance")
    plt.close(fig)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()

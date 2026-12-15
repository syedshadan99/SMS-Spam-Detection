import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spamdetect.config import RANDOM_SEED
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import load_final_config, metrics_row, save_figure, save_table
from spamdetect.models.baselines import fit_pipeline, predict_df
from spamdetect.models.model_io import load_bundle


def _metrics_row(experiment, split, source, config, metrics, seconds):
    row = metrics_row(experiment, split, config["cleaner"], config["features"], config["model_type"],
                      config["model_params"], config["imbalance"], metrics, seconds)
    row["evaluation_source"] = source
    if min(metrics["n_ham"], metrics["n_spam"]) == 0:
        row["precision"] = None
        row["f1"] = None
        row["macro_f1"] = None
        row["fpr"] = None if metrics["n_ham"] == 0 else metrics["fpr"]
        row["recall"] = None if metrics["n_spam"] == 0 else metrics["recall"]
    return row


def _plot_confusions(matrices):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (title, matrix) in zip(axes, matrices):
        matrix = np.asarray(matrix)
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1], ["Ham", "Spam"])
        ax.set_yticks([0, 1], ["Ham", "Spam"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center")
    fig.tight_layout()
    return fig


def main() -> None:
    config = load_final_config()
    bundle = load_bundle()
    if bundle.get("config") != config:
        raise ValueError("Final bundle and final_config.json do not describe the same model.")
    splits = load_splits()
    uci_train = splits["uci_train"]
    local_train = splits["local_train"]
    holdout = splits["local_holdout"]
    uci_test = splits["uci_test"]
    if not local_train["source"].isin({"synthetic"}).all() or not holdout["source"].isin({"local", "synthetic_test"}).all():
        raise ValueError("Source-based local split contract is invalid.")

    results = []
    confusion = []
    for experiment, training in (("E1_uci_only", uci_train), ("E2_uci_plus_synthetic", pd.concat([uci_train, local_train], ignore_index=True))):
        started = time.perf_counter()
        pipeline = fit_pipeline(training, config["cleaner"], config["features"], config["model_type"],
                                config["model_params"], config["imbalance"], RANDOM_SEED)
        fit_seconds = time.perf_counter() - started
        for split_name, evaluation in (("local_holdout", holdout), ("uci_test", uci_test)):
            prediction_started = time.perf_counter()
            prediction, _ = predict_df(pipeline, evaluation)
            elapsed = fit_seconds + time.perf_counter() - prediction_started
            labels = evaluation["label"].map({"ham": 0, "spam": 1}).to_numpy()
            metrics = compute_metrics(labels, prediction)
            results.append(_metrics_row(experiment, split_name, "all", config, metrics, elapsed))
            if split_name == "local_holdout":
                confusion.append((experiment, metrics["confusion_matrix"]))
            if split_name == "local_holdout":
                for source, subset in evaluation.groupby("source", sort=True):
                    subset_started = time.perf_counter()
                    subset_prediction, _ = predict_df(pipeline, subset)
                    subset_seconds = time.perf_counter() - subset_started
                    subset_labels = subset["label"].map({"ham": 0, "spam": 1}).to_numpy()
                    subset_metrics = compute_metrics(subset_labels, subset_prediction)
                    results.append(_metrics_row(experiment, split_name, source, config, subset_metrics, subset_seconds))

    frame = pd.DataFrame(results)
    save_table(frame, "e1_e2_uci_vs_local")
    fig = _plot_confusions(confusion)
    save_figure(fig, "e1_e2_confusion")
    plt.close(fig)
    print(frame.to_string(index=False))
    print("The local holdout includes separately tagged genuine-web and synthetic-test subsets.")


if __name__ == "__main__":
    main()

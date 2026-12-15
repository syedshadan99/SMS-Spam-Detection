import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spamdetect.config import ALPHA_GRID, LOGREG_C_GRID, RANDOM_SEED
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import metrics_row, save_figure, save_table
from spamdetect.models.baselines import fit_pipeline, predict_df


def main() -> None:
    splits = load_splits(uci_only=True)
    train_df = splits["uci_train"]
    val_df = splits["uci_val"]
    y_true = val_df["label"].map({"ham": 0, "spam": 1}).to_numpy()
    configurations = []
    for model_type, features, grid, param_name in (
        ("scratch_nb", "bow", ALPHA_GRID, "alpha"),
        ("sklearn_nb", "bow", ALPHA_GRID, "alpha"),
        ("logreg", "tfidf", LOGREG_C_GRID, "C"),
        ("logreg", "bow", LOGREG_C_GRID, "C"),
    ):
        configurations.extend((model_type, features, {param_name: value}) for value in grid)

    rows = []
    fitted = {}
    for model_type, features, params in configurations:
        started = time.perf_counter()
        pipeline = fit_pipeline(train_df, "sms", features, model_type, params, "none", RANDOM_SEED)
        predicted, _ = predict_df(pipeline, val_df)
        metrics = compute_metrics(y_true, predicted)
        elapsed = time.perf_counter() - started
        rows.append(metrics_row("e3_compare_models", "uci_val", "sms", features, model_type, params, "none", metrics, elapsed))
        fitted[(model_type, features, tuple(sorted(params.items())))] = pipeline

    scratch = fit_pipeline(train_df, "sms", "bow", "scratch_nb", {"alpha": 1.0}, seed=RANDOM_SEED)
    sklearn = fit_pipeline(train_df, "sms", "bow", "sklearn_nb", {"alpha": 1.0}, seed=RANDOM_SEED)
    scratch_pred, _ = predict_df(scratch, val_df)
    sklearn_pred, _ = predict_df(sklearn, val_df)
    agreement = float((scratch_pred == sklearn_pred).mean())
    frame = pd.DataFrame(rows)
    save_table(frame, "e3_compare_models")
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [f"{r['model']}\n{r['features']}\n{r['params']}" for r in rows]
    x = range(len(frame))
    ax.bar([i - 0.2 for i in x], frame["precision"], width=0.2, label="Precision")
    ax.bar(x, frame["recall"], width=0.2, label="Recall")
    ax.bar([i + 0.2 for i in x], frame["f1"], width=0.2, label="Spam F1")
    ax.set_xticks(list(x), names, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("E3: UCI validation model comparison")
    fig.tight_layout()
    save_figure(fig, "e3_model_comparison")
    plt.close(fig)
    print(frame.to_string(index=False))
    print(f"Scratch/sklearn Naive Bayes prediction agreement at alpha=1: {agreement:.4f}")


if __name__ == "__main__":
    main()

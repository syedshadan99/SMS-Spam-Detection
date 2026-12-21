import time

import pandas as pd

from spamdetect.bonus.distilbert_model import (
    evaluate_distilbert,
    save_distilbert,
    train_distilbert,
)
from spamdetect.config import ARTIFACTS_DIR, FINAL_BUNDLE_PATH, LABEL_TO_INT, RANDOM_SEED
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import load_final_config, save_table
from spamdetect.models.baselines import fit_pipeline, predict_df
from spamdetect.models.model_io import load_bundle


def _baseline_row(train_df: pd.DataFrame, test_df: pd.DataFrame, y_true) -> dict:
    train_seconds = 0.0
    if FINAL_BUNDLE_PATH.exists():
        pipeline = load_bundle(FINAL_BUNDLE_PATH)
    else:
        config = load_final_config()
        train_start = time.perf_counter()
        pipeline = fit_pipeline(
            train_df,
            config["cleaner"],
            config["features"],
            config["model_type"],
            config.get("model_params"),
            config.get("imbalance", "none"),
            RANDOM_SEED,
        )
        train_seconds = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    preds, _ = predict_df(pipeline, test_df)
    eval_seconds = time.perf_counter() - eval_start
    metrics = compute_metrics(y_true, preds)
    return {
        "model": str(pipeline.get("model_type") or "baseline"),
        "split": "uci_test",
        "n_ham": metrics["n_ham"],
        "n_spam": metrics["n_spam"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "macro_f1": metrics["macro_f1"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
    }


def main() -> None:
    splits = load_splits()
    train_df = pd.concat([splits["uci_train"], splits["local_train"]], ignore_index=True)
    if not train_df["source"].isin({"uci", "synthetic"}).all():
        raise ValueError("Training data may contain only UCI train and synthetic Run A.")
    val_df = splits["uci_val"]
    test_df = splits["uci_test"]
    y_true = test_df["label"].astype(str).str.strip().str.lower().map(LABEL_TO_INT).to_numpy(dtype=int)

    train_start = time.perf_counter()
    model_bundle = train_distilbert(train_df, val_df, epochs=3, max_length=128, seed=RANDOM_SEED)
    train_seconds = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    distilbert_metrics = evaluate_distilbert(model_bundle, test_df)
    eval_seconds = time.perf_counter() - eval_start

    out_dir = ARTIFACTS_DIR / "distilbert"
    save_distilbert(model_bundle, out_dir)

    distilbert_row = {
        "model": "distilbert",
        "split": "uci_test",
        "n_ham": distilbert_metrics["n_ham"],
        "n_spam": distilbert_metrics["n_spam"],
        "accuracy": distilbert_metrics["accuracy"],
        "precision": distilbert_metrics["precision"],
        "recall": distilbert_metrics["recall"],
        "f1": distilbert_metrics["f1"],
        "macro_f1": distilbert_metrics["macro_f1"],
        "fp": distilbert_metrics["fp"],
        "fn": distilbert_metrics["fn"],
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
    }
    baseline_row = _baseline_row(train_df, test_df, y_true)

    comparison = pd.DataFrame([baseline_row, distilbert_row])
    out_table = save_table(comparison, "distilbert_metrics")
    print(f"Saved DistilBERT model to {out_dir}")
    print(f"Saved comparison table to {out_table}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

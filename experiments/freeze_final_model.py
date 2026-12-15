import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spamdetect.config import FINAL_BUNDLE_PATH, RANDOM_SEED, THRESHOLD
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import load_final_config, metrics_row, save_final_config, save_figure, save_table
from spamdetect.models.baselines import fit_pipeline, predict_df
from spamdetect.models.model_io import save_bundle


MODEL_ORDER = {"scratch_nb": 0, "sklearn_nb": 1, "logreg": 2}
RESULT_FILES = ("e3_compare_models.csv", "e4_imbalance.csv", "e5_bow_vs_tfidf.csv")


def _read_candidates() -> pd.DataFrame:
    from spamdetect.config import TABLES_DIR

    frames = []
    for name in RESULT_FILES:
        path = TABLES_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Required validation result is missing: {path}")
        frame = pd.read_csv(path, encoding="utf-8")
        if frame.empty or not {"split", "cleaner", "features", "model", "params", "imbalance", "f1", "precision", "fp"}.issubset(frame.columns):
            raise ValueError(f"Validation result has an invalid schema: {path.name}")
        frames.append(frame[frame["split"].eq("uci_val")].copy())
    candidates = pd.concat(frames, ignore_index=True)
    if candidates.empty or not candidates["model"].isin(MODEL_ORDER).all():
        raise ValueError("No valid UCI validation candidates were found.")
    for field in ("f1", "precision", "fp"):
        candidates[field] = pd.to_numeric(candidates[field], errors="raise")
    candidates["_simplicity"] = candidates["model"].map(MODEL_ORDER)
    candidates = candidates.sort_values(
        ["f1", "precision", "fp", "_simplicity"],
        ascending=[False, False, True, True], kind="stable"
    ).drop(columns="_simplicity").reset_index(drop=True)
    return candidates


def _plot_final_confusion(matrix) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Ham", "Spam"])
    ax.set_yticks([0, 1], ["Ham", "Spam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Frozen model: UCI test confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(matrix[i][j])), ha="center", va="center")
    fig.tight_layout()
    save_figure(fig, "final_confusion_matrix")
    plt.close(fig)


def main() -> None:
    candidates = _read_candidates()
    candidates.insert(0, "rank", range(1, len(candidates) + 1))
    print("Validation-only candidate ranking:")
    print(candidates.to_string(index=False))
    winner = candidates.iloc[0].to_dict()
    print("Selected configuration:")
    print({key: winner[key] for key in ("cleaner", "features", "model", "params", "imbalance", "f1", "precision", "fp")})
    try:
        splits = load_splits()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Final freeze is blocked until approved source data and splits are ready: {exc}")
        return
    if input("Type yes to freeze: ").strip().lower() != "yes":
        print("Freeze cancelled; no final artifacts were written.")
        return

    train_df = pd.concat([splits["uci_train"], splits["local_train"]], ignore_index=True)
    if not train_df["source"].isin({"uci", "synthetic"}).all():
        raise ValueError("Final training data may contain only UCI train and synthetic Run A.")
    params = json.loads(winner["params"]) if isinstance(winner["params"], str) else dict(winner["params"] or {})
    config = {
        "cleaner": winner["cleaner"],
        "features": winner["features"],
        "model_type": winner["model"],
        "model_params": params,
        "imbalance": winner["imbalance"],
        "threshold": THRESHOLD,
        "trained_on": "uci_train+local_train",
        "seed": RANDOM_SEED,
        "selected_on": "uci_val",
    }

    pipeline = fit_pipeline(
        train_df, config["cleaner"], config["features"], config["model_type"],
        config["model_params"], config["imbalance"], RANDOM_SEED
    )
    test_df = splits["uci_test"]
    y_true = test_df["label"].map({"ham": 0, "spam": 1}).to_numpy()
    test_rows = []
    for model_name in MODEL_ORDER:
        model_candidates = candidates[candidates["model"].eq(model_name)]
        if model_candidates.empty:
            continue
        best = model_candidates.iloc[0].to_dict()
        best_params = json.loads(best["params"]) if isinstance(best["params"], str) else dict(best["params"] or {})
        use_frozen_pipeline = (
            model_name == config["model_type"]
            and best["cleaner"] == config["cleaner"]
            and best["features"] == config["features"]
            and best["imbalance"] == config["imbalance"]
            and best_params == config["model_params"]
        )
        train_started = time.perf_counter()
        test_pipeline = pipeline if use_frozen_pipeline else fit_pipeline(
            train_df, best["cleaner"], best["features"], model_name, best_params,
            best["imbalance"], RANDOM_SEED
        )
        prediction, _ = predict_df(test_pipeline, test_df)
        metrics = compute_metrics(y_true, prediction)
        row = metrics_row("final_test", "uci_test", best["cleaner"], best["features"], model_name,
                          best_params, best["imbalance"], metrics, time.perf_counter() - train_started)
        row["selected_config"] = use_frozen_pipeline
        test_rows.append(row)
        if use_frozen_pipeline:
            selected_confusion = metrics["confusion_matrix"]

    choice = candidates.copy()
    choice["selected"] = False
    match = (
        choice["model"].eq(config["model_type"])
        & choice["cleaner"].eq(config["cleaner"])
        & choice["features"].eq(config["features"])
        & choice["imbalance"].eq(config["imbalance"])
        & choice["params"].astype(str).eq(json.dumps(config["model_params"], sort_keys=True, separators=(",", ":")))
    )
    if not match.any():
        match = choice.index == 0
    choice.loc[match, "selected"] = True
    _plot_final_confusion(selected_confusion)
    save_table(choice, "final_model_choice")
    save_table(pd.DataFrame(test_rows), "final_test_metrics")
    save_bundle(
        FINAL_BUNDLE_PATH, pipeline["cleaner"], pipeline["vectorizer"], pipeline["model"],
        pipeline["model_type"], config
    )
    save_final_config(config)
    verified = load_final_config()
    if verified != config:
        raise RuntimeError("Saved final model configuration failed round-trip verification.")
    print(f"Final bundle saved to {FINAL_BUNDLE_PATH}")
    print(pd.DataFrame(test_rows).to_string(index=False))


if __name__ == "__main__":
    main()

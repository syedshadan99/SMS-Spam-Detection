import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spamdetect.config import ARTIFACTS_DIR, RANDOM_SEED, RESULTS_DIR
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import save_figure, save_table
from spamdetect.models.baselines import build_logreg, build_sklearn_nb
from spamdetect.models.imbalance import oversample
from spamdetect.models.model_io import load_bundle
from spamdetect.models.naive_bayes import MultinomialNaiveBayes
from spamdetect.text.vectorize import build_vectorizer


def _encode_labels(series) -> list[int]:
    return [1 if str(val).strip().lower() == "spam" else 0 for val in series]


def _make_model(model_name: str, imbalance: str):
    if model_name == "scratch_nb":
        return MultinomialNaiveBayes(alpha=1.0)
    if model_name == "sklearn_nb":
        return build_sklearn_nb(alpha=1.0)
    if model_name == "logreg":
        weight = "balanced" if imbalance == "class_weight" else None
        return build_logreg(class_weight=weight)
    raise ValueError(f"Unknown model: {model_name}")


def _load_frozen_choice() -> dict:
    choice_path = RESULTS_DIR / "tables" / "final_model_choice.csv"
    if not choice_path.exists():
        raise FileNotFoundError(
            "Missing final_model_choice.csv. Run experiments/freeze_final_model.py first."
        )
    df = pd.read_csv(choice_path)
    selected = df[df["selected"] == True]
    if selected.empty:
        raise ValueError("No selected model row found in final_model_choice.csv")
    return selected.iloc[0].to_dict()


def _build_row(exp_name: str, choice: dict, metrics: dict, seconds: float) -> dict:
    return {
        "experiment": exp_name,
        "split": "local_holdout",
        "cleaner": choice["cleaner"],
        "features": choice["features"],
        "model": choice["model"],
        "imbalance": choice["imbalance"],
        "n_ham": metrics["n_ham"],
        "n_spam": metrics["n_spam"],
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "f1": round(metrics["f1"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "seconds": round(seconds, 4),
    }


def _plot_confusion_matrices(cm_e1: list, cm_e2: list):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    titles = ["E1: UCI Only -> Local Holdout", "E2: UCI + Local -> Local Holdout"]
    matrices = [np.array(cm_e1), np.array(cm_e2)]
    labels = ["Ham", "Spam"]

    for ax, title, mat in zip(axes, titles, matrices):
        ax.imshow(mat, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        max_val = mat.max() if mat.size else 1
        for i in range(2):
            for j in range(2):
                color = "white" if mat[i, j] > max_val / 2 else "black"
                ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", color=color)

    fig.tight_layout()
    return fig


def main() -> None:
    choice = _load_frozen_choice()
    bundle_path = ARTIFACTS_DIR / "final" / "final_model.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            "Missing frozen model bundle. Run experiments/freeze_final_model.py first."
        )

    splits = load_splits()
    uci_train = splits["uci_train"]
    local_train = splits["local_train"]
    holdout = splits["local_holdout"]
    y_holdout = _encode_labels(holdout["label"])
    holdout_texts = holdout["text"].tolist()

    start_e1 = time.perf_counter()
    bundle = load_bundle(bundle_path)
    X_holdout_e1 = bundle["vectorizer"].transform(holdout_texts)
    y_pred_e1 = bundle["model"].predict(X_holdout_e1)
    sec_e1 = time.perf_counter() - start_e1
    m_e1 = compute_metrics(y_holdout, y_pred_e1)

    start_e2 = time.perf_counter()
    combined_train = pd.concat([uci_train, local_train], ignore_index=True)
    y_combined = _encode_labels(combined_train["label"])
    vec_e2 = build_vectorizer(choice["features"], choice["cleaner"])
    X_train_e2 = vec_e2.fit_transform(combined_train["text"].tolist())
    X_holdout_e2 = vec_e2.transform(holdout_texts)
    if choice["imbalance"] == "oversample":
        X_fit_e2, y_fit_e2 = oversample(X_train_e2, y_combined, RANDOM_SEED)
    else:
        X_fit_e2, y_fit_e2 = X_train_e2, y_combined
    model_e2 = _make_model(choice["model"], choice["imbalance"])
    model_e2.fit(X_fit_e2, y_fit_e2)
    y_pred_e2 = model_e2.predict(X_holdout_e2)
    sec_e2 = time.perf_counter() - start_e2
    m_e2 = compute_metrics(y_holdout, y_pred_e2)

    results_df = pd.DataFrame(
        [
            _build_row("E1_uci_only", choice, m_e1, sec_e1),
            _build_row("E2_uci_plus_local", choice, m_e2, sec_e2),
        ]
    )
    table_path = save_table(results_df, "e1_e2_uci_vs_local")

    fig = _plot_confusion_matrices(m_e1["confusion_matrix"], m_e2["confusion_matrix"])
    fig_path = save_figure(fig, "e1_e2_uci_vs_local")
    plt.close(fig)

    print(f"Holdout size: n_ham={m_e1['n_ham']}, n_spam={m_e1['n_spam']}")
    print("E1 confusion matrix [[TN, FP], [FN, TP]]:", m_e1["confusion_matrix"])
    print("E2 confusion matrix [[TN, FP], [FN, TP]]:", m_e2["confusion_matrix"])
    print(f"Saved table to {table_path}")
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()

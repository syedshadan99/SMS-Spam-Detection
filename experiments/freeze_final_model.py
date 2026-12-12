import time
import pandas as pd

from spamdetect.config import ARTIFACTS_DIR, RANDOM_SEED
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.metrics import compute_metrics
from spamdetect.evaluation.results_io import save_table
from spamdetect.models.baselines import build_logreg, build_sklearn_nb
from spamdetect.models.imbalance import oversample
from spamdetect.models.model_io import save_bundle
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


def _simplicity_rank(model_name: str, imbalance: str) -> int:
    model_scores = {"scratch_nb": 3, "sklearn_nb": 2, "logreg": 1}
    imb_bonus = 1 if imbalance == "none" else 0
    return model_scores.get(model_name, 0) * 10 + imb_bonus


def _select_best(rows: list[dict]) -> dict:
    best_f1 = max(row["f1"] for row in rows)
    close = [row for row in rows if row["f1"] >= best_f1 - 0.005]
    return max(
        close,
        key=lambda r: (
            _simplicity_rank(r["model"], r["imbalance"]),
            -r["fp"],
            r["precision"],
            r["f1"],
        ),
    )


def main() -> None:
    splits = load_splits()
    train_df = splits["uci_train"]
    val_df = splits["uci_val"]

    y_train = _encode_labels(train_df["label"])
    y_val = _encode_labels(val_df["label"])

    candidates = [
        ("scratch_nb", "none"),
        ("scratch_nb", "oversample"),
        ("sklearn_nb", "none"),
        ("logreg", "none"),
        ("logreg", "class_weight"),
        ("logreg", "oversample"),
    ]

    rows = []
    for cleaner in ["simple", "sms"]:
        for features in ["bow", "tfidf"]:
            vectorizer = build_vectorizer(features, cleaner)
            X_train = vectorizer.fit_transform(train_df["text"].tolist())
            X_val = vectorizer.transform(val_df["text"].tolist())

            for model_name, imbalance in candidates:
                start = time.perf_counter()
                if imbalance == "oversample":
                    X_fit, y_fit = oversample(X_train, y_train, RANDOM_SEED)
                else:
                    X_fit, y_fit = X_train, y_train

                model = _make_model(model_name, imbalance)
                model.fit(X_fit, y_fit)
                y_pred = model.predict(X_val)
                elapsed = time.perf_counter() - start

                m = compute_metrics(y_val, y_pred)
                rows.append(
                    {
                        "experiment": "model_selection",
                        "split": "uci_val",
                        "cleaner": cleaner,
                        "features": features,
                        "model": model_name,
                        "imbalance": imbalance,
                        "n_ham": m["n_ham"],
                        "n_spam": m["n_spam"],
                        "precision": round(m["precision"], 4),
                        "recall": round(m["recall"], 4),
                        "f1": round(m["f1"], 4),
                        "macro_f1": round(m["macro_f1"], 4),
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "seconds": round(elapsed, 4),
                        "selected": False,
                    }
                )

    winner = _select_best(rows)
    for row in rows:
        if (
            row["cleaner"] == winner["cleaner"]
            and row["features"] == winner["features"]
            and row["model"] == winner["model"]
            and row["imbalance"] == winner["imbalance"]
        ):
            row["selected"] = True
            break

    final_vec = build_vectorizer(winner["features"], winner["cleaner"])
    X_train_final = final_vec.fit_transform(train_df["text"].tolist())
    if winner["imbalance"] == "oversample":
        X_fit_final, y_fit_final = oversample(X_train_final, y_train, RANDOM_SEED)
    else:
        X_fit_final, y_fit_final = X_train_final, y_train

    final_model = _make_model(winner["model"], winner["imbalance"])
    final_model.fit(X_fit_final, y_fit_final)

    final_dir = ARTIFACTS_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = final_dir / "final_model.joblib"
    save_bundle(bundle_path, winner["cleaner"], final_vec, final_model)

    choice_df = pd.DataFrame(rows)
    out_path = save_table(choice_df, "final_model_choice")
    print(f"Chosen model: {winner['model']} ({winner['cleaner']}, {winner['features']}, {winner['imbalance']})")
    print(f"Saved choice table to {out_path}")
    print(f"Saved frozen bundle to {bundle_path}")


if __name__ == "__main__":
    main()

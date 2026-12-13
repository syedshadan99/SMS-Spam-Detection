import matplotlib.pyplot as plt
import pandas as pd

from spamdetect.config import ARTIFACTS_DIR
from spamdetect.evaluation.results_io import save_figure, save_table
from spamdetect.models.model_io import load_bundle


def _extract_scores(vectorizer, model) -> list[tuple[str, float]]:
    vocab = vectorizer.vocabulary_
    if hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        score_name = "log_odds"
    elif hasattr(model, "coef_"):
        weights = model.coef_[0]
        score_name = "coefficient"
    else:
        raise ValueError("Model does not expose feature_log_prob_ or coef_")

    rows = []
    for token, idx in vocab.items():
        rows.append((token, float(weights[idx]), score_name))
    rows.sort(key=lambda item: item[1], reverse=True)
    return rows


def main() -> None:
    bundle_path = ARTIFACTS_DIR / "final" / "final_model.joblib"
    if not bundle_path.exists():
        print(f"Missing frozen model at {bundle_path}. Run experiments/freeze_final_model.py first.")
        return

    bundle = load_bundle(bundle_path)
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]

    ranked = _extract_scores(vectorizer, model)[:20]
    df = pd.DataFrame(ranked, columns=["token", "spam_score", "metric"])
    table_path = save_table(df, "e6_spammy_words")

    plot_df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(plot_df["token"], plot_df["spam_score"])
    ax.set_xlabel("Spam Score")
    ax.set_title("Top 20 Spam-Indicating Words")
    fig_path = save_figure(fig, "e6_spammy_words")
    plt.close(fig)

    print(df.to_string(index=False))
    print(f"Saved table to {table_path}")
    print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()

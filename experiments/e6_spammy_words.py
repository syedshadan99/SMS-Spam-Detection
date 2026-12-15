from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spamdetect.config import MIN_TOKEN_COUNT, RANDOM_SEED, TOP_WORDS
from spamdetect.data.splits import load_splits
from spamdetect.evaluation.results_io import load_final_config, save_figure, save_table
from spamdetect.models.model_io import load_bundle
from spamdetect.text.vectorize import get_cleaner


def main() -> None:
    config = load_final_config()
    bundle = load_bundle()
    if bundle.get("config") != config:
        raise ValueError("Final bundle and final_config.json do not describe the same model.")
    splits = load_splits()
    train_df = pd.concat([splits["uci_train"], splits["local_train"]], ignore_index=True)
    if not train_df["source"].isin({"uci", "synthetic"}).all():
        raise ValueError("Global token counts may use only approved final training data.")
    analyzer = get_cleaner(bundle["cleaner"])
    counts = Counter(token for text in train_df["text"] for token in analyzer(text))
    model = bundle["model"]
    if hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    elif hasattr(model, "coef_"):
        weights = model.coef_[0]
    else:
        raise ValueError("Frozen model does not expose token weights.")
    inverse = {index: token for token, index in bundle["vectorizer"].vocabulary_.items()}
    eligible = [(inverse[index], float(weight), counts[inverse[index]])
                for index, weight in enumerate(weights)
                if index in inverse and counts[inverse[index]] >= MIN_TOKEN_COUNT]
    spam = sorted((row for row in eligible if row[1] > 0), key=lambda row: row[1], reverse=True)[:TOP_WORDS]
    ham = sorted((row for row in eligible if row[1] < 0), key=lambda row: row[1])[:TOP_WORDS]
    rows = [{"token": token, "direction": "spam", "score": score, "training_occurrences": count} for token, score, count in spam]
    rows.extend({"token": token, "direction": "ham", "score": score, "training_occurrences": count} for token, score, count in ham)
    frame = pd.DataFrame(rows, columns=["token", "direction", "score", "training_occurrences"])
    save_table(frame, "e6_spammy_words")

    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, items, title, color in ((axes[0], spam, "Spam-indicating", "firebrick"),
                                    (axes[1], ham, "Ham-indicating", "steelblue")):
        plotting = list(reversed(items))
        ax.barh([item[0] for item in plotting], [item[1] for item in plotting], color=color)
        ax.set_title(title)
    fig.suptitle(f"E6: Training-only global token evidence (seed={RANDOM_SEED})")
    fig.tight_layout()
    save_figure(fig, "e6_spammy_words")
    plt.close(fig)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()

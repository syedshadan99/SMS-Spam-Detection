import pandas as pd

from spamdetect.config import FINAL_BUNDLE_PATH
from spamdetect.data.merge_local import load_tricky
from spamdetect.evaluation.results_io import load_final_config, save_table
from spamdetect.models.baselines import predict_df
from spamdetect.models.model_io import load_bundle


def main() -> None:
    config = load_final_config()
    bundle = load_bundle(FINAL_BUNDLE_PATH)
    if bundle.get("config") != config:
        raise ValueError("Final bundle and final_config.json do not describe the same model.")
    tricky = load_tricky()
    if not tricky["label"].eq("ham").all() or not tricky["source"].eq("tricky").all():
        raise ValueError("E7 accepts only ham records with source=tricky.")
    predictions, scores = predict_df(bundle, tricky)
    rows = pd.DataFrame({
        "id": tricky["id"].astype(str),
        "actual_label": "ham",
        "predicted_label": ["spam" if value == 1 else "ham" for value in predictions],
        "spam_score": scores,
    })
    false_positives = int((predictions == 1).sum())
    total = len(tricky)
    summary = pd.DataFrame([{
        "dataset": "synthetic tricky Run C",
        "total_tricky": total,
        "incorrectly_predicted_spam": false_positives,
        "false_positive_rate": false_positives / total if total else 0.0,
        "n_ham": total,
        "n_spam": 0,
        "precision": None,
        "recall": None,
        "f1": None,
    }])
    save_table(rows, "e7_tricky_messages")
    save_table(summary, "e7_summary")
    print(summary.to_string(index=False))
    print("E7 contains only ham records; precision and F1 are not meaningful.")


if __name__ == "__main__":
    main()

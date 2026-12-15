from pathlib import Path
import tempfile

import joblib
from spamdetect.config import FINAL_BUNDLE_PATH


def save_bundle(path, cleaner: str, vectorizer, model, model_type=None, config=None) -> None:
    if cleaner not in {"simple", "sms"}:
        raise ValueError(f"Unknown cleaner: {cleaner}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features = "tfidf" if vectorizer.__class__.__name__ == "TfidfVectorizer" else "bow"
    inferred_type = {
        "MultinomialNaiveBayes": "scratch_nb",
        "MultinomialNB": "sklearn_nb",
        "LogisticRegression": "logreg",
    }.get(model.__class__.__name__)
    bundle = {
        "cleaner": cleaner,
        "features": features,
        "vectorizer": vectorizer,
        "model": model,
        "model_type": model_type or inferred_type,
        "config": dict(config or {}),
    }
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=f"{out_path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
        joblib.dump(bundle, temporary_path)
        temporary_path.replace(out_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_bundle(path=FINAL_BUNDLE_PATH) -> dict:
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {in_path}. Run the approved validation experiments "
            "and freeze_final_model.py to create the final bundle."
        )
    bundle = joblib.load(in_path)
    if not isinstance(bundle, dict) or not {"cleaner", "vectorizer", "model"}.issubset(bundle.keys()):
        raise ValueError("Invalid model bundle format")
    bundle.setdefault("features", "tfidf" if bundle["vectorizer"].__class__.__name__ == "TfidfVectorizer" else "bow")
    bundle.setdefault("model_type", None)
    bundle.setdefault("config", {})
    return bundle

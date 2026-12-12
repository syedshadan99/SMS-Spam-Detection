from pathlib import Path

import joblib


def save_bundle(path, cleaner: str, vectorizer, model) -> None:
    if cleaner not in {"simple", "sms"}:
        raise ValueError(f"Unknown cleaner: {cleaner}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "cleaner": cleaner,
        "vectorizer": vectorizer,
        "model": model,
    }
    joblib.dump(bundle, out_path)


def load_bundle(path) -> dict:
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {in_path}")
    bundle = joblib.load(in_path)
    if not isinstance(bundle, dict) or not {"cleaner", "vectorizer", "model"}.issubset(bundle.keys()):
        raise ValueError("Invalid model bundle format")
    return bundle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from spamdetect.config import LABEL_TO_INT, RANDOM_SEED, THRESHOLD
from spamdetect.models.imbalance import oversample
from spamdetect.models.naive_bayes import MultinomialNaiveBayes
from spamdetect.text.vectorize import build_vectorizer, get_cleaner


def build_sklearn_nb(alpha: float = 1.0):
    return MultinomialNB(alpha=alpha)


def build_logreg(class_weight=None, C: float = 1.0):
    return LogisticRegression(
        class_weight=class_weight,
        C=C,
        max_iter=1000,
        random_state=RANDOM_SEED,
    )


def build_model(model_type: str, params: dict | None = None, class_weight=None):
    params = dict(params or {})
    if model_type == "scratch_nb":
        if class_weight is not None:
            raise ValueError("Class weighting is supported only by Logistic Regression.")
        return MultinomialNaiveBayes(alpha=float(params.get("alpha", 1.0)))
    if model_type == "sklearn_nb":
        if class_weight is not None:
            raise ValueError("Class weighting is supported only by Logistic Regression.")
        return build_sklearn_nb(alpha=float(params.get("alpha", 1.0)))
    if model_type == "logreg":
        return build_logreg(class_weight=class_weight, C=float(params.get("C", 1.0)))
    raise ValueError(f"Unknown model type: {model_type}")


def fit_pipeline(
    train_df,
    cleaner,
    features,
    model_type,
    params=None,
    imbalance="none",
    seed=RANDOM_SEED,
) -> dict:
    required = {"text", "label"}
    if not required.issubset(train_df.columns):
        raise ValueError("Training data must contain text and label columns.")
    if "source" in train_df.columns and not train_df["source"].isin({"uci", "synthetic"}).all():
        raise ValueError("Training data may contain only UCI and synthetic training sources.")
    if train_df.empty or train_df["text"].isna().any() or train_df["label"].isna().any():
        raise ValueError("Training data must be non-empty and have no missing text or labels.")
    labels = train_df["label"].astype(str).str.strip().str.lower()
    if not labels.isin(LABEL_TO_INT).all() or set(labels) != set(LABEL_TO_INT):
        raise ValueError("Training data must contain both ham and spam labels only.")
    if imbalance not in {"none", "class_weight", "oversample"}:
        raise ValueError(f"Unknown imbalance method: {imbalance}")
    if imbalance == "class_weight" and model_type != "logreg":
        raise ValueError("Class weighting is supported only by Logistic Regression.")

    get_cleaner(cleaner)
    vectorizer = build_vectorizer(features, cleaner)
    texts = train_df["text"].astype(str).tolist()
    X_train = vectorizer.fit_transform(texts)
    y_train = labels.map(LABEL_TO_INT).to_numpy(dtype=int)

    if imbalance == "oversample":
        X_fit, y_fit = oversample(X_train, y_train, seed)
        class_weight = None
    elif imbalance == "class_weight":
        class_weight = "balanced"
        X_fit, y_fit = X_train, y_train
    else:
        class_weight = None
        X_fit, y_fit = X_train, y_train

    model = build_model(model_type, params, class_weight=class_weight)
    model.fit(X_fit, y_fit)
    return {
        "cleaner": cleaner,
        "features": features,
        "vectorizer": vectorizer,
        "model": model,
        "model_type": model_type,
        "params": dict(params or {}),
    }


def predict_df(pipeline: dict, df) -> tuple[np.ndarray, np.ndarray]:
    required = {"text"}
    if not required.issubset(df.columns):
        raise ValueError("Prediction data must contain a text column.")
    if "vectorizer" not in pipeline or "model" not in pipeline:
        raise ValueError("Pipeline must contain a fitted vectorizer and model.")
    if df["text"].isna().any():
        raise ValueError("Prediction text must not contain missing values.")
    if df.empty:
        return np.asarray([], dtype=int), np.asarray([], dtype=float)
    matrix = pipeline["vectorizer"].transform(df["text"].astype(str).tolist())
    model = pipeline["model"]
    probabilities = np.asarray(model.predict_proba(matrix), dtype=float)
    classes = np.asarray(model.classes_)
    spam_positions = np.flatnonzero(classes == 1)
    if len(spam_positions) != 1:
        raise ValueError("Fitted model does not expose the spam class (1).")
    spam_scores = probabilities[:, int(spam_positions[0])]
    labels = (spam_scores >= THRESHOLD).astype(int)
    return labels, spam_scores

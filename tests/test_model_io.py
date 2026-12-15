import numpy as np
import pytest

from spamdetect.explain.token_evidence import explain_message
from spamdetect.models.baselines import build_logreg
from spamdetect.models.baselines import fit_pipeline, predict_df
from spamdetect.models.model_io import load_bundle, save_bundle
from spamdetect.models.naive_bayes import MultinomialNaiveBayes
from spamdetect.text.vectorize import build_vectorizer


def test_model_io_roundtrip_and_explanation(tmp_path) -> None:
    texts = [
        "meet me at the campus library today",
        "submit your assignment before five",
        "win free cash prize click http://example.com",
        "urgent claim free lottery prize call 03001234567",
    ]
    y = np.array([0, 0, 1, 1])

    vec = build_vectorizer("bow", "sms")
    X = vec.fit_transform(texts)
    model = MultinomialNaiveBayes(alpha=1.0).fit(X, y)

    bundle_path = tmp_path / "nb_bundle.joblib"
    save_bundle(bundle_path, "sms", vec, model)
    loaded = load_bundle(bundle_path)

    probe_texts = [
        "free cash prize",
        "campus assignment today",
        "unknownwordxyz",
    ]
    X_orig = vec.transform(probe_texts)
    X_loaded = loaded["vectorizer"].transform(probe_texts)

    assert np.array_equal(model.predict(X_orig), loaded["model"].predict(X_loaded))
    assert np.allclose(model.predict_proba(X_orig), loaded["model"].predict_proba(X_loaded))

    exp = explain_message(loaded, "campus free prize", top_k=10)
    X_single = loaded["vectorizer"].transform(["campus free prize"])
    expected_prob = float(loaded["model"].predict_proba(X_single)[0, 1])
    expected_label = "spam" if int(loaded["model"].predict(X_single)[0]) == 1 else "ham"
    assert exp["label"] == expected_label
    assert np.isclose(exp["spam_probability"], expected_prob)

    prior_diff = float(loaded["model"].class_log_prior_[1] - loaded["model"].class_log_prior_[0])
    log_odds = prior_diff + sum(w for _, w in exp["spam_words"]) - sum(w for _, w in exp["ham_words"])
    assert np.isclose(1.0 / (1.0 + np.exp(-log_odds)), exp["spam_probability"])


def test_model_io_logreg_bundle(tmp_path) -> None:
    texts = [
        "hello friend see you tomorrow",
        "class assignment due monday",
        "win free prize now",
        "urgent cash bonus claim now",
    ]
    y = np.array([0, 0, 1, 1])

    vec = build_vectorizer("tfidf", "simple")
    X = vec.fit_transform(texts)
    model = build_logreg().fit(X, y)

    bundle_path = tmp_path / "lr_bundle.joblib"
    save_bundle(bundle_path, "simple", vec, model)
    loaded = load_bundle(bundle_path)

    X_test = loaded["vectorizer"].transform(["free cash prize", "class tomorrow"])
    assert np.array_equal(model.predict(vec.transform(["free cash prize", "class tomorrow"])), loaded["model"].predict(X_test))

    exp = explain_message(loaded, "free cash prize", top_k=5)
    assert np.isclose(exp["spam_probability"], float(loaded["model"].predict_proba(loaded["vectorizer"].transform(["free cash prize"]))[0, 1]))


def test_shared_pipeline_all_model_types_and_vectorizers() -> None:
    import pandas as pd

    train = pd.DataFrame(
        {
            "text": ["ordinary class notice", "meeting tomorrow", "claim a reward", "urgent reward offer"],
            "label": ["ham", "ham", "spam", "spam"],
            "source": ["uci"] * 4,
        }
    )
    probe = pd.DataFrame({"text": ["class tomorrow", "reward offer"]})
    for cleaner in ("simple", "sms"):
        for features in ("bow", "tfidf"):
            for model_type in ("scratch_nb", "sklearn_nb", "logreg"):
                pipeline = fit_pipeline(train, cleaner, features, model_type)
                labels, scores = predict_df(pipeline, probe)
                assert labels.shape == (2,)
                assert scores.shape == (2,)
                assert np.all((scores >= 0) & (scores <= 1))
                assert pipeline["vectorizer"].analyzer.__module__ in {
                    "spamdetect.text.simple_cleaner", "spamdetect.text.sms_cleaner"
                }


def test_missing_bundle_has_actionable_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="freeze_final_model.py"):
        load_bundle(tmp_path / "missing.joblib")

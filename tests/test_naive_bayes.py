import numpy as np
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB

from spamdetect.models.naive_bayes import MultinomialNaiveBayes


def test_hand_calculated_example_and_laplace_smoothing() -> None:
    X = np.array(
        [
            [2, 1, 0],
            [1, 1, 0],
            [0, 1, 2],
            [0, 0, 3],
        ],
        dtype=float,
    )
    y = np.array([0, 0, 1, 1])

    model = MultinomialNaiveBayes(alpha=1.0).fit(X, y)

    assert np.allclose(model.class_log_prior_, np.log([0.5, 0.5]))
    assert np.allclose(model.feature_log_prob_[0], np.log([4 / 8, 3 / 8, 1 / 8]))
    assert np.allclose(model.feature_log_prob_[1], np.log([1 / 9, 2 / 9, 6 / 9]))


def test_matches_sklearn_probabilities_and_predictions() -> None:
    X_train = sparse.csr_matrix(
        [
            [3, 1, 0, 0],
            [2, 2, 1, 0],
            [1, 0, 0, 0],
            [0, 1, 2, 3],
            [0, 0, 3, 2],
        ],
        dtype=float,
    )
    y_train = np.array([0, 0, 0, 1, 1])

    scratch = MultinomialNaiveBayes(alpha=1.0).fit(X_train, y_train)
    sk = MultinomialNB(alpha=1.0).fit(X_train, y_train)

    X_test = sparse.csr_matrix(
        [
            [2, 0, 0, 0],
            [0, 0, 2, 1],
            [0, 0, 0, 0],
        ],
        dtype=float,
    )

    assert np.array_equal(scratch.predict(X_test), sk.predict(X_test))
    probs = scratch.predict_proba(X_test)
    assert np.allclose(probs, sk.predict_proba(X_test))
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_empty_message_uses_prior_only() -> None:
    X_train = np.array(
        [
            [2, 0],
            [1, 0],
            [3, 0],
            [0, 2],
        ],
        dtype=float,
    )
    y_train = np.array([0, 0, 0, 1])

    model = MultinomialNaiveBayes(alpha=1.0).fit(X_train, y_train)
    probs = model.predict_proba(np.array([[0, 0]], dtype=float))
    assert np.allclose(probs[0], [0.75, 0.25])
    assert int(model.predict(np.array([[0, 0]], dtype=float))[0]) == 0


def test_unseen_words_and_negative_rejection() -> None:
    X_train = np.array([[1, 0], [0, 1]], dtype=float)
    y_train = np.array([0, 1])
    model = MultinomialNaiveBayes(alpha=1.0).fit(X_train, y_train)

    probs = model.predict_proba(np.array([[0, 0]], dtype=float))
    assert np.allclose(probs[0], [0.5, 0.5])

    try:
        model.predict(np.array([[-1, 0]], dtype=float))
        raise AssertionError("Expected ValueError on negative input")
    except ValueError:
        pass

import math

import numpy as np
from numpy import ndarray
from scipy import sparse


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0) -> None:
        if not math.isfinite(float(alpha)) or alpha <= 0:
            raise ValueError("alpha must be greater than 0")
        self.alpha = float(alpha)
        self.classes_ = np.array([0, 1], dtype=int)
        self.class_log_prior_ = np.zeros(2, dtype=float)
        self.feature_log_prob_ = np.empty((2, 0), dtype=float)
        self.n_features_in_ = 0

    def _validate_X(self, X):
        if sparse.issparse(X):
            if X.ndim != 2:
                raise ValueError("X must be 2-dimensional")
            if X.nnz > 0 and (np.any(~np.isfinite(X.data)) or np.any(X.data < 0)):
                raise ValueError("X must contain finite non-negative values")
            return X
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError("X must contain finite non-negative values")
        return arr

    def fit(self, X, y) -> "MultinomialNaiveBayes":
        X_checked = self._validate_X(X)
        y_raw = np.asarray(y)
        if y_raw.ndim != 1 or not np.isin(y_raw, [0, 1]).all():
            raise ValueError("y must contain only 0 (ham) and 1 (spam)")
        y_arr = y_raw.astype(int)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_checked.shape[0]:
            raise ValueError("y must be 1D with the same number of rows as X")

        n_samples, n_features = X_checked.shape
        if n_samples == 0:
            raise ValueError("X must not be empty")
        if n_features == 0:
            raise ValueError("X must contain at least one feature")

        self.n_features_in_ = n_features
        self.class_log_prior_ = np.zeros(2, dtype=float)
        self.feature_log_prob_ = np.zeros((2, n_features), dtype=float)

        for idx, cls in enumerate(self.classes_):
            mask = y_arr == cls
            cls_count = int(np.sum(mask))
            if cls_count == 0:
                raise ValueError(f"Missing class {cls} in training labels")
            self.class_log_prior_[idx] = np.log(cls_count / n_samples)
            word_counts = np.asarray(X_checked[mask].sum(axis=0), dtype=float).ravel()
            total_words = float(np.sum(word_counts))
            numerator = word_counts + self.alpha
            denominator = total_words + self.alpha * n_features
            self.feature_log_prob_[idx] = np.log(numerator) - np.log(denominator)

        return self

    def _joint_log_likelihood(self, X) -> ndarray:
        if self.feature_log_prob_.shape[1] == 0:
            raise ValueError("Model must be fitted before calling predict")
        X_checked = self._validate_X(X)
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than training data")
        scores = X_checked @ self.feature_log_prob_.T
        return np.asarray(scores, dtype=float) + self.class_log_prior_

    def predict_proba(self, X) -> ndarray:
        jll = self._joint_log_likelihood(X)
        max_jll = np.max(jll, axis=1, keepdims=True)
        exp_jll = np.exp(jll - max_jll)
        probs = exp_jll / np.sum(exp_jll, axis=1, keepdims=True)
        return probs

    def predict(self, X) -> ndarray:
        jll = self._joint_log_likelihood(X)
        best_idx = np.argmax(jll, axis=1)
        return self.classes_[best_idx]

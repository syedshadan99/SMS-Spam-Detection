from numpy import ndarray


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0) -> None:
        raise NotImplementedError

    def fit(self, X, y) -> "MultinomialNaiveBayes":
        raise NotImplementedError

    def predict(self, X) -> ndarray:
        raise NotImplementedError

    def predict_proba(self, X) -> ndarray:
        raise NotImplementedError

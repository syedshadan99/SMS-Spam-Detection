from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from spamdetect.config import RANDOM_SEED


def build_sklearn_nb(alpha: float = 1.0):
    return MultinomialNB(alpha=alpha)


def build_logreg(class_weight=None):
    return LogisticRegression(
        class_weight=class_weight,
        max_iter=1000,
        random_state=RANDOM_SEED,
    )

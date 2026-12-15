from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from spamdetect.text.simple_cleaner import clean_simple
from spamdetect.text.sms_cleaner import clean_sms


def get_cleaner(name: str):
    if name == "simple":
        return clean_simple
    if name == "sms":
        return clean_sms
    raise ValueError(f"Unknown cleaner: {name}")


def build_vectorizer(kind: str, cleaner: str):
    analyzer = get_cleaner(cleaner)

    if kind == "bow":
        return CountVectorizer(analyzer=analyzer, min_df=1, lowercase=False)
    if kind == "tfidf":
        return TfidfVectorizer(analyzer=analyzer, min_df=1, lowercase=False)
    raise ValueError(f"Unknown vectorizer kind: {kind}")

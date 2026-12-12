from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from spamdetect.text.simple_cleaner import clean_simple
from spamdetect.text.sms_cleaner import clean_sms


def build_vectorizer(kind: str, cleaner: str):
    if cleaner == "simple":
        analyzer = clean_simple
    elif cleaner == "sms":
        analyzer = clean_sms
    else:
        raise ValueError(f"Unknown cleaner: {cleaner}")

    if kind == "bow":
        return CountVectorizer(analyzer=analyzer, min_df=1, lowercase=False)
    if kind == "tfidf":
        return TfidfVectorizer(analyzer=analyzer, min_df=1, lowercase=False)
    raise ValueError(f"Unknown vectorizer kind: {kind}")

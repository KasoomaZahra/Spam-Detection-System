"""Feature extraction: TF-IDF and Count vectorizers."""
from typing import Literal

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def build_vectorizer(
    method: Literal["tfidf", "count"] = "tfidf",
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
):
    """Create a sklearn text vectorizer."""
    common = dict(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.95,
    )
    if method == "count":
        return CountVectorizer(**common)
    return TfidfVectorizer(**common, sublinear_tf=True)

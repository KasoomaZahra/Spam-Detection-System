"""Text preprocessing pipeline for spam detection."""
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def _ensure_nltk_data() -> None:
    """Download required NLTK resources if missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


class TextPreprocessor:
    """
    Reusable preprocessing: lowercase, clean, tokenize,
    stopword removal, lemmatization.
    """

    def __init__(self, language: str = "english"):
        _ensure_nltk_data()
        self._stopwords = set(stopwords.words(language))
        self._lemmatizer = WordNetLemmatizer()

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"\d+", "", text)
        text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess(self, text: str) -> str:
        """Transform raw message into space-separated lemmatized tokens."""
        cleaned = self._clean_text(str(text))
        tokens = word_tokenize(cleaned)
        tokens = [
            self._lemmatizer.lemmatize(t)
            for t in tokens
            if t not in self._stopwords and len(t) > 1
        ]
        return " ".join(tokens)

    def transform_batch(self, texts: list[str]) -> list[str]:
        return [self.preprocess(t) for t in texts]

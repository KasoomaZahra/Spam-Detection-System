"""Inference: predict_message and artifact loading."""
from pathlib import Path

import joblib
import numpy as np

import config
from src.preprocessing import TextPreprocessor


class SpamPredictor:
    """Load saved artifacts and run end-to-end prediction."""

    def __init__(
        self,
        model_path: Path | None = None,
        vectorizer_path: Path | None = None,
        preprocessor_path: Path | None = None,
    ):
        model_path = model_path or config.BEST_MODEL_PATH
        vectorizer_path = vectorizer_path or config.VECTORIZER_PATH
        preprocessor_path = preprocessor_path or config.PREPROCESSOR_PATH

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run train.py first."
            )

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.preprocessor = joblib.load(preprocessor_path)

    def predict(self, text: str) -> dict:
        """
        Classify a raw message.

        Returns:
            label: "Spam" or "Not Spam"
            confidence: probability of predicted class
            raw_label: spam/ham
        """
        processed = self.preprocessor.preprocess(text)
        features = self.vectorizer.transform([processed])

        raw = self.model.predict(features)[0]

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(features)[0]
            classes = list(self.model.classes_)
            idx = classes.index(raw)
            confidence = float(proba[idx])
        elif hasattr(self.model, "decision_function"):
            scores = self.model.decision_function(features)[0]
            confidence = float(1 / (1 + np.exp(-scores)))
            if raw == config.LABEL_HAM:
                confidence = 1 - confidence
        else:
            confidence = 1.0

        display = (
            config.DISPLAY_SPAM if raw == config.LABEL_SPAM else config.DISPLAY_HAM
        )
        return {
            "label": display,
            "raw_label": raw,
            "confidence": round(confidence, 4),
            "processed_text": processed,
        }


def predict_message(text: str) -> dict:
    """
    Reusable function: raw text -> Spam/Not Spam + confidence.

    Example:
        >>> predict_message("WIN a free prize now!")
        {'label': 'Spam', 'confidence': 0.92, ...}
    """
    predictor = SpamPredictor()
    return predictor.predict(text)

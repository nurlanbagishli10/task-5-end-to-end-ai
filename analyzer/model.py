"""Loads the saved sentiment model, predicts, and explains predictions word by word."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import sklearn

from analyzer.text import Span, tokenize, word_spans

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

# Below this share of known words the text is probably not English, or not a review. The model
# would then fall back on "most reviews are positive", so the answer is reported as unclear.
MIN_KNOWN_WORDS = 0.5


class ModelLoadError(RuntimeError):
    """The saved model cannot be used safely in this environment."""


class Prediction(NamedTuple):
    label: str  # negative, mixed, positive or unclear
    probabilities: dict[str, float]
    known_words: float


class WordWeight(NamedTuple):
    span: Span
    weight: float  # above zero pushes towards positive, below zero towards negative


class SentimentModel:
    def __init__(self, folder: Path = ARTIFACTS):
        info_file, model_file = folder / "model_info.json", folder / "sentiment.joblib"
        if not info_file.exists() or not model_file.exists():
            raise ModelLoadError(f"No model in {folder}. Create it with: python -m training.train")
        self.info = json.loads(info_file.read_text(encoding="utf-8"))

        # Checked before unpickling: a pickle from another scikit-learn version may load and then
        # quietly predict something else.
        if self.info["sklearn_version"] != sklearn.__version__:
            raise ModelLoadError(
                f"The model was trained with scikit-learn {self.info['sklearn_version']}, but "
                f"{sklearn.__version__} is installed. Install the version pinned in "
                "requirements.txt, or retrain with: python -m training.train"
            )
        if hashlib.sha256(model_file.read_bytes()).hexdigest() != self.info["sha256"]:
            raise ModelLoadError(f"{model_file.name} does not match the checksum in {info_file.name}.")

        self.labels: list[str] = self.info["labels"]
        self._weights = np.array(self.info["decision_weights"])
        pipeline = joblib.load(model_file)
        self._pipeline = pipeline
        self._features = pipeline.named_steps["features"]
        classifier = pipeline.named_steps["classifier"]
        classes = list(classifier.classes_)
        self._column_order = [classes.index(label) for label in self.labels]
        self._push = (
            classifier.coef_[classes.index("positive")] - classifier.coef_[classes.index("negative")]
        )

    def probabilities(self, texts: list[str]) -> np.ndarray:
        """One row per text, columns in the order of `self.labels`."""
        if not texts:
            return np.empty((0, len(self.labels)))
        return self._pipeline.predict_proba(texts)[:, self._column_order]

    def known_word_share(self, text: str) -> float:
        words = tokenize(text)
        vocabulary = self._features.vocabulary_
        return sum(word in vocabulary for word in words) / len(words) if words else 0.0

    def predict(self, texts: list[str]) -> list[Prediction]:
        rows = self.probabilities(texts)
        best = (rows * self._weights).argmax(axis=1)
        predictions = []
        for text, row, index in zip(texts, rows, best):
            known = self.known_word_share(text)
            label = self.labels[index] if known >= MIN_KNOWN_WORDS else "unclear"
            values = {name: float(p) for name, p in zip(self.labels, row)}
            predictions.append(Prediction(label, values, known))
        return predictions

    def explain(self, text: str) -> list[WordWeight]:
        """How much each word moved the score from negative (below zero) to positive (above zero).

        The model is linear: its score is a sum of (TF-IDF value x coefficient) over words and word
        pairs. A pair's share is split evenly between its words, so the weights returned here add up
        exactly to the text's score apart from the constant term (tests/test_model.py checks it).
        """
        spans = word_spans(text)
        words = [span.text for span in spans]
        values = self._features.transform([text])
        vocabulary = self._features.vocabulary_
        max_n = self._features.ngram_range[1]

        occurrences = [
            (vocabulary[term], start, n)
            for n in range(1, max_n + 1)
            for start in range(len(words) - n + 1)
            if (term := " ".join(words[start : start + n])) in vocabulary
        ]
        times_seen = Counter(feature for feature, _, _ in occurrences)
        weights = np.zeros(len(words))
        for feature, start, n in occurrences:
            total = values[0, feature] * self._push[feature]
            weights[start : start + n] += total / times_seen[feature] / n
        return [WordWeight(span, float(weight)) for span, weight in zip(spans, weights)]

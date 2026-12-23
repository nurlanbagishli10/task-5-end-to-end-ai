"""Compares aspect mentions with the hand-labelled sentences in data/aspect_labels_*.csv.

`python -m training.aspect_scoring` compares values of COMPLAINT_BELOW on the development labels
and on training reviews. `training.evaluate` scores the chosen value on the test labels.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analyzer import service
from analyzer.aspects import ASPECTS
from analyzer.model import SentimentModel
from analyzer.service import analyze
from training.data import ROOT, SEED, load_reviews, split_by_product


def load_labels(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def score_aspects(model: SentimentModel, labels: pd.DataFrame) -> dict:
    results = analyze(model, list(labels["sentence"]))
    true, predicted = [], []
    for (_, row), result in zip(labels.iterrows(), results):
        opinions = {a: o for o in ("neutral", "praise", "complaint") for a in result.aspects_with(o)}
        for aspect in ASPECTS:
            true.append(row[aspect])
            predicted.append(opinions.get(aspect, ""))
    true, predicted = np.array(true), np.array(predicted)
    both = (true != "") & (predicted != "")
    return {
        "sentences": len(labels),
        "aspect_found": precision_recall(true != "", predicted != ""),
        "complaint_found": precision_recall(true == "complaint", predicted == "complaint"),
        "opinion_accuracy_when_aspect_found": round(float((true == predicted)[both].mean()), 3),
    }


def precision_recall(true: np.ndarray, predicted: np.ndarray) -> dict:
    hits = int((true & predicted).sum())
    return {
        "precision": round(hits / max(int(predicted.sum()), 1), 3),
        "recall": round(hits / max(int(true.sum()), 1), 3),
        "labelled": int(true.sum()),
        "predicted": int(predicted.sum()),
    }


def main() -> None:
    model = SentimentModel()
    labels = load_labels(ROOT / "data" / "aspect_labels_dev.csv")
    train, _ = split_by_product(load_reviews())
    five_star = list(train.loc[train["rating"] == 5, "text"].sample(1000, random_state=SEED))
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7):
        service.COMPLAINT_BELOW = threshold
        scores = score_aspects(model, labels)
        blamed = np.mean([bool(r.aspects_with("complaint")) for r in analyze(model, five_star)])
        print(
            f"{threshold}: opinion accuracy {scores['opinion_accuracy_when_aspect_found']}, "
            f"complaints {scores['complaint_found']}, 5-star reviews with a complaint {blamed:.0%}"
        )


if __name__ == "__main__":
    main()

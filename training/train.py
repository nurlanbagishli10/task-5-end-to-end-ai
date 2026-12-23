"""Compare candidate models by cross-validation, then fit and save the chosen one.

Run from the project root:  python -m training.train
The test split is not touched here; `training.evaluate` uses it.
"""

import hashlib
import json
import platform
from dataclasses import dataclass
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from analyzer.text import tokenize
from training.data import LABELS, ROOT, SEED, load_reviews, split_by_product

MODEL_VERSION = "1.0.0"
N_FOLDS = 5
WEIGHT_GRID = np.round(np.arange(1.0, 5.01, 0.25), 2)


def word_features(max_n: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,  # tokenize() already lower-cases
        ngram_range=(1, max_n),
        min_df=3,
        sublinear_tf=True,
    )


def word_and_char_features() -> FeatureUnion:
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, sublinear_tf=True)
    return FeatureUnion([("words", word_features(2)), ("chars", chars)])


def logistic(alpha: float) -> LogisticRegression:
    # newton-cg converges in a few steps here, while lbfgs stops early on this very sparse matrix.
    return LogisticRegression(alpha=alpha, solver="newton-cg", tol=1e-3, max_iter=200)


@dataclass(frozen=True)
class Candidate:
    name: str
    build: Callable[[], Pipeline]
    # Titles are added to the training folds as extra short examples with the review's own label.
    with_titles: bool = True
    # Whether the classifier gives probabilities that the decision weights can be applied to.
    weighted: bool = True


def pipeline(features, classifier) -> Pipeline:
    return Pipeline([("features", features), ("classifier", classifier)])


# alpha is the strength of regularisation; a higher value means smaller, more cautious weights.
CANDIDATES = [
    Candidate(
        "majority baseline",
        lambda: pipeline(word_features(1), DummyClassifier(strategy="prior")),
        weighted=False,
    ),
    Candidate("complement NB, words 1-2", lambda: pipeline(word_features(2), ComplementNB(alpha=0.3))),
    Candidate(
        "linear SVM, words 1-2",
        lambda: pipeline(word_features(2), LinearSVC(C=0.1, class_weight="balanced", random_state=SEED)),
        weighted=False,
    ),
    Candidate("logistic, words 1, alpha 1", lambda: pipeline(word_features(1), logistic(1.0))),
    Candidate(
        "logistic, words 1-2, alpha 1, no titles",
        lambda: pipeline(word_features(2), logistic(1.0)),
        with_titles=False,
    ),
    Candidate("logistic, words 1-2, alpha 3", lambda: pipeline(word_features(2), logistic(3.0))),
    Candidate("logistic, words 1-2, alpha 1", lambda: pipeline(word_features(2), logistic(1.0))),
    Candidate("logistic, words 1-2, alpha 0.3", lambda: pipeline(word_features(2), logistic(0.3))),
    Candidate("logistic, words 1-3, alpha 1", lambda: pipeline(word_features(3), logistic(1.0))),
    Candidate(
        "logistic, words 1-2 + chars 3-5, alpha 1", lambda: pipeline(word_and_char_features(), logistic(1.0))
    ),
]


def training_examples(df: pd.DataFrame, with_titles: bool) -> tuple[list[str], list[str]]:
    texts, labels = list(df["text"]), list(df["label"])
    if with_titles:
        titled = df[df["title"] != ""]
        texts += list(titled["title"])
        labels += list(titled["label"])
    return texts, labels


def tune_weights(probabilities: np.ndarray, y: np.ndarray) -> list[float]:
    """Class weights for the decision `argmax(probability * weight)`, chosen for macro-F1.

    Most reviews are positive, so plain argmax hardly ever answers "mixed". Weighting the decision
    fixes that and leaves the probabilities themselves honest, which `class_weight="balanced"`
    would not do.
    """
    # Integer codes: f1_score is many times slower on strings and runs once per grid point.
    codes = np.array([LABELS.index(label) for label in y])
    best_score, best = -1.0, [1.0, 1.0, 1.0]
    for negative in WEIGHT_GRID:
        for mixed in WEIGHT_GRID:
            weights = [float(negative), float(mixed), 1.0]
            decision = (probabilities * np.array(weights)).argmax(axis=1)
            score = f1_score(codes, decision, average="macro")
            if score > best_score:
                best_score, best = score, weights
    return best


def decide(probabilities: np.ndarray, weights: list[float]) -> np.ndarray:
    return np.array(LABELS)[(probabilities * np.array(weights)).argmax(axis=1)]


def scores_in_label_order(model: Pipeline, texts) -> np.ndarray:
    raw = model.predict_proba(texts) if hasattr(model, "predict_proba") else model.decision_function(texts)
    order = [list(model.classes_).index(label) for label in LABELS]
    return raw[:, order]


def cross_validate(candidate: Candidate, train: pd.DataFrame, folds) -> tuple[dict, np.ndarray]:
    """Fold scores, plus the out-of-fold probabilities for every training review."""
    y = train["label"].to_numpy()
    out_of_fold = np.zeros((len(train), len(LABELS)))
    title_scores = np.full((len(train), len(LABELS)), np.nan)
    feature_counts = []
    for fit_idx, val_idx in folds:
        model = candidate.build()
        model.fit(*training_examples(train.iloc[fit_idx], candidate.with_titles))
        feature_counts.append(len(model.named_steps["features"].get_feature_names_out()))
        out_of_fold[val_idx] = scores_in_label_order(model, train["text"].iloc[val_idx])
        titled = val_idx[(train["title"].iloc[val_idx] != "").to_numpy()]
        title_scores[titled] = scores_in_label_order(model, train["title"].iloc[titled])

    review_f1, title_f1, pr_auc = [], [], []
    for fit_idx, val_idx in folds:
        # The weights for a fold come from the other folds, so no fold picks its own.
        weights = tune_weights(out_of_fold[fit_idx], y[fit_idx]) if candidate.weighted else [1, 1, 1]
        # The SVM's signed scores are never weighted, so argmax is its normal decision.
        review_f1.append(f1_score(y[val_idx], decide(out_of_fold[val_idx], weights), average="macro"))
        titled = val_idx[~np.isnan(title_scores[val_idx, 0])]
        title_f1.append(f1_score(y[titled], decide(title_scores[titled], weights), average="macro"))
        pr_auc.append(average_precision_score(y[val_idx] == "negative", out_of_fold[val_idx, 0]))

    # The service scores whole reviews and, for the aspects, single clauses. Titles are the only short
    # texts with a rating, so they stand in for clauses and count for half of the selection score.
    score = (np.array(review_f1) + np.array(title_f1)) / 2
    result = {
        "candidate": candidate.name,
        "features": round(float(np.mean(feature_counts))),
        "macro_f1_reviews": round(float(np.mean(review_f1)), 4),
        "macro_f1_titles": round(float(np.mean(title_f1)), 4),
        "score": round(float(np.mean(score)), 4),
        "score_std_error": round(float(np.std(score, ddof=1) / np.sqrt(len(folds))), 4),
        "pr_auc_negative": round(float(np.mean(pr_auc)), 4),
    }
    return result, out_of_fold


def choose(results: list[dict]) -> str:
    """Among the candidates within one standard error of the best, the one with fewest features."""
    best = max(results, key=lambda r: r["score"])
    close = [r for r in results if r["score"] >= best["score"] - best["score_std_error"]]
    return min(close, key=lambda r: (r["features"], -r["score"]))["candidate"]


def main() -> None:
    train, test = split_by_product(load_reviews())
    print(f"{len(train)} training reviews; {len(test)} test reviews stay untouched")
    splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(train["text"], train["label"], groups=train["product"]))

    results, probabilities = [], {}
    for candidate in CANDIDATES:
        result, probabilities[candidate.name] = cross_validate(candidate, train, folds)
        results.append(result)
        print(result, flush=True)

    chosen_name = choose(results)
    chosen = next(c for c in CANDIDATES if c.name == chosen_name)
    print("chosen:", chosen_name)

    model = chosen.build().fit(*training_examples(train, chosen.with_titles))
    weights = tune_weights(probabilities[chosen_name], train["label"].to_numpy())

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    model_file = artifacts / "sentiment.joblib"
    joblib.dump(model, model_file, compress=6)
    info = {
        "version": MODEL_VERSION,
        "model": chosen_name,
        "labels": LABELS,
        "decision_weights": weights,
        "features": len(model.named_steps["features"].get_feature_names_out()),
        "training_reviews": len(train),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
    }
    (artifacts / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (ROOT / "reports").mkdir(exist_ok=True)
    report = {"folds": N_FOLDS, "grouped_by": "Clothing ID", "chosen": chosen_name, "results": results}
    (ROOT / "reports" / "cross_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

"""Score the saved model and write reports/*.json and the figures.

Run from the project root after training:  python -m training.evaluate
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score,
    precision_recall_curve,
)

from analyzer.model import SentimentModel
from training.aspect_scoring import load_labels, score_aspects
from training.data import LABELS, ROOT, SEED, load_reviews, split_by_product
from training.train import (
    CANDIDATES, decide, scores_in_label_order, training_examples,
)

REPORTS = ROOT / "reports"
BLUE, RED, INK, MUTED, GRID = "#257de0", "#dc3c3d", "#191919", "#666666", "#e4e4e4"


def save_json(name: str, data: dict) -> None:
    (REPORTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def bootstrap_interval(y: np.ndarray, predicted: np.ndarray, products: np.ndarray) -> list[float]:
    """95% interval for macro-F1. Whole products are resampled, as their reviews are related."""
    rng = np.random.default_rng(SEED)
    rows_of = [np.flatnonzero(products == p) for p in np.unique(products)]
    scores = []
    for _ in range(500):
        picked = rng.integers(0, len(rows_of), len(rows_of))
        rows = np.concatenate([rows_of[i] for i in picked])
        scores.append(f1_score(y[rows], predicted[rows], average="macro"))
    return [round(float(v), 3) for v in np.percentile(scores, [2.5, 97.5])]


def calibration_bins(p: np.ndarray, truth: np.ndarray, bins: int = 10) -> tuple[list[dict], float]:
    """Mean predicted against observed share per tenth of the scale, and the expected gap (ECE)."""
    index = np.minimum((p * bins).astype(int), bins - 1)
    table = [
        {
            "reviews": int((index == b).sum()),
            "mean_predicted": round(float(p[index == b].mean()), 3),
            "observed": round(float(truth[index == b].mean()), 3),
        }
        for b in range(bins)
        if (index == b).any()
    ]
    gap = sum(r["reviews"] * abs(r["mean_predicted"] - r["observed"]) for r in table) / len(p)
    return table, round(float(gap), 4)


def evaluate_test_set(model: SentimentModel, test: pd.DataFrame) -> tuple[dict, np.ndarray]:
    y = test["label"].to_numpy()
    probabilities = model.probabilities(list(test["text"]))
    predictions = model.predict(list(test["text"]))
    # Every test review counts, so the few "unclear" ones are scored by the label behind the flag.
    predicted = decide(probabilities, model.info["decision_weights"])
    is_negative = y == "negative"
    report = classification_report(y, predicted, labels=LABELS, output_dict=True, zero_division=0)
    bins, gap = calibration_bins(probabilities[:, 0], is_negative)
    by_urgency = np.argsort(-probabilities[:, 0])[:100]
    always_positive = np.full(len(y), "positive")

    metrics = {
        "test_reviews": len(test),
        "test_products": int(test["product"].nunique()),
        "model": {
            "accuracy": round(accuracy_score(y, predicted), 3),
            "macro_f1": round(f1_score(y, predicted, average="macro"), 3),
            "macro_f1_95_interval": bootstrap_interval(y, predicted, test["product"].to_numpy()),
            "per_class": {
                label: {k: round(float(report[label][k]), 3) for k in ("precision", "recall", "f1-score")}
                | {"reviews": int(report[label]["support"])}
                for label in LABELS
            },
            "pr_auc_negative": round(average_precision_score(is_negative, probabilities[:, 0]), 3),
        },
        "majority_baseline": {
            "accuracy": round(accuracy_score(y, always_positive), 3),
            "macro_f1": round(f1_score(y, always_positive, average="macro"), 3),
            "pr_auc_negative": round(float(is_negative.mean()), 3),
        },
        "confusion_matrix": {
            "rows_true_columns_predicted": LABELS,
            "counts": confusion_matrix(y, predicted, labels=LABELS).tolist(),
        },
        "calibration_negative": {"expected_calibration_error": gap, "bins": bins},
        "most_urgent_100": {
            "rated_1_or_2": int((test["rating"].to_numpy()[by_urgency] <= 2).sum()),
            "rated_1_to_3": int((test["rating"].to_numpy()[by_urgency] <= 3).sum()),
        },
        "flagged_unclear": sum(p.label == "unclear" for p in predictions),
    }
    return metrics, probabilities


def evaluate_challenge_set(model: SentimentModel) -> dict:
    cases = pd.read_csv(ROOT / "data" / "challenge_set.csv")
    predictions = model.predict(list(cases["text"]))
    cases["predicted"] = [p.label for p in predictions]
    cases["p_negative"] = [round(p.probabilities["negative"], 3) for p in predictions]
    cases["correct"] = cases["expected"] == cases["predicted"]
    by_category = {
        name: {
            "cases": len(group),
            "correct": int(group["correct"].sum()),
            "unclear": int((group["predicted"] == "unclear").sum()),
        }
        for name, group in cases.groupby("category", sort=False)
    }
    return {
        "cases": len(cases),
        "correct": int(cases["correct"].sum()),
        "by_category": by_category,
        "all": cases.to_dict("records"),
    }


def evaluate_unseen_departments(model: SentimentModel, reviews: pd.DataFrame) -> list[dict]:
    """Retrain without one department, then test on it: how well does the model travel?

    The comparison score is the chosen setup trained on the normal split, on the same department.
    """
    candidate = next(c for c in CANDIDATES if c.name == model.info["model"])
    train, test = split_by_product(reviews)
    weights = model.info["decision_weights"]
    rows = []
    for department in ["Tops", "Dresses", "Bottoms", "Intimate", "Jackets"]:
        target = test[test["department"] == department]
        others = train[train["department"] != department]
        other_model = candidate.build().fit(*training_examples(others, candidate.with_titles))
        y = target["label"].to_numpy()
        without = decide(scores_in_label_order(other_model, target["text"]), weights)
        usual = decide(model.probabilities(list(target["text"])), weights)
        rows.append(
            {
                "department": department,
                "test_reviews": len(target),
                "macro_f1_trained_without_it": round(f1_score(y, without, average="macro"), 3),
                "macro_f1_trained_with_it": round(f1_score(y, usual, average="macro"), 3),
            }
        )
        print(rows[-1], flush=True)
    return rows


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_confusion(metrics: dict) -> None:
    counts = np.array(metrics["confusion_matrix"]["counts"])
    shares = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout="constrained")
    ax.imshow(shares, cmap=LinearSegmentedColormap.from_list("blue", ["#f3f8fe", BLUE, "#0e3d7e"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{shares[i, j]:.0%}\n{counts[i, j]:,} reviews", ha="center", va="center",
                color="white" if shares[i, j] > 0.45 else INK,
            )
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("True (from the star rating)", color=MUTED)
    ax.set_title("Where the test reviews end up", loc="left", color=INK)
    style(ax)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(0.5, 2), minor=True)
    ax.set_yticks(np.arange(0.5, 2), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_negative_quality(metrics: dict, probabilities: np.ndarray, test: pd.DataFrame) -> None:
    is_negative = (test["label"] == "negative").to_numpy()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")

    precision, recall, _ = precision_recall_curve(is_negative, probabilities[:, 0])
    base = metrics["majority_baseline"]["pr_auc_negative"]
    left.plot(recall, precision, color=BLUE, linewidth=2)
    left.axhline(base, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    left.text(0.01, base + 0.02, f"picking at random: {base:.3f}", color=MUTED)
    left.set_title(
        f"Finding negative reviews (PR-AUC {metrics['model']['pr_auc_negative']:.2f})", loc="left", color=INK
    )
    left.set_xlabel("Recall: share of negative reviews found", color=MUTED)
    left.set_ylabel("Precision: share of found that are negative", color=MUTED)

    bins = metrics["calibration_negative"]["bins"]
    right.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    right.text(0.70, 0.60, "perfect", color=MUTED)
    right.plot(
        [b["mean_predicted"] for b in bins], [b["observed"] for b in bins], color=BLUE, linewidth=2,
        marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5,
    )
    right.set_title("Can the probability be trusted?", loc="left", color=INK)
    right.set_xlabel("Predicted probability of negative", color=MUTED)
    right.set_ylabel("Share that really is negative", color=MUTED)
    for ax in (left, right):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID, linewidth=1)
        style(ax)
    fig.savefig(REPORTS / "negative_reviews.png", dpi=150)
    plt.close(fig)


def main() -> None:
    model = SentimentModel()
    reviews = load_reviews()
    _, test = split_by_product(reviews)

    metrics, probabilities = evaluate_test_set(model, test)
    save_json("test_metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "calibration_negative"}, indent=2))
    plot_confusion(metrics)
    plot_negative_quality(metrics, probabilities, test)

    challenge = evaluate_challenge_set(model)
    save_json("challenge_set.json", challenge)
    print(json.dumps(challenge["by_category"], indent=2))

    labels = load_labels(ROOT / "data" / "aspect_labels_test.csv")
    aspects = {pool: score_aspects(model, group) for pool, group in labels.groupby("pool")}
    save_json("aspects.json", aspects)
    print(json.dumps(aspects, indent=2))

    save_json("unseen_departments.json", {"departments": evaluate_unseen_departments(model, reviews)})


if __name__ == "__main__":
    main()

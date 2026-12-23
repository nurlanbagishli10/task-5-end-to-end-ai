"""Loading the reviews, turning ratings into labels, and splitting without leakage."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "clothing_reviews.csv.gz"
SEED = 42

LABELS = ["negative", "mixed", "positive"]
RATING_TO_LABEL = {1: "negative", 2: "negative", 3: "mixed", 4: "positive", 5: "positive"}


def load_reviews(path: Path = DATA_FILE) -> pd.DataFrame:
    """Reviews with text, one row per distinct text."""
    raw = pd.read_csv(path)
    df = pd.DataFrame(
        {
            "product": raw["Clothing ID"],
            "department": raw["Department Name"].fillna("Unknown"),
            "title": raw["Title"].fillna("").str.strip(),
            "text": raw["Review Text"].fillna("").str.strip(),
            "rating": raw["Rating"],
        }
    )
    df = df[df["text"] != ""]
    # Compare texts without case and spacing, so near-identical copies cannot sit on both sides.
    key = df["text"].str.lower().str.split().str.join(" ")
    df = df[~key.duplicated()].reset_index(drop=True)
    df["label"] = df["rating"].map(RATING_TO_LABEL)
    return df


def split_by_product(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """About 80% train and 20% test, with every product entirely on one side.

    Reviews of one product repeat the same details ("the zipper", "the lace"), so a random split
    would test the model on products it has already read about.
    """
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(folds.split(df["text"], df["label"], groups=df["product"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

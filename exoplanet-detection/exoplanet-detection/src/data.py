"""Data loading, cleaning, and leakage-safe splitting.

Key idea: several KOIs can orbit the SAME host star and therefore share
identical stellar parameters (koi_steff, koi_srad, ...). A naive random
split can put siblings on both sides of the train/test boundary, letting
the model "recognise the star" instead of generalising. We therefore split
by host star id (kepid) using group-aware splitters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import (
    DATA_CSV, TARGET_COL, POSITIVE_CLASS, NEGATIVE_CLASS,
    GROUP_COL, FEATURES, TEST_SIZE, RANDOM_STATE,
)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    expected = set(FEATURES + [TARGET_COL, GROUP_COL])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def make_labelled_and_candidates(df: pd.DataFrame):
    """Return (labelled, candidates).

    labelled   : rows with a definitive disposition, plus binary `label`
                 (1 = CONFIRMED planet, 0 = FALSE POSITIVE).
    candidates : unresolved CANDIDATE rows, held completely out of
                 training/evaluation and later scored by the final model.
    """
    labelled = df[df[TARGET_COL].isin([POSITIVE_CLASS, NEGATIVE_CLASS])].copy()
    labelled["label"] = (labelled[TARGET_COL] == POSITIVE_CLASS).astype(int)
    candidates = df[df[TARGET_COL] == "CANDIDATE"].copy()
    return labelled, candidates


def train_test_split_by_star(labelled: pd.DataFrame):
    """Group-aware hold-out split: no host star appears in both sets."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    idx_train, idx_test = next(
        splitter.split(labelled, labelled["label"], groups=labelled[GROUP_COL])
    )
    train = labelled.iloc[idx_train].reset_index(drop=True)
    test = labelled.iloc[idx_test].reset_index(drop=True)

    overlap = set(train[GROUP_COL]) & set(test[GROUP_COL])
    assert not overlap, f"Star leakage across split: {len(overlap)} shared kepids"
    return train, test


def get_xy(frame: pd.DataFrame):
    X = frame[FEATURES].astype(float)
    y = frame["label"].to_numpy()
    return X, y


def data_summary(labelled: pd.DataFrame, candidates: pd.DataFrame,
                 train: pd.DataFrame, test: pd.DataFrame) -> dict:
    return {
        "n_total_kois": int(len(labelled) + len(candidates)),
        "n_labelled": int(len(labelled)),
        "n_confirmed": int((labelled["label"] == 1).sum()),
        "n_false_positive": int((labelled["label"] == 0).sum()),
        "n_candidates_heldout": int(len(candidates)),
        "n_unique_stars_labelled": int(labelled[GROUP_COL].nunique()),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_pos_rate": float(train["label"].mean()),
        "test_pos_rate": float(test["label"].mean()),
        "n_features": len(FEATURES),
        "missing_frac_per_feature": {
            c: float(labelled[c].isna().mean()) for c in FEATURES
        },
    }


if __name__ == "__main__":
    df = load_raw()
    labelled, candidates = make_labelled_and_candidates(df)
    train, test = train_test_split_by_star(labelled)
    import json
    print(json.dumps(data_summary(labelled, candidates, train, test), indent=2))

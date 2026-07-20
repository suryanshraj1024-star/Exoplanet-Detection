"""Model training: baseline -> classical ML -> gradient boosting.

Model selection is done with 5-fold *StratifiedGroupKFold* cross-validation
on the training set only (groups = host star), using PR-AUC (average
precision) as the primary metric. The untouched test set is used exactly
once, in evaluate.py.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import (
    GROUP_COL, MODEL_DIR, N_CV_FOLDS, RANDOM_STATE, RESULTS_DIR,
)
from data import (
    get_xy, load_raw, make_labelled_and_candidates, train_test_split_by_star,
)

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "accuracy": "accuracy",
}


def build_models(scale_pos_weight: float) -> dict:
    """Every model is a full sklearn Pipeline so that imputation/scaling are
    fitted inside each CV fold (no preprocessing leakage across folds)."""
    return {
        "Dummy (majority)": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", DummyClassifier(strategy="prior")),
        ]),
        "Logistic Regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=5000, class_weight="balanced",
                C=1.0, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=2,
                class_weight="balanced", n_jobs=-1,
                random_state=RANDOM_STATE)),
        ]),
        "XGBoost": Pipeline([
            # XGBoost handles NaN natively -> no imputation step needed
            ("clf", XGBClassifier(
                n_estimators=600, learning_rate=0.05,
                max_depth=5, subsample=0.9, colsample_bytree=0.9,
                reg_lambda=1.0, scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr", n_jobs=-1,
                random_state=RANDOM_STATE)),
        ]),
    }


def cross_validate_models(models: dict, X, y, groups) -> pd.DataFrame:
    cv = StratifiedGroupKFold(
        n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X, y, groups=groups, cv=cv,
                             scoring=SCORING, n_jobs=1)
        row = {"model": name}
        for metric in SCORING:
            scores = res[f"test_{metric}"]
            row[f"{metric}_mean"] = scores.mean()
            row[f"{metric}_std"] = scores.std()
        rows.append(row)
        print(f"[CV] {name:20s} PR-AUC={row['pr_auc_mean']:.4f}"
              f"±{row['pr_auc_std']:.4f}  ROC-AUC={row['roc_auc_mean']:.4f}")
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    df = load_raw()
    labelled, _ = make_labelled_and_candidates(df)
    train, _ = train_test_split_by_star(labelled)
    X_train, y_train = get_xy(train)
    groups = train[GROUP_COL].to_numpy()

    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    models = build_models(scale_pos_weight=spw)

    cv_table = cross_validate_models(models, X_train, y_train, groups)
    cv_table.to_csv(RESULTS_DIR / "cv_results.csv", index=False)

    # Fit every model on the full training set (for test-set comparison),
    # persist all of them; evaluate.py reports each exactly once on test.
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(pipe, MODEL_DIR / f"{fname}.joblib")

    best_name = cv_table.iloc[0]["model"]
    (RESULTS_DIR / "best_model.json").write_text(
        json.dumps({"best_model": best_name,
                    "selection_metric": "pr_auc (5-fold StratifiedGroupKFold)",
                    "scale_pos_weight": spw}, indent=2)
    )
    print(f"\nBest model by CV PR-AUC: {best_name}")


if __name__ == "__main__":
    main()

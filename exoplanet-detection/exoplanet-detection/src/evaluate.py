"""One-shot evaluation on the held-out (group-disjoint) test set + figures.

Produces:
  results/test_metrics.csv          per-model test metrics
  results/final_report_numbers.json numbers consumed by the report
  figures/*.png                     EDA + evaluation plots
"""

from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve, accuracy_score,
)

from config import FEATURES, FIG_DIR, MODEL_DIR, RESULTS_DIR, RANDOM_STATE
from data import (
    get_xy, load_raw, make_labelled_and_candidates, train_test_split_by_star,
)

MODEL_FILES = {
    "Dummy (majority)": "dummy_majority.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}
BEST = "XGBoost"


# ----------------------------- EDA figures --------------------------------

def eda_figures(labelled: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    counts = labelled["koi_disposition"].value_counts()
    ax.bar(counts.index, counts.values, color=["#d1495b", "#2e86ab"])
    ax.set_ylabel("KOIs")
    ax.set_title("Labelled KOIs by disposition")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 40, str(v), ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_balance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for lab, color, name in [(1, "#2e86ab", "Confirmed planet"),
                             (0, "#d1495b", "False positive")]:
        sub = labelled[labelled["label"] == lab]
        ax.scatter(sub["koi_period"], sub["koi_depth"], s=5, alpha=0.35,
                   color=color, label=name, rasterized=True)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Orbital period [days]")
    ax.set_ylabel("Transit depth [ppm]")
    ax.set_title("Period vs transit depth by class")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_period_depth.png", dpi=150)
    plt.close(fig)


# --------------------------- evaluation figures ----------------------------

def curves_figure(results: dict, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, proba in results.items():
        if name.startswith("Dummy"):
            continue
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[0].plot(fpr, tpr,
                     label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(rec, prec,
                     label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="ROC curves (held-out test set)")
    base = y_test.mean()
    axes[1].axhline(base, color="k", ls="--", lw=1,
                    label=f"Chance (AP={base:.3f})")
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title="Precision-Recall curves (held-out test set)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def confusion_figure(y_test, y_pred, threshold):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["False positive", "Planet"]) \
        .plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{BEST} @ threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return cm


def calibration_figure(y_test, proba):
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10,
                                            strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot(mean_pred, frac_pos, "o-", label=BEST)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    ax.set(xlabel="Mean predicted probability",
           ylabel="Observed planet fraction", title="Calibration (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)


def importance_figure(model, X_test, y_test):
    imp = permutation_importance(
        model, X_test, y_test, scoring="average_precision",
        n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1,
    )
    order = np.argsort(imp.importances_mean)[-12:]
    fig, ax = plt.subplots(figsize=(6.8, 5))
    ax.barh([FEATURES[i] for i in order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color="#2e86ab")
    ax.set_xlabel("Mean drop in PR-AUC when feature is permuted")
    ax.set_title(f"Permutation importance — {BEST} (test set)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)
    top = [(FEATURES[i], float(imp.importances_mean[i])) for i in order[::-1]]
    return top


def threshold_figure(y_test, proba):
    prec, rec, thr = precision_recall_curve(y_test, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    best_i = int(np.nanargmax(f1[:-1]))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(thr, prec[:-1], label="Precision")
    ax.plot(thr, rec[:-1], label="Recall")
    ax.plot(thr, f1[:-1], label="F1")
    ax.axvline(thr[best_i], color="k", ls=":",
               label=f"Max-F1 threshold = {thr[best_i]:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Score",
           title=f"Threshold analysis — {BEST} (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_analysis.png", dpi=150)
    plt.close(fig)
    return float(thr[best_i])


# --------------------------------- main ------------------------------------

def main():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_raw()
    labelled, _ = make_labelled_and_candidates(df)
    train, test = train_test_split_by_star(labelled)
    X_test, y_test = get_xy(test)

    eda_figures(labelled)

    rows, probas = [], {}
    for name, fname in MODEL_FILES.items():
        model = joblib.load(MODEL_DIR / fname)
        proba = model.predict_proba(X_test)[:, 1]
        probas[name] = proba
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "model": name,
            "pr_auc": average_precision_score(y_test, proba),
            "roc_auc": roc_auc_score(y_test, proba),
            "f1@0.5": f1_score(y_test, pred),
            "precision@0.5": precision_score(y_test, pred, zero_division=0),
            "recall@0.5": recall_score(y_test, pred, zero_division=0),
            "accuracy@0.5": accuracy_score(y_test, pred),
        })
    metrics = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    metrics.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    print(metrics.to_string(index=False))

    best_model = joblib.load(MODEL_DIR / MODEL_FILES[BEST])
    best_proba = probas[BEST]

    curves_figure(probas, y_test)
    calibration_figure(y_test, best_proba)
    best_thr = threshold_figure(y_test, best_proba)
    y_pred_thr = (best_proba >= best_thr).astype(int)
    cm = confusion_figure(y_test, y_pred_thr, best_thr)
    top_features = importance_figure(best_model, X_test, y_test)

    report_numbers = {
        "test_metrics": metrics.to_dict(orient="records"),
        "best_model": BEST,
        "max_f1_threshold": best_thr,
        "metrics_at_max_f1_threshold": {
            "precision": float(precision_score(y_test, y_pred_thr)),
            "recall": float(recall_score(y_test, y_pred_thr)),
            "f1": float(f1_score(y_test, y_pred_thr)),
        },
        "confusion_matrix_at_max_f1": {
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        },
        "top_permutation_features": top_features,
    }
    (RESULTS_DIR / "final_report_numbers.json").write_text(
        json.dumps(report_numbers, indent=2))
    print(f"\nMax-F1 threshold: {best_thr:.3f}")
    print("Top features:", [f for f, _ in top_features[:5]])


if __name__ == "__main__":
    main()

"""Apply the final model to the 1,984 unresolved CANDIDATE KOIs.

These rows were excluded from training and evaluation entirely. The output
is a ranked list of candidates by predicted planet probability — the same
kind of prioritisation NASA follow-up programmes perform.
"""

from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FEATURES, FIG_DIR, MODEL_DIR, RESULTS_DIR
from data import load_raw, make_labelled_and_candidates

KEEP_COLS = ["kepoi_name", "kepid", "koi_period", "koi_prad",
             "koi_teq", "koi_model_snr"]


def main():
    df = load_raw()
    _, candidates = make_labelled_and_candidates(df)

    model = joblib.load(MODEL_DIR / "xgboost.joblib")
    proba = model.predict_proba(candidates[FEATURES].astype(float))[:, 1]

    out = candidates[KEEP_COLS].copy()
    out["planet_probability"] = proba
    out = out.sort_values("planet_probability", ascending=False)
    out.to_csv(RESULTS_DIR / "candidate_rankings.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.hist(proba, bins=40, color="#2e86ab", edgecolor="white")
    ax.set(xlabel="Predicted planet probability", ylabel="Candidates",
           title="Model scores for 1,984 unresolved CANDIDATE KOIs")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "candidate_scores.png", dpi=150)
    plt.close(fig)

    n_hi = int((proba >= 0.9).sum())
    n_lo = int((proba <= 0.1).sum())
    print(f"Scored {len(out)} candidates: "
          f"{n_hi} with P>=0.9 (likely planets), "
          f"{n_lo} with P<=0.1 (likely false positives)")
    print("\nTop 10 candidates:")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

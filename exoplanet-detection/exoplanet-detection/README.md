# Exoplanet Vetting with Machine Learning 🪐

Classifying NASA Kepler transit signals as **confirmed exoplanets** vs
**false positives** from physical transit, detection-statistic, and
host-star features — with a leakage-audited, group-aware evaluation
protocol.

**Best model (XGBoost), held-out test set:** PR-AUC **0.995** · ROC-AUC
**0.997** · F1 **0.981** (precision 0.979 / recall 0.984 at the tuned
threshold). The final model is then used to rank **1,984 unresolved
candidate signals** by planet probability.

![ROC and PR curves](figures/roc_pr_curves.png)

## The problem

The Kepler space telescope monitored ~200,000 stars for the tiny periodic
dips in brightness caused by transiting planets. Its pipeline produced
~9,600 *Kepler Objects of Interest* (KOIs) — but many are impostors:
eclipsing binary stars, background blends, and instrumental artefacts.
Deciding which signals are real planets is a binary classification problem
that NASA historically solved with expert vetting. This project reproduces
that vetting decision with ML.

## Data

- **Source:** NASA Exoplanet Archive, *KOI cumulative table* (Kepler DR25,
  export dated 2023-10-01), 9,564 KOIs × 83 columns.
  A mirror of the archive export is included at `data/koi_cumulative.csv`;
  an identical fresh copy can be exported from the
  [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative).
- **Labels:** `koi_disposition` — 2,741 CONFIRMED, 4,839 FALSE POSITIVE
  (used for supervised learning), 1,984 CANDIDATE (held out, scored at the
  end).
- **Features:** 27 physically meaningful columns (orbital period, transit
  depth/duration, signal-to-noise, centroid-offset diagnostics, stellar
  parameters). See `src/config.py` for the full annotated schema.

## What makes the evaluation trustworthy

1. **Leakage audit.** The KOI table contains the *outputs* of NASA's
   vetting (`koi_score`, the four `koi_fpflag_*` flags, `koi_pdisposition`,
   `kepler_name`, comment strings). Training on them means predicting the
   answer from the answer — a mistake common in public notebooks that
   report ~99%+ accuracy. All such columns are explicitly excluded and the
   exclusion is verified empirically in the report.
2. **Group-aware splitting.** Multiple KOIs can orbit the same star and
   share identical stellar parameters. Train/test splitting and
   cross-validation are grouped by host star (`kepid`) using
   `GroupShuffleSplit` / `StratifiedGroupKFold`, so the model can never
   "recognise the star".
3. **Pipelines everywhere.** Imputation and scaling are fitted inside each
   CV fold via sklearn `Pipeline`s — no preprocessing leakage.
4. **Single-use test set.** Model selection uses 5-fold grouped CV on the
   training split only; the 20% test split is touched exactly once.

## Results

| Model | CV PR-AUC (5-fold) | Test PR-AUC | Test ROC-AUC | Test F1@0.5 |
|---|---|---|---|---|
| Dummy (majority) | 0.360 ± 0.000 | 0.369 | 0.500 | 0.000 |
| Logistic Regression | 0.954 ± 0.010 | 0.942 | 0.973 | 0.903 |
| Random Forest | 0.991 ± 0.002 | 0.995 | 0.997 | 0.979 |
| **XGBoost** | **0.994 ± 0.002** | **0.995** | **0.997** | **0.979** |

Threshold tuning on the PR curve gives a max-F1 operating point at
p ≥ 0.594: **precision 0.979, recall 0.984** (12 false alarms and 9 missed
planets out of 1,535 test KOIs).

Permutation importance shows the model relies on the same evidence human
vetters use: **centroid offsets** (`koi_dikco_msky`, `koi_dicco_msky` —
the classic signature of background eclipsing binaries), the
**multiple-event detection statistic**, **planet radius** (impostors are
often implausibly large), and **KOI multiplicity** (multi-planet systems
are rarely false positives).

Applied to the 1,984 unresolved CANDIDATEs, the model assigns P ≥ 0.9 to
467 of them (likely planets worth follow-up) and P ≤ 0.1 to 1,098 — see
`results/candidate_rankings.csv`.

## Repository layout

```
├── run_pipeline.py            # run everything end to end
├── data/koi_cumulative.csv    # NASA Exoplanet Archive KOI table (DR25)
├── src/
│   ├── config.py              # feature schema + leakage exclusion list
│   ├── data.py                # cleaning + group-aware splits
│   ├── train.py               # grouped CV comparison + training
│   ├── evaluate.py            # single-shot test evaluation + figures
│   └── score_candidates.py    # rank unresolved candidates
├── figures/                   # EDA + evaluation plots
├── results/                   # metrics tables, candidate rankings
├── models/                    # persisted sklearn/XGBoost pipelines
└── REPORT.md                  # full technical report
```

## Quickstart

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Runs in ~2 minutes on a laptop; no GPU required.

## Limitations & future work

- Labels are NASA's 2023 dispositions; some candidates have since been
  resolved — retraining on a fresh archive export is a one-line change.
- Catalog features summarise the light curve; a natural extension is a
  1D CNN on the raw flux time series (via `lightkurve`) to compare
  feature-based vs end-to-end learning.
- Probabilities are already well calibrated (see
  `figures/calibration_curve.png`); isotonic recalibration could tighten
  them further for follow-up prioritisation.

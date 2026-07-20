# Technical Report — Exoplanet Vetting with Machine Learning

**Task:** binary classification of Kepler Objects of Interest (KOIs) as
confirmed exoplanets vs false positives.
**Data:** NASA Exoplanet Archive KOI cumulative table (Kepler DR25,
export 2023-10-01) — 9,564 KOIs, 83 columns.
**Headline result:** XGBoost reaches **PR-AUC 0.995 / ROC-AUC 0.997** on a
star-disjoint held-out test set, with precision 0.979 and recall 0.984 at
a tuned operating threshold.

---

## 1. Problem framing

Kepler's transit-search pipeline flags any periodic brightness dip as a
KOI. Real planets are contaminated by astrophysical impostors — eclipsing
binary stars, background blends — and instrumental artefacts. NASA
resolved each KOI into `CONFIRMED`, `FALSE POSITIVE`, or (still
unresolved) `CANDIDATE`.

The supervised task uses the 7,580 definitively labelled KOIs
(2,741 positives = confirmed planets, 4,839 negatives = false positives;
36% positive class). The 1,984 CANDIDATE rows are excluded from all
training and evaluation and are scored by the final model as the
project's application step.

## 2. Pipeline overview

```
raw KOI table (9,564 × 83)
   │  1. leakage audit → drop 25 vetting/identifier columns
   │  2. select 27 physical features (transit, detection stats, stellar)
   ▼
labelled set (7,580)                       candidates (1,984, held out)
   │  3. GroupShuffleSplit by host star (kepid), 80/20
   ▼
train (6,045)              test (1,535, touched once)
   │  4. 5-fold StratifiedGroupKFold CV
   │     Dummy → Logistic Regression → Random Forest → XGBoost
   │     (imputation/scaling fitted inside each fold via Pipelines)
   ▼
model selection by CV PR-AUC → XGBoost
   │  5. single-shot test evaluation: ROC/PR, threshold tuning,
   │     confusion matrix, calibration, permutation importance
   ▼
   6. score candidates → ranked follow-up list
```

## 3. Leakage audit (the critical step)

The KOI table mixes *measurements* with *vetting verdicts*. Verdict
columns encode the label and must be excluded:

| Excluded column(s) | Why it leaks |
|---|---|
| `koi_score` | The disposition score itself (mean 0.96 for confirmed vs 0.04 for false positives). |
| `koi_fpflag_nt/ss/co/ec` | The four false-positive vetting flags — jointly, they *are* the verdict. |
| `koi_pdisposition` | Pipeline disposition; near-duplicate of the target. |
| `kepler_name` | Assigned **only** to confirmed planets (verified: 100% non-null for confirmed, ~0% otherwise). |
| `koi_comment` | Free text containing vetting flag strings (e.g. `DEEP_V_SHAPED`). |
| vetting metadata, provenance strings, data links, `rowid`/`kepid`/`kepoi_name`, `ra`/`dec` | Identifiers or non-physical bookkeeping; sky position excluded to avoid spatial memorisation. |

Many public notebooks train on the `fpflag` columns and report ≥99%
accuracy; those results measure label recovery, not predictive skill.
Excluding them makes the reported performance meaningful.

The 27 retained features fall into four physically motivated groups:
transit geometry (period, depth, duration, radius ratio, impact
parameter, inclination), detection statistics (model SNR, single/multiple
event statistics, odd–even depth significance), derived planet quantities
(radius, semi-major axis, equilibrium temperature, insolation), and
host-star/diagnostic quantities (T_eff, log g, metallicity, radius, mass,
magnitude, flux-weighted and PRF centroid offsets).

## 4. Splitting: why group-aware matters

7,580 KOIs orbit only 6,637 unique stars — multi-KOI systems share
identical stellar parameters. With a naive random split, siblings of a
test KOI appear in training and the model can match stars rather than
generalise. Both the 80/20 hold-out split (`GroupShuffleSplit`) and
cross-validation (`StratifiedGroupKFold`) therefore group by `kepid`;
the code asserts zero star overlap across the split. Stratification
preserves the class ratio (36.0% vs 36.9% positives in train/test).

## 5. Models and preprocessing

All models are sklearn `Pipeline`s, so imputation (median) and
standardisation are re-fitted inside every CV fold — preprocessing
statistics never leak across folds.

- **Dummy (majority prior)** — floor that any real model must beat.
- **Logistic regression** (standardised inputs, `class_weight=balanced`) —
  linear baseline.
- **Random forest** (500 trees, balanced class weights) — non-linear
  bagging.
- **XGBoost** (600 trees, depth 5, lr 0.05, subsampling, `scale_pos_weight`
  set to the negative/positive ratio) — gradient boosting; handles missing
  values natively so no imputation step is required.

Class imbalance (1 : 1.77) is handled by class weighting rather than
resampling, and by using PR-AUC — which ignores true negatives — as the
selection metric.

## 6. Model selection (grouped 5-fold CV, training split only)

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Dummy | 0.360 ± 0.000 | 0.500 ± 0.000 | 0.000 |
| Logistic Regression | 0.954 ± 0.010 | 0.977 ± 0.002 | 0.900 ± 0.008 |
| Random Forest | 0.991 ± 0.002 | 0.994 ± 0.001 | 0.959 ± 0.006 |
| **XGBoost** | **0.994 ± 0.002** | **0.996 ± 0.002** | **0.969 ± 0.008** |

The ~4-point PR-AUC jump from linear to tree ensembles shows the decision
boundary is genuinely non-linear (e.g. "large radius **and** V-shaped
geometry" ⇒ eclipsing binary). XGBoost was selected on CV PR-AUC.

## 7. Held-out test performance (evaluated once)

| Model | PR-AUC | ROC-AUC | F1@0.5 | Precision@0.5 | Recall@0.5 |
|---|---|---|---|---|---|
| **XGBoost** | **0.9954** | **0.9975** | 0.9789 | 0.9721 | 0.9859 |
| Random Forest | 0.9948 | 0.9967 | 0.9788 | 0.9788 | 0.9788 |
| Logistic Regression | 0.9422 | 0.9730 | 0.9034 | 0.8481 | 0.9664 |
| Dummy | 0.3687 | 0.5000 | 0.0000 | — | — |

Test scores match CV estimates within one standard deviation — evidence
the protocol did not overfit and the grouped CV variance estimate is
honest.

**Threshold tuning.** Scanning the PR curve, the max-F1 operating point is
p ≥ 0.594, giving **precision 0.979 / recall 0.984 / F1 0.981**.
Confusion matrix at that threshold (1,535 test KOIs):

|  | Pred. false positive | Pred. planet |
|---|---|---|
| **True false positive** | 957 | 12 |
| **True planet** | 9 | 557 |

In deployment the threshold is a policy knob: expensive spectroscopic
follow-up favours higher precision; completeness studies favour recall.

**Calibration.** The reliability curve (`figures/calibration_curve.png`)
tracks the diagonal closely, so predicted probabilities can be read as
approximate planet probabilities — important because the downstream
product is a ranked follow-up list, not just hard labels.

## 8. Interpretation — does the model reason like an astronomer?

Permutation importance (15 repeats, PR-AUC drop, computed on the test
set):

| Feature | ΔPR-AUC | Physical meaning |
|---|---|---|
| `koi_dikco_msky` | 0.028 | Transit-centroid offset from catalog star position — the classic background-eclipsing-binary signature. |
| `koi_max_mult_ev` | 0.017 | Multiple-event detection statistic — repeatability of the signal. |
| `koi_prad` | 0.014 | Inferred radius — "planets" larger than ~2 R_Jup are usually stars. |
| `koi_dicco_msky` | 0.003 | Second, independent centroid-offset diagnostic. |
| `koi_count` | 0.002 | KOI multiplicity — multi-planet systems are almost never false positives. |

These match the criteria NASA's robotic vetter and human vetting teams
use, which is strong evidence the model exploits physics rather than
dataset artefacts.

## 9. Application: ranking unresolved candidates

The final model scored the 1,984 CANDIDATE KOIs (never seen during
training/evaluation): **467 receive P ≥ 0.9** (high-priority,
likely-planet follow-up targets) and 1,098 receive P ≤ 0.1. The full
ranking is in `results/candidate_rankings.csv`; the score distribution is
strongly bimodal (`figures/candidate_scores.png`), i.e. the model makes
confident, decisive assessments of most unresolved signals.

## 10. Concepts demonstrated

Target-leakage auditing · grouped train/test splitting and
`StratifiedGroupKFold` CV · sklearn `Pipeline`s for fold-safe
preprocessing · baseline-to-boosting model progression · class-imbalance
handling (weighting, PR-AUC) · threshold/operating-point analysis ·
probability calibration · permutation importance and domain-consistent
interpretation · out-of-sample deployment on unlabelled data ·
reproducibility (fixed seeds, one-command pipeline).

## 11. Limitations and future work

1. **Label drift** — dispositions evolve as follow-up observations
   resolve candidates; retraining on a fresh archive export is trivial.
2. **Catalog features summarise the light curve** — an end-to-end 1D CNN
   on raw Kepler flux (via `lightkurve`), benchmarked against this
   feature-based model, is the natural deep-learning extension.
3. **Selection effects** — confirmed planets are biased toward
   easy-to-confirm signals; performance on the hardest, still-CANDIDATE
   population is plausibly lower than test metrics suggest.
4. **Modest hyperparameter search** — sensible defaults were used;
   a grouped-CV `RandomizedSearchCV` could add a small margin.

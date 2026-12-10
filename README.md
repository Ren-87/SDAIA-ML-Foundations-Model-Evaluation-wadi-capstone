# Wadi Fitness Clubs: Membership Non-Renewal Prediction

**Author:** Renad AlAli (GitHub: Ren-87)
**Course:** SDAIA Academy AE-201, Machine Learning Foundations and Model Evaluation (capstone, Option A: Wadi Fitness Clubs)

The sections below follow the nine implementation requirements of the capstone guide, in the same order.

## 1. Frame the task

| Item | Choice |
|---|---|
| Decision | Which expiring memberships should the retention team call next month? |
| Target | `lapsed` (1 = did not renew, 0 = renewed) |
| Prediction unit | One membership at one renewal date (`member_id` + `period_end`). Members repeat across rows (2,936 members, 12,000 rows) |
| Prediction moment | About one month before `period_end` |
| Eligible population | Memberships ending next month; calls are capped at 20% of them **per month** |
| Costs | Call = SAR 25. A call prevents 1 in 4 would-be lapses. A lapse costs SAR 600 |
| Break-even | A call pays off if P(lapse) > 25 / (0.25 x 600) = 0.167 |
| Excluded columns | `row_id`, `member_id` (identifiers), `age` (data minimisation), `exit_survey_score` and `member_lapse_rate` (leakage, section 4) |

Net saving of one call = `lapsed x 150 - 25` SAR. "No action" saves 0 by definition.

## 2. Baselines

Evaluated on validation rows only (5 folds, mean +/- std, SAR saved per 1,000 expiring memberships; script `src/01_framing_baselines.py`):

| Baseline | Saving per 1,000 | Precision |
|---|---|---|
| No action (majority class: nobody is called) | 0 | n/a |
| Simple rule: call the 20% with the fewest visits in the last 30 days | **8,277 +/- 1,438** | 0.44 |
| Simple rule: call the 20% with the largest drop in visits | 4,503 +/- 1,157 | 0.32 |

## 3. Prepare and validate

- **Pipeline** (`src/utils.py`, `build_pipeline`): median imputation (with missing-indicator), one-hot encoding of categorical columns, standard scaling for the linear model. Everything is a scikit-learn `Pipeline`, so imputation, encoding and scaling are **fitted on training rows only**.
- **Chronological validation**, because the real task is predicting next month from the past, and because members repeat across rows (random or row-level splits would put the same member in training and validation).
- **Split:** Dev = 2025-01 to 2026-02 (9,467 rows); **Test = 2026-03 to 2026-06 (2,533 rows), reserved for one final evaluation** (`src/06_final_test.py`).
- **CV inside Dev:** 5 expanding-window folds with a **1-month gap** between training and validation, because outcomes of the month just before the validation block are not known at prediction time.

## 4. Audit leakage

Script: `src/02_leakage_audit.py` (Dev rows only).

| Column | How it was detected | Verdict |
|---|---|---|
| `exit_survey_score` | Single-column AUC = 1.000. Cross-tab with the target: always 0 for renewers and always 1-5 for lapsers. An exit survey is filled in **after** leaving, so it does not exist at prediction time | Leak, removed |
| `member_lapse_rate` | Single-column AUC = 0.868. For members with a single Dev row it equals their own label in 89% of cases. It equals the member's mean lapse over **all** rows (present and future) in 100% of rows* | Leak, removed |

\*This last check uses all rows, including Test, **only to diagnose a column that is excluded anyway**. It never influenced model or threshold choice. A legitimate past-only version of the rate has AUC 0.607 (vs 0.868 for the raw column).

Logistic-regression validation AUC before and after removal (same folds):

| Stage | Mean AUC | Std |
|---|---|---|
| Both leaks kept | 0.9998 | 0.0003 |
| Remove `exit_survey_score` | 0.9122 | 0.0051 |
| Remove both (clean) | **0.7754** | 0.0127 |

![Leakage audit](figures/leakage_audit.png)

## 5. Train and compare models

Script: `src/03_models_cv.py`. Same folds for every model, leak-free features, mean +/- std over 5 folds. Policy: top 20% per month with p >= 0.167.

| Model | AP | AUC | Brier | Saving per 1,000 SAR |
|---|---|---|---|---|
| **Regularised logistic regression** (L2, C = 0.1) | **0.513 +/- 0.028** | **0.775 +/- 0.013** | 0.145 | **10,236 +/- 1,337** |
| Gradient-boosted trees (HistGradientBoosting) | 0.475 +/- 0.047 | 0.752 +/- 0.026 | 0.152 | 9,626 +/- 1,305 |
| Baseline: fewest-visits rule | 0.396 +/- 0.044 | 0.717 +/- 0.016 | n/a | 8,277 +/- 1,437 |
| Baseline: no action | 0.227 | 0.500 | n/a | 0 |

## 6. Evaluate and set a threshold

Script: `src/04_threshold_errors.py`.

![Precision-recall](figures/precision_recall.png)
![Calibration](figures/calibration.png)

Mean predicted probability is 0.212 against an observed rate of 0.227, so the model slightly under-predicts risk.

Threshold sweep on pooled validation rows (logistic regression, 20% monthly cap):

| Threshold | Coverage | Saving per 1,000 SAR |
|---|---|---|
| 0.00 to 0.30 | 20.0% | **10,169** (identical) |
| 0.35 | 18.9% | 9,878 |
| 0.40 | 14.4% | 8,587 |
| 0.50 | 7.4% | 5,485 |

![Saving by threshold](figures/threshold_saving.png)

The **20% capacity cap is the binding constraint**, not the break-even probability: the 80th-percentile probability in each month is about 0.34, well above 0.167. The frozen operating policy is therefore **"top 20% per month and p >= 0.167"** (the economic minimum inside the flat region). On validation this gives coverage 20%, expected saving **SAR 10,169 per 1,000 members** (SAR 75,975 over 7,471 validation rows).

## 7. Analyse errors

All 17 slices (logistic regression, frozen policy, pooled validation rows). Recall, precision and false-alarm rate are measured on the members the policy selected; the last two columns show the effect of the one tested change.

| Slice | Value | n | Lapses | Lapse rate | Recall | Precision | False-alarm rate | Recall after change | Change |
|---|---|---|---|---|---|---|---|---|---|
| plan | annual | 1915 | 403 | 0.210 | 0.437 | 0.455 | 0.140 | 0.449 | +0.012 |
| plan | monthly | 1892 | 345 | 0.182 | 0.177 | 0.492 | 0.041 | 0.174 | -0.003 |
| plan | quarterly | 1863 | 358 | 0.192 | 0.358 | 0.500 | 0.085 | 0.352 | -0.006 |
| plan | student | 1801 | 589 | 0.327 | 0.662 | 0.539 | 0.276 | 0.664 | +0.002 |
| joined_channel | app | 1869 | 472 | 0.253 | 0.439 | 0.504 | 0.146 | 0.443 | +0.004 |
| joined_channel | corporate | 1914 | 276 | 0.144 | 0.225 | 0.492 | 0.039 | 0.221 | -0.004 |
| joined_channel | referral | 1895 | 584 | 0.308 | 0.606 | 0.524 | 0.245 | 0.606 | +0.000 |
| joined_channel | walk_in | 1793 | 363 | 0.202 | 0.364 | 0.473 | 0.103 | 0.369 | +0.006 |
| club | WADI-A | 819 | 155 | 0.189 | 0.368 | 0.523 | 0.078 | 0.368 | +0.000 |
| club | WADI-B | 933 | 220 | 0.236 | 0.491 | 0.460 | 0.178 | 0.491 | +0.000 |
| club | WADI-C | 780 | 125 | 0.160 | 0.344 | 0.422 | 0.090 | 0.352 | +0.008 |
| club | WADI-D | 756 | 208 | 0.275 | 0.433 | 0.566 | 0.126 | 0.447 | +0.014 |
| club | WADI-E | 797 | 151 | 0.189 | 0.411 | 0.517 | 0.090 | 0.417 | +0.007 |
| club | WADI-F | 832 | 191 | 0.230 | 0.497 | 0.490 | 0.154 | 0.492 | -0.005 |
| club | WADI-G | 819 | 220 | 0.269 | 0.445 | 0.497 | 0.165 | 0.436 | -0.009 |
| club | WADI-H | 798 | 187 | 0.234 | 0.358 | 0.519 | 0.101 | 0.364 | +0.005 |
| club | WADI-I | 937 | 238 | 0.254 | 0.567 | 0.549 | 0.159 | 0.567 | +0.000 |

**Weakest slice** (lowest recall among slices with at least 100 lapses): **`plan = monthly`**. Recall 0.177, coverage only 6.6%, observed lapse rate 0.182 vs mean predicted 0.143. Precision inside the slice is normal (0.49); the model simply gives monthly members low scores.

**Investigation:** the monthly lapse rate changed over time while other plans stayed flat:

| Plan | 2025-01 to 2025-08 | 2025-09 to 2026-02 |
|---|---|---|
| monthly | 13.6% | **22.0%** |
| annual | 20.8% | 21.9% |
| quarterly | 18.1% | 19.4% |
| student | 32.4% | 32.5% |

A model trained on earlier months under-predicts monthly members. This is a descriptive finding, not a proven cause.

**One change tested:** add `plan x visits_last_30d` interaction features (hypothesis: the visits effect differs by plan). Effect on every slice is in the table above: monthly recall 0.177 -> 0.174; overall saving 10,169 -> 10,230 per 1,000; 8 of 17 slices improved and 9 got slightly worse or stayed equal (change from -0.9 to +1.4 points of recall). The hypothesis was **not supported**: the problem looks like drift, not a different slope.

## 8. Compare with uncertainty

Script: `src/05_comparison.py`.

- **Matched rows:** the same 7,471 validation rows (2,534 members) for all models.
- **Metric:** mean net saving per membership (SAR), paired difference.
- **95% CI:** bootstrap over **members** (5,000 resamples, seed 42), because one member has several correlated rows.
- **Minimum worthwhile effect**, fixed in `config.yaml` **before** the experiments: **SAR 2.00 per membership** (SAR 2,000 per 1,000). Rule: adopt a challenger only if the CI lower bound is above it.

| Challenger | Compared with | Difference (SAR per membership) | 95% CI | Decision |
|---|---|---|---|---|
| Gradient-boosted trees | Logistic regression | -0.62 | -1.13 to -0.13 | Do not adopt (worse) |
| Logistic + plan x visits | Logistic regression | +0.06 | -0.08 to +0.20 | Do not adopt (no reliable difference) |
| Logistic regression | Fewest-visits rule | +1.97 | 1.22 to 2.72 | Real gain, but not shown to exceed 2.00 |

**Decision:** keep the regularised logistic regression as the model. It beats the simple rule by about SAR 2 per membership, but the lower CI bound (1.22) is under the predefined 2.00, so replacing the rule is justified only if running the model costs less than roughly SAR 1.2 per membership.

## Final test result (opened once)

Script: `src/06_final_test.py`. Model trained on Dev rows up to 2026-01 (the last Dev month is skipped as the gap), policy frozen as in section 6.

| | Logistic regression | Fewest-visits rule | No action |
|---|---|---|---|
| Calls (coverage) | 505 (19.9%) | 505 (19.9%) | 0 |
| Precision / Recall | 0.576 / 0.385 | 0.501 / 0.335 | n/a |
| **Net saving** | **SAR 31,025 (12,248 per 1,000)** | SAR 25,325 (9,998 per 1,000) | 0 |
| AP / AUC | 0.549 / 0.756 | n/a / 0.717 | n/a |

Logistic minus rule on Test: +2.25 SAR per membership (95% CI 0.85 to 3.67), consistent with validation. The Test lapse rate is 0.298 vs 0.227 in Dev, and mean predicted risk is 0.225: the drift continues and the model under-predicts, especially for monthly members (observed 0.306, predicted 0.166, recall 0.175).

## 9. Responsible use and reproducibility

**Harms from missed cases (false negatives):** members leave without being offered help, each costing SAR 600. The weakest groups (monthly plan, corporate channel) are systematically under-contacted, so retention effort is unevenly distributed. Overall recall is only 0.385 on Test.

**Harms from false alarms (false positives):** each wasted call costs SAR 25 and may annoy a member who was going to renew. About 42% of calls go to members who would have renewed.

**Unnecessary data omitted:** `age` and identifiers are excluded; only 9 behavioural and plan features are used. The model should support staff, not decide alone, and monthly under-prediction should be monitored.

**Validation limitations:**
- Data are **synthetic** with planted leakage; results do not transfer to real clubs.
- **Drift:** the lapse rate rose from about 20% to 30% over time, and monthly-plan lapses jumped in mid-2025. Expanding-window CV only partly reflects this.
- The call success rate (1 in 4) and the 20% capacity are **assumptions** from the brief, not measurements.
- Members repeat across rows; the 1-month gap and the member-level bootstrap reduce, but do not remove, this dependence.
- Only one threshold policy and one weak-slice change were tested.
- The leakage diagnosis for `member_lapse_rate` used all rows (stated in section 4).

**Reproducibility:** Python 3.12, fixed seed **42** and all settings (split date, costs, capacity, minimum effect, model parameters) in `config.yaml`, pinned dependencies in `requirements.txt` (environment lock file).

```bash
git clone https://github.com/Ren-87/SDAIA-ML-Foundations-Model-Evaluation-wadi-capstone.git
cd SDAIA-ML-Foundations-Model-Evaluation-wadi-capstone
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py               # runs steps 01 to 06
```

Run logs: `logs/run.log`. Result tables: `artifacts/results/`. Figures: `figures/`. The commit history shows the work step by step.

## Repository layout

```
config.yaml            all settings (seed, split, costs, capacity, minimum effect)
run_all.py             runs everything in order
requirements.txt       pinned dependencies
data/raw/wadi_renewals.csv
src/utils.py           split, folds, pipelines, cost functions
src/01_framing_baselines.py
src/02_leakage_audit.py
src/03_models_cv.py
src/04_threshold_errors.py
src/05_comparison.py
src/06_final_test.py   the only script that evaluates on Test
notebooks/exploratory_analysis.ipynb
figures/  artifacts/results/  logs/
```
## Course and resources

- [SDAIA Academy](https://github.com/SDAIAAcademy)
- [Course resources (AE-201)](https://github.com/SDAIAAcademy/ae-201)

This project is the capstone of the SDAIA Academy AE-201 course, *Machine Learning Foundations and Model Evaluation*.

# 2. Multivariate models

**Question.** Does combining all 110 factors beat the best single factor, and which model works better?

**Setup.** Logistic regression (standardised factors, missing-value indicators, L2 penalty chosen by inner-fold AUC) and
LightGBM (64 trees, 7-15 leaves, minimum 500 rows per leaf), both on the same purged folds. Tuning on up to 150,000
training rows, refit on all training rows. Held-out results only.

**Pooled held-out results (hit AUC; mean R of all candidates and of the model's top 20% / 10%):**

| Validation · model | Rows | AUC | Mean R, all | Top 20% | Top 10% |
|---|---:|---:|---:|---:|---:|
| Walk-forward · logistic | 455,531 | 0.6886 | +0.2408 | +0.3894 | +0.4136 |
| Walk-forward · LightGBM | 455,531 | 0.6893 | +0.2408 | +0.3194 | +0.3382 |
| Blocked · logistic | 651,538 | 0.6926 | +0.2358 | +0.3657 | +0.3850 |
| Blocked · LightGBM | 651,538 | 0.6966 | +0.2358 | +0.3509 | +0.3919 |

**Findings.**
- The combined model reaches an AUC of about 0.69, against about 0.63 for the best single factor.
- Both models rank equally well by AUC; the logistic model's top quintile earns more R in walk-forward tests
  (+0.39R vs +0.32R) and it is simpler, so it is carried forward.
- Selecting the model's top 20% raises the average outcome from +0.24R to about +0.39R per trade.

# 4. Final model

**Model.** Logistic regression on all 110 factors; inside each training fold the stop/target pair, the penalty and the
ranking rule (expected R or a direct ridge regression of R) are chosen; the next-average stop with the R3 target was
chosen in every fold.

**Held-out results, pooled:**

| Validation | Population | Hit AUC | Score AUC | Mean R, all (median) | Top 20% (median) | Top 10% (median) |
|---|---|---:|---:|---|---|---|
| Walk-forward 2017-2025 | All | 0.6886 | 0.6290 | +0.2408 (−0.5476) | +0.4154 (−0.7235) | +0.5336 (−0.7265) |
| Blocked, 5 folds | All | 0.6926 | 0.6368 | +0.2358 (−0.5389) | +0.4197 (−0.6840) | +0.4854 (−0.7024) |

**Ranking within the same day.** On days with at least five candidates, the model's top 20% beats that day's average by
+0.17R per trade on 63% of days (walk-forward; +0.37R in 2017 and +0.35R in 2021, +0.05R in 2022 and +0.04R in 2024).

**Market breadth.** On days when the share of universe stocks above their 50-day EMA passes the threshold chosen in
training (mostly 60%), candidates average +0.33R against +0.07R on other days.

**Held-out factor-group importance** (drop in top-20% mean R when a group is shuffled, walk-forward average): monthly
pivots 0.108, trend 0.066, volatility/base 0.042, market 0.026, relative strength 0.021, support 0.016, stock type 0.016,
horizontal/falling resistance 0.013, volume 0.008; channel and the chart-pattern groups about 0.

**Findings.**
- The median candidate loses about half its planned risk; the average is positive because of a minority of large
  winners. The model's top picks lean further on those winners (higher mean, lower median).
- The model ranks well across days and within a day, and breadth adds information the factors do not capture.

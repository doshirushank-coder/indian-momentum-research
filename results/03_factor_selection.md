# 3. Factor selection (drop-one test)

**Question.** Can factor groups be removed without hurting out-of-sample results?

**Setup.** 15 factor groups. Each group is removed in turn and the model refit in every blocked fold; a group is kept only
if removing it hurts held-out results in most blocks. Rankings use expected R = p × planned reward/risk − (1 − p).

**Result.** The rule kept only two groups, **trend and relative strength**. That reduced model, however, did worse than
the full model in four of the five blocks on the top-quintile return:

| Test block | All candidates, mean R | Full model, top 20% | Trend + RS only, top 20% |
|---|---:|---:|---:|
| 2012-01-01 | 0.3845 | 0.5849 | 0.5972 |
| 2014-10-12 | 0.1967 | 0.3293 | 0.2515 |
| 2017-07-23 | 0.0086 | 0.1327 | 0.0969 |
| 2020-05-03 | 0.2958 | 0.6153 | 0.3696 |
| 2023-02-12 | 0.2621 | 0.4974 | 0.4063 |

The reduced model's ranking-score AUC of about 0.51 is not a failure to predict hits: its hit-probability AUC is 0.62. The
ranking score multiplies the hit probability by the planned payoff, and distant targets are hit less often, so the two
measures diverge.

**Decision.** The full model with all 15 groups is kept; no second selection round. Removing groups one at a time
understates the value of correlated groups (each can stand in for the others when removed alone).

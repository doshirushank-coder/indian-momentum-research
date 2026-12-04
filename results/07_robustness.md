# 7. Robustness

Basis: price-only prices with dividend cash, frozen rules, ₹10 lakh, frozen model settings (logistic C 0.01, ranking by
predicted R); each run's breadth threshold chosen on its own training years. The holdout is not used.

**Start date.** The walk-forward backtest from each of the 52 weekly start dates in 2017, each to 2025-11-23:

| | CAGR | Max drawdown | Longest losing streak |
|---|---:|---:|---:|
| Worst | 29.5% | −20.1% | 22 |
| 25th percentile | 30.6% | −17.6% | 22 |
| Median | 31.3% | −17.4% | 22 |
| 75th percentile | 32.4% | −17.2% | 21 |
| Best | 35.7% | −17.0% | 13 |

All 52 start dates beat the NIFTY Smallcap 250 TRI over the same dates, by 16.2 to 19.0 points a year.

**Each blocked-CV block traded with a model trained on the other four** (60-session purge, fresh ₹10 lakh):

| Block | CAGR | Max DD | Trades | Mean R | Smallcap 250 TRI CAGR |
|---|---:|---:|---:|---:|---:|
| 2012-01-02 to 2014-10-10 | 42.7% | −6.4% | 238 | +0.87 | 31.0% |
| 2014-10-13 to 2017-07-21 | 17.0% | −21.6% | 290 | +0.47 | 19.5% |
| 2017-07-24 to 2020-04-30 | 7.4% | −5.1% | 83 | +0.92 | −17.0% |
| 2020-05-04 to 2023-02-10 | 45.4% | −8.7% | 271 | +0.81 | 41.6% |
| 2023-02-13 to 2025-11-21 | 28.1% | −14.3% | 239 | +0.72 | 24.7% |

**Trained once, never retrained.**

| Training data | Traded | CAGR | Max DD | Trades | Mean R | Smallcap 250 TRI CAGR |
|---|---|---:|---:|---:|---:|---:|
| 2012-2016 | 2017-01-02 to 2025-11-21 | 28.5% | −26.3% | 1,032 | +0.51 | 16.6% |
| 2020-2025 | 2012-01-02 to 2019-12-31 | 12.8% | −12.9% | 450 | +0.44 | 13.5% |

Yearly return gap of the model trained once on 2012-2016 versus the yearly-retrained model (points): 2017 −12.0, 2018
−10.3, 2019 +4.5, 2020 −7.6, 2021 −5.6, 2022 −15.9, 2023 +12.6, 2024 −10.8, 2025 −10.8.

**Factor stability across 16 models** (5 blocks, 2 train-once windows, 9 walk-forward years). No factor changes
direction in any model. Always in the top 15 with the same direction: close relative to monthly R2 and R1 (higher is
better), close relative to the monthly pivot P (higher is worse), extension above the 50-day SMA, 14-day ATR%, market
breadth, size group, close within 3% above the 50-day WMA (all higher is better); upside to R3 (15 of 16) and distance
below the 52-week high (15 of 16, higher is worse). Group importance when shuffled (mean drop in top-20% R): market
+0.071, pivots +0.060, trend +0.047, volatility/base +0.046, relative strength +0.033; chart-pattern groups about 0.

**Findings.**
- Results depend little on the start date; the median start earns about 31% a year.
- Every block is positive; one in five (2014-2017) trails the small-cap index.
- Without retraining, returns stay well above the index but with a deeper drawdown and no time trend in the gap; a model
  fitted only to 2020-2025 transfers less well to 2012-2019. Yearly retraining is worth keeping.
- The main factors keep their direction across regimes; their rank shifts.

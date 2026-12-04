# 6. Holdout and price-only rerun

**Frozen model** (fixed before any holdout data was read): one model trained on all 651,538 study candidates whose
outcomes were known before 2025-11-24; next-average stop / R3 target, logistic penalty C = 0.01, ranking by predicted R,
breadth threshold 60%. Run once on 2025-11-24 → 2026-11-23, ₹10 lakh, no changes afterwards.

**Holdout result (broker-adjusted prices):** +28.3% (₹10.0 → ₹12.83 lakh), max drawdown −4.0%, 55 trades, longest losing
streak 6, mean R +1.155, median R +0.041, win rate 51%, fully in cash on 55% of days (no trades before 2026).

| Benchmark, same dates | Total return |
|---|---:|
| NIFTY 50 TRI | −1.76% |
| NIFTY 500 TRI | +0.71% |
| NIFTY Midcap 150 TRI | +2.41% |
| NIFTY Smallcap 250 TRI | +6.24% |

Concentration: without its 3 best trades the holdout return is +18.1%; the 5 best trades produced 56% of the profit.

**Price-only rerun.** Broker prices already fold some dividends into prices. The full pipeline was rebuilt on price-only
prices (splits, bonuses, rights, demergers, capital actions; no dividends), with dividends credited as cash, and every
model refit with its original settings:

| | CAGR / return | Max DD | Longest losing streak | Trades | Mean R | Median R | Dividends credited |
|---|---:|---:|---:|---:|---:|---:|---:|
| Backtest 2017-2025, broker prices (₹10 lakh) | 37.1% | −17.2% | 19 | 926 | +0.84 | −0.62 | — |
| Backtest 2017-2025, price-only + dividend cash | 35.7% | −17.0% | 21 | 935 | +0.83 | −0.59 | ₹3,57,186 |
| Holdout, broker prices | +28.3% | −4.0% | 6 | 55 | +1.15 | +0.04 | — |
| Holdout, price-only + dividend cash | +26.0% | −4.3% | 8 | 55 | +1.07 | −0.43 | ₹5,579 |

The price-series change costs about 2.6 points a year; dividend cash adds back about 1.2. No change exceeds 3 points.

**Caveat.** The holdout is semi-clean: rule-based backtests of the same setups had covered that period before the model
study. 55 trades is a small sample.

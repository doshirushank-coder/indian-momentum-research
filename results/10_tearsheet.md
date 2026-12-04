# 10. Tearsheet

Basis: walk-forward backtest 2017-01-02 to 2025-11-21, price-only prices with dividend cash, ₹10 lakh, 10 slots, delivery
costs plus 5 bp slippage. Benchmark NIFTY Smallcap 250 TRI (16.6% CAGR; NIFTY 50 TRI 15.3%, NIFTY 500 TRI 16.1%).

## Returns and risk

| Measure | Value |
|---|---:|
| CAGR | 35.65% |
| After-tax CAGR (20% + 4% cess on yearly net realised gains, paid from the account) | 28.73% |
| Max drawdown | −17.04% (2018-04-30 → bottom 2019-09-19 → recovered 2020-01-14, 624 days) |
| Annualised volatility | 13.33% |
| Sharpe (95% stationary-bootstrap range) | 2.39 (1.57 to 3.20) |
| Sortino | 3.73 |
| Ulcer index | 6.22% |
| Omega (daily, threshold 0) | 1.60 |
| Worst day | −5.33% (2020-08-31) |
| Rolling 12-month return: worst / median / best | −13.5% / +32.0% / +145.1% |
| Rolling 36-month return: worst / median / best | +44.4% / +173.4% / +324.4% |
| Worst / best quarter | −7.06% (Q2 2019) / +32.04% (Q1 2021) |
| Daily VaR / CVaR 95% | 1.16% / 1.88% |
| Daily VaR / CVaR 99% | 2.29% / 3.30% |
| Monthly VaR / CVaR 95% | 3.83% / 4.58% |
| Skew / excess kurtosis (daily) | −0.26 / 4.91 |

## Against the benchmark (monthly, 107 months)

Tracking error 19.6%, information ratio 0.69, beta 0.40, R² 0.34, Treynor 0.80, months beating the index 57.9%, monthly
alpha 2.05% (Newey-West t 4.21).

**Four-factor regression** (IIM Ahmedabad Indian market, size, value, momentum factors; 106 months, R² 0.374): monthly
alpha 1.39% (Newey-West t 2.95), market 0.39, size 0.26, value 0.25, momentum 0.26. Survivorship-adjusted factors give
the same result.

## Trades

935 trades; win rate 40.9%; expectancy ₹14,989 per trade; SQN 8.98 (2.94 with N capped at 100). R percentiles: 5th −2.10,
25th −1.23, median −0.59, 75th +3.54, 95th +5.98. Holding period: median 12 sessions (5th 2, 95th 43). 340 trades (36%)
lost more than the planned 1R (average −1.57R, worst −4.17R), mostly exits triggered at a close and filled at the next
open. Median adverse excursion −1.07R; winners gave back a median 13% of their best open profit before exit.

| Exit reason | Trades | Mean R |
|---|---:|---:|
| R3 target touched | 256 | +4.66 |
| R3 target at the open | 27 | +5.07 |
| Session limit | 12 | +3.55 |
| Close below the 50-day EMA | 341 | −0.47 |
| Close below the next average | 194 | −1.27 |
| Intraday stop | 92 | −1.78 |
| Stop at the open | 13 | −1.88 |

## Capacity and costs

Positions are a median 0.43% and a 95th percentile 2.67% (maximum 8.54%) of the stock's 30-day average traded value. The
95th-percentile position reaches 1% of daily traded value at about a ₹9.6 lakh account, 2% at ₹19.2 lakh and 5% at
₹48 lakh. Costs ran 2.6-4.8% of average equity a year (full years 2017-2024), mostly STT (1.6-2.9%) and slippage (0.8-1.4%); brokerage is zero.

| Extra slippage per side | CAGR | Max drawdown |
|---|---:|---:|
| none | 35.65% | −17.04% |
| 0.25% | 28.71% | −22.96% |
| 0.5% | 22.25% | −29.48% |
| 1% | 10.31% | −40.81% |

## Overfitting and model diagnostics

- 18 portfolio variants tested: probability of backtest overfitting (CSCV, 16 blocks) 0.27; deflated Sharpe ≈ 1.00
  (daily Sharpe 0.151 against a hurdle of 0.038; the variants are highly correlated, so this test is lenient).
- Training vs held-out AUC by walk-forward year: hit-probability AUC 0.71-0.72 in training, 0.66-0.72 held out.
- Calibration (held-out deciles of predicted hit probability vs actual hit rate): 0.030/0.030, 0.124/0.142, 0.268/0.266,
  0.366/0.335 (lowest, middle, ninth and top decile): well calibrated, top decile slightly optimistic.
- No accuracy decay over the 12 months after each January retrain.
- Kelly fraction from trade returns: about 25× the 10% per-position size (half-Kelly about 12×); this assumes independent
  sequential bets and overstates safe size for 10 correlated positions.

## Summary

- **Realistic return:** 35.7% before tax and 28.7% after tax in the backtest; with fills about 0.25% worse per side, as
  is plausible in small caps, roughly 20-25% after costs and tax.
- **Capacity:** small; about ₹10-20 lakh before the largest positions reach 1-2% of daily traded value.
- **Edge:** survives the four-factor regression (alpha 1.39% a month, t 2.95) and the deflated Sharpe; the 27% probability
  of backtest overfitting is moderate.
- **Main risks:** execution cost and slippage in small caps (about 7 CAGR points per extra 0.25% per side); regime
  dependence and long flat spells (624 days under water in 2018-2020); exit gaps beyond the planned stop on 36% of trades.

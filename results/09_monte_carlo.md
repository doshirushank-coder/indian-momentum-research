# 9. Monte Carlo risk ranges

**Basis.** Walk-forward backtest 2017-2025, price-only prices with dividend cash, ₹10 lakh, 935 trades. 10,000 paths per
method.

**Methods.** (1) reshuffle the trades; (2) resample trades with replacement; both applied sequentially at 10% of equity
per trade on the actual calendar of exit dates; (3) monthly block bootstrap of daily returns (whole calendar months kept
intact, 108-month paths). A supplementary trade-month bootstrap (whole months of trades kept together) measures losing
streaks with clustering preserved.

**Which method to trust.** Trade-level reshuffling and resampling treat trades as independent, but losses cluster in weak
markets: those methods place the actual history at the extreme (max drawdown −17.0% at the 0th percentile, losing streak
21 at the 99.5th) and understate risk. Reshuffling cannot change the final value at all. The monthly block bootstrap keeps
weak spells together and places the actual history in the normal range (CAGR 51st percentile, drawdown 13th).

**Monthly block bootstrap (9-year paths):**

| Measure | 5th | 25th | Median | 75th | 95th | Actual | Actual percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAGR | 24.30% | 30.66% | 35.49% | 40.40% | 47.76% | 35.65% | 50.9% |
| Max drawdown | −19.42% | −15.36% | −13.30% | −11.75% | −9.77% | −17.04% | 12.9% |
| Longest time under water (days) | 165 | 222 | 280 | 365 | 554 | 624 | 97.3% |
| Worst 12-month return | −14.08% | −6.98% | −1.87% | 3.29% | 10.73% | −13.94% | 5.2% |

| Event | Probability |
|---|---:|
| Max drawdown worse than −20% / −25% / −30% | 4.02% / 0.48% / 0.04% |
| Any losing calendar year | 16.81% |
| Two losing years in a row | 0.29% |
| 9-year total below the Smallcap 250 TRI (16.6% a year) | 0.14% |

Losing streak (trade-month bootstrap): median 17, 95th percentile 26, actual 21 (78th percentile); P(≥ 25) 7.7%,
P(≥ 30) 1.1%.

**Normal range and warning levels.** A drawdown of −15% to −20%, about a year under water and streaks of around 20 losing
trades are within normal behaviour. Outside the normal range (beyond the 5th/95th percentile): a drawdown worse than −20%
(beyond −25% suggests something is broken rather than bad luck), 27 or more consecutive losing trades, more than about 18
months under water, a rolling 12-month return below −14%, or two losing calendar years in a row.

**Caveat.** The trade-based paths use a simplified sequential model, which overstates CAGR by 2.6 points on the actual
order. All paths are built from 2017-2025 behaviour.

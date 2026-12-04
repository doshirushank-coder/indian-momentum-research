# 5. Portfolio rules

**Question.** How does the frozen model trade as a portfolio, which market rule works best, and which fixed rules matter?

**Setup.** Walk-forward scores 2017-01-01 to 2025-11-23, ₹1 crore, 10 slots of 10%, at most 4 per sector, delivery costs
plus 5 bp slippage, cash at 0%. Prices in this study: broker-adjusted (before the price-only rerun, see study 6).

**Market rules:**

| Rule | Total return | CAGR | Max DD | Longest losing streak | Trades | Days fully in cash | Mean R | Median R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No gate | +1,524% | 36.8% | −40.5% | 52 | 1,602 | 1.9% | +0.49 | −0.70 |
| **Breadth ≥ training threshold** | **+1,547%** | **37.0%** | **−16.9%** | **19** | 926 | 17% | **+0.84** | −0.62 |
| Advance/decline | +1,230% | 33.8% | −22.0% | 28 | 1,336 | 0.8% | +0.53 | −0.69 |
| Advance/decline + sector exception | +1,388% | 35.5% | −24.2% | 28 | 1,386 | 0.8% | +0.57 | −0.68 |

NIFTY 50 TRI over the period: +255%.

- Trades taken on days the breadth gate would skip earned +225R in total (958R of gains, 733R of losses), +0.24R each; at
  portfolio level the gate matched the ungated return while cutting the drawdown from −40.5% to −16.9%.
- The 338 trades admitted by the sector exception averaged +0.27R but lost ₹19 lakh in total and lost money in 5 of 9 years.

**Fixed rules switched off one at a time (breadth gate):**

| Rule switched off | CAGR | Max DD | Trades | Mean R | Median R |
|---|---:|---:|---:|---:|---:|
| None (all rules on) | 37.1% | −16.9% | 926 | +0.84 | −0.62 |
| Stage 2 | 37.7% | −16.0% | 963 | +0.85 | −0.54 |
| 3% support band | 21.7% | −35.7% | 934 | +0.38 | −0.96 |
| 8% maximum loss | 33.1% | −14.8% | 938 | +0.81 | −0.64 |
| Reward/risk ≥ 2 | 37.5% | −16.9% | 929 | +0.83 | −0.60 |
| Exit below the 50-day EMA | 33.9% | −16.0% | 831 | +0.87 | −0.98 |

**Findings.** The breadth gate is the best market rule. The support band is the most important fixed rule; the 8%
maximum loss and the 50-day EMA exit add about 3-4 points a year; reward/risk ≥ 2 changes little because the ranking
already avoids low payoffs; the small gain from dropping Stage 2 comes from signals the model never saw in training.

# Final frozen strategy rules

The rules below were fixed before the holdout and the forward test. Nothing was changed after seeing either.

## Signals (at the daily close)

1. Stock is in the liquidity universe (see [methodology](methodology.md)).
2. Stage 2: close above a rising 200-day SMA; 50-day EMA above the 200-day SMA.
3. Close within 0–3% above a support (lower channel line, channel rider average, monthly pivot P, 21-day EMA,
   50-day WMA or 50-day EMA).
4. 50-day average ATR ≥ 1.25% of price.
5. Planned stop and target valid at the close: reward/risk ≥ 2, stop at least 1 × ATR and at most 8% below the close.

## Ranking

All candidates of the day are scored by the frozen model (110 factors, logistic regression with L2 penalty C = 0.01;
ranking by predicted R, "direct R"). Free slots are filled with the highest-scored candidates.

## Market gate

Trade only on days when at least **60%** of universe stocks close above their 50-day EMA (breadth). When the gate is
off, no new entries; open positions are managed normally. The 60% threshold was the value the training data chose.

## Portfolio

- ₹10 lakh starting capital; **10 slots of 10% of equity** each, sized at the entry open; at most **4 positions per
  sector**; one position per stock; cash earns 0%.
- Entry at the next session's open; no entry if the open is at or above the target.

## Exits

| Exit | Rule |
|---|---|
| Hard stop | 8% below the signal close, intraday |
| Next-average stop | a close below the next moving average under price (at least 1 × ATR below the signal close), sold at the next open |
| Trend exit | a close below the 50-day EMA, sold at the next open |
| Target | monthly pivot resistance R3, intraday (or at the open if it gaps above) |
| Time | 60 sessions after entry, at the close |

## Costs and data basis

Zerodha delivery charges plus 5 bp slippage per side; price-only adjusted prices; dividends credited as cash on the
ex-date for shares held at the previous close.

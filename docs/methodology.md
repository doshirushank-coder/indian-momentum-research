# Methodology

Research on long-only, delivery (overnight) momentum trading in Indian equities (NSE and BSE). Everything is
point-in-time: a signal on day *t* uses only data available at the close of *t*, and trades execute at the next open.

## 1. Data

- **Prices.** Daily candles for every NSE and BSE equity, including delisted stocks, 2011 onward. Sources: a broker
  historical-data API for history, and the exchanges' public daily bhavcopy files for gaps, delisted names and the
  forward period. Index candles for the NIFTY family; total-return indices (TRI) from niftyindices.com.
- **One series per company.** BSE prices are used before a company's first NSE trading day and NSE prices from that day
  on (never BSE after the switch); volume always comes from the same exchange as the price.
- **Cleaning.** Bad candles are flagged, not deleted. Corporate-action days (splits, bonuses, rights, demergers,
  schemes) are matched against the exchanges' corporate-action files; unexplained price jumps are excluded from returns.
- **Corporate-action adjustment.** Two adjusted series are built from native exchange prices:
  - *price-only* (used by the final strategy): splits, bonuses and consolidations by their share ratios; rights by the
    theoretical ex-rights price from the issue terms (no adjustment when the issue price is at or above the market price);
    demergers by the special pre-open session price (the ex-date return is close ÷ open); schemes and capital reductions
    without measurable terms keep a 0% return on the event day. No dividend adjustment.
  - *total-return*: the same plus cash dividends, reinvested on the ex-date as NSE's TRI does: (close + D) / previous
    close.
  Any event-day return beyond the ±20% circuit band is treated as unexplained and not applied.
  Dividends are credited to the portfolio as cash on the ex-date for shares held at the previous close.

## 2. Universe

A liquidity universe rebuilt every day from information available on that day only:

- liquidity = median daily traded value over the last 60 sessions up to *t − 1*;
- enter above the 72nd percentile (about ₹3 crore/day at the reference date), leave below the 68th percentile
  (about ₹2 crore), with a hard floor of ₹25 lakh/day;
- at least 60 days of history, traded in the last 20 sessions; SME-board stocks excluded while on the SME board;
- delisted stocks stay in the data until they stop trading (no survivorship bias).

Index-based studies use historical index membership, never today's lists.

## 3. Setups (candidate stock-days)

A stock-day is a candidate when the stock is

1. **in Stage 2**: close above a rising 200-day SMA (higher than 20 sessions ago) and the 50-day EMA above the 200-day SMA;
2. **within 0–3% above a support**: the lower line of a fitted price channel, the channel's "rider" moving average, the
   monthly pivot P, the 21-day EMA, the 50-day WMA or the 50-day EMA;
3. **volatile enough**: 50-day average ATR at least 1.25% of price.

689,124 candidate stock-days (2,018 stocks) from 2012 to the study cutoff.

## 4. Labels

Each candidate is labelled with a grid of exits, entry at the next open, 60-session horizon:

- stops: 1, 1.5, 2, 2.5 × ATR, or a close below the next moving average (sold at the next open); every stop at least
  1 × ATR and at most 8% below the signal close;
- targets: 2, 3, 4, 5 × ATR or the monthly pivot resistances R1, R2, R3;
- **hit** = target reached before stop; **R** = realised return after delivery costs and slippage ÷ planned risk;
- fixed rules (not tested): reward/risk ≥ 2 at the signal close; exit on a close below the 50-day EMA; no entry if the
  open is already at or above the target.

The stop/target pair is chosen inside each training fold; the next-average stop with the R3 target was chosen in every fold.

## 5. Factors

110 factors in 15 groups measured at the signal close: trend, relative strength, channel, support, volume, monthly
pivots, volatility/base, five chart-pattern groups (base, flag, double bottom, inverse head and shoulders, horizontal
and falling resistance), market (breadth, sector and size index momentum), stock type and other. See
[factors.md](factors.md).

## 6. Models

- Logistic regression (standardised factors, missing-value indicators, L2 penalty chosen by inner-fold AUC) for the hit
  probability *p*.
- A ranking score chosen inside each training fold between expected R = *p* × planned reward/risk − (1 − *p*) and a
  ridge regression of R itself ("direct R").
- Gradient boosting (LightGBM) as a comparison model and for partial-dependence diagnostics.

## 7. Validation

- **No random splits.** Two schemes, both reported out of sample only:
  - blocked 5-fold cross-validation over contiguous time blocks (2012-01-01, 2014-10-12, 2017-07-23, 2020-05-03,
    2023-02-12 to the cutoff) with a 60-session purge on both sides of each test block;
  - walk-forward: train on all earlier years (60-session purge), test the next calendar year, 2017 onward.
- Scalers, feature choices and hyperparameters are fitted on training data only.
- **Study cutoff 2025-11-23.** Data after it (to 2026-11-23) is the holdout, used once, after the strategy was frozen.
  The holdout is semi-clean: earlier rule-based backtests of the same setups had covered that period.
- Every portfolio variant tried is counted (multiple-testing record), and the deflated Sharpe ratio and the probability of
  backtest overfitting are reported.

## 8. Costs

Zerodha equity-delivery charges: zero brokerage, STT 0.1% on buy and sell, exchange and SEBI fees, GST, stamp duty on
buys, depository charge per sell, plus 5 bp slippage per side. Costs are always on.

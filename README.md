# Indian momentum research

A research project on **long-only swing momentum in Indian equities** (NSE and BSE): which entry setups work, how to rank
them with a simple machine-learning model, and how the resulting strategy behaves as a portfolio once costs, taxes,
capacity and overfitting are taken into account. Daily data, delivery (overnight) trades only, no shorting.

> **Disclaimer.** This is historical research for education only. It is **not investment advice** and not a
> recommendation to buy or sell any security. Backtests and a one-year holdout are not guarantees of future results;
> real trading involves costs, slippage, taxes and risks that a backtest can only approximate.

## The strategy in one paragraph

Every day, the strategy looks for stocks in a long-term uptrend (Stage 2) that have pulled back to within 3% of a support
level (a channel line, a moving average or the monthly pivot), with enough volatility to be worth trading. A logistic
regression on 110 factors ranks these candidates by expected outcome. When at least 60% of liquid stocks are above their
50-day average (market breadth), it buys the top-ranked names at the next open, ten positions of 10% each, at most four
per sector. Each trade has a stop at the next moving average (between 1 ATR and 8% below the entry signal) and a target at
the monthly pivot resistance R3, and exits on a close below the 50-day EMA or after 60 sessions. See
[docs/strategy_rules.md](docs/strategy_rules.md).

## Headline results

Walk-forward backtest, 2017-01-02 to 2025-11-21 (each year scored by a model trained only on earlier years), ₹10 lakh,
price-only prices with dividends credited as cash, Zerodha delivery costs plus 5 bp slippage:

| | Strategy | NIFTY Smallcap 250 TRI |
|---|---:|---:|
| CAGR | 35.7% | 16.6% |
| CAGR after 20.8% short-term gains tax | 28.7% | — |
| Max drawdown | −17.0% | — |
| Sharpe (95% range) | 2.39 (1.57-3.20) | — |
| Trades / win rate | 935 / 40.9% | — |
| Four-factor alpha (market, size, value, momentum) | 1.39% a month, t = 2.95 | — |

Holdout (2025-11-24 to 2026-11-23, run once after the model was frozen): +26.0% on price-only prices with dividend cash
(+28.3% on broker-adjusted prices), max drawdown −4.3%, 55 trades, against +6.2% for the Smallcap 250 TRI and −1.8% for
the NIFTY 50 TRI.

With fills 0.25% worse per side than modelled, the backtest CAGR falls to 28.7% and the drawdown deepens to −23.0%. A
realistic planning figure after costs and tax is roughly 20-25% a year. Full details: [results/10_tearsheet.md](results/10_tearsheet.md).

## How it works

1. **Data** — daily candles for every NSE/BSE equity including delisted stocks; one stitched series per company; bad
   candles flagged; corporate actions matched to the exchanges' files; price-only and total-return adjusted series.
2. **Universe** — a point-in-time liquidity universe (median traded value over 60 sessions, entry/exit percentiles,
   ₹25 lakh/day floor). No survivorship bias.
3. **Setups** — Stage 2 stocks within 3% above a support; 689,124 candidate stock-days, 2012-2025.
4. **Labels** — a grid of stops and targets; hit = target before stop within 60 sessions; R after costs.
5. **Factors** — 110 factors in 15 groups ([docs/factors.md](docs/factors.md)).
6. **Validation** — purged blocked 5-fold cross-validation and yearly walk-forward; a study cutoff and a one-time holdout.
7. **Portfolio** — an event-driven daily simulator with position, sector and cash rules and itemised costs.

Method details: [docs/methodology.md](docs/methodology.md).

## What worked

- **Combining factors.** The model's held-out AUC is about 0.69 against 0.63 for the best single factor; its top 20% of
  candidates average about +0.42R against +0.24R for all candidates ([results/04_final_model.md](results/04_final_model.md)).
- **A market-breadth gate.** Trading only when ≥ 60% of stocks are above their 50-day EMA kept the return and cut the
  drawdown from −40.5% to −16.9% ([results/05_portfolio_rules.md](results/05_portfolio_rules.md)).
- **The 3% support band, the 8% maximum loss and the 50-day EMA exit** each add return or reduce risk.
- **Stable factors.** Price versus the monthly pivots, trend extension, volatility and breadth keep the same direction in
  all 16 models tested across regimes ([results/07_robustness.md](results/07_robustness.md)).
- **Robust to start date and block.** 52 different 2017 start dates all beat the small-cap index; every
  cross-validation block is positive.

## What didn't

- **Chart patterns** (flags, double bottoms, inverse head and shoulders, bases) added almost nothing out of sample.
- **Removing factor groups** one at a time pointed to a much smaller model that did worse; the full model was kept
  ([results/03_factor_selection.md](results/03_factor_selection.md)).
- **Alternative market gates** — looser or stricter breadth thresholds, an advance/decline gate, a sector exception and two
  "recovering breadth" rules — none beat the 60% gate under a rule fixed in advance
  ([results/08_breadth_variants.md](results/08_breadth_variants.md)).
- A model trained once on 2012-2016 and never retrained still worked but with a deeper drawdown; a model trained on recent
  years transferred poorly to older ones.

## Weaknesses

- **Execution sensitivity.** About 18× annual turnover; each extra 0.25% of slippage per side costs about 7 points of CAGR.
- **Small capacity.** The largest 5% of positions reach 1% of a stock's daily traded value at about a ₹10 lakh account and
  5% at about ₹48 lakh.
- **Regime dependence.** Returns concentrate in strong markets; flat spells are long (624 days under water in 2018-2020).
- **Losses beyond the plan.** 36% of trades lost more than the planned risk, mostly exits filled at the next open.
- **Moderate overfitting risk.** 18 portfolio variants were tested; probability of backtest overfitting 0.27.
- **Semi-clean holdout** of 55 trades; rule-based backtests of the same setups had covered that period earlier.
- **Data limits.** Broker-adjusted history before the price-only rebuild; corporate actions without measurable terms are
  left unadjusted; BSE-only history is not dividend-adjusted.

Risk ranges and warning levels: [results/09_monte_carlo.md](results/09_monte_carlo.md).

## Repository structure

```
config/            study, universe, feature and strategy settings
src/
  data/            downloads, exchange files, cleaning, stitching, corporate-action adjustment
  universe/        point-in-time liquidity universe
  features/        indicators, pivots, volume, RS rating, channels, patterns, sector and size momentum, breadth inputs
  models/          candidates, labels, factors, validation, single-factor, multivariate, final and refit models
  backtest/        costs, simulators, portfolio engine, variants, Monte Carlo, tearsheet
  strategies/      rule-based setup definitions
tests/             unit and point-in-time tests (pytest)
docs/              methodology, strategy rules, factor dictionary
results/           one summary per study (01-10)
```

## How to rebuild

Market data is **not included**. You need your own access:

- a [Zerodha Kite Connect](https://kite.trade) API subscription for historical candles (put `KITE_API_KEY` and
  `KITE_API_SECRET` in a local `.env`, never commit it);
- the exchanges' public daily files (NSE/BSE bhavcopy, NSE corporate-action and price-band archives) and niftyindices.com
  total-return indices, downloaded by the scripts in `src/data/`;
- optionally the IIM Ahmedabad Indian four-factor data for the factor regression.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # tests needing the full data build are skipped without it

# data (in order)
python -m src.data.instruments && python -m src.data.securities
python -m src.data.download --interval day --all          # broker daily candles (resumable)
python -m src.data.bhavcopy download && python -m src.data.bhavcopy build
python -m src.data.nse_archive actions && python -m src.data.nse_archive bands
python -m src.data.tri
python -m src.data.stitch && python -m src.data.quality_build
python -m src.universe.build
python -m src.data.adjusted && python -m src.data.adjusted_tr --price-only

# features, candidates, labels, factors
python -m src.features.core && python -m src.features.pivots && python -m src.features.volume
python -m src.features.rs_rating && python -m src.features.channel --section channel_tuned
python -m src.models.candidates && python -m src.models.labels && python -m src.models.factors

# studies
python -m src.models.single_factors && python -m src.models.multivariate
python -m src.models.dropone && python -m src.models.final_model
python -m src.backtest.ml_portfolio --rule all
```

Each script documents its options with `--help`; most steps are resumable. A full build takes several hours on a laptop.

## License

MIT — see [LICENSE](LICENSE).

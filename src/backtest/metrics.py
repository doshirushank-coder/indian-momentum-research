"""Performance statistics computed from the same cash ledger as portfolio NAV."""
import numpy as np
import pandas as pd


def round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each flat-to-flat position, with net P&L recognized on its exit."""
    ticker = fills["instrument"]
    # Each entry from flat starts a new episode, including after a full exit.
    entry = fills["position"] == fills["shares"]
    episode = entry.groupby(ticker).cumsum()
    trades = fills.groupby([ticker, episode.rename("episode")], sort=False).agg(
        entry_date=("date", "first"), exit_date=("date", "last"),
        net_pnl=("cash_flow", "sum"), remaining=("position", "last"),
    )
    return trades.loc[trades["remaining"] == 0].reset_index().drop(columns=["remaining", "episode"])


def _summary(bars, fills, trips, opening_date, opening_equity, periods):
    equity = bars["equity"]
    returns = bars["return"].dropna()
    days = (equity.index[-1].date() - opening_date.date()).days
    ratio = equity.iloc[-1] / opening_equity
    volatility = returns.std(ddof=1) * np.sqrt(periods)
    downside = np.sqrt(returns.clip(upper=0).pow(2).mean() * periods)
    annual_mean = returns.mean() * periods
    peaks = equity.cummax().clip(lower=opening_equity)
    return {
        "total_return": ratio - 1,
        "cagr": ratio ** (365.25 / days) - 1 if days else np.nan,
        "volatility": volatility,
        "sharpe": annual_mean / volatility if volatility > 0 else np.nan,
        "sortino": annual_mean / downside if downside > 0 else np.nan,
        "max_drawdown": (equity / peaks - 1).min(),
        "win_rate": (trips["net_pnl"] > 0).mean(),
        "number_of_trades": len(trips),
        "number_of_fills": len(fills),
        "turnover": bars["turnover"].sum(),
        "total_cost": fills["total_cost"].sum(),
    }


def performance(bars, fills, trips, initial_cash, periods):
    """Full-period and year-by-year statistics, carrying prior year-end equity.

    Risk ratios use zero cash/risk-free return and zero downside target.
    Drawdowns are signed fractions. Turnover sums gross fill value divided by
    prior closing equity per bar. Open trades enter NAV and close only on a fill.
    """
    start = bars.index[0]
    overall = _summary(bars, fills, trips, start, initial_cash, periods)
    yearly = {}
    opening_equity = initial_cash
    for year, group in bars.groupby(bars.index.year):
        annual_fills = fills.loc[fills["date"].dt.year == year]
        exits = trips.loc[trips["exit_date"].dt.year == year]
        yearly[year] = _summary(group, annual_fills, exits, start, opening_equity, periods)
        start, opening_equity = group.index[-1], group["equity"].iloc[-1]
    return pd.Series(overall), pd.DataFrame.from_dict(yearly, orient="index").rename_axis("year")

"""Write the exchange stitching research-period coverage and rights-issue audit from local daily prices."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import RESEARCH_CUTOFF, load
from src.data._storage import atomic_output
from src.data.stitch import ROOT, TZ, read_daily

# Event metadata and theoretical price factors from published exchange circulars.
RIGHTS = [
    ("RELIANCE", "2020-05-13", 0.99061, 1479.25, "https://nsearchives.nseindia.com/content/circulars/FAOP44356.pdf"),
    ("IDEA", "2019-03-29", 0.604, 29.0, "https://www.msei.in/SX-Content/Circulars/2019/March/Circular-7473.pdf"),
    ("M&MFIN", "2020-07-22", 0.609697, 227.90, "https://www.msei.in/SX-Content/Circulars/2020/July/Circular-9256.pdf"),
    ("BHARTIARTL", "2021-09-27", 0.981571, 739.40, "https://archives.nseindia.com/content/circulars/FAOP49720.pdf"),
]


def ratio_windows(other: pd.Series, nse_daily: pd.Series, event: pd.Timestamp):
    ratio = other[other > 0].div(nse_daily[nse_daily > 0]).dropna().sort_index()
    before = ratio[ratio.index < event].tail(20)
    after = ratio[ratio.index >= event].head(20)
    if len(before) < 20 or len(after) < 20:
        return "insufficient pairs"
    return f"{before.median():.5f} / {after.median():.5f}"


def rights_table(data: Path, hourly: Path | None):
    table = [
        "| Security and ex-date | Published factor | Official cum-close × factor | Kite NSE / BSE cum-closes | BSE daily / NSE daily, before / after | "
        "NSE last hourly close / NSE daily, before / after |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for symbol, day, factor, official_cum_close, url in RIGHTS:
        event = pd.Timestamp(day, tz=TZ)
        daily = {}
        for exchange in ["NSE", "BSE"]:
            path = data / "raw/day" / f"{exchange}_{symbol}.parquet"
            if path.is_file():
                daily[exchange] = read_daily(path).set_index("date").close
        cum_closes = "unavailable"
        daily_ratio = "unavailable"
        hourly_ratio = "unavailable"
        if daily.keys() >= {"NSE", "BSE"}:
            daily_ratio = ratio_windows(daily["BSE"], daily["NSE"], event)
            common = pd.concat(daily, axis=1, join="inner").dropna().sort_index()
            previous = common.loc[common.index < event].tail(1)
            if len(previous) and event - previous.index[0] <= pd.Timedelta(days=5):
                cum_closes = f"{previous.NSE.iat[0]:.2f} / {previous.BSE.iat[0]:.2f}"
        if hourly and (path := hourly / f"NSE_{symbol}.parquet").is_file() and "NSE" in daily:
            frame = read_daily(path).sort_values("date")
            last = frame.groupby(frame.date.dt.normalize()).close.last()
            hourly_ratio = ratio_windows(last, daily["NSE"], event)
        table.append(f"| [{symbol}, {day}]({url}) | {factor:.6f} | {factor * official_cum_close:.2f} | "
                     f"{cum_closes} | {daily_ratio} | {hourly_ratio} |")
    return "\n".join(table)


def write_report(data, results, hourly=None):
    audit = pd.read_csv(results / "stitch_by_isin.csv")
    cfg = load()["stitch"]
    totals = audit[audit.rows.gt(0)]
    counts = totals.switch_calibration.value_counts()
    flags = totals.price_gap_flag.eq(True).sum()
    pre = totals.pre_nse_years.dropna()
    sme = totals.pre_main_sme_years.dropna()
    listing = totals.listing_check.value_counts()
    fills = audit.archive_fill.value_counts()
    unstable = audit.loc[audit.archive_fill.eq("unstable")].sort_values("isin")
    unstable_table = "Every candidate had a stable archive factor."
    if len(unstable):
        master = pd.read_parquet(data / "processed/securities.parquet", columns=["isin", "chosen_symbol"])
        unstable_table = "\n".join([
            "| ISIN | Symbol | Reason |", "|---|---|---|",
            *(f"| {row.isin} | {row.chosen_symbol} | {row.archive_fill_reason} |"
              for row in unstable.merge(master, on="isin", validate="one_to_one").itertuples()),
        ])
    def years(sample):
        return f"{sample.mean():.3f}" if len(sample) else "n/a"
    report = f"""# the exchange stitching daily history through {RESEARCH_CUTOFF}

| Research-period coverage | Result |
|---|---:|
| ISIN files in `data/processed/day/` | {len(totals):,} |
| Daily candles | {int(totals.rows.sum()):,} |
| Master or archive ISINs with no research-period candles | {len(audit) - len(totals):,} |
| Companies gaining BSE history before NSE | {len(pre):,} |
| Mean calendar years gained among those companies | {years(pre)} |
| ISINs with dated SME candles | {totals.sme_rows.gt(0).sum():,} |
| Observed SME-to-main migrations | {totals.migration_date.notna().sum():,} |
| ISINs gaining leading SME history before observed main-board trading | {len(sme):,} |
| Mean calendar years gained among those ISINs | {years(sme)} |
| Candles with dated SME evidence | {int(totals.sme_rows.sum()):,} |
| Candles whose historical board segment is unknown | {int(totals.unknown_segment_rows.sum()):,} |
| ISINs flagged for a close-price gap | {flags:,} |
| Master ISINs with a dated NSE symbol/ISIN conflict | {totals.isin_conflict_rows.gt(0).sum():,} |
| Selected Kite NSE rows with that conflict | {int(totals.isin_conflict_rows.sum()):,} |
| Official listing-date matches / mismatches / unavailable for an observed NSE listing | {listing.get('match', 0):,} / {listing.get('mismatch', 0):,} / {listing.get('unavailable', 0):,} |

[Per-ISIN audit](stitch_by_isin.csv) includes first observed NSE dates, official comparison status,
history gains, both overlap counts, median and maximum price gaps, switch factors and their stability.
Calendar years gained use elapsed days divided by 365.2425. An ongoing SME-only listing has no
observed main-board baseline. Migration dates are first observed main-board sessions following
dated SME evidence. A gap in archive coverage can delay that observation.

## Inputs and dated evidence

Kite files come from today's security master; the delisted-stock recovery archive candles enter by ISIN. Every Kite NSE
candle is checked against `data/processed/nse_sessions.parquet`, NSE's own bhavcopy for every ISIN
(`python -m src.data.bhavcopy sessions`).

| Dated evidence | Result |
|---|---:|
| Kite NSE rows confirmed (current ISIN traded on NSE that day) | {int(totals.identity_confirmed_rows.sum()):,} |
| Kite NSE rows of the same company under an earlier ISIN (`identity = old_isin`) | {int(totals.identity_old_isin_rows.sum()):,} in {totals.identity_old_isin_rows.gt(0).sum():,} ISINs |
| Rows in old-ISIN files marked `superseded_by` (the liquidity universe must not count them twice) | {int(totals.superseded_rows.sum()):,} in {totals.superseded_rows.gt(0).sum():,} files |
| Kite NSE rows whose symbol belonged to another security (`mismatch`) | {int(totals.identity_mismatch_rows.sum()):,} in {totals.identity_mismatch_rows.gt(0).sum():,} ISINs |
| Kite NSE rows with no archive evidence (`unverified`) | {int(totals.identity_unverified_rows.sum()):,} |
| Kite NSE rows dropped: dated before the security's first NSE archive record | {int(audit.pre_listing_kite_rows_dropped.fillna(0).sum()):,} in {audit.pre_listing_kite_rows_dropped.fillna(0).gt(0).sum():,} ISINs |
| Rows with a dated board segment (NSE bhavcopy series SM/ST = SME, or archive source) | {int(totals.segment_from_bhavcopy_rows.sum()):,} |
| BSE rows set SME because the listing is BSE SME today (migration only goes SME → main) | {int(totals.segment_assumed_rows.sum()):,} |
| Rows with unknown segment (mostly BSE main-board listings; no BSE archive) | {int(totals.unknown_segment_rows.sum()):,} |
| Listing check: match / listed before 2011 / mismatch / no official date | {listing.get('match', 0):,} / {listing.get('listed_before_history', 0):,} / {listing.get('mismatch', 0):,} / {listing.get('unavailable', 0):,} |

Same-company test (`_same_security`): rank correlation ≥ 0.7 of non-overlapping 5-session returns,
because Kite rounds back-adjusted prices (BAJFINANCE 2011 shows as ₹7.0) and stray rows at a split can
make the plain correlation useless. Too few sessions → `unverified`. On 300 random unrelated pairs it
judged none the same. Listing dates come from the securities list archived NSE main and SME lists by default.
Listing mismatches: {int(((totals.listing_check == 'mismatch') & (totals.listing_gap_days < 0)).sum()):,} have NSE data before the official date
({int(((totals.listing_check == 'mismatch') & (totals.listing_gap_days < 0) & (totals.sme_rows > 0)).sum()):,} of them have SME-period rows: the list gives the main-board date) and
{int(((totals.listing_check == 'mismatch') & (totals.listing_gap_days > 0)).sum()):,} start after it (first NSE candle later than listing). BSE has no dated archive here, so BSE main-board rows keep an unknown
segment; the liquidity universe must decide how to treat them.

## Price continuity and volume

### NSE archive fills before Kite NSE starts

| Archive fill audit | Result |
|---|---:|
| Filled ISINs / unstable ISINs / no candidate period | {fills.get('filled', 0):,} / {fills.get('unstable', 0):,} / {fills.get('none', 0):,} |
| Archive trades on the adjusted BSE basis | {int(audit.archive_rows_filled.sum()):,} |
| Accepted factor segments | {int(audit.archive_factor_segments.sum()):,} |
| BSE rows retained in long NSE gaps / affected ISINs | {int(audit.bse_gap_rows.sum()):,} / {audit.bse_gap_rows.gt(0).sum():,} |

For each current ISIN with archive trades before its first retained Kite NSE candle, pair archive
and Kite BSE closes by date. A change of at least {cfg['archive_step_ratio']:.2f}× between adjacent
pairs and between the median levels on either side starts a segment. A step across unpaired archive
trades is unresolved. Each segment needs {cfg['archive_min_pairs']} positive pairs,
{cfg['archive_required_share']:.0%} within {cfg['archive_pair_tolerance']:.0%} of its median and all
within {cfg['archive_max_deviation']:.0%}. A failed segment preserves the previous source selection
for the entire ISIN, including any existing SME archive rows.

Filled OHLC is divided by the segment median (`archive_factor`) and volume multiplied by it.
`volume_nse` keeps the original share count. The product of close and volume therefore preserves
the archived traded value. Segment medians and gap classifications use the completed archive period
and describe retrospective reconstruction. Before the first Kite NSE candle, `prices_asof` returns
the selected archive trades at their original prices and volumes and defers an open BSE gap until NSE
trading resumes. Use the price basis and link flags when computing returns.

#### Unstable ISINs

{unstable_table}

### Exchange selection and calibration

During an accepted archive fill, BSE rows between consecutive NSE trades through the first Kite NSE
day are retained when more than {cfg['archive_gap_sessions']} exchange-wide NSE sessions intervene.
These rows carry `bse_in_nse_gap`. Shorter gaps stay absent. Each row carries its own exchange volume
and the available raw venue volumes.
`volume_warmup` covers the first {cfg['volume_warmup_sessions']} selected NSE sessions after
a BSE period and restarts after each long gap. `volume_feature` masks the computed feature on those sessions. Liquidity uses
native close and volume throughout.

The price check uses positive overlapping closes with the same feed. For each feed it measures
the median and maximum of |NSE / BSE − 1|. An ISIN is flagged if either feed exceeds
{cfg['median_gap']:.2%} for the median or {cfg['single_day_gap']:.2%} on any single day.
There were {int(totals.kite_pairs.sum()):,} comparable Kite pairs and {int(totals.bhav_pairs.sum()):,}
archive pairs. A missing overlap produces empty gap statistics.

The audit measures the median NSE / BSE close ratio during the first {cfg['overlap_sessions']}
NSE sessions on the calibration feed. For accepted fills the window starts at the first Kite NSE
candle and uses Kite prices on both venues. Calibration requires
{cfg['min_overlap_pairs']} valid pairs and maximum relative deviation from the median of
at most {cfg['max_ratio_deviation']:.2%}. It found {counts.get('stable', 0):,} stable switches,
{counts.get('unstable', 0):,} unstable, {counts.get('insufficient_overlap', 0):,} with insufficient
overlap, and {counts.get('incompatible_basis', 0):,} crossing adjustment bases.

**What the {flags:,} price-gap flags mean.** Of the flagged ISINs, {totals[totals.price_gap_flag.eq(True) & totals.bse_rows_used.eq(0)].shape[0]:,}
never use BSE prices (dual-listed from the start or NSE-only), so the flag is a data-quality note
only. `gap_type` = `level` (median gap above the limit: Kite adjusted the two exchanges differently,
e.g. RELIANCE before 2020) or `spikes` (only single days above {cfg['single_day_gap']:.0%}; cause not yet
checked). For switch stocks, `bse_returns_usable` says whether returns across the switch can
be used: {int(totals.bse_returns_usable.eq(True).sum()):,} yes, {int(totals.bse_returns_usable.eq(False).sum()):,} no
(unstable ratio more than {cfg['median_gap']:.1%} from 1, e.g. GOYALALUM ×10 at a face-value split, where
Kite adjusted NSE and BSE differently; a stable ratio is rescaled, e.g. TMPV ×4.9). Traded value (the liquidity universe) uses native
price × volume and is unaffected.

From the last session of a stable calibration window, `prices_asof(daily, date)` scales the
linked BSE history to NSE, including archive fills and Kite BSE gap rows on the same basis.
`price_link_unverified` flags a switch or a change between Kite and unadjusted archive
candles. Unresolved links and unadjusted bhavcopy corporate actions need review before
cross-boundary returns are used in a backtest.

## Rights issues

The final two columns compare median same-day close ratios over 20 overlapping sessions on
each side of the ex-date. The ex-date begins the second window. Published theoretical
rights factors come from the linked exchange circulars. All candle measurements use local
prices. The last hourly close and official daily close can differ even on the same basis.

{rights_table(data, hourly)}

These ratios measure relative treatment. For RELIANCE, a pre-event BSE/NSE ratio near
the theoretical rights factor followed by parity supports an additional adjustment in BSE
daily relative to NSE daily. IDEA and BHARTIARTL show daily parity and both venues'
cum-closes are near the published rights-adjusted values. M&MFIN also shows daily
parity, but its absolute cum-closes differ from the single-event adjustment.
Later actions can change all historical price levels. The four comparisons do not
support an exchange-wide rights correction.
The earlier the daily download review recorded RELIANCE hourly tracking BSE daily. Multi-stock hourly
confirmation remains pending wherever the table says unavailable.
"""
    with atomic_output(results / "stitch_report.md") as path:
        path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--hourly-dir", type=Path)
    args = parser.parse_args()
    write_report(args.data, args.results, args.hourly_dir)

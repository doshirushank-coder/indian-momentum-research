"""Write the data cleaning-quality report from the build ledgers and case review."""
import csv
from pathlib import Path

import pandas as pd

from src.config import RESEARCH_CUTOFF, load
from src.data.quality import FLAGS


def report(results=Path("results"), data=Path("data")):
    def table(name):
        return pd.read_csv(results / f"t5_{name}.csv")

    counts, raw, checks = table("counts"), table("kite_counts"), table("validation")
    events, actions, removed = table("restructures"), table("actions_checked"), table("removed")
    sub3, levels = table("sub3_actions"), table("level_breaks_2015").sort_values("symbol")
    cfg = load()["quality"]
    duplicates = data / "raw/dropped_duplicates.csv"
    with duplicates.open(newline="") if duplicates.exists() else __import__("contextlib").nullcontext([]) as f:
        audit_count = sum(1 for _ in csv.DictReader(f))
    sample = table("jump_sample")
    review = results / "jump_review.csv"
    if review.exists():
        sample = sample.merge(pd.read_csv(review), on=["isin","date"], how="left", validate="1:1")
    else:
        sample["finding"] = None
    flags = ["gaps", *FLAGS]
    lines = [
        "# the data cleaning daily data quality and weekly bars", "",
        f"Through {RESEARCH_CUTOFF}, {len(counts):,} the exchange stitching ISIN files supplied "
        f"{counts.input_rows.sum():,} candles. Cleaning retained {counts.rows.sum():,} daily candles "
        f"and produced {counts.weeks.sum():,} completed weekly bars. Daily and weekly Parquets are in "
        "`data/processed/clean/day/` and `data/processed/clean/week/`.", "",
        "## Stitched daily series", "",
        "| Flag | Affected ISINs | Rows |", "|---|---:|---:|",
        *[f"| {f} | {counts[f].gt(0).sum():,} | {counts[f].sum():,} |" for f in flags], "",
        f"A stale run starts with the first equal close and is flagged from observation {cfg['stale_sessions']}. "
        "A long break restarts the count. A gap counts a missing session where other instruments traded. "
        f"A break is an elapsed interval strictly over {cfg['break_days']} calendar days between consecutive "
        "retained candles. These measure absences in the series. A suspension requires separate exchange evidence. "
        "An open-ended disappearance has no observed resumption.", "",
        "The [break ledger](breaks.csv) gives the last observed session, the next observed session "
        "and elapsed days. Pass `trading_eligibility(market_dates, isins, breaks)` to the backtest engine as "
        "`trading_eligible` on a full daily market panel. Positions keep their last mark while suspended "
        "and, once trading resumes, the strategy's targets decide (no forced exit). Use daily execution for weekly signals when the exact "
        "resumption price matters.", "",
        "Sub-₹1 flags preserve the original adjusted-price rounding exposure and include prices brought "
        "below ₹1 by the data cleaning. ₹0.05 to ₹0.10 is a single ₹0.05 price step. Unadjusted bhavcopy prints can "
        "show the same tick effect. [Counts per ISIN](clean_counts.csv).", "",
        "## Price corrections and corporate actions", "",
        f"The [large-move ledger](restructures.csv) lists {len(events):,} moves exceeding "
        f"{cfg['restructure_multiple']:g}× in either direction. Of these, "
        f"{events.reason.eq('matched documented terms').sum():,} were rescaled to documented share terms "
        f"and {events.action.eq('exclude_return').sum():,} returns were excluded. The remaining rescalings "
        "are corroborated Kite NSE level breaks listed below. KAUSHALYA and SIMPLXPAP each use 100× "
        "and CENTRUM uses 1/60. PRIVISCL's demerger return is excluded.", "",
        "### Corporate actions within the 3× screen", "",
        f"The [complete action ledger](sub3_actions.csv) lists {len(sub3):,} flagged observations "
        f"in {sub3['isin'].nunique():,} ISINs with a close ratio between ⅓ and 3, inclusive. "
        f"{sub3.action.eq('rescale').sum():,} were rescaled and "
        f"{sub3.action.eq('exclude_return').sum():,} returns were excluded. Matched terms apply "
        "strictly before the effective session, on the continuous exchange and price basis. "
        "OHLC is multiplied by the documented factor and volume is divided by it. Multiple share "
        "actions on one session use the product of their factors. A mismatch, unknown terms, "
        "an unverified basis change or an invalid endpoint excludes the event return. "
        "The ledger includes effective and ex-dates, both observed ratios, combined terms, "
        "the applied price factor, the decision and source links. The appendix lists every case.", "",
        *[f"{r.symbol} on {r.date[:10]} had a 1:1 bonus. The {r.applied_factor:g}× "
          f"factor leaves a {r.price_factor/r.applied_factor-1:+.2%} return."
          for r in sub3[sub3.symbol.isin(["RAJPALAYAM", "THEBYKE"])
                        & sub3.subject.str.contains("Bonus 1:1", case=False)
                        & sub3.action.eq("rescale")].itertuples()], "",
        *[f"{r.symbol} on {r.date[:10]} appears in the large-move ledger. The documented "
          f"factor was {r.terms_factor:g}× and the observed price ratio was {r.price_factor:.5g}. "
          f"Decision: {r.action}."
          for r in events[events.terms_factor.between(1/3, 3, inclusive="neither")].itertuples()], "",
        "### Kite NSE on 2015-01-01", "",
        f"Of {len(levels)} audited ISINs, {levels.action.eq('rescale').sum()} had a corroborated level "
        f"shift, {levels.action.eq('exclude_return').sum()} returns were excluded and "
        f"{levels.action.eq('keep_return').sum()} lay exactly on the 20% boundary. The last two were "
        "genuine 20% moves in the NSE archive. The original 12 included SAKSOFT through floating-point "
        "roundoff and omitted FEL-BZ and FELDVR-BZ because their returns were already excluded. "
        "Two BSE-to-NSE transitions are listed for reconciliation.", "",
        f"Within {cfg['level_window_days']} calendar days either side, require the nearest "
        f"{cfg['level_pairs']} traded dates on each side common to Kite NSE, Kite BSE and the same "
        "dated ISIN in the NSE archive, including both return endpoints. The price multiplier is "
        "the post/pre ratio of median Kite NSE / archive closes. The BSE-implied multiplier must "
        f"agree within {cfg['level_bse_tolerance']:.0%}. Within each side every NSE price and "
        f"volume ratio must be within {cfg['level_archive_tolerance']:.0%} of its median and "
        f"each BSE price ratio within {cfg['level_bse_tolerance']:.0%}. Keep the archive's market "
        "move in the corrected return. Earlier volume is adjusted reciprocally only where its own "
        "archive ratios show that change. For the price-only cases, corrected historical traded "
        "value changes. For a point-in-time view, pass the calendar and dated level references to "
        "`clean_asof`. The return stays excluded until enough confirming trades are available. "
        "[Evidence for every case](level_breaks_2015.csv).", "",
        "| Stock | ISIN | Kite move | Archive move | Price multiplier | Volume multiplier | Decision |",
        "|---|---|---:|---:|---:|---:|---|",
        *[f"| {r.symbol} | {r.isin} | {r.price_factor-1:+.2%} | "
          f"{format(r.archive_close_return, '+.2%') if pd.notna(r.archive_close_return) else '—'} | "
          f"{r.applied_factor:.6g} | {r.volume_multiplier:.6g} | {r.action} |" for r in levels.itertuples()], "",
        f"The [calendar](action_calendar.csv) covers the NSE equity and SME ex-date feeds plus cited "
        f"individual filings. The [dated checks](actions_checked.csv) give both closes' dates, their "
        f"ratio and each action's terms ({len(actions):,} matched action/ISIN observations). The first "
        "trade following an ex-date is compared with the preceding observed close. A move over "
        f"{cfg['action_return_threshold']:.0%} or a close match to a documented unit change is flagged. "
        "Rights and schemes can require valuations beyond the share ratio. BSE-wide calendar coverage "
        "was unavailable (HTTP 403). The flag is a screen and smaller effects may remain.", "",
        f"The [removal log](removed.csv) records all {len(removed):,} omitted candles, their original "
        "OHLCV, reason and confirmation date. A large excursion must revert within "
        f"{cfg['reversion_tolerance']:.0%} of the prior close on the next observation, with each neighbour "
        f"within {cfg['max_neighbor_days']} calendar days, on the same feed, with zero volume or impossible "
        "OHLC on the suspect day. Ambiguous reversions remain flagged. Adjustments and removal confirmation "
        "are retrospective. For a decision at an earlier close, use `clean_asof` on the original the exchange stitching file. "
        "Use `clean_return` for returns. Invalid OHLC endpoints, unresolved large moves and unverified the exchange stitching "
        "price links have missing returns. The original sub-₹1, listing and stale flags remain available "
        "as separate filters.", "",
        "Weekly groups run Saturday through Friday. The bar carries the last actual observation date and "
        "a separate nominal Friday. Open and close come from the first and last observations, high and low "
        "from the extrema, and volume from the daily sum. A missing Friday produces a holiday or illiquid-week "
        "bar dated at its last observation. Buckets ending after the cutoff are omitted. For historical "
        "signals the bucket is complete by its nominal Friday.", "",
        "## Kite files and standing validator", "",
        "| Kite flag | Listing files | Research rows |", "|---|---:|---:|",
        *[f"| {f} | {raw[f].gt(0).sum():,} | {raw[f].sum():,.0f} |" for f in raw.columns
          if f not in ("filename","rows")], "",
        "Kite counts use listing files, including dual listings and indices. Index volume is zero by "
        "construction. The [per-file counts](kite_counts.csv) and [dated listing checks]"
        "(kite_pre_listing.parquet) use the securities list references. Only NSE rows are compared with NSE "
        "listing dates. Dated SME evidence on an earlier main-board-reference row explains that row. "
        "`pre_listing_error` denotes a reference discrepancy requiring review. Earlier BSE trades "
        "are valid evidence of BSE history. The raw listing check also covers rows the exchange stitching already removed.", "",
        *[f"- `{r.directory}` passed on {r.files:,} files and {r.rows:,} timestamps."
          for r in checks.itertuples()], "",
        "Run `.venv/bin/python -m src.data.validate_daily` after downloads. It reads timestamps across "
        "the entire file, including holdout dates, and exits with an error for a duplicate Kolkata date, "
        "missing date, naive timestamp or non-midnight local time. All price and volume checks use research "
        f"rows only. The append-only downloader audit has {audit_count:,} records across intervals. "
        "Audit coverage starts with the new logger. Earlier dropped values cannot be reconstructed.", "",
        "## Twenty sampled jumps above 50%", "",
        f"Seed {cfg['sample_seed']} samples uniformly without replacement from ISIN/date pairs in "
        "sorted order after removing confirmed bad candles, rescaling clear events, and excluding invalid "
        "OHLC endpoints and excluded returns. Absolute close-to-close movement is measured on the "
        "event basis. Unverified historical links are included for diagnosis.", "",
        "| ISIN / symbol | Date | Move | Finding |", "|---|---|---:|---|",
    ]
    for row in sample.itertuples():
        finding = row.finding if pd.notna(row.finding) else "Pending source review for this sample."
        lines.append(f"| {row.isin} / {row.symbol} | {row.date[:10]} | {row.observed_return:+.1%} | {finding} |")
    lines.extend(["", "The [per-case source checks](jump_review.csv) include cached calendar checks and local price evidence. [Sample values and flags](jump_sample.csv).", "",
                  "Rebuild offline with `.venv/bin/python -m src.data.quality_build`. Refresh only the "
                  "public action snapshot with `.venv/bin/python -m src.data.quality_actions`. Generate this "
                  "report with `.venv/bin/python -m src.data.quality_report`.", "",
                  "## Appendix · every corporate action within the 3× screen", "",
                  "| Stock | ISIN | Effective session | Ex-date(s) | Subject | Observed price ratio | Applied factor | Decision |",
                  "|---|---|---|---|---|---:|---:|---|"])
    for row in sub3.sort_values(["symbol", "date", "isin"]).itertuples():
        subject = row.subject.replace("|", " / ")
        lines.append(f"| {row.symbol} | {row.isin} | {row.date[:10]} | {row.ex_dates.replace(' | ', ', ')} | "
                     f"{subject} | {row.price_factor:.6g} | {row.applied_factor:.6g} | {row.action} |")
    (results / "quality_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()

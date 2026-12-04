"""Normalize public NSE ex-date records for the offline the data cleaning build."""
import math
import re
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import requests

from src.config import RESEARCH_CUTOFF

ACTION = r"bonus|split|sub.?division|rights?|scheme of arr|consolidation|capital reduction|demerger|amalgamation"
CALENDAR = "https://www.nseindia.com/api/corporates-corporateActions"
TERMS = Path(__file__).with_name("quality_action_terms.csv")


def price_factor(subject):
    """Exact share-unit conversion only. Rights and schemes need bespoke valuation."""
    subject = subject.lower()
    if re.search(r"right|scheme|demerger|amalgamation|reduction", subject):
        return None
    factors = []
    marker = re.search(r"split|division", subject)
    if marker:
        # Some filings quote a dividend before the split's old face value.
        split_text = subject[marker.end():]
        split = re.search(r"(?:rs|re)\.?\s*(\d+(?:\.\d+)?).*?\bto\s*(?:rs|re)\.?\s*(\d+(?:\.\d+)?)", split_text)
        if not split or float(split[1]) <= 0:
            return None
        factors.append(float(split[2]) / float(split[1]))
    if "bonus" in subject:
        bonus = re.search(r"bonus\s*(?:issue)?\s*[-:]?\s*(\d+)\s*:\s*(\d+)", subject)
        if not bonus or int(bonus[2]) <= 0:
            return None
        factors.append(int(bonus[2]) / (int(bonus[1]) + int(bonus[2])))
    if factors:
        return math.prod(factors)


def normalize(records, sessions=None):
    records = records[records.subject.str.contains(ACTION, case=False, na=False)].copy()
    records["date"] = pd.to_datetime(records.date, format="%d-%b-%Y").dt.date
    # The SME feed supplies filing numbers in its ISIN field. Resolve only
    # against an unambiguous dated SME quote in the local exchange archive.
    if sessions is not None:
        sme = records[records.url.str.contains("index=sme")][["symbol", "date"]].drop_duplicates()
        with duckdb.connect() as db:
            db.execute("SET TimeZone='Asia/Kolkata'")
            matches = db.execute("""
                SELECT a.symbol, a.date, min(s.isin) resolved FROM sme a
                JOIN read_parquet(?) s ON s.date::DATE=a.date AND s.symbol=a.symbol
                WHERE s.series IN ('SM','ST') GROUP BY a.symbol,a.date HAVING count(DISTINCT s.isin)=1
            """, [str(sessions)]).df()
        matches["date"] = pd.to_datetime(matches.date).dt.date
        records = records.merge(matches, how="left", on=["symbol","date"])
        sme_rows = records.url.str.contains("index=sme")
        records.loc[sme_rows,"isin"] = records.loc[sme_rows,"resolved"]
        records = records.drop(columns="resolved")
    records["factor"] = records.subject.map(price_factor)
    return pd.concat([records, pd.read_csv(TERMS)], ignore_index=True).drop_duplicates()


def refresh(destination):
    rows = []
    for board in ("equities", "sme"):
        for year in range(2011, RESEARCH_CUTOFF.year + 1):
            end = min(date(year, 12, 31), RESEARCH_CUTOFF)
            url = f"{CALENDAR}?index={board}&from_date=01-01-{year}&to_date={end:%d-%m-%Y}"
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json",
                                    "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-actions"},
                                    timeout=35)
            response.raise_for_status()
            for row in response.json():
                rows.append(dict(isin=row["isin"], symbol=row["symbol"], date=row["exDate"],
                                 subject=row["subject"].strip(), url=url))
    normalize(pd.DataFrame(rows), Path("data/processed/nse_sessions.parquet")).to_csv(destination, index=False)


if __name__ == "__main__":
    refresh(Path("results/action_calendar.csv"))

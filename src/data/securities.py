"""Build the active equity security master from public exchange files and local Kite data."""

import argparse
from collections import Counter
from datetime import date
from io import BytesIO
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

from src.data._storage import INSTRUMENTS_PATH, atomic_output, kolkata_date


REFERENCE_DIR = INSTRUMENTS_PATH.parent / "reference"
SECURITIES_PATH = INSTRUMENTS_PATH.parents[1] / "processed" / "securities.parquet"
NSE_ARCHIVE = "https://nsearchives.nseindia.com"
REFERENCE_URLS = {
    "nse_equity.csv": f"{NSE_ARCHIVE}/content/equities/EQUITY_L.csv",
    "nse_sme.csv": f"{NSE_ARCHIVE}/emerge/corporates/content/SME_EQUITY_L.csv",
    "nse_etf.csv": f"{NSE_ARCHIVE}/content/equities/eq_etfseclist.csv",
    "nse_mutual_funds.csv": f"{NSE_ARCHIVE}/content/equities/mf_close-end.csv",
    "bse_scrip.zip": "https://www.bseindia.com/downloads/Help/file/scrip.zip",
}

NSE_MAIN_SERIES = {"EQ", "BE", "BZ"}
NSE_SME_SERIES = {"SM", "ST", "SZ"}  # SZ is the SME non-compliance series.
NSE_SHARE_SERIES = NSE_MAIN_SERIES | NSE_SME_SERIES
BSE_SME_GROUPS = {"M", "MT", "MS", "TS"}
BSE_EQUITY_GROUPS = {"A", "B", "P", "T", "X", "XT", "Y", "Z", "ZP"} | BSE_SME_GROUPS
SHARE_ISIN = re.compile(r"IN[E9][A-Z0-9]{4}01[A-Z0-9]{2}[0-9]")
RIGHTS_SYMBOL = re.compile(r"-RE[0-9]*$")
NSE_EXCLUDED_SERIES = {
    "GS": "government securities",
    "SG": "state development loans",
    "TB": "treasury bills",
    "GB": "sovereign gold bonds",
    "MF": "mutual funds",
    "ME": "mutual funds",
    "SF": "mutual funds",
    "RR": "REITs",
    "RT": "REITs",
    "IV": "InvITs",
    "ID": "InvITs",
}
EXCLUSION_TYPES = (
    "government securities", "state development loans", "treasury bills",
    "sovereign gold bonds", "bonds and other debt", "ETFs", "mutual funds",
    "REITs", "InvITs", "preference shares", "rights entitlements", "warrants",
    "partly paid shares", "ETF indicative NAV", "inactive BSE shares",
    "other or missing reference",
)


def _reference_path(directory: Path, name: str, snapshot_date: date) -> Path:
    path = Path(name)
    return directory / f"{path.stem}_{snapshot_date:%Y-%m-%d}{path.suffix}"


def download_references(directory: Path, snapshot_date: date) -> None:
    """Save the original public exchange downloads with the retrieval date."""
    for name, url in REFERENCE_URLS.items():
        try:
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            response.raise_for_status()
        except requests.RequestException as error:
            raise ValueError(f"Could not download {name}: {error}") from error
        with atomic_output(_reference_path(directory, name, snapshot_date)) as temporary:
            temporary.write_bytes(response.content)


def _read_csv(data: bytes, required: set[str], source: str) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip().str.upper().str.replace("_", " ")
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(f"{source} is empty or missing columns: {sorted(required - set(frame.columns))}")
    return frame


def _nse_reference(data: bytes, source: str) -> pd.DataFrame:
    columns = {
        "SYMBOL": "nse_symbol", "SERIES": "nse_series", "NAME OF COMPANY": "nse_name",
        "ISIN NUMBER": "isin", "PAID UP VALUE": "paid_up", "FACE VALUE": "face_value",
    }
    frame = _read_csv(data, set(columns), source)[list(columns)].rename(columns=columns)
    for column in frame:
        frame[column] = frame[column].str.strip()
    frame["tradingsymbol"] = frame["nse_symbol"].where(
        frame["nse_series"].eq("EQ"), frame["nse_symbol"] + "-" + frame["nse_series"]
    )
    return frame


def _bse_reference(data: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(data)) as archive:
        members = [
            name for name in archive.namelist()
            if re.fullmatch(r"BSE_EQ_SCRIP_[0-9]{8}\.csv", Path(name).name, re.IGNORECASE)
        ]
        if len(members) != 1:
            raise ValueError("BSE scrip archive must contain one dated BSE_EQ_SCRIP CSV.")
        content = archive.read(members[0])

    columns = {
        "FININSTRMID": "bse_code", "SCTYSRS": "bse_group", "FININSTRMNM": "bse_name",
        "ISIN": "isin", "SCTYTPFLG": "security_type", "FININSTRMTP": "instrument_type_bse",
        "STS": "status", "TCKRSYMB": "reference_symbol",
    }
    frame = _read_csv(content, set(columns), "BSE scrip master")
    frame = frame[list(columns)].rename(columns=columns)
    for column in frame:
        frame[column] = frame[column].str.strip()
    frame["bse_code"] = frame["bse_code"].astype("Int64")
    return frame.drop_duplicates()


def _nse_exclusion(symbol: str, series: str) -> str:
    if RIGHTS_SYMBOL.search(symbol):
        return "rights entitlements"
    if symbol.endswith("INAV"):
        return "ETF indicative NAV"
    if series in NSE_EXCLUDED_SERIES:
        return NSE_EXCLUDED_SERIES[series]
    if series in NSE_SHARE_SERIES | {"BL", "BO"}:
        return "other or missing reference"
    for pattern, category in (
        (r"[EX][1-9A-Z]", "partly paid shares"),
        (r"[POQF][1-9A-Z]", "preference shares"),
        (r"[WK][1-9A-Z]", "warrants"),
        (r"[NYZABDUM][0-9A-Z]", "bonds and other debt"),
    ):
        if re.fullmatch(pattern, series):
            return category
    return "other or missing reference"


def _nse_matches(
    kite: pd.DataFrame, listings: pd.DataFrame, etf_symbols: set[str],
    etf_isins: set[str], fund_symbols: set[str],
) -> pd.DataFrame:
    matches = kite.merge(listings.drop_duplicates(), on="tradingsymbol", how="left",
                         validate="one_to_one")
    exclusions = []
    for row in matches.fillna("").itertuples(index=False):
        symbol = row.tradingsymbol
        base, separator, suffix = symbol.rpartition("-")
        base, suffix = (base, suffix) if separator else (symbol, "")
        equity_symbol = base if suffix in NSE_SHARE_SERIES else symbol
        if equity_symbol in etf_symbols or symbol in etf_symbols or row.isin in etf_isins:
            reason = "ETFs"
        elif symbol in fund_symbols:
            reason = "mutual funds"
        elif RIGHTS_SYMBOL.search(row.nse_symbol or equity_symbol):
            reason = "rights entitlements"
        elif row.nse_series in NSE_SHARE_SERIES and SHARE_ISIN.fullmatch(row.isin):
            reason = "partly paid shares" if float(row.paid_up) < float(row.face_value) else ""
        else:
            reason = _nse_exclusion(row.nse_symbol or equity_symbol, row.nse_series or suffix)
        exclusions.append(reason)
    matches["exclusion"] = exclusions
    matches["nse_is_sme"] = matches["nse_series"].isin(NSE_SME_SERIES)
    return matches.rename(columns={"instrument_token": "nse_token", "tradingsymbol": "nse_kite_symbol"})


def _bse_exclusion(row, etf_isins: set[str]) -> str:
    symbol, name, isin = row.reference_symbol, row.bse_name, row.isin
    if row.bse_group == "R" or RIGHTS_SYMBOL.search(symbol):
        return "rights entitlements"
    if row.bse_group == "W" or (isin.startswith("INE") and isin[7:9] == "13"):
        return "warrants"
    if row.bse_group == "IF":
        return "REITs" if isin[7:9] == "25" or "REIT" in name.upper() else "InvITs"
    if isin in etf_isins:
        return "ETFs"
    if row.security_type == "MF" or isin.startswith("INF"):
        if row.bse_group == "E" or "ETF" in symbol or "ETF" in name.upper():
            return "ETFs"
        return "mutual funds"
    if row.security_type == "GS":
        if symbol.startswith("SGB") or "SOVEREIGN GOLD" in name.upper():
            return "sovereign gold bonds"
        if re.match(r"(?:91|182|364)TB", symbol):
            return "treasury bills"
        if isin.startswith("INB") or re.match(r"IN[1-9]", isin) or "SDL" in name.upper():
            return "state development loans"
        return "government securities"
    if (isin.startswith(("INE", "IN9")) and isin[7:9] in {"02", "03", "04"}
            and row.security_type != "DB"):
        return "preference shares"
    if row.security_type == "DB" or row.instrument_type_bse in {"D", "C"} or row.bse_group == "F":
        return "bonds and other debt"
    # BSE uses 890xxx scrip codes for partly paid equity, whose ISIN can otherwise
    # look like a fully paid share with differential voting rights (also IN9...01).
    # Some ordinary scrips have a blank flag. Their group and ISIN still identify shares.
    equity_flag = row.security_type == "EQ" or (
        not row.security_type and row.bse_group in BSE_EQUITY_GROUPS
    )
    if equity_flag and row.instrument_type_bse == "E" and SHARE_ISIN.fullmatch(isin):
        if str(row.bse_code).startswith("890"):
            return "partly paid shares"
        return "" if row.status == "A" else "inactive BSE shares"
    return "other or missing reference"


def build_securities(master: pd.DataFrame, references: dict[str, bytes]) -> tuple[pd.DataFrame, Counter]:
    """Join approved listings to the local Kite master and report skipped Kite rows."""
    listings = pd.concat([
        _nse_reference(references[name], name) for name in ("nse_equity.csv", "nse_sme.csv")
    ], ignore_index=True)
    etfs = _read_csv(references["nse_etf.csv"], {"SYMBOL", "ISINNUMBER"}, "NSE ETF list")
    etf_symbols = set(etfs["SYMBOL"].str.strip()) - {""}
    etf_isins = set(etfs["ISINNUMBER"].str.strip()) - {""}
    funds = _read_csv(references["nse_mutual_funds.csv"], {"SYMBOL", "SERIES"}, "NSE mutual fund list")
    fund_symbols = set(funds["SYMBOL"].str.strip() + "-" + funds["SERIES"].str.strip())
    bse = _bse_reference(references["bse_scrip.zip"])

    nse = _nse_matches(
        master.loc[master["exchange"].eq("NSE") & master["segment"].eq("NSE"),
                   ["tradingsymbol", "instrument_token"]],
        listings, etf_symbols, etf_isins, fund_symbols,
    )
    bse_kite = master.loc[master["exchange"].eq("BSE") & master["segment"].eq("BSE"),
                          ["exchange_token", "tradingsymbol", "instrument_token"]].rename(
        columns={"tradingsymbol": "bse_symbol", "instrument_token": "bse_token"}
    )
    bse_kite["bse_code"] = bse_kite.pop("exchange_token").astype("Int64")
    bse = bse_kite.merge(bse, on="bse_code", how="left", validate="one_to_one")
    bse["exclusion"] = [_bse_exclusion(row, etf_isins) for row in bse.fillna("").itertuples(index=False)]
    bse["bse_is_sme"] = bse["bse_group"].isin(BSE_SME_GROUPS)

    exclusions = Counter(reason for reason in pd.concat([nse["exclusion"], bse["exclusion"]]) if reason)
    exclusions["indices and other segments"] = len(master) - len(nse) - len(bse)
    nse_columns = ["isin", "nse_name", "nse_symbol", "nse_series", "nse_token", "nse_kite_symbol", "nse_is_sme"]
    bse_columns = ["isin", "bse_name", "bse_code", "bse_token", "bse_symbol", "bse_is_sme"]
    nse_shares = nse.loc[nse["exclusion"].eq(""), nse_columns].astype({"nse_token": "Int64"})
    bse_shares = bse.loc[bse["exclusion"].eq(""), bse_columns].astype({"bse_token": "Int64"})
    securities = nse_shares.merge(bse_shares, on="isin", how="outer", validate="one_to_one")
    if securities.empty:
        raise ValueError("No equity listings matched the local Kite instrument master.")

    has_nse = securities["nse_token"].notna()
    return securities.assign(
        name=securities.pop("nse_name").combine_first(securities.pop("bse_name")),
        chosen_exchange=has_nse.map({True: "NSE", False: "BSE"}),
        chosen_symbol=securities.pop("nse_kite_symbol").combine_first(securities["bse_symbol"]),
        chosen_token=securities["nse_token"].combine_first(securities["bse_token"]),
        is_sme=securities.pop("nse_is_sme").where(has_nse, securities.pop("bse_is_sme")).astype(bool),
    ).sort_values("isin", ignore_index=True), exclusions


def save_securities(instruments_path: Path, reference_dir: Path, output_path: Path,
                    snapshot_date: date) -> tuple[pd.DataFrame, Counter]:
    """Build and publish securities using local, dated exchange reference files."""
    references = {
        name: _reference_path(reference_dir, name, snapshot_date).read_bytes()
        for name in REFERENCE_URLS
    }
    securities, exclusions = build_securities(pd.read_parquet(instruments_path), references)
    with atomic_output(output_path) as temporary:
        securities.to_parquet(temporary, engine="pyarrow", index=False)
    return securities, exclusions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-date", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Reuse archived exchange reference downloads from this date.")
    args = parser.parse_args(argv)
    snapshot_date = args.reference_date or kolkata_date()
    try:
        if not INSTRUMENTS_PATH.is_file():
            raise ValueError(f"Local Kite instrument snapshot is missing: {INSTRUMENTS_PATH}")
        if args.reference_date is None:
            download_references(REFERENCE_DIR, snapshot_date)
        securities, exclusions = save_securities(
            INSTRUMENTS_PATH, REFERENCE_DIR, SECURITIES_PATH, snapshot_date
        )
    except (OSError, ValueError, BadZipFile) as error:
        print(f"Could not build securities: {error}", file=sys.stderr)
        return 1

    nse = securities["nse_token"].notna()
    print(f"Saved {len(securities)} securities to {SECURITIES_PATH}.")
    print(f"NSE: {nse.sum()} | Dual-listed: {(nse & securities['bse_token'].notna()).sum()} "
          f"| BSE-only: {(~nse).sum()} | SME: {securities['is_sme'].sum()}")
    print("Excluded Kite rows")
    for category in (*EXCLUSION_TYPES, "indices and other segments"):
        print(f"  {category}: {exclusions[category]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

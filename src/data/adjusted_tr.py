"""Offline the corporate-action adjustment total-return candles. Run with --smoke before the first full build."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESEARCH_CUTOFF, research_only
from src.data import adjusted, bhavcopy, quality_bc
from src.data._storage import atomic_output
from src.data.quality import weekly_bars
from src.data.stitch import OHLC, TZ

ROOT = adjusted.ROOT
OUTPUT = adjusted.ADJUSTED.with_name("adjusted_tr")
# The price-only rerun-only mode (--price-only): same events, but dividends do not enter the price series; the ex-date return is
# The native price return C/P (also removing dividends Kite embedded). Output data/processed/adjusted_px/ with a
# `dividend_yield` column (D / native prior close) for crediting dividends as cash.
PRICE_ONLY = False
LEDGER_NAME, REPORT_NAME = "corporate_action_events.csv", "corporate_action_report.md"
RESULTS = ROOT / "results"
# Event-day total return must lie inside the 20% circuit band, else the event is not applied.
MAX_EVENT_MOVE = (0.8, 1.2)
FACE_REFERENCE = ROOT / "data/raw/reference/nse_equity_2026-11-26.csv"
CALENDARS = ("action_calendar.csv", "action_calendar_bc.csv", "nse_bc_capital_actions.csv",
             "actions_checked.csv")
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
RUPEES = r"(?:RS|RE|INR|₹)\s*\.?\s*[-:]?\s*"
FACE = re.compile(rf"(?:FACE\s*VALUE|\bFV)\s*(?:OF\s*)?[-:=]?\s*(?:{RUPEES})?({NUMBER})")
FACE_CHANGE = re.compile(rf"(?:SPLIT|SPLT|SUB.?DIVISION|CONSOLIDATION|CAPITAL REDUCTION).*?(?:RS|RE)\.?\s*({NUMBER}).*?\bTO\s*(?:RS|RE)\.?\s*({NUMBER})", re.I)
DIV = re.compile(r"(?<!SUB)(?<!SUB-)(?<!SUB )DIV(?!ISION)|(?:SPL|SP|INT|FIN|SPCL)\s*DV|\b(?:IDV|DV|DI)\b|\b(?:INT|FIN)\s*[-:]?\s*(?:RS|RE)")
CAPITAL = {
    "demerger": re.compile(r"DE[- ]?MERG"),
    "capital_reduction": re.compile(r"CAP(?:ITAL)?\s*RED|REDUCTION.*CAPITAL"),
    "scheme": re.compile(r"SCHEME|SCHM?\s+(?:OF|AGMT)|AMALG|\bMERGER"),
    "rights": re.compile(r"R(?:IGHT|GHT|IGT|HT|GT)S?"),
}
DIV_END = re.compile(r"(?:BON(?:US)?(?=\b|\d)|(?:FV\s*)?SPLIT|FV\s*SPL|STK\s*SPT|\bSPT\s*\d|SUB.?DIVISION|R(?:IGHT|GHT|IGT|HT|GT)S?|DE-?MERGER|SCHEME|BUY\s*BACK)")
DATE_FIELD = re.compile(r"(?:\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2})?")
LEDGER = ["isin", "native_isin", "symbol", "ex_date", "applied_date", "type", "amount", "terms",
          "P", "prior_date", "native_close", "native_open", "issue_price", "face_value", "f", "method", "open_factor",
          "rights_difference", "flagged_rights", "source", "status", "reason", "event_return"]


def _positive(value):
    return value is not None and np.isfinite(value) and value > 0


def dividend_parts(purpose, face_value=None, *, known_only=False):
    """Return (kind, rupees) components, or None when the amount cannot be established."""
    text = purpose.upper().strip()
    if not DIV.search(text):
        return None
    # Drop separately described capital terms, whether before or after the dividend.
    pieces = DIV_END.split(text)
    text = next((p for p in pieces if DIV.search(p)), "")
    marker = DIV.search(text)
    if not marker:
        return None
    # Exclude share ratios and record dates from unrelated text before the dividend.
    prefix = re.search(r"(?:INT(?:ERIM)?|FIN(?:AL)?|SPL|SPECIAL|SPCL)\s*$", text[:marker.start()])
    start = prefix.start() if prefix else marker.start()
    text = text[start:]
    fv_match = FACE.search(text)
    if fv_match:
        face_value = float(fv_match[1])
        text = text[:fv_match.start()] + text[fv_match.end():]
    text = re.sub(r"\b\d+(?:ST|ND|RD|TH)\b", "", text)
    # A dot following RS/RE in the archive is punctuation (RS.4 means four).
    text = re.sub(r"(RS|RE)\.(?=\d)", r"\1 ", text)
    text = re.sub(r"(\d),(\d{1,2})(?!\d)", r"\1.\2", text)
    if re.search(r"\d,\d|\d\s*:\s*\d|\b(?:FROM|REVISED|CANCEL\w*|INCLUD\w*)\b", text):
        return None
    matches = list(re.finditer(rf"({NUMBER})\s*(%)?", text))
    if not matches:
        return None
    parts = []
    end = 0
    for match in matches:
        context = text[end:match.start()]
        labels = re.findall(r"SPECIAL|SPCL|SPL|SP(?=\.?\s*(?:DIV|DV))|INT(?:ERIM)?|FIN(?:AL)?", context)
        kind = labels[-1] if labels else "DIV"
        kind = "SPL" if kind.startswith("SP") else kind[:3]
        amount = float(match[1])
        if match[2]:
            if not _positive(face_value):
                if known_only:
                    end = match.end()
                    continue
                return None
            amount *= face_value / 100
        parts.append((kind, amount))
        end = match.end()
    return parts if parts and all(_positive(v) for _, v in parts) else None


def rights_terms(purpose, face_value=None):
    """Ordinary equity rights only. A quoted premium is never the issue price."""
    text = purpose.upper()
    ratios = list(re.finditer(r"(\d+)\s*:\s*(\d+)", text))
    if not ratios or re.search(r"NCD|WRN?T|WARRANT|CCPS|DEBENTURE", text):
        return None
    if len(ratios) > 1:
        # Concurrent fully and partly paid tranches enter the same TERP numerator.
        if "FULLY PAID" not in text or "PARTLY PAID" not in text:
            return None
        ends = [r.start() for r in ratios[1:]] + [len(text)]
        tranches = [rights_terms(text[r.start():end], face_value) for r, end in zip(ratios, ends)]
        if any(t is None for t in tranches):
            return None
        denominator = math.lcm(*(b for _, b, _ in tranches))
        shares = [a * (denominator // b) for a, b, _ in tranches]
        cost = sum(n * price for n, (_, _, price) in zip(shares, tranches))
        return sum(shares), denominator, cost / sum(shares)
    a, b = map(int, ratios[0].groups())
    fv = FACE.search(text)
    fv = float(fv[1]) if fv else face_value
    issue = re.search(rf"(?:ISSUE\s*PRICE\s*(?:OF\s*)?|@\s*(?:PAR\s*)?|AT\s+)({RUPEES})({NUMBER})", text)
    premium = re.search(rf"(?:PREMIUM|PREMUM|PREUM|PRIUM|PREM|PRM)\s*(?:OF\s*)?@?\s*(?:{RUPEES})?({NUMBER})", text)
    if issue:
        price = float(issue[2])
    elif _positive(fv) and (premium or re.search(r"\bAT\s+PAR\b", text)):
        price = fv + (float(premium[1]) if premium else 0)
    else:
        return None
    return (a, b, price) if a > 0 and b > 0 and _positive(price) else None


def terp_factor(P, terms):
    a, b, subscription = terms
    return (b * P + a * subscription) / ((a + b) * P)


@lru_cache(maxsize=32768)
def _date(text):
    text = text.strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text) if "-" in text else datetime.strptime(text, "%d/%m/%Y").date()
    except ValueError:
        return None


def _kind(text):
    return next((kind for kind, pattern in CAPITAL.items() if pattern.search(text)), None)


def input_files():
    bc = [(datetime.strptime(p.stem[3:], "%Y%m%d").date(), p) for p in quality_bc.BC_DIR.glob("bc_*.csv")]
    archives = []
    for p in bhavcopy.ARCHIVE_DIR.glob("*.zip"):
        if p.name.startswith("cm"):
            day = datetime.strptime(p.name[2:11], "%d%b%Y").date()
        else:
            day = datetime.strptime(p.name.split("_")[6], "%Y%m%d").date()
        archives.append((day, p))
    return tuple(sorted((d, p) for d, p in group if d <= RESEARCH_CUTOFF) for group in (bc, archives))


def filings(bc_files, results):
    """Latest source for each distinct filing; retain repetitions across dates only once."""
    by_key = defaultdict(dict)
    first_seen, last_seen = {}, {}
    due = defaultdict(set)
    revisions = []
    for file_day, path in bc_files:
        if file_day > RESEARCH_CUTOFF:
            continue
        snapshot = defaultdict(set)
        with path.open(encoding="cp1252", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 10 or row[0].strip() not in bhavcopy.EQUITY_SERIES:
                    continue
                # As in quality_bc.parse_bc_file, locate six date-or-blank columns
                # after SECURITY. The archive switched from dd/mm/yyyy to ISO.
                k = 3
                while k + 6 < len(row) and not all(DATE_FIELD.fullmatch(s.strip()) for s in row[k:k+6]):
                    k += 1
                if k + 6 >= len(row):
                    continue
                day = _date(row[k + 3])
                if day is None or day > RESEARCH_CUTOFF:
                    continue
                purpose = ",".join(row[k+6:]).strip().upper()
                symbol = row[1].strip().upper()
                by_key[day, symbol][purpose, "bc"] = path.name
                key = day, symbol, purpose
                first_seen.setdefault(key, file_day)
                last_seen[key] = file_day
                due[day].add((symbol, purpose))
                snapshot[symbol, purpose].add(day)
        # A dated revision needs positive exchange evidence: on the original
        # ex-date the same notice names a replacement, first published after
        # the old version disappeared. Verify that replacement persisted.
        for symbol, purpose in due.get(file_day, ()):
            old = file_day, symbol, purpose
            alternatives = snapshot[symbol, purpose]
            if file_day in alternatives or len(alternatives) != 1:
                continue
            new_day, = alternatives
            new = new_day, symbol, purpose
            if last_seen[old] < first_seen[new]:
                revisions.append((old, new, path.name))
    for old, new, source in revisions:
        day, symbol, purpose = old
        if last_seen[new] >= new[0] and last_seen[old] < day:
            by_key[day, symbol][purpose, "revised"] = f"{source} replacement EX_DT {new[0]}"
    for name in CALENDARS:
        with (results / name).open(newline="") as handle:
            for row in csv.DictReader(handle):
                day = _date((row.get("ex_date") or row.get("date") or "")[:10])
                if day is None or day > RESEARCH_CUTOFF:
                    continue
                if name == "nse_bc_capital_actions.csv" and row["file_date"] > RESEARCH_CUTOFF.strftime("%Y%m%d"):
                    continue
                purpose = (row.get("subject") or row.get("PURPOSE") or "").upper().strip()
                symbol = (row.get("symbol") or row.get("SYMBOL") or "").upper().strip()
                if purpose and symbol:
                    by_key[day, symbol][purpose, "calendar"] = name
    return by_key


@dataclass(frozen=True, slots=True)
class Quote:
    isin: str
    close: float
    open: float
    day: date
    filename: str


def quotes(path, day, inferred, by_symbol):
    """Read native equity opens and closes using bhavcopy's archive schemas and H1 mapping."""
    udiff = day >= bhavcopy.UDIFF_START
    schema = bhavcopy.UDIFF_COLUMNS if udiff else bhavcopy.CM_COLUMNS
    columns = {k: v for k, v in schema.items() if v in ("date", "symbol", "series", "isin", "close", "open")}
    frame = pd.read_csv(path, usecols=lambda c: c.strip() in columns, encoding="utf-8-sig",
                        dtype=str, keep_default_na=False)
    frame.columns = frame.columns.str.strip()
    frame = frame.rename(columns=columns)
    dates = {day.isoformat()} if udiff else {day.strftime("%d-%b-%Y").upper(), day.strftime("%d-%b-%y").upper()}
    if not set(frame.date.str.strip().str.upper().unique()) <= dates:
        raise ValueError(f"Unexpected trading date in {path}")
    if "isin" not in frame:
        frame["isin"] = ""
    # As in the data cleaning, infer the missing identifiers of early CM files from the first
    # ISIN-bearing session, preferring series-specific, unambiguous identities.
    result = {}
    priority = {}
    for symbol, series, isin, close, opening in frame[["symbol", "series", "isin", "close", "open"]].itertuples(index=False, name=None):
        series, symbol, isin = series.strip().upper(), symbol.strip().upper(), isin.strip().upper()
        if series not in bhavcopy.EQUITY_SERIES or bhavcopy.RIGHTS_SYMBOL.search(symbol):
            continue
        isin = isin or inferred.get((symbol, series), by_symbol.get(symbol, ""))
        if not bhavcopy.SHARE_ISIN.fullmatch(isin):
            continue
        rank = bhavcopy.EQUITY_SERIES.index(series)
        if rank < priority.get(symbol, 99):
            priority[symbol] = rank
            result[symbol] = Quote(isin, float(close), float(opening), day, path.name)
    return result


def initial_mapping(archives):
    for day, path in archives:
        if day > bhavcopy.ISIN_SEARCH_END:
            break
        with bhavcopy.ZipFile(path) as zipped:
            csv_name, = [s for s in zipped.namelist() if s.lower().endswith(".csv")]
            with zipped.open(csv_name) as handle:
                if "ISIN" not in handle.readline().decode("utf-8-sig").upper():
                    continue
        first = pd.read_csv(path, usecols=lambda c: c.strip() in {"SYMBOL", "SERIES", "ISIN"},
                            dtype=str, keep_default_na=False, encoding="utf-8-sig")
        first.columns = first.columns.str.strip().str.lower()
        for column in first:
            first[column] = first[column].str.strip().str.upper()
        first = first[first.series.isin(bhavcopy.EQUITY_SERIES) & first["isin"].str.fullmatch(bhavcopy.SHARE_ISIN)]
        if first["isin"].ne("").any():
            return day, bhavcopy._inference_map(first).to_dict(), bhavcopy._inference_map(first, ["symbol"]).to_dict()
    return date.min, {}, {}


def _dividends(records, face):
    """Combine separate payments, resolving duplicate filings and superseded terms."""
    entries = []
    for text, source in records:
        parts = dividend_parts(text, face, known_only=True)
        if parts:
            entries.append((source, parts))
    if not entries:
        return None
    # A later snapshot can replace a provisional amount. Filings present in the
    # same snapshot can describe distinct payments or repeat the combined filing.
    components = {}
    for source, parts in sorted(entries, key=lambda x: (x[0], len(x[1]))):
        grouped = defaultdict(list)
        for label, amount in parts:
            grouped[label].append(amount)
        for label, amounts in grouped.items():
            if label not in components or source > components[label][0]:
                components[label] = (source, set())
            components[label][1].add(tuple(sorted(amounts)))
    by_label = {k: [v for group in amounts for v in group] for k, (_, amounts) in components.items()}
    if "DIV" in by_label and len(by_label) > 1:
        specified = [v for k, amounts in by_label.items() if k != "DIV" for v in amounts]
        # Generic notices often repeat the typed notice or its total. Explicit
        # components of a single multi-dividend filing are always additive.
        paired = {v for _, parts in entries if len(parts) > 1 for k, v in parts if k == "DIV"}
        for amount in by_label["DIV"].copy():
            if amount in by_label.get("FIN", ()):
                by_label["DIV"].remove(amount)
                continue
            same_snapshot = any(components[label][0] == components["DIV"][0] and amount in values
                                for label, values in by_label.items() if label != "DIV")
            repeats_total = len(specified) > 1 and math.isclose(amount, sum(specified))
            if amount not in paired and (repeats_total or (amount in specified and not same_snapshot)):
                by_label["DIV"].remove(amount)
    return sum(sum(values) for values in by_label.values())


def face_history(results, reference):
    """Use the NSE issuer and security-type fields of the ISIN across face-value changes."""
    current = {}
    with reference.open(newline="") as handle:
        for r in csv.DictReader(handle, skipinitialspace=True):
            current[r["ISIN NUMBER"][:9]] = float(r["FACE VALUE"]), reference.name
    changes = defaultdict(dict)
    for name in ("action_calendar.csv", "action_calendar_bc.csv", "actions_checked.csv"):
        with (results / name).open(newline="") as handle:
            for r in csv.DictReader(handle):
                day = _date((r.get("ex_date") or r["date"])[:10])
                if not day or not bhavcopy.SHARE_ISIN.fullmatch(r["isin"]):
                    continue
                text = quality_bc.normalise_purpose(r["subject"].replace("To Face Value", "To Rs"))
                if not re.search(r"split|splt|division|consolidation", text):
                    continue
                matches = FACE_CHANGE.findall(text)
                if matches:
                    old, new = float(matches[0][0]), float(matches[-1][1])
                    if min(old, new) <= 0:
                        continue
                    ratio = new / old
                else:
                    # These calendar subjects give the unit change separately from any bonus.
                    old = new = None
                    consolidation = re.search(r"consolidation of (\d+) shares into one", text)
                    if consolidation:
                        ratio = float(consolidation[1])
                    elif text.startswith(("ten-for-one split", "two-for-one split")):
                        ratio = 0.1 if text.startswith("ten") else 0.5
                    else:
                        continue
                changes[r["isin"][:9]].setdefault(day, (old, new, ratio, f"{name} [{r['subject']}]"))
    return current, {key: sorted(values.items(), reverse=True) for key, values in changes.items()}


def historical_face(isin, day, current, changes):
    key = isin[:9]
    value, source = current.get(key, (None, ""))
    for changed, (old, new, ratio, notice) in changes.get(key, ()):
        if changed <= day:
            if value is None and new is not None:
                value, source = new, notice
            break
        if old is not None:
            value, source = old, notice + " (old face value)"
        elif value is not None:
            value, source = value / ratio, f"{source} via {notice}"
    return value, source


def filed_rights_terms(evidence, face):
    # The long-form exchange calendar resolves truncated Bc prices. Otherwise
    # use the latest dated Bc filing, requiring agreement at the chosen priority.
    ranked = defaultdict(set)
    for subject, path in evidence:
        value = rights_terms(subject, face)
        if value:
            priority = (2, "") if path in ("action_calendar.csv", "actions_checked.csv") else (
                (1, path) if path.startswith("bc_") else (0, ""))
            ranked[priority].add(value)
    if ranked:
        best = ranked[max(ranked)]
        if len(best) == 1:
            return next(iter(best))


def event_rows(day, symbol, items, current, prior, face_info):
    revisions = {text: path for (text, origin), path in items.items() if origin == "revised"}
    if revisions:
        retired = {(t, "bc"): f"{items[t, 'bc']}; {path}" for t, path in revisions.items()}
        for row in event_rows(day, symbol, retired, current, prior, face_info):
            yield dict(row, status="superseded ex-date")
        live_kinds = {_kind(t) for (t, origin) in items if origin == "bc" and t not in revisions}
        retired_kinds = {_kind(t) for t in revisions} - live_kinds
        items = {(t, origin): path for (t, origin), path in items.items()
                 if t not in revisions and (origin == "bc" or _kind(t) not in retired_kinds)}
    records = [(text, path) for (text, origin), path in items.items() if origin == "bc" and DIV.search(text)]
    capital = [(text, path) for (text, _), path in items.items() if _kind(text)]
    kinds = ([("dividend", records)] if records else [])
    if capital:
        kinds.append((next(k for k in CAPITAL if any(_kind(t) == k for t, _ in capital)), capital))
    for kind, evidence in kinds:
        face, face_source = face_info
        exact = current is not None and current.day == day
        P = prior.close if prior else None
        opening = current.open if exact else None
        close = current.close if exact else None
        open_factor = opening / P if _positive(P) and _positive(opening) else None
        terms = sorted({t for t, _ in evidence})
        sources = [f"{p} [{t}]" for t, p in sorted(set(evidence))]
        if prior:
            sources.append(f"{prior.filename} CLOSE")
        if exact:
            sources.append(f"{current.filename} OPEN, CLOSE")
        if face_source:
            sources.append(face_source)
        row = dict(native_isin=current.isin if current else "", symbol=symbol, ex_date=day.isoformat(),
                   type=kind, P=P, prior_date=prior.day.isoformat() if prior else None,
                   native_close=close, native_open=opening, terms=" | ".join(terms), source=" | ".join(sources),
                   face_value=face, f=None, amount=None, issue_price=None, flagged_rights=False,
                   rights_difference=None, open_factor=open_factor, status="ready", method="")
        if kind == "dividend":
            row["amount"] = amount = _dividends(evidence, face)
            if _positive(amount) and _positive(close) and _positive(P):
                row.update(f=close / (close + amount), method="cash dividend")
        elif kind == "rights":
            terms_value = filed_rights_terms(evidence, face)
            if terms_value and _positive(P):
                # Rights priced at or above the market transfer no value: no price adjustment.
                f = min(1.0, terp_factor(P, terms_value))
                diff = open_factor / f - 1 if open_factor else None
                row.update(f=f, issue_price=terms_value[2], method="TERP", rights_difference=diff,
                           flagged_rights=diff is not None and abs(diff) > 0.05 + 1e-12)
        elif kind == "demerger" and open_factor:
            row.update(f=open_factor, method="demerger OPEN")
        if not current:
            row["status"] = "unmapped symbol"
        elif not _positive(P):
            row["status"] = "missing native prior close"
        elif not _positive(row["f"]):
            row["status"] = {"dividend": "unparsed dividend or missing face value" if row["amount"] is None
                             else "missing native ex-date close", "rights": "undetermined rights terms",
                             "demerger": "missing native ex-date open"}.get(kind, "undetermined factor")
        unpriced = [f"{p} [{t}]" for t, p in evidence if "%" in t and not FACE.search(t)
                    and not _positive(face)] if kind == "dividend" else []
        if unpriced and row["amount"] is not None:
            yield dict(row, source=" | ".join(unpriced), f=None, amount=None, method="",
                       status="percentage dividend missing face value")
        elif unpriced and row["status"] == "unparsed dividend or missing face value":
            row["status"] = "percentage dividend missing face value"
        yield row


def event_table(bc_files, archives, results=RESULTS, reference=FACE_REFERENCE):
    by_key = filings(bc_files, results)
    by_day = defaultdict(list)
    for (day, symbol), evidence in by_key.items():
        by_day[day].append((symbol, evidence))
    archives = [(d, p) for d, p in archives if d <= RESEARCH_CUTOFF]
    files = dict(archives)
    first_day, inferred, by_symbol = initial_mapping(archives)
    last_symbol, last_isin = {}, {}
    current_faces, changes = face_history(results, reference)
    events = []
    for day in sorted(files.keys() | by_day.keys()):
        current = {}
        if day in files:
            current = quotes(files[day], day, inferred if day < first_day else {}, by_symbol if day < first_day else {})
        for symbol, evidence in by_day[day]:
            quote = current.get(symbol, last_symbol.get(symbol))
            prior = last_isin.get(quote.isin) if quote else None
            # A face-value split can change the ISIN on the ex-date.
            prior_symbol = last_symbol.get(symbol)
            if quote and prior_symbol:
                if prior_symbol.isin == quote.isin and (not prior or prior_symbol.day >= prior.day):
                    prior = prior_symbol
                elif not prior and prior_symbol.isin[:7] == quote.isin[:7]:
                    prior = prior_symbol
            face_info = historical_face(quote.isin, day, current_faces, changes) if quote else (None, "")
            events.extend(event_rows(day, symbol, evidence, quote, prior, face_info))
        last_symbol.update(current)
        last_isin.update((q.isin, q) for q in current.values())
    return pd.DataFrame(events)


def adjust_stock(adj_bars, clean_bars, candidates, price_only=None):
    """Overlay event returns on the adjusted prices close chain. Return bars and audit dispositions."""
    daily = research_only(adj_bars).reset_index(drop=True).copy()
    raw = research_only(clean_bars).reset_index(drop=True)
    if not daily.date.equals(raw.date) or not daily.date.is_monotonic_increasing or daily.date.duplicated().any():
        raise ValueError("Expected aligned, unique and ordered the data cleaning and the adjusted prices dates")
    isin = daily["isin"].iat[0]
    dates = pd.DatetimeIndex(daily.date)
    native = daily["isin"].where(~daily.identity.eq("old_isin").fillna(False), daily.identity_isin)
    nse = daily.exchange.eq("NSE").to_numpy()
    valid = ~daily.bad_price.to_numpy()
    excluded = daily.excluded_return.to_numpy()
    share = daily.share_factor.to_numpy()
    price_only = PRICE_ONLY if price_only is None else price_only
    multiplier = np.ones(len(daily))
    dividend = np.zeros(len(daily))
    dividend_yield = np.zeros(len(daily))
    labels = np.full(len(daily), "", dtype=object)
    audit, by_bar, excluded_notices = [], defaultdict(list), defaultdict(list)
    for candidate in candidates:
        day = pd.Timestamp(candidate["ex_date"], tz=TZ)
        if day.date() > RESEARCH_CUTOFF:
            continue
        i = int(dates.searchsorted(day))
        if i == len(dates) or day < dates[0] or candidate["native_isin"] not in (
                native.iat[i], native.iat[max(0, i-1)]):
            continue
        row = dict(candidate, isin=isin, applied_date=None)
        audit.append(row)
        if excluded[i] and nse[i] and row["status"] != "superseded ex-date":
            excluded_notices[i].append(row)
        if row["status"] != "ready":
            continue
        if not i or not (nse[i] and nse[i-1]):
            row["status"] = "no NSE-to-NSE return"
        elif not (valid[i] and valid[i-1]) or daily.price_link_unverified.iat[i]:
            row["status"] = "invalid or unverified price link"
        elif not excluded[i] and not np.isfinite(daily.clean_return.iat[i]):
            row["status"] = "unusable the data cleaning return"
        else:
            by_bar[i].append(row)

    for i, rows in by_bar.items():
        base_growth = daily.close.iat[i] / daily.close.iat[i-1]
        growth = base_growth
        # Fix (2026-12-02): Kite may already embed an event (e.g. MAJESCO's ₹974 special dividend), so the
        # event-day return comes from the native NSE endpoints whenever both adjacent quotes exist, for every event
        # type (dividends included): native close / native prior close / event factor = (close + D) / P for a
        # dividend. Kite's return is used only when native endpoints are missing.
        exact = next((r for r in rows if r["ex_date"] == dates[i].date().isoformat()
                      and r["prior_date"] == dates[i-1].date().isoformat()
                      and _positive(r["native_close"]) and _positive(r["P"])), None)
        if exact:
            growth = exact["native_close"] / exact["P"]
            # Native quotes still include any simultaneous share conversion.
            if share[i-1] != share[i]:
                growth /= share[i-1] / share[i]
                # A dividend declared per old share on a split day: value it against the close per old share.
                k = share[i] / share[i-1]
                for r in rows:
                    if r["type"] == "dividend" and _positive(r.get("amount")):
                        c = k * exact["native_close"]
                        r["f"] = c / (c + r["amount"])
        elif excluded[i]:
            if daily.price_basis.iat[i] != daily.price_basis.iat[i-1]:
                for r in rows:
                    r["status"] = "unverified cross-basis endpoints"
                continue
            growth = raw.close.iat[i] / raw.close.iat[i-1]
        event_growth = growth / math.prod(r["f"] for r in rows)
        # A demerger's factor is ex-date open / prior close, so its day return is close / open on the ex-date. Use that
        # directly: it needs no prior-day alignment (Kite may miss or pre-adjust the prior candle).
        demerger = [r for r in rows if r["type"] == "demerger" and r["ex_date"] == dates[i].date().isoformat()
                    and _positive(r.get("native_open")) and _positive(r.get("native_close"))]
        if demerger and len(rows) == len(demerger):
            event_growth = demerger[0]["native_close"] / demerger[0]["native_open"]
        if not _positive(event_growth):
            raise ValueError(f"Invalid event return for {isin} on {dates[i]}")
        # An event-day total return beyond the 20% circuit band means the event does not explain the price
        # change (undocumented split, double-counted adjustment, suspension gap): do not apply it. On a data cleaning-excluded
        # day the adjusted prices 0% is kept (the retained loop below); otherwise the adjusted prices return stands.
        if not MAX_EVENT_MOVE[0] <= event_growth <= MAX_EVENT_MOVE[1]:
            for r in rows:
                r.update(status="implausible event return", event_return=event_growth - 1)
            continue
        if price_only:
            # Plausibility was judged on the total return above; the series itself takes the price-only return.
            event_growth *= math.prod(r["f"] for r in rows if r["type"] == "dividend")
        multiplier[i] = base_growth / event_growth
        labels[i] = "+".join(sorted({r["type"] for r in rows}))
        for r in rows:
            r.update(status="applied", applied_date=dates[i].date().isoformat(), event_return=event_growth - 1)
            if r["type"] == "dividend":
                dividend[i] += r["amount"]
                dividend_yield[i] += r["amount"] / r["P"] if _positive(r.get("P")) else 0.0

    for i in np.flatnonzero(excluded):
        if labels[i]:
            continue
        if i in excluded_notices:
            labels[i] = "+".join(sorted({r["type"] for r in excluded_notices[i]}))
            for r in excluded_notices[i]:
                r.update(reason=r["status"], status="retained the adjusted prices", applied_date=dates[i].date().isoformat(),
                         event_return=0.0 if i else None)
            continue
        kind = "share_event" if i > 0 and share[i-1] != share[i] else "unexplained"
        labels[i] = kind
        audit.append(dict(isin=isin, symbol=daily.symbol.iat[i], ex_date=dates[i].date().isoformat(),
                          applied_date=dates[i].date().isoformat(), type=kind, status="retained the adjusted prices",
                          method="flat return", source="the data cleaning excluded_return; the adjusted prices share_factor",
                          f=None, flagged_rights=False, event_return=0.0 if i else None))
    scale = np.ones(len(daily))
    scale[-2::-1] = np.cumprod(multiplier[:0:-1])
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"Invalid cumulative adjustment for {isin}")
    daily[OHLC] = daily[OHLC].mul(scale, axis=0)
    daily["tr_factor"], daily["event"], daily["dividend"] = scale, labels, dividend
    if price_only:
        daily["dividend_yield"] = dividend_yield
    return daily, audit


def tr_weekly(daily):
    weekly = weekly_bars(daily)
    friday = daily.date + pd.to_timedelta((4 - daily.date.dt.day_of_week) % 7, unit="D")
    groups = daily.groupby(friday)
    weekly["tr_factor"] = weekly.week_ending.map(groups.tr_factor.last())
    weekly["dividend"] = weekly.week_ending.map(groups.dividend.sum())
    events = daily.event.ne("")
    names = daily.event[events].groupby(friday[events]).agg("|".join)
    weekly["event"] = weekly.week_ending.map(names).astype("string").fillna("")
    return weekly


def file_key(path):
    stat = path.stat()
    return f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"


def catalog(bc, archives, state):
    deps = [Path(__file__), FACE_REFERENCE, adjusted.ROOT / "config/research.toml", Path(quality_bc.__file__),
            Path(bhavcopy.__file__), *(RESULTS / name for name in CALENDARS),
            *(p for _, p in bc), *(p for _, p in archives)]
    key = hashlib.sha256("\n".join(file_key(p) for p in deps).encode()).hexdigest()
    cache = state / f"events-{key}.parquet"
    if cache.exists():
        return key, pd.read_parquet(cache)
    table = event_table(bc, archives)
    with atomic_output(cache) as tmp:
        table.to_parquet(tmp, index=False)
    return key, table


def smoke_sample(table, paths):
    large = "RELIANCE TCS INFY HDFCBANK ITC LT HINDUNILVR ONGC COALINDIA NTPC POWERGRID SBIN HCLTECH WIPRO MARUTI ASIANPAINT BAJFINANCE AXISBANK ICICIBANK SUNPHARMA".split()
    available = set(paths)
    applied = table[table.status.eq("ready") & table.native_isin.isin(available)]
    chosen = []
    def take(rows, count):
        ranked = rows.native_isin.value_counts().index
        chosen.extend([x for x in ranked if x not in chosen][:count])
    take(applied[applied.symbol.isin(large) & applied.type.eq("dividend")], 20)
    take(applied[applied.method.eq("TERP")], 8)
    take(applied[applied.type.eq("rights")], 8)
    take(applied[applied.type.eq("demerger")], 10)
    take(applied[applied.type.eq("scheme")], 4)
    take(applied[applied.type.eq("dividend")], 50-len(chosen))
    if len(chosen) != 50:
        raise ValueError("Smoke sample requires 50 eligible securities")
    return sorted(chosen)


def _process(path, table_by_id, output):
    base = pd.read_parquet(adjusted.ADJUSTED / "day" / path.name)
    base = research_only(base)
    ids = {path.stem, *base.loc[base.identity.eq("old_isin"), "identity_isin"].dropna().unique()}
    candidates = [r for isin in sorted(ids) for r in table_by_id.get(isin, ())]
    raw = pd.read_parquet(path, columns=["date", "close"])
    daily, audit = adjust_stock(base, raw, candidates)
    weekly = tr_weekly(daily)
    for interval, frame in (("day", daily), ("week", weekly)):
        with atomic_output(output / interval / path.name) as tmp:
            frame.to_parquet(tmp, index=False)
    nse = daily.exchange.eq("NSE")
    stats = dict(days=len(daily), weeks=len(weekly), pre_nse=int((~nse.cummax()).sum()),
                 nse=int(nse.sum()), excluded=int(daily.excluded_return.sum()))
    return stats, audit


def _records(table):
    # SQLite checkpoints use JSON nulls, including absent native prices.
    return table.astype(object).where(table.notna(), None).to_dict("records")


def report(events, stats, timing, smoke_measurement=None):
    applied = events[events.status.eq("applied")]
    unique = applied.drop_duplicates(["native_isin", "symbol", "ex_date", "type"])
    lines = ["# the corporate-action adjustment total-return adjustment", "",
             f"Through {RESEARCH_CUTOFF}, {len(stats):,} ISIN files contain {stats.days.sum():,} daily "
             f"and {stats.weeks.sum():,} completed weekly candles. {stats.nse.sum():,} rows are NSE. "
             f"{stats.pre_nse.sum():,} rows precede the first NSE candle or belong to BSE-only histories.",
             "", f"{len(applied):,} applications represent {len(unique):,} distinct native events. "
             "A confirmed predecessor can contribute to both a historical ISIN and its stitched successor.",
             "", "## Applied events by ex-date year", "",
             "| Year | " + " | ".join(CAP_REPORT) + " |", "|---|" + "---:|" * len(CAP_REPORT)]
    for year, rows in applied.groupby(applied.ex_date.astype("string").str[:4]):
        counts = rows.type.value_counts()
        lines.append(f"| {year} | " + " | ".join(f"{counts.get(k, 0):,}" for k in CAP_REPORT) + " |")
    flat = events[events.status.eq("retained the adjusted prices")].drop_duplicates(["isin", "applied_date", "type"])
    lines.extend(["| Total | " + " | ".join(f"{(applied.type == k).sum():,}" for k in CAP_REPORT) + " |",
                  "", "## Determined factors and flat returns by type", "",
                  "Counts cover each output ISIN and event type. Flat returns are counted on the data cleaning-excluded "
                  "sessions. The ledger records other skipped notices separately.", "",
                  "| Type | Determined and applied | Retained the adjusted prices at 0% |", "|---|---:|---:|"])
    for kind in [*CAP_REPORT, "share_event", "unexplained"]:
        lines.append(f"| {kind} | {applied.type.eq(kind).sum():,} | {flat.type.eq(kind).sum():,} |")
    lines.extend(["", "## Largest absolute event-day returns", "",
                  "Ranked by the absolute adjusted daily close return for each output ISIN and session. "
                  "The table shows signed returns. Stitched histories can repeat a native event.", "",
                  "| ISIN | Symbol | Session | Event | Return |", "|---|---|---|---|---:|"])
    days = events[events.event_return.notna()].sort_values(["isin", "applied_date", "type"])
    days = days.groupby(["isin", "applied_date"], as_index=False).agg(
        symbol=("symbol", "first"), type=("type", lambda kinds: "+".join(sorted(set(kinds)))),
        event_return=("event_return", "first"))
    for r in days.loc[days.event_return.abs().nlargest(20).index].itertuples():
        lines.append(f"| {r.isin} | {r.symbol} | {r.applied_date} | {r.type} | {r.event_return:+.2%} |")
    lines.extend(["", "## Coverage and unresolved records", "",
                  f"the data cleaning excluded {stats.excluded.sum():,} daily returns. the corporate-action adjustment retained "
                  f"{(events.type == 'unexplained').sum():,} unexplained days and "
                  f"{(events.type == 'share_event').sum():,} share-conversion days at the adjusted prices flat return.",
                  "", "| Event ledger status | Rows |", "|---|---:|"])
    for label, count in events.status.value_counts().items():
        lines.append(f"| {label} | {count:,} |")
    unexplained = events[events.type.eq("unexplained")]
    lines.extend(["", "<details><summary>Unexplained dates by ISIN</summary>", "",
                  "| ISIN | Session dates retained at zero return |", "|---|---|"])
    for isin, rows in unexplained.groupby("isin", sort=True):
        lines.append(f"| {isin} | {', '.join(sorted(rows.ex_date))} |")
    lines.extend(["", "</details>"])
    rights = events[events.method.eq("TERP") & ~events.status.eq("superseded ex-date")].drop_duplicates(
        ["native_isin", "symbol", "ex_date"])
    flags = rights[rights.flagged_rights.eq(True)]
    lines.extend(["", "## Rights cross-check", "",
                  f"{rights.rights_difference.notna().sum():,} of {len(rights):,} native TERP valuations "
                  f"have an ex-date opening quote. {len(flags):,} differ by over 5% "
                  "(native open / TERP − 1).", "",
                  "| Native ISIN | Ex-date | TERP factor | Open / prior close | Difference |",
                  "|---|---|---:|---:|---:|"])
    for r in flags.itertuples():
        lines.append(f"| {r.native_isin} | {r.ex_date} | {r.f:.6g} | {r.open_factor:.6g} | {r.rights_difference:.2%} |")
    lines.extend(["", "The CSV lists every application, skipped notice and retained flat day with its ISIN, "
                  "date and evidence. Demergers use the native opening price divided by the previous native close. "
                  "Rights premiums and percentage dividends use the ex-date face value. The reference snapshot "
                  "and dated split or consolidation terms supply the face-value history.",
                  "", "Daily OHLC equals the adjusted prices OHLC times the cumulative tr_factor. Volume and share units follow "
                  "the adjusted prices. Dividend is rupees per native share on the application date. Weekly dividend sums the "
                  "week’s cash amounts, event lists its action days, and tr_factor is the last session’s value. "
                  "Compute the corporate-action adjustment returns from close. The inherited the data cleaning return columns and flags retain their source meaning.",
                  "", "The dividend factor is C / (C + D), where C is the native ex-date close and D is cash "
                  "per share. The cash-inclusive native return is (C + D) / P − 1. Ordinary dividend days "
                  "apply this factor to the data cleaning price return. "
                  "The latest close anchors each chain. Historical levels incorporate later events.",
                  "", f"Full invocation took {timing:.1f} seconds through candle generation and ledger assembly."])
    if smoke_measurement:
        lines.extend(["", f"The 50-stock smoke build took {smoke_measurement['elapsed']:.1f}s "
                      f"({smoke_measurement['prep']:.1f}s of shared archive preparation). "
                      f"The projected full build was {smoke_measurement['estimate']/60:.2f} minutes."])
    return "\n".join(lines) + "\n"


CAP_REPORT = ["dividend", "rights", "demerger", "scheme", "capital_reduction"]


def build(smoke=False):
    started = time.monotonic()
    paths = {p.stem: p for p in adjusted.CLEAN_DAY.glob("*.parquet")}
    expected = {p.stem for p in (adjusted.ADJUSTED / "day").glob("*.parquet")}
    if not paths or paths.keys() != expected:
        raise ValueError("the data cleaning/the adjusted prices ISIN file sets must be nonempty and identical")
    state = OUTPUT / ".resume"
    state.mkdir(parents=True, exist_ok=True)
    bc, archives = input_files()
    if not bc or not archives:
        raise ValueError("Missing Bc or bhavcopy archive inputs")
    key, table = catalog(bc, archives, state)
    selected = smoke_sample(table, paths) if smoke else sorted(paths)
    table_by_id = defaultdict(list)
    for index, row in enumerate(_records(table)):
        row["candidate"] = index
        table_by_id[row["native_isin"]].append(row)
    prep = time.monotonic() - started
    print(f"Prepared {len(table):,} candidate events in {prep:.1f}s; processing {len(selected):,} ISINs", flush=True)
    stats, audit, reused = [], [], 0
    with sqlite3.connect(state / "stocks.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS stocks (isin TEXT PRIMARY KEY, signature TEXT, stats TEXT, audit TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS smoke (signature TEXT PRIMARY KEY, measurement TEXT)")
        for isin in selected:
            path = paths[isin]
            day, week = (OUTPUT / interval / path.name for interval in ("day", "week"))
            inputs = key + file_key(path) + file_key(adjusted.ADJUSTED / "day" / path.name)
            checkpoint = db.execute("SELECT signature, stats, audit FROM stocks WHERE isin=?", (isin,)).fetchone()
            if (not smoke and checkpoint and day.exists() and week.exists()
                    and checkpoint[0] == inputs + file_key(day) + file_key(week)):
                counts, rows = json.loads(checkpoint[1]), json.loads(checkpoint[2])
                reused += 1
            else:
                counts, rows = _process(path, table_by_id, OUTPUT)
                db.execute("INSERT OR REPLACE INTO stocks VALUES (?, ?, ?, ?)",
                           (isin, inputs + file_key(day) + file_key(week), json.dumps(counts), json.dumps(rows)))
                db.commit()  # Only mark complete after both atomic Parquet writes have succeeded.
            stats.append(counts)
            audit.extend(rows)
        elapsed = time.monotonic() - started
        if smoke:
            estimate = prep + (elapsed - prep) * len(paths) / len(selected)
            db.execute("INSERT OR REPLACE INTO smoke VALUES (?, ?)",
                       (key, json.dumps(dict(prep=prep, elapsed=elapsed, estimate=estimate))))
        smoke_record = db.execute("SELECT measurement FROM smoke WHERE signature=?", (key,)).fetchone()
    if smoke:
        applied = Counter(r["type"] for r in audit if r["status"] == "applied")
        print(f"Smoke {len(selected)} ISINs in {elapsed:.1f}s (stock phase {elapsed-prep:.1f}s); "
              f"estimated full build {estimate / 60:.2f} minutes. Applied {dict(applied)}", flush=True)
        return
    seen = {r["candidate"] for r in audit if "candidate" in r}
    for i, row in enumerate(_records(table)):
        if i not in seen:
            if row["status"] == "ready":
                row["status"] = "outside covered ISIN history"
            audit.append(dict(row, isin=row["native_isin"]))
    events = pd.DataFrame(audit).reindex(columns=LEDGER).sort_values(["isin", "ex_date", "type"])
    with atomic_output(RESULTS / LEDGER_NAME) as tmp:
        events.to_csv(tmp, index=False)
    with atomic_output(RESULTS / REPORT_NAME) as tmp:
        tmp.write_text(report(events, pd.DataFrame(stats), time.monotonic() - started,
                              json.loads(smoke_record[0]) if smoke_record else None), encoding="utf-8")
    print(f"Built {len(selected):,} ISINs ({reused:,} resumed) in {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Time a fresh 50-stock sample and estimate full runtime")
    parser.add_argument("--price-only", action="store_true", help="the price-only rerun: price-only series in data/processed/adjusted_px")
    args = parser.parse_args()
    if args.price_only:
        PRICE_ONLY, OUTPUT = True, adjusted.ADJUSTED.with_name("adjusted_px")
        LEDGER_NAME, REPORT_NAME = "price_only_events.csv", "price_only_report.md"
    build(args.smoke)

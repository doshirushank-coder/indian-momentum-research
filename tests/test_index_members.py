from datetime import date, timedelta

import pandas as pd
import pytest

from src.config import RESEARCH_CUTOFF
from src.data.index_members import (FILES, MembershipUnavailable, build, members_on,
                                    missing_data, report)

START = "2011-01-03"
CHANGE = "2011-01-10"
OLD, NEW, OTHER = "INE001A01010", "INE002A01018", "INE003A01016"


def store(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def example(tmp_path):
    data = tmp_path / "data"
    start = pd.Timestamp(START, tz="Asia/Kolkata")
    change = pd.Timestamp(CHANGE, tz="Asia/Kolkata")
    sessions = pd.DataFrame({"date": [start, change, change], "symbol": ["REUSED", "REUSED", "EXTRA"],
                             "isin": [OLD, NEW, OTHER]})
    store(sessions, data / "processed/nse_sessions.parquet")
    notices = tmp_path / "notices.csv"
    pd.DataFrame([
        ["opening", START, START, START, "REUSED", "", "opening roster"],
        ["remove", "2011-01-06", CHANGE, START, "REUSED", "", "replacement"],
        ["add", "2011-01-06", CHANGE, CHANGE, "REUSED", "", "replacement"],
    ], columns=["action", "published_on", "effective_on", "identity_on", "symbol", "isin",
                "source"]).to_csv(notices, index=False)
    periods = tmp_path / "periods.csv"
    periods.write_text("first_day,last_day,opening_count\n2011-01-03,2011-01-12,1\n")
    return notices, periods, data


@pytest.mark.parametrize("index", FILES)
def test_dated_roster_and_no_lookahead(index, tmp_path):
    notices, periods, data = example(tmp_path)
    build(index, notices, periods, data=data, directory=tmp_path)
    get = lambda day: members_on(index, day, directory=tmp_path)
    assert get(START) == get("2011-01-06") == get("2011-01-09") == {OLD}
    assert get(CHANGE) == get("2011-01-12") == {NEW}
    assert get("2011-01-09T19:00:00Z") == {NEW}  # Monday in India
    for day in ["2011-01-02", "2011-01-13", RESEARCH_CUTOFF + timedelta(days=1)]:
        with pytest.raises(MembershipUnavailable):
            get(day)
    records = pd.read_csv(notices)
    records.loc[2, "symbol"] = "EXTRA"
    records.to_csv(notices, index=False)
    build(index, notices, periods, data=data, directory=tmp_path)
    assert get("2011-01-09") == {OLD}
    assert get(CHANGE) == {OTHER}


def test_gaps_published_untraded_isin_and_invalid_inputs(tmp_path):
    notices, periods, data = example(tmp_path)
    records = pd.read_csv(notices)
    later = records.iloc[:1].assign(symbol="MERGED", isin=OTHER, published_on="2011-02-01",
                                    identity_on="2011-02-01", effective_on="2011-02-01")
    pd.concat([records, later]).to_csv(notices, index=False)
    with periods.open("a") as f:
        f.write("2011-02-01,2011-02-01,1\n")
    build("NIFTY 500", notices, periods, data=data, directory=tmp_path)
    assert members_on("NIFTY 500", "2011-02-01", directory=tmp_path) == {OTHER}
    with pytest.raises(MembershipUnavailable):
        members_on("NIFTY 500", "2011-01-13", directory=tmp_path)
    output = (tmp_path / FILES["NIFTY 500"]).read_bytes()
    for invalid, error in [
        (later.assign(isin=""), "Cannot resolve"),
        (later.assign(identity_on="2011-02-02"), "identity date"),
        (later.assign(published_on="2011-02-02"), "effective/identity date"),
        (later.assign(action="add"), "opening roster"),
        (later.assign(effective_on="2011-01-29"), "opening roster"),
    ]:
        pd.concat([records, invalid]).to_csv(notices, index=False)
        with pytest.raises(ValueError, match=error):
            build("NIFTY 500", notices, periods, data=data, directory=tmp_path)
        assert (tmp_path / FILES["NIFTY 500"]).read_bytes() == output


def test_missing_identity_transition_prevents_publication(tmp_path):
    notices, periods, data = example(tmp_path)
    pd.read_csv(notices).iloc[:1].to_csv(notices, index=False)
    with pytest.raises(ValueError, match="Reconcile dated symbol/ISIN change"):
        build("NIFTY 50", notices, periods, data=data, directory=tmp_path)
    assert not (tmp_path / FILES["NIFTY 50"]).exists()


def test_coverage_keeps_missing_and_credits_documented_predecessor(tmp_path):
    notices, periods, data = example(tmp_path)
    build("NIFTY 50", notices, periods, data=data, directory=tmp_path)
    (tmp_path / FILES["NIFTY 500"]).write_text((tmp_path / FILES["NIFTY 50"]).read_text().splitlines()[0] + "\n")
    store(pd.DataFrame([[NEW, "NSE", "ACTIVE", "ACTIVEB"], [OTHER, "NSE", "OTHER", None]],
                       columns=["isin", "chosen_exchange", "chosen_symbol", "bse_symbol"]),
          data / "processed/securities.parquet")
    dates = pd.to_datetime([START]).tz_localize("Asia/Kolkata")
    store(pd.DataFrame({"date": dates}), data / "raw/day/BSE_ACTIVEB.parquet")
    holdout = pd.Timestamp(RESEARCH_CUTOFF + timedelta(days=1), tz="Asia/Kolkata")
    store(pd.DataFrame({"date": [holdout]}), data / "raw/day/NSE_OTHER.parquet")
    store(pd.DataFrame({"date": dates, "identity": ["old_isin"], "source": ["kite_nse"],
                        "identity_isin": [OLD]}), data / f"processed/day/{NEW}.parquet")
    assert missing_data({OLD, NEW, OTHER}, data=data) == ([OTHER], sorted([OLD, OTHER]))
    rendered = report(directory=tmp_path, data=data)
    assert "2 distinct ISINs" in rendered and "Missing Kite (0)" in rendered
    assert f"Missing the exchange stitching (1): {OLD}" in rendered and "unknown" in rendered
    assert members_on("NIFTY 50", date(2011, 1, 4), directory=tmp_path) == {OLD}

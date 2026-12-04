from datetime import date

import pandas as pd
import pytest

from src import config


def test_research_cutoff_is_a_single_configured_date():
    assert config.RESEARCH_CUTOFF == date(2026, 11, 23)
    assert config.load()["research_cutoff"] == config.RESEARCH_CUTOFF


def test_index_symbols_are_exchange_qualified_and_unique():
    symbols = config.INDEX_SYMBOLS
    assert {"NSE:NIFTY 50", "NSE:NIFTY 500", "NSE:INDIA VIX"} <= set(symbols)
    assert len(symbols) == len(set(symbols))
    assert all(s.startswith("NSE:") for s in symbols)


def test_research_only_drops_the_holdout_including_tz_aware_dates():
    dates = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25"]).tz_localize("Asia/Kolkata")
    frame = pd.DataFrame({"date": dates, "close": [1.0, 2.0, 3.0, 4.0]})
    kept = config.research_only(frame)
    assert kept.close.tolist() == [1.0, 2.0]
    hourly = pd.DataFrame({"date": pd.to_datetime(["2026-11-23 15:15", "2026-11-24 09:15"]).tz_localize("Asia/Kolkata")})
    assert len(config.research_only(hourly)) == 1


def test_bad_cutoff_is_rejected(tmp_path):
    path = tmp_path / "research.toml"
    path.write_text('research_cutoff = "soon"\n[indices]\nsymbols = []\n')
    with pytest.raises(ValueError):
        config.load(path)

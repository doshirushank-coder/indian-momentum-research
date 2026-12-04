from datetime import date

import numpy as np
import pandas as pd

from src.features import index_momentum as im

DAYS = pd.bdate_range("2020-01-01", periods=120, tz="Asia/Kolkata")


def test_flags_need_close_above_50ema_and_the_stack():
    up = pd.Series(np.linspace(100, 200, len(DAYS)), index=DAYS)
    f = im.index_flags(up)
    assert not f.market_ok.iloc[:48].any()                       # 50 EMA undefined
    assert f.market_ok.iloc[-1] and f.in_momentum.iloc[-1]
    down = pd.Series(np.linspace(200, 100, len(DAYS)), index=DAYS)
    assert not im.index_flags(down).market_ok.iloc[-1]


def test_attach_uses_sector_then_size_then_broad():
    rising = pd.Series(np.linspace(100, 200, len(DAYS)), index=DAYS)
    falling = pd.Series(np.linspace(200, 100, len(DAYS)), index=DAYS)
    late = rising.copy(); late.iloc[:100] = np.nan                    # sector index with no history before day 100
    indices = pd.concat([im.index_flags(rising).assign(index="NIFTY IT").reset_index(names="date"),
                         im.index_flags(falling).assign(index="NIFTY SMLCAP 250").reset_index(names="date"),
                         im.index_flags(rising).assign(index="NIFTY 500").reset_index(names="date"),
                         im.index_flags(rising).assign(index="NIFTY MIDCAP 150").reset_index(names="date"),
                         im.index_flags(late.dropna()).assign(index="NIFTY CHEMICALS").reset_index(names="date")])
    sectors = pd.DataFrame({"isin": ["A", "B", "C"], "sector_index": ["NIFTY IT", None, "NIFTY CHEMICALS"]})
    size = pd.DataFrame({"isin": ["A", "B", "C"], "effective_from": [date(2020, 1, 1)] * 3,
                         "effective_to": [date(2020, 12, 31)] * 3, "group": ["small", "small", "mid"]})
    rows = pd.DataFrame({"date": [DAYS[-1]] * 3 + [DAYS[60]], "isin": ["A", "B", "C", "C"]})
    out = im.attach(rows, indices, sectors, size).reset_index(drop=True)
    # C: NIFTY CHEMICALS has only 20 bars on the last day (50 EMA undefined) -> falls back to its size index (mid, rising).
    assert out.market_source.tolist() == ["sector", "size", "size", "size"]
    assert out.market_index.tolist() == ["NIFTY IT", "NIFTY SMLCAP 250", "NIFTY MIDCAP 150", "NIFTY MIDCAP 150"]
    assert out.market_ok.tolist() == [True, False, True, True]
    nogroup = im.attach(pd.DataFrame({"date": [DAYS[-1]], "isin": ["Z"]}), indices, sectors, size)
    assert nogroup.market_source.iloc[0] == "broad" and nogroup.market_index.iloc[0] == "NIFTY 500"

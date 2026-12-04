from datetime import date
from unittest.mock import MagicMock

import pytest

from src.data import tri


def test_fetch_range_parses_tri_and_ntr_and_stops_on_errors():
    session = MagicMock()
    ok = MagicMock(status_code=200)
    ok.json.return_value = [{"Date": "31 Jan 2011", "TotalReturnsIndex": "6,910.76", "NTR_Value": "6664.46"},
                            {"Date": "28 Jan 2011", "TotalReturnsIndex": "6918.59", "NTR_Value": "6672.01"}]
    session.post.return_value = ok
    frame = tri.fetch_range(session, "NIFTY 50", date(2011, 1, 1), date(2011, 1, 31))
    assert frame.tri.tolist() == [6910.76, 6918.59] and frame.ntr.iloc[0] == 6664.46
    assert str(frame.date.dt.tz) == "Asia/Kolkata"
    body = session.post.call_args.kwargs["data"]
    assert "01-Jan-2011" in body and "31-Jan-2011" in body and "NIFTY 50" in body
    session.post.return_value = MagicMock(status_code=403)
    with pytest.raises(RuntimeError, match="403"):
        tri.fetch_range(session, "NIFTY 50", date(2011, 1, 1), date(2011, 1, 31))

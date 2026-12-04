import io
import zipfile
from datetime import date
from unittest.mock import MagicMock

from src.data import nse_archive


def response(status, content=b""):
    r = MagicMock(); r.status_code = status; r.content = content
    return r


def test_fetch_resumes_records_404_and_stops_on_block(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_archive, "BANDS_DIR", tmp_path / "bands")
    session = MagicMock()
    session.get.side_effect = [response(200, b"Symbol,Series,Security Name,Band\nA,EQ,A Ltd,5\n"), response(404)]
    counts = nse_archive.fetch("bands", date(2020, 1, 1), date(2020, 1, 2), session=session, pause=0)
    assert counts == {"downloaded": 1, "cached": 0, "unavailable": 1}
    session.get.side_effect = [response(403)]
    again = nse_archive.fetch("bands", date(2020, 1, 1), date(2020, 1, 2), session=session, pause=0)
    assert again == {"downloaded": 0, "cached": 1, "unavailable": 1}       # no request needed
    try:
        nse_archive.fetch("bands", date(2020, 1, 3), date(2020, 1, 3), session=session, pause=0)
        raise AssertionError("a 403 must stop the run")
    except RuntimeError as error:
        assert "403" in str(error)


def test_actions_keep_only_the_bc_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(nse_archive, "ACTIONS_DIR", tmp_path / "actions")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Bc030111.csv", "SERIES,SYMBOL,PURPOSE\nEQ,X,BONUS 1:1\n"); z.writestr("Pd030111.csv", "big")
        z.writestr("ffix030111.csv", "INDEX_FLG,SYMBOL\n,S&P CNX Nifty Sec.\n")
    session = MagicMock(); session.get.side_effect = [response(200, buf.getvalue())]
    nse_archive.fetch("actions", date(2011, 1, 3), date(2011, 1, 3), session=session, pause=0)
    assert (tmp_path / "actions/bc_20110103.csv").read_text().startswith("SERIES,SYMBOL,PURPOSE")
    assert (tmp_path / "actions/ffix_20110103.csv").read_text().startswith("INDEX_FLG")

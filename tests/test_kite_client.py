from io import BytesIO
from unittest.mock import MagicMock, Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from kiteconnect.exceptions import DataException, TokenException

from src.data import kite_client


@pytest.fixture
def mock_login(monkeypatch, tmp_path):
    monkeypatch.setenv("KITE_API_KEY", "fake-api-key")
    monkeypatch.setenv("KITE_API_SECRET", "fake-api-secret")
    monkeypatch.setattr(kite_client, "load_dotenv", Mock())
    monkeypatch.setattr(kite_client, "KiteConnect", Mock())
    monkeypatch.setattr(kite_client, "TOKEN_PATH", tmp_path / "data" / ".kite_token")
    monkeypatch.setattr(kite_client, "HTTPServer", MagicMock())
    monkeypatch.setattr(kite_client.webbrowser, "open", Mock(return_value=True))
    kite = kite_client.KiteConnect.return_value
    kite.login_url.return_value = "https://example.invalid/login?api_key=fake-api-key"
    kite.generate_session.return_value = {"access_token": "fake-access-token"}
    return kite


def test_cli_exchanges_callback_and_caches_token(mock_login, capsys):
    def handle_request():
        login_url = kite_client.webbrowser.open.call_args.args[0]
        login_query = parse_qs(urlsplit(login_url).query)
        state = parse_qs(login_query["redirect_params"][0])["state"][0]
        path, expected_status = next(callbacks)
        request = f"GET {path.format(state=state)} HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n"
        socket = Mock()
        socket.makefile.return_value = BytesIO(request.encode("ascii"))
        handler = kite_client.HTTPServer.call_args.args[1]
        handler(socket, ("127.0.0.1", 12345), server)

        response = b"".join(call.args[0] for call in socket.sendall.call_args_list)
        assert response.startswith(f"HTTP/1.0 {expected_status} ".encode())
        assert b"fake-request-token" not in response

    callbacks = iter([
        ("/favicon.ico", 404),
        ("/?request_token=fake-request-token&status=success&state=wrong", 400),
        ("/?status=success&state={state}", 400),
        ("/?request_token=fake-request-token&status=success&state={state}", 200),
    ])
    server = kite_client.HTTPServer.return_value
    server.handle_request.side_effect = handle_request

    assert kite_client.main() == 0

    kite_client.load_dotenv.assert_called_once_with(kite_client.PROJECT_ROOT / ".env")
    kite_client.KiteConnect.assert_called_once_with(api_key="fake-api-key")
    assert kite_client.HTTPServer.call_args.args[0] == ("127.0.0.1", 5000)
    mock_login.profile.assert_not_called()
    mock_login.generate_session.assert_called_once_with("fake-request-token", api_secret="fake-api-secret")
    assert kite_client.TOKEN_PATH.read_text() == "fake-access-token"
    assert kite_client.TOKEN_PATH.stat().st_mode & 0o777 == 0o600
    assert list(kite_client.TOKEN_PATH.parent.iterdir()) == [kite_client.TOKEN_PATH]
    assert capsys.readouterr() == ("Kite session is ready.\n", "")


def test_reuses_cached_session(mock_login):
    kite_client.TOKEN_PATH.parent.mkdir()
    kite_client.TOKEN_PATH.write_text("fake-cached-token\n")

    assert kite_client.get_client() is mock_login

    mock_login.set_access_token.assert_called_once_with("fake-cached-token")
    mock_login.profile.assert_called_once_with()
    mock_login.generate_session.assert_not_called()
    kite_client.HTTPServer.assert_not_called()
    kite_client.webbrowser.open.assert_not_called()


def test_replaces_rejected_session(mock_login, monkeypatch):
    kite_client.TOKEN_PATH.parent.mkdir()
    kite_client.TOKEN_PATH.write_text("fake-expired-token")
    mock_login.profile.side_effect = TokenException("Session rejected")
    monkeypatch.setattr(kite_client, "_receive_request_token", Mock(return_value="fake-request-token"))

    assert kite_client.get_client() is mock_login

    mock_login.set_access_token.assert_called_once_with("fake-expired-token")
    mock_login.generate_session.assert_called_once_with("fake-request-token", api_secret="fake-api-secret")
    assert kite_client.TOKEN_PATH.read_text() == "fake-access-token"


def test_profile_error_keeps_cache_and_hides_api_response(mock_login, capsys):
    kite_client.TOKEN_PATH.parent.mkdir()
    kite_client.TOKEN_PATH.write_text("fake-cached-token")
    mock_login.profile.side_effect = DataException("Raw response with fake-cached-token")

    assert kite_client.main() == 1

    assert kite_client.TOKEN_PATH.read_text() == "fake-cached-token"
    kite_client.webbrowser.open.assert_not_called()
    assert capsys.readouterr() == ("", "Could not validate the cached Kite session. Try again shortly.\n")


def test_failed_exchange_hides_api_response_and_leaves_no_cache(mock_login, monkeypatch, capsys):
    monkeypatch.setattr(kite_client, "_receive_request_token", Mock(return_value="fake-request-token"))
    mock_login.generate_session.side_effect = DataException("Raw response with fake-request-token")

    assert kite_client.main() == 1

    assert not kite_client.TOKEN_PATH.exists()
    assert capsys.readouterr() == ("", "Could not exchange the Kite login callback. Run the login helper again.\n")


def test_missing_credentials_do_not_start_login(mock_login, monkeypatch, capsys):
    monkeypatch.delenv("KITE_API_SECRET")

    assert kite_client.main() == 1

    kite_client.KiteConnect.assert_not_called()
    kite_client.webbrowser.open.assert_not_called()
    assert capsys.readouterr() == ("", "Set KITE_API_KEY and KITE_API_SECRET in the project .env file.\n")


def test_callback_timeout_closes_server(mock_login, monkeypatch):
    monkeypatch.setattr(kite_client, "monotonic", Mock(side_effect=[0, 0, kite_client.CALLBACK_TIMEOUT]))

    with pytest.raises(kite_client.KiteLoginError, match="Timed out waiting for Kite login"):
        kite_client.get_client()

    server = kite_client.HTTPServer.return_value
    server.handle_request.assert_called_once_with()
    server.__exit__.assert_called_once()
    mock_login.generate_session.assert_not_called()

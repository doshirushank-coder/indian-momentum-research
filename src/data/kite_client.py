"""Authenticate a Kite Connect client for market data research."""

import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from os import getenv
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import parse_qs, urlencode

from dotenv import load_dotenv
from kiteconnect import KiteConnect
from kiteconnect.exceptions import TokenException


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKEN_PATH = PROJECT_ROOT / "data" / ".kite_token"
CALLBACK_ADDRESS = ("127.0.0.1", 5000)
CALLBACK_TIMEOUT = 180


class KiteLoginError(RuntimeError):
    """A login failure with a message safe to display in the terminal."""


def _receive_request_token(kite: KiteConnect) -> str:
    state = token_urlsafe(32)
    redirect_params = urlencode({"state": state})
    login_url = kite.login_url() + "&" + urlencode({"redirect_params": redirect_params})
    request_token = None

    class CallbackHandler(BaseHTTPRequestHandler):
        timeout = 5  # A browser may open a connection before sending its request.

        def log_message(self, format, *args):
            # The default request log includes the token in the query string.
            pass

        def do_GET(self):
            nonlocal request_token
            path, _, query = self.path.partition("?")
            params = parse_qs(query, keep_blank_values=True)
            tokens = params.get("request_token", [])

            if path != "/":
                status = HTTPStatus.NOT_FOUND
                body = b"Callback not found."
            elif (
                params.get("state") != [state]
                or params.get("status") != ["success"]
                or len(tokens) != 1
                or not tokens[0].strip()
            ):
                status = HTTPStatus.BAD_REQUEST
                body = b"Invalid Kite login callback."
            else:
                request_token = tokens[0]
                status = HTTPStatus.OK
                body = b"Kite login received. Return to the terminal to check the result."

            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

    try:
        server = HTTPServer(CALLBACK_ADDRESS, CallbackHandler)
    except OSError:
        raise KiteLoginError("Could not listen for the Kite redirect at http://127.0.0.1:5000/.") from None

    with server:
        try:
            opened = webbrowser.open(login_url)
        except (webbrowser.Error, OSError):
            opened = False
        if not opened:
            raise KiteLoginError("Could not open the browser for Kite login.")

        deadline = monotonic() + CALLBACK_TIMEOUT
        while request_token is None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise KiteLoginError("Timed out waiting for Kite login at http://127.0.0.1:5000/.")
            server.timeout = remaining
            server.handle_request()

    return request_token


def _cache_token(token: str) -> None:
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    # NamedTemporaryFile creates a private file. Replace the cache atomically.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=TOKEN_PATH.parent, delete=False) as file:
        temporary_path = Path(file.name)
        try:
            file.write(token)
            file.close()
            temporary_path.replace(TOKEN_PATH)
        finally:
            temporary_path.unlink(missing_ok=True)


def get_client() -> KiteConnect:
    """Return an authenticated client, prompting for browser login when needed."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = getenv("KITE_API_KEY")
    api_secret = getenv("KITE_API_SECRET")
    if not api_key or not api_secret:
        raise KiteLoginError("Set KITE_API_KEY and KITE_API_SECRET in the project .env file.")

    kite = KiteConnect(api_key=api_key)
    try:
        cached_token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        cached_token = ""
    except OSError:
        raise KiteLoginError("Could not read data/.kite_token.") from None

    if cached_token:
        try:
            kite.set_access_token(cached_token)
            kite.profile()
        except TokenException:
            pass  # Kite expired or revoked the session.
        except Exception:
            # SDK errors can include raw response bodies. Keep them out of terminal output.
            raise KiteLoginError("Could not validate the cached Kite session. Try again shortly.") from None
        else:
            return kite

    request_token = _receive_request_token(kite)
    try:
        session = kite.generate_session(request_token, api_secret=api_secret)
        access_token = session["access_token"]
    except Exception:
        raise KiteLoginError("Could not exchange the Kite login callback. Run the login helper again.") from None
    if not isinstance(access_token, str) or not access_token.strip():
        raise KiteLoginError("Kite returned an empty or invalid access token.")

    try:
        _cache_token(access_token)
    except OSError:
        raise KiteLoginError("Could not save data/.kite_token.") from None
    return kite


def main() -> int:
    try:
        get_client()
    except KiteLoginError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Kite login cancelled.", file=sys.stderr)
        return 130
    print("Kite session is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

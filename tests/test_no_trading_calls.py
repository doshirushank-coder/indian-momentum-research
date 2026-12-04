"""Safety guard: code in src/ must never place, change or cancel orders, or touch GTT/funds.

This project is research and backtesting only. The test scans every Python file in src/ and fails
if it references a Kite order, GTT or funds method, either directly (kite.place_order(...)),
by name (getattr(kite, "place_order")), or through the SDK's raw request helpers or URL paths.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

FORBIDDEN_NAMES = {
    # Orders
    "place_order", "modify_order", "cancel_order", "exit_order", "place_autoslice_order",
    "convert_position",
    # Mutual fund orders and SIPs
    "place_mf_order", "cancel_mf_order", "place_mf_sip", "modify_mf_sip", "cancel_mf_sip",
    # GTT (all of it, including reads)
    "place_gtt", "modify_gtt", "delete_gtt", "get_gtt", "get_gtts",
    # Funds
    "margins",
    # Raw SDK write helpers that bypass the named methods
    "_post", "_put", "_delete",
}

# Raw Kite REST paths and SDK route keys for the same endpoints.
FORBIDDEN_FRAGMENTS = (
    "/orders", "/gtt", "/user/margins", "/mf/orders", "/mf/sips",
    "order.place", "order.modify", "order.cancel", "gtt.", "user.margins",
)


def find_violations(source: str, filename: str = "<string>") -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.Attribute):
            name = node.attr
        elif isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.alias):
            name = node.asname or node.name.rsplit(".", 1)[-1]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_NAMES:
                name = node.value
            elif node.value == "gtt" or any(f in node.value for f in FORBIDDEN_FRAGMENTS):
                found.append(f"{filename}:{node.lineno}: {node.value!r}")
                continue
            else:
                continue
        else:
            continue
        if name in FORBIDDEN_NAMES:
            found.append(f"{filename}:{node.lineno}: {name}")
    return found


def test_src_has_no_order_gtt_or_funds_calls():
    files = sorted(SRC.rglob("*.py"))
    assert files, "no Python files found in src/"
    violations = [
        v for path in files
        for v in find_violations(path.read_text(encoding="utf-8"), str(path.relative_to(SRC.parent)))
    ]
    assert not violations, "Trading/GTT/funds calls are not allowed in src/:\n" + "\n".join(violations)


@pytest.mark.parametrize("snippet", [
    "kite.place_order(variety='regular')",
    "kite.modify_order('regular', 1)",
    "kite.cancel_order('regular', 1)",
    "kite.place_gtt()",
    "kite.get_gtts()",
    "kite.margins()",
    "getattr(kite, 'place_order')()",
    "from kiteconnect.connect import KiteConnect as K; K.cancel_order",
    "kite._post('order.place', url_args={'variety': 'regular'})",
    "requests.post(root + '/orders/regular')",
    "requests.get(root + '/user/margins')",
])
def test_guard_catches_forbidden_calls(snippet):
    assert find_violations(snippet)


@pytest.mark.parametrize("snippet", [
    "kite.profile()",
    "kite.instruments('NSE')",
    "kite.historical_data(738561, start, end, 'day')",
    "kite.generate_session(token, api_secret=secret)",
])
def test_guard_allows_data_calls(snippet):
    assert not find_violations(snippet)

"""Estimated retail delivery charges for one net fill per scrip per session."""
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd

DEFAULT_COSTS = Path(__file__).with_name("costs.toml")


def price_fills(fills: pd.DataFrame, cost_config: Path) -> pd.DataFrame:
    """Add fill price, statutory charges and signed cash flow to open-price fills."""
    with Path(cost_config).open("rb") as handle:
        rates = tomllib.load(handle)
    numbers = [rates[k] for k in ("brokerage", "stt", "sebi", "gst", "stamp_buy",
                                   "dp_sell_inr", "slippage_bps")]
    numbers.extend(rates["exchange"].values())
    numbers.extend(rates["ipft"].values())
    if not all(np.isfinite(n) and n >= 0 for n in numbers) or rates["slippage_bps"] >= 10_000:
        raise ValueError("Cost settings must be finite, nonnegative and slippage below 100%")

    exchange_rate = fills["exchange"].map(rates["exchange"]).astype(float)
    if exchange_rate.isna().any():
        raise ValueError("Missing or unknown exchange tariff on a fill")
    side = np.sign(fills["shares"])
    fills = fills.copy()
    fills["fill_price"] = fills["open"] * (1 + side * rates["slippage_bps"] / 10_000)
    value = fills["shares"].abs() * fills["fill_price"]
    fills["value"] = value
    fills["slippage"] = fills["shares"] * (fills["fill_price"] - fills["open"])
    fills["brokerage"] = value * rates["brokerage"]
    fills["stt"] = value * rates["stt"]
    fills["exchange_fee"] = value * exchange_rate
    fills["sebi"] = value * rates["sebi"]
    ipft_rate = fills["exchange"].map(rates["ipft"]).astype(float).fillna(0)
    fills["ipft"] = value * ipft_rate
    taxable = fills["brokerage"] + fills["exchange_fee"] + fills["sebi"] + fills["ipft"]
    fills["gst"] = taxable * rates["gst"]
    fills["stamp"] = value * rates["stamp_buy"] * (side > 0)
    fills["dp"] = rates["dp_sell_inr"] * (side < 0)
    fees = taxable + fills["gst"] + fills["stt"] + fills["stamp"] + fills["dp"]
    fills["total_cost"] = fees + fills["slippage"]
    fills["cash_flow"] = -side * value - fees
    return fills

"""Warehouse IO + data-vintage content hash for the SIFT data pipeline.

Layout under the warehouse root (default ``data/warehouse`` in the repo,
gitignored — raw vendor data never leaves the server):

    meta/exchanges-list.json            cached /exchanges-list response
    meta/symbol-list/<EX>-active.json   cached /exchange-symbol-list/<EX>
    meta/symbol-list/<EX>-delisted.json cached ...?delisted=1
    eod/<EX>/<SYMBOL>.parquet           one file per ticker, daily bars
    splits/<EX>/<SYMBOL>.json           cached /splits/<SYMBOL>.<EX> events
    live/<SYMBOL>.parquet               real-time quote snapshots
    universe/ranked_<asof>.parquet      full ranked candidate table
    universe/top<N>_pit_<asof>.parquet  point-in-time top-N listing
    universe/quarantined_<asof>.parquet symbols quarantined by quality screens
    universe/manifest.json              latest build metadata
    state/calls.json                    API call accounting (not vintage data)
    VINTAGE                             the data-vintage content hash
    vintage.json                        hash + build details

The *data vintage* (v3 scope doc section 3.2 / 5: "data vintage = content
hash") is a sha256 over every data file under the warehouse (meta/, eod/,
splits/, live/, universe/ — excluding the call-accounting state and the vintage
files themselves), so any byte change in the warehouse changes the hash.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Optional

import pandas as pd

VINTAGE_FILE = "VINTAGE"
VINTAGE_JSON = "vintage.json"
_EXCLUDED_TOP = {VINTAGE_FILE, VINTAGE_JSON, "state"}

EOD_COLUMNS = [
    "date", "open", "high", "low", "close", "adjusted_close",
    "volume", "dollar_volume", "symbol", "exchange",
]

# Per-exchange currency / sub-unit and calendar metadata for EODHD All-World.
# Sub-unit exchanges quote prices in minor currency units (e.g. LSE in GBX
# pence = 0.01 GBP); dollar_volume scaling resolves per-symbol currency first
# (via symbol_metadata[sym]["Currency"]) before falling back here.
EXCHANGE_SPECS: dict[str, dict[str, object]] = {
    "US": {"currency": "USD", "price_subunit_scale": 1.0, "calendar_profile": "US"},
    "LSE": {"currency": "GBP", "price_subunit_scale": 0.01, "calendar_profile": "UK"},
    "JSE": {"currency": "ZAR", "price_subunit_scale": 0.01, "calendar_profile": "ZA"},
    "TA": {"currency": "ILS", "price_subunit_scale": 0.01, "calendar_profile": "IL"},
    "XETRA": {"currency": "EUR", "price_subunit_scale": 1.0, "calendar_profile": "EU"},
    "PA": {"currency": "EUR", "price_subunit_scale": 1.0, "calendar_profile": "EU"},
    "TO": {"currency": "CAD", "price_subunit_scale": 1.0, "calendar_profile": "CA"},
    "TSE": {"currency": "JPY", "price_subunit_scale": 1.0, "calendar_profile": "JP"},
    "AU": {"currency": "AUD", "price_subunit_scale": 1.0, "calendar_profile": "AU"},
}

# Case-sensitive sub-unit codes (e.g. "GBp" pence vs "GBP" pounds) are checked
# BEFORE upper-casing; uppercase minor-unit codes ("GBX", "ZAC", "ILA") follow.
_SUBUNIT_CURRENCIES_EXACT: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 0.01),
    "ZAc": ("ZAR", 0.01),
    "ILa": ("ILS", 0.01),
}
SUBUNIT_CURRENCIES_UPPER: dict[str, tuple[str, float]] = {
    "GBX": ("GBP", 0.01),
    "ZAC": ("ZAR", 0.01),
    "ILA": ("ILS", 0.01),
}

# Conservative reference USD FX spot rates for major All-World currencies when
# explicit warehouse meta/fx_to_usd.json or eod/FOREX/*.parquet are absent.
REFERENCE_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "JPY": 0.0065,
    "AUD": 0.65,
    "ZAR": 0.055,
    "ILS": 0.27,
    "CHF": 1.13,
    "HKD": 0.128,
    "SEK": 0.094,
    "NOK": 0.091,
    "DKK": 0.145,
    "SGD": 0.75,
    "NZD": 0.59,
    "KRW": 0.00072,
    "TWD": 0.031,
    "INR": 0.012,
    "BRL": 0.17,
    "MXN": 0.050,
}


def exchange_spec(exchange: str) -> dict[str, object]:
    """Return currency, price sub-unit scale, and calendar profile for ``exchange``."""
    return dict(
        EXCHANGE_SPECS.get(
            str(exchange or "US").strip().upper(),
            {"currency": "UNKNOWN", "price_subunit_scale": 1.0, "calendar_profile": "NON_US"},
        )
    )


def symbol_currency_and_scale(
    exchange: str, symbol_meta: dict | None = None
) -> tuple[str, float]:
    """Resolve ``(major_currency, price_subunit_scale)`` per symbol from metadata.

    Prefers ``symbol_meta["Currency"]`` (converting sub-unit codes ``GBX``/``GBp``
    -> ``("GBP", 0.01)``, ``ZAC``/``ZAc`` -> ``("ZAR", 0.01)``, ``ILA``/``ILa``
    -> ``("ILS", 0.01)``, and major currencies to ``1.0``) before falling back
    to the exchange-level default.
    """
    if isinstance(symbol_meta, dict):
        raw_ccy = str(symbol_meta.get("Currency") or "").strip()
        if raw_ccy:
            if raw_ccy in _SUBUNIT_CURRENCIES_EXACT:
                return _SUBUNIT_CURRENCIES_EXACT[raw_ccy]
            up = raw_ccy.upper()
            if up in SUBUNIT_CURRENCIES_UPPER:
                return SUBUNIT_CURRENCIES_UPPER[up]
            return (up, 1.0)
    spec = exchange_spec(exchange)
    return (str(spec["currency"]), float(spec["price_subunit_scale"]))


def price_subunit_scale(exchange: str, symbol_meta: dict | None = None) -> float:
    """Scale factor converting quoted price units into major currency units."""
    return symbol_currency_and_scale(exchange, symbol_meta)[1]


def load_fx_rates_to_usd(root: str, asof: str | None = None) -> dict[str, float]:
    """Load warehouse USD FX conversion rates from ``meta/fx_to_usd.json`` and
    ``eod/FOREX/*.parquet`` up to ``asof``."""
    rates: dict[str, float] = {"USD": 1.0}
    asof_cut = str(asof)[:10] if asof else None

    fx_json = read_json(os.path.join(root, "meta", "fx_to_usd.json"))
    if isinstance(fx_json, dict):
        for k, val in fx_json.items():
            ccy = str(k or "").strip().upper()
            if not ccy:
                continue
            if isinstance(val, (int, float)):
                f = float(val)
                if math.isfinite(f) and f > 0.0:
                    rates[ccy] = f
            elif isinstance(val, dict):
                candidates = []
                for dk, dv_raw in val.items():
                    d_str = str(dk)[:10]
                    if asof_cut is not None and d_str > asof_cut:
                        continue
                    try:
                        f = float(dv_raw)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(f) and f > 0.0:
                        candidates.append((d_str, f))
                if candidates:
                    candidates.sort(key=lambda item: item[0])
                    rates[ccy] = candidates[-1][1]

    forex_dir = os.path.join(root, "eod", "FOREX")
    if os.path.isdir(forex_dir):
        for name in sorted(os.listdir(forex_dir)):
            if not name.endswith(".parquet"):
                continue
            stem = name[:-len(".parquet")].split(".")[0].upper()
            if len(stem) != 6 or not (stem.endswith("USD") or stem.startswith("USD")):
                continue
            df = read_parquet(os.path.join(forex_dir, name))
            if df is None or df.empty or "close" not in df.columns or "date" not in df.columns:
                continue
            work = df[["date", "close"]].copy()
            work["_d"] = work["date"].astype(str).str.slice(0, 10)
            if asof_cut is not None:
                work = work[work["_d"] <= asof_cut]
            work["close"] = pd.to_numeric(work["close"], errors="coerce")
            work = work[work["close"].notna() & (work["close"] > 0.0)].sort_values("_d")
            if work.empty:
                continue
            last_close = float(work["close"].iloc[-1])
            if not math.isfinite(last_close) or last_close <= 0.0:
                continue
            if stem.endswith("USD"):
                rates[stem[:3]] = last_close
            else:
                rates[stem[3:]] = 1.0 / last_close

    rates["USD"] = 1.0
    return rates


def resolve_fx_to_usd(
    currency: str,
    fx_rates_to_usd: dict[str, float] | None = None,
    *,
    allow_reference_fallback: bool = True,
) -> float | None:
    """Resolve ``1 unit of currency -> USD`` or ``None`` if unavailable (fail-closed)."""
    ccy = str(currency or "").strip().upper()
    if not ccy or ccy == "UNKNOWN":
        return None
    if ccy == "USD":
        return 1.0
    if fx_rates_to_usd and ccy in fx_rates_to_usd:
        val = float(fx_rates_to_usd[ccy])
        if math.isfinite(val) and val > 0.0:
            return val
    if allow_reference_fallback and ccy in REFERENCE_FX_TO_USD:
        return float(REFERENCE_FX_TO_USD[ccy])
    return None


def write_json_atomic(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_parquet_atomic(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def read_parquet(
    path: str,
    columns: list[str] | tuple[str, ...] | None = None,
) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    if columns is None:
        return pd.read_parquet(path)
    try:
        return pd.read_parquet(path, columns=list(columns))
    except Exception:  # noqa: BLE001
        df = pd.read_parquet(path)
        keep = [c for c in columns if c in df.columns]
        return df[keep] if keep else df


def eod_parquet_path(root: str, exchange: str, symbol: str) -> str:
    safe = symbol.replace("/", "_").replace("\\", "_")
    return os.path.join(root, "eod", exchange.upper(), f"{safe}.parquet")


def splits_json_path(root: str, exchange: str, symbol: str) -> str:
    safe = symbol.replace("/", "_").replace("\\", "_")
    return os.path.join(root, "splits", exchange.upper(), f"{safe}.json")


def live_parquet_path(root: str, symbol: str) -> str:
    safe = symbol.replace("/", "_").replace("\\", "_")
    return os.path.join(root, "live", f"{safe}.parquet")


def sectors_parquet_path(root: str, exchange: str = "US") -> str:
    return os.path.join(root, "meta", "sectors", f"{exchange.upper()}.parquet")


def warehouse_vintage_hash(root: str) -> str:
    """sha256 over (relpath, sha256(bytes)) of every data file under root.

    Deterministic: files are processed in sorted relpath order. The call
    accounting under ``state/``, sector metadata under ``meta/sectors/``
    (which carries build timestamps unrelated to market bars/splits), and the
    vintage files themselves are excluded.
    """
    h = hashlib.sha256()
    if not os.path.isdir(root):
        return h.hexdigest()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        top = rel_dir.split("/")[0]
        if (top in _EXCLUDED_TOP and rel_dir != ".") or (
            rel_dir == "meta/sectors" or rel_dir.startswith("meta/sectors/")
        ):
            dirnames[:] = []
            continue
        for name in sorted(filenames):
            if rel_dir == "." and name in _EXCLUDED_TOP:
                continue
            if name.endswith(".tmp"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if rel.startswith("meta/sectors/"):
                continue
            with open(full, "rb") as f:
                digest = hashlib.sha256(f.read()).digest()
            h.update(rel.encode("utf-8") + b"\0" + digest + b"\n")
    return h.hexdigest()


def write_vintage(root: str, extra: dict | None = None) -> dict:
    """Compute and persist the data-vintage content hash. Returns the record."""
    record = {
        "vintage": warehouse_vintage_hash(root),
        "algorithm": "sha256 over sorted (relpath, sha256(file)) of warehouse data files",
        "excluded": ["state/", "meta/sectors/", VINTAGE_FILE, VINTAGE_JSON],
        **(extra or {}),
    }
    write_json_atomic(record, os.path.join(root, VINTAGE_JSON))
    with open(os.path.join(root, VINTAGE_FILE), "w", encoding="utf-8") as f:
        f.write(record["vintage"] + "\n")
    return record


def read_vintage(root: str) -> Optional[str]:
    p = os.path.join(root, VINTAGE_FILE)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return f.read().strip() or None

"""Tests for scripts.validate_warehouse calendar-breadth check (DATA-01)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import universe as pit_universe
from data import warehouse as wh
from scripts.validate_warehouse import main as validate_main
from scripts.validate_warehouse import validate_warehouse
from sift.web.compliance import guard_api_payload


def _write_eod(
    wh_root: Path,
    symbol: str,
    dates: pd.DatetimeIndex,
    close: np.ndarray,
    *,
    volume: float = 500_000.0,
) -> None:
    df = pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adjusted_close": close,
            "volume": np.full(len(dates), float(volume), dtype=float),
            "dollar_volume": close * float(volume),
            "symbol": f"{symbol}.US",
            "exchange": "US",
        }
    )
    wh.write_parquet_atomic(df, wh.eod_parquet_path(str(wh_root), "US", symbol))
    wh.write_json_atomic([], wh.splits_json_path(str(wh_root), "US", symbol))


def _seed_pit_panel(wh_root: Path, *, n_symbols: int, inject_rogue: bool) -> tuple[str, list[str], str | None]:
    from data.dollar_volume import _observed_fixed_holiday, us_only_holidays

    raw_dates = pd.bdate_range("2022-01-03", periods=360)
    hols: set = set()
    for y in range(2022, 2025):
        hols.update(us_only_holidays(y))
        hols.add(_observed_fixed_holiday(y, 1, 1))
        hols.add(_observed_fixed_holiday(y, 12, 25))
    dates = pd.DatetimeIndex([d for d in raw_dates if d.date() not in hols])[:300]
    asof = dates[-1].strftime("%Y-%m-%d")

    rogue_date: str | None = None
    rogue_dates = dates
    if inject_rogue:
        sat = pd.Timestamp("2022-06-04")  # Saturday closure date
        assert sat not in dates
        rogue_dates = dates.insert(100, sat)
        rogue_date = sat.strftime("%Y-%m-%d")

    rng = np.random.Generator(np.random.PCG64(123))
    syms = [f"STK{i:02d}" for i in range(n_symbols)]
    for i, sym in enumerate(syms):
        if inject_rogue and i == 0:
            px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(rogue_dates))))
            _write_eod(wh_root, sym, rogue_dates, px)
        elif i == n_symbols - 1 and n_symbols >= 4:
            # Include one delisted name so delisted_coverage passes cleanly
            px = 90.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates) - 30)))
            _write_eod(wh_root, sym, dates[:-30], px)
        else:
            px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates))))
            _write_eod(wh_root, sym, dates, px)

    rc = pit_universe.main(["--warehouse", str(wh_root), "--n", str(max(10, n_symbols)), "--asof", asof])
    assert rc == 0
    return asof, syms, rogue_date


def test_validate_warehouse_detects_rogue_closure_date_ticker_free(tmp_path: Path):
    wh_root = tmp_path / "wh_rogue"
    _asof, syms, rogue_date = _seed_pit_panel(wh_root, n_symbols=12, inject_rogue=True)
    assert rogue_date is not None

    # Fails when max_rogue_dates=0
    rep_fail = validate_warehouse(
        str(wh_root),
        min_selected=12,
        bellwethers=(),
        skip_vintage_rehash=True,
        check_calendar_breadth=True,
        max_rogue_dates=0,
    )
    assert rep_fail["ok"] is False
    cb = rep_fail["checks"]["calendar_breadth"]
    assert cb["ok"] is False
    detail = cb["detail"]
    assert detail["rogue_dates"] == [{"date": rogue_date, "active_count": 1}]
    assert detail["median_breadth"] == 12.0
    assert detail["min_breadth_threshold"] == 2
    assert detail["dates_checked"] == 301

    # Strictly ticker-free detail (and passes compliance guard)
    guard_api_payload(detail, extra_symbols=syms)
    detail_text = json.dumps(detail)
    for sym in syms:
        assert sym not in detail_text

    # Passes when max_rogue_dates >= 1 (including via CLI flags)
    rc = validate_main([
        "--warehouse",
        str(wh_root),
        "--min-selected",
        "12",
        "--bellwethers",
        "",
        "--skip-vintage-rehash",
        "--check-calendar-breadth",
        "--max-rogue-dates",
        "1",
    ])
    assert rc == 0


def test_validate_warehouse_calendar_breadth_skips_small_panel(tmp_path: Path):
    wh_root = tmp_path / "wh_small"
    _seed_pit_panel(wh_root, n_symbols=6, inject_rogue=True)

    rep = validate_warehouse(
        str(wh_root),
        min_selected=6,
        bellwethers=(),
        skip_vintage_rehash=True,
        check_calendar_breadth=True,
        max_rogue_dates=0,
    )
    assert rep["ok"] is True
    cb = rep["checks"]["calendar_breadth"]
    assert cb["ok"] is True
    assert cb["detail"]["skipped_small_panel"] is True
    assert cb["detail"]["rogue_dates"] == []

"""Tests for Track 2A real-data validation suite harness (`scripts/run_validation_suite.py`)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from data import warehouse as wh
from scripts import run_validation_suite as vs


def _make_synthetic_warehouse(
    root: Path,
    *,
    symbols: list[str],
    start: str = "2012-01-02",
    end: str = "2026-11-25",
    seed: int = 2026,
) -> Path:
    rng = np.random.Generator(np.random.PCG64(seed))
    dates = pd.bdate_range(start=start, end=end)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    T = len(date_strs)

    uni_rows = []
    for rank, sym in enumerate(symbols, start=1):
        rets = rng.normal(0.0002, 0.012, size=T)
        close = 50.0 * np.exp(np.cumsum(rets))
        df = pd.DataFrame({
            "date": date_strs,
            "open": close,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "adjusted_close": close,
            "volume": np.full(T, 1_000_000.0),
            "dollar_volume": close * 1_000_000.0,
            "symbol": f"{sym}.US",
            "exchange": "US",
        })
        wh.write_parquet_atomic(df, wh.eod_parquet_path(str(root), "US", sym))
        uni_rows.append({
            "rank": rank,
            "symbol": f"{sym}.US",
            "exchange": "US",
            "avg_dollar_volume": float(np.median(df["dollar_volume"])),
            "bars": T,
            "first_date": date_strs[0],
            "last_date": date_strs[-1],
            "asof": "2026-11-25",
            "ended_before_asof": False,
            "delisted": False,
            "delist_idx_available": True,
            "in_top_n": True,
        })

    uni_path = root / "universe" / "top1000_pit_2026-11-25.parquet"
    wh.write_parquet_atomic(pd.DataFrame(uni_rows), str(uni_path))
    wh.write_json_atomic(
        {"asof": "2026-11-25", "delist_idx_available": True},
        str(root / "universe" / "manifest.json"),
    )
    wh.write_vintage(str(root))
    return uni_path


def _base_symbols() -> list[str]:
    fillers = [f"FILL{i:02d}" for i in range(1, 13)]
    return ["KO", "PEP", "XOM", "CVX", *fillers]


def test_validation_suite_end_to_end_common_stock_vintage(tmp_path: Path):
    wh_root = tmp_path / "warehouse"
    out_dir = tmp_path / "out"
    uni_path = _make_synthetic_warehouse(wh_root, symbols=_base_symbols())

    rc = vs.main([
        "--warehouse", str(wh_root),
        "--universe", str(uni_path),
        "--out-dir", str(out_dir),
        "--n-shuffled", "10",
        "--s2-B", "50",
        "--holdout-bars", "60",
    ])
    assert rc == 0

    json_path = out_dir / "validation_report.json"
    csv_path = out_dir / "validation_report.csv"
    assert json_path.is_file()
    assert csv_path.is_file()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == vs.CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == len(report["trials"])

    # All 9 S0 golden fixtures must pass
    s0 = report["s0_calibration"]
    assert len(s0) == 9
    assert {r["fixture"] for r in s0} == {
        "F-PAIR",
        "F-REGIME",
        "F-DELIST",
        "F-NULL",
        "F-LEADLAG",
        "F-LEADLAG-CONTEMP",
        "F-LEADLAG-REGIME",
        "F-LEADLAG-DELIST",
        "F-LEADLAG-NULL",
    }
    assert all(r["ok"] is True for r in s0), s0

    # D2 ran across all 4 v4.4 horizons (25Y honestly insufficient_history on ~15Y synthetic data)
    d2_horizons = {
        r["scope_id"]: r
        for r in report["trials"]
        if r["candidate"] == "D2"
    }
    assert set(d2_horizons) == {
        "horizon_5y_top1k",
        "horizon_10y_top1k",
        "horizon_15y_top1k",
        "horizon_25y_top1k",
    }
    assert d2_horizons["horizon_5y_top1k"]["status"] == "executed"
    assert d2_horizons["horizon_10y_top1k"]["status"] == "executed"
    assert d2_horizons["horizon_15y_top1k"]["status"] == "executed"
    assert d2_horizons["horizon_25y_top1k"]["status"] == "insufficient_history"

    # D2 calendar sub-windows ran, with short 2023-2026 labeled subwindow_diagnostic
    d2_sw = {
        r["candidate"]: r
        for r in report["trials"]
        if r["candidate"].startswith("D2-")
    }
    assert set(d2_sw) == {"D2-2013-2018", "D2-2016-2026", "D2-2023-2026"}
    assert d2_sw["D2-2013-2018"]["status"] == "executed"
    assert d2_sw["D2-2016-2026"]["status"] == "executed"
    assert d2_sw["D2-2023-2026"]["status"] == "executed"
    assert d2_sw["D2-2023-2026"]["scope_id"] == "subwindow_diagnostic"

    # Unavailable ETF/commodity/forex catalog entries emitted explicitly with missing_symbols
    unavail = {
        r["candidate"]: r
        for r in report["trials"]
        if r["status"] == "unavailable_in_common_stock_vintage"
        and r["cohort"] == "known_answer"
    }
    assert set(unavail) == {"C1", "C2", "C3", "C4", "D1", "D3"}
    for cand, row in unavail.items():
        assert len(row["missing_symbols"]) >= 1, cand
    assert "WTI" in unavail["C1"]["missing_symbols"]
    assert "GLD" in unavail["D1"]["missing_symbols"]
    assert "GDX" in unavail["D1"]["missing_symbols"]

    # Control panel separation
    ctrl_rows = [r for r in report["trials"] if r["cohort"] == "common_stock_control"]
    assert len(ctrl_rows) == 12 * 4

    # Shuffled controls produce valid Wilson 95% CIs and pre-registered upper bounds
    shuf = report["controls"]["shuffled_real"]
    assert set(shuf) == {"pairs", "lead_lag"}
    for fam, s in shuf.items():
        assert s["m"] == 10
        lo, hi = s["admit_wilson_95_ci"]
        assert 0.0 <= lo <= s["admit_rate"] <= hi <= 1.0, fam
        expected_bound = 0.10 + 3.0 * math.sqrt(0.10 * 0.90 / 10)
        assert math.isclose(s["upper_bound"], expected_bound, rel_tol=1e-12)
        assert isinstance(s["within_bound"], bool)

    # Reproducibility check must pass
    assert report["reproducibility"]["ok"] is True
    assert report["acceptance_criteria"]["E_reproducibility"]["ok"] is True
    assert report["acceptance_criteria"]["A_confirmed_in_window"] == "na_etf_absent_in_common_stock_vintage"
    assert report["acceptance_criteria"]["B_decay_honesty"]["ok"] is True

    # Compliance sanity: no raw price series embedded in JSON report
    assert "adjusted_close" not in json_path.read_text(encoding="utf-8")


def test_d1_executes_when_gld_and_gdx_exist(tmp_path: Path):
    wh_root = tmp_path / "warehouse"
    out_dir = tmp_path / "out"
    uni_path = _make_synthetic_warehouse(
        wh_root,
        symbols=[*_base_symbols(), "GLD", "GDX"],
        seed=909,
    )

    rc = vs.main([
        "--warehouse", str(wh_root),
        "--universe", str(uni_path),
        "--out-dir", str(out_dir),
        "--n-shuffled", "10",
        "--s2-B", "50",
        "--holdout-bars", "60",
    ])
    assert rc == 0

    report = json.loads((out_dir / "validation_report.json").read_text(encoding="utf-8"))
    d1_rows = {
        r["scope_id"]: r
        for r in report["trials"]
        if r["candidate"] == "D1"
    }
    assert set(d1_rows) == {
        "horizon_5y_top1k",
        "horizon_10y_top1k",
        "horizon_15y_top1k",
        "horizon_25y_top1k",
    }
    assert d1_rows["horizon_5y_top1k"]["status"] == "executed"
    assert d1_rows["horizon_5y_top1k"]["status"] != "unavailable_in_common_stock_vintage"
    assert d1_rows["horizon_10y_top1k"]["status"] == "executed"
    assert d1_rows["horizon_25y_top1k"]["status"] == "insufficient_history"

    # C2 also resolves when both GLD & GDX exist, while C1, C3, C4, D3 stay unavailable
    unavail_ka = {
        r["candidate"]
        for r in report["trials"]
        if r["cohort"] == "known_answer"
        and r["status"] == "unavailable_in_common_stock_vintage"
    }
    assert unavail_ka == {"C1", "C3", "C4", "D3"}

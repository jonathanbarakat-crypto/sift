"""Fast unit + synthetic end-to-end tests for Track 2B baseline sweep & null calibration."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data import warehouse as wh  # noqa: E402
from scripts import run_null_calibration as rnc  # noqa: E402
from scripts import run_v44_baseline_sweep as rbs  # noqa: E402


def _make_synthetic_warehouse(
    tmp_path: Path,
    *,
    n_active: int = 14,
    n_delisted: int = 0,
    n_bars: int = 1400,
    with_dup_cluster: bool = False,
    seed: int = 77,
) -> tuple[str, str, list[str]]:
    root = tmp_path / "wh"
    uroot = root / "universe"
    uroot.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    dates = pd.bdate_range("2000-01-03", periods=n_bars).strftime("%Y-%m-%d").tolist()
    asof = dates[-1]
    rows_uni = []
    symbols: list[str] = []

    for i in range(n_active + n_delisted):
        sym = f"ZZQ{i:02d}.US"
        stem = sym[:-3]
        symbols.append(sym)
        is_del = i >= n_active
        valid_len = n_bars - 120 if is_del else n_bars
        r = rng.normal(0.0002, 0.012, size=valid_len)
        px = 100.0 * np.exp(np.cumsum(r))
        df = pd.DataFrame({
            "date": dates[:valid_len],
            "open": px,
            "high": px * 1.005,
            "low": px * 0.995,
            "close": px,
            "adjusted_close": px,
            "volume": np.full(valid_len, 1e6),
            "dollar_volume": px * 1e6,
            "symbol": sym,
            "exchange": "US",
        })
        wh.write_parquet_atomic(df, wh.eod_parquet_path(str(root), "US", stem))
        rows_uni.append({
            "rank": i + 1,
            "symbol": sym,
            "exchange": "US",
            "avg_dollar_volume": 1e8 - i * 1e4,
            "bars": valid_len,
            "first_date": dates[0],
            "last_date": dates[valid_len - 1],
            "asof": asof,
            "ended_before_asof": is_del,
            "delisted": is_del,
            "delist_idx_available": True,
            "in_top_n": True,
        })

    if with_dup_cluster and n_active >= 2:
        dup_path = uroot / f"duplicate_clusters_{asof}.json"
        dup_payload = {
            "asof": asof,
            "clusters": [[symbols[0], symbols[1]]],
        }
        dup_path.write_text(json.dumps(dup_payload), encoding="utf-8")
        (uroot / "manifest.json").write_text(
            json.dumps({
                "asof": asof,
                "vendor": "eodhd",
                "research_grade": False,
                "delist_idx_available": True,
                "duplicate_history_clusters": {
                    "clusters_count": 1,
                    "path": dup_path.name,
                    "symbols_in_clusters": 2,
                },
            }),
            encoding="utf-8",
        )

    uni_path = uroot / f"top{len(symbols)}_pit_{asof}.parquet"
    wh.write_parquet_atomic(pd.DataFrame(rows_uni), str(uni_path))
    wh.write_vintage(str(root), extra={"built_by": "test_block2_calibration"})
    return str(root), str(uni_path), symbols


def test_phase_randomize_preserves_std_and_destroys_corr():
    rng = np.random.Generator(np.random.PCG64(1234))
    t = 2500
    base = rng.normal(0.0, 0.015, size=t)
    x = base + rng.normal(0.0, 0.005, size=t)
    y = base + rng.normal(0.0, 0.005, size=t)
    assert np.corrcoef(x, y)[0, 1] > 0.85

    xr = rnc.phase_randomize_returns(x, rng)
    yr = rnc.phase_randomize_returns(y, rng)
    assert xr.shape == x.shape
    assert yr.shape == y.shape
    assert abs(xr.std(ddof=1) - x.std(ddof=1)) / x.std(ddof=1) < 0.10
    assert abs(yr.std(ddof=1) - y.std(ddof=1)) / y.std(ddof=1) < 0.10
    assert abs(np.corrcoef(xr, yr)[0, 1]) < 0.15


def test_phase_randomize_zero_mean_removes_drift():
    rng = np.random.Generator(np.random.PCG64(2468))
    x = rng.normal(0.005, 0.015, size=2500)
    assert x.mean() > 0.004
    out = rnc.phase_randomize_returns(x, rng, zero_mean=True)
    assert out.shape == x.shape
    assert abs(float(out.mean())) < 1e-12
    centered_std = float((x - x.mean()).std(ddof=1))
    assert abs(float(out.std(ddof=1)) - centered_std) / centered_std < 0.10


def test_block_shuffle_preserves_sorted_values_and_std():
    rng = np.random.Generator(np.random.PCG64(5678))
    x = rng.standard_t(df=3, size=500) * 0.01
    out = rnc.block_shuffle_returns(x, block_len=11, rng=rng)
    assert out.shape == x.shape
    assert np.array_equal(np.sort(out), np.sort(x))
    assert out.std(ddof=1) == pytest.approx(x.std(ddof=1), rel=1e-12)


def test_fdr_band_exact_math():
    rows = rnc.fdr_band(0.0027, priors=(0.001, 0.005, 0.01, 0.05), powers=(0.50, 0.80))
    assert len(rows) == 8
    for row in rows:
        pi, pw = row["prior"], row["power"]
        expected = ((1.0 - pi) * 0.0027) / (((1.0 - pi) * 0.0027) + pi * pw)
        assert row["fdr"] == pytest.approx(expected, abs=1e-6)
    zero_rows = rnc.fdr_band(0.0)
    assert all(r["fdr"] == 0.0 for r in zero_rows)


def test_null_panel_to_prices_positive():
    r = np.array([[0.01, -0.02], [0.03, 0.01]])
    p = rnc.null_panel_to_prices(r, p0=100.0)
    assert p.shape == r.shape
    assert np.all(p > 0.0)
    np.testing.assert_allclose(p, 100.0 * np.exp(np.cumsum(r, axis=0)))


def test_v44_baseline_sweep_synthetic_end_to_end(tmp_path: Path):
    wh_root, uni_path, symbols = _make_synthetic_warehouse(
        tmp_path,
        n_active=14,
        n_delisted=2,
        n_bars=1400,
        with_dup_cluster=True,
        seed=42,
    )
    out_dir = tmp_path / "sweep_out"
    rc = rbs.main([
        "--warehouse", wh_root,
        "--universe", uni_path,
        "--out-dir", str(out_dir),
        "--max-pairs", "6",
        "--s2-B", "50",
        "--horizons", "5y",
        "--holdout-bars", "60",
        "--seed", "42",
    ])
    assert rc == 0
    summary_path = out_dir / "v44_baseline_summary.json"
    assert summary_path.is_file()
    raw_text = summary_path.read_text(encoding="utf-8")
    for sym in symbols:
        assert sym not in raw_text
        assert sym[:-3] not in raw_text

    data = json.loads(raw_text)
    assert data["holdout_bars"] == 60
    assert data["peak_rss_gb"] > 0.0
    assert set(data["universe_eligibility"].keys()) == {"5Y", "10Y", "15Y", "25Y"}
    e5 = data["universe_eligibility"]["5Y"]
    assert e5["active_stocks_disc"] == 14
    # Delisted stocks have 1280 contiguous pre-delist bars inside 1340 discovery bars (>= 1260),
    # but fail T_disc + holdout_bars = 1320.
    assert e5["delisted_stocks_disc"] == 2
    assert e5["delisted_stocks_disc_plus_holdout"] == 0
    # 14 active stocks = 91 pairs minus 1 duplicate cluster pair = 90
    assert e5["eligible_pairs_active_active"] == 90
    # 16 total stocks (14 active + 2 delisted) = 120 pairs minus 1 duplicate cluster pair = 119
    assert e5["eligible_pairs_total_contig"] == 119

    by_fam = {s["family"]: s for s in data["strata"]}
    assert set(by_fam.keys()) == {"pairs", "lead_lag"}
    for fam in ("pairs", "lead_lag"):
        s = by_fam[fam]
        assert s["n_trials"] == 6
        assert "bronze_floor_not_met" in s["killed_by_stage"]
        assert set(s["card_tiers"].keys()) == {"bronze", "silver", "gold", "platinum"}
        lo, hi = s["kill_rate_wilson_95"]
        assert 0.0 <= lo <= hi <= 1.0
        assert s["cache_speedup_x"] is not None and s["cache_speedup_x"] > 1.0
        assert s["admission_epoch"] is not None
        assert "holdout_summary" in s


def test_null_calibration_synthetic_end_to_end(tmp_path: Path):
    wh_root, uni_path, symbols = _make_synthetic_warehouse(
        tmp_path,
        n_active=12,
        n_delisted=0,
        n_bars=6600,
        with_dup_cluster=False,
        seed=99,
    )
    out_dir = tmp_path / "calib_out"
    rc = rnc.main([
        "--warehouse", wh_root,
        "--universe", uni_path,
        "--out-dir", str(out_dir),
        "--B-card", "8",
        "--B-deck", "8",
        "--s2-B", "50",
        "--K-deck", "5",
        "--seed", "2026",
    ])
    assert rc == 0
    report_path = out_dir / "null_calibration_report.json"
    assert report_path.is_file()
    raw_text = report_path.read_text(encoding="utf-8")
    for sym in symbols:
        assert sym not in raw_text
        assert sym[:-3] not in raw_text

    data = json.loads(raw_text)
    assert data["synthetic_tiled_fallback"] is False
    card_by_name = {c["name"]: c for c in data["experiment_a_cards"]}
    for req in (
        "pairs_5y_phase_randomized",
        "pairs_25y_phase_randomized",
        "lead_lag_5y_phase_randomized",
    ):
        assert req in card_by_name
        c = card_by_name[req]
        assert c["B"] == 8
        lo, hi = c["wilson_95_ci"]
        assert 0.0 <= lo <= hi <= 1.0
        assert len(c["fdr_bands"]) == 8

    s6_by_name = {c["name"]: c for c in data["experiment_b_s6_decks"]}
    assert set(s6_by_name.keys()) == {
        "s6_horizon_5y_preregistered",
        "s6_horizon_25y_preregistered",
        "s6_5y_exploratory_tau_3_0",
    }
    for name, c in s6_by_name.items():
        assert c["B"] == 8
        lo, hi = c["wilson_95_ci"]
        assert 0.0 <= lo <= hi <= 1.0
        assert len(c["fdr_bands"]) == 8
        assert c["zero_mean_components"] is True
        assert "Observation only" in c["note"]
    assert s6_by_name["s6_5y_exploratory_tau_3_0"]["tau"] == pytest.approx(3.0)
    assert s6_by_name["s6_5y_exploratory_tau_3_0"]["observation_only"] is True
    assert s6_by_name["s6_horizon_25y_preregistered"]["tau"] == pytest.approx(3.0)
    assert s6_by_name["s6_horizon_5y_preregistered"]["tau"] == pytest.approx(3.737046, abs=1e-4)

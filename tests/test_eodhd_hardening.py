"""Unit tests for PR #74 EODHD production-readiness hardening & remediations (P0–P2).

Covers:
  * Decision A3: active-only noisy US OTC filtering (excludes active PINK/OTCGREY/OTCCE/OTCBB,
    retains delisted=1 bankrupt majors & OTCMKTS/OTCQX/OTCQB; --include-otc opt-in)
  * C4: internal dormancy / ticker-reuse >90d gap virtual segmentation (preserves both
    pre-gap SYM__seg1 and post-gap SYM, zero lookahead on post-asof gaps, PairCatalog date clipping)
  * H1: duplicate/copied pre-spinoff history clusters across full ranked table strictly inside
    discovery window (bin +/- 1 index, noise-tolerant prefix, holdout isolation), clone dedup in
    panel_corr, PairCatalog.resolve_slots blocking (direct/anchored/uniform_random for pairs &
    lead_lag), and fail-closed asof-keyed first_run.py
  * H2 & H3: UK substitute Boxing Days (Dec 27/28) + 2020 VE Day May 8 anniversary, causal
    single-bar spike screen ($1B floor, 20-bar IPO grace, roll_med==0 positive fallback)
  * Decision A4: per-symbol Currency subunit scaling (GBX/GBp=0.01 vs GBP/USD=1.0), USD FX
    conversion (meta/fx_to_usd.json & eod/FOREX/), missing FX fail-closed, --exchange filtering
  * H4: calendar-bounded --adv-window-bars anchored to symbol last_date <= asof
  * C1: --bulk-update split & dividend full historical refetch + fail-closed on bulk errors
  * H5a & H5b: validate_warehouse.py (stale manifest, delisted > 0, path containment) &
    audit_warehouse_crosscheck.py (BRK.B<->BRK-B normalization, coverage, terminal-date agreement)
"""
from __future__ import annotations

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from data import dollar_volume as dv
from data import ingest_eodhd, universe
from data import warehouse as wh
from data.eodhd_client import EodhdError
from data.security_type import is_common_stock_metadata
from scripts import audit_warehouse_crosscheck as crosscheck
from scripts import validate_warehouse as val_wh
from sift.engine import first_run
from sift.web.mining import MiningError, PairCatalog
from tests.test_dollar_volume_basis import (
    _bars_from_triples,
    _us_trading_days,
    _write_eod,
    _write_splits,
)
from tests.test_ingest_eodhd import FakeResponse, FakeSession


# --------------------------------------------------------------------------
# Decision A3: Active-only noisy OTC exclusion + delisted bankrupt retention
# --------------------------------------------------------------------------
def test_active_only_noisy_otc_excluded_while_delisted_majors_retained(tmp_path):
    assert not is_common_stock_metadata("HLAN", name="Heartland Banccorp", exchange="PINK")
    assert not is_common_stock_metadata("TLNE", name="Talen Energy", exchange="OTCGREY")
    assert not is_common_stock_metadata("FOO", name="Foo Corp", exchange="OTCBB")
    assert not is_common_stock_metadata("BAR", name="Bar Corp", exchange="OTCCE")
    assert is_common_stock_metadata("WYE", name="Wyeth", exchange="OTCMKTS")
    assert is_common_stock_metadata("FNMA", name="Fannie Mae", exchange="OTCQB")
    assert is_common_stock_metadata("SCTY", name="SolarCity", exchange="OTCQX")
    # Delisted=1 noisy OTC (bankrupt NYSE/NASDAQ major) is retained!
    assert is_common_stock_metadata(
        "LEHMQ", name="Lehman Brothers", exchange="PINK", is_delisted=True
    )
    assert is_common_stock_metadata(
        "WAMUQ", name="Washington Mutual", exchange="OTCBB", is_delisted=True
    )
    # --include-otc admits active PINK while still rejecting unmapped Exchange=="US"
    assert is_common_stock_metadata(
        "HLAN", name="Heartland Banccorp", exchange="PINK", include_otc=True
    )
    assert not is_common_stock_metadata(
        "KLS", name="Kelsian Group", exchange="US", include_otc=True, is_delisted=True
    )

    root = str(tmp_path / "wh")
    for sym in ("AAPL", "WYE", "HLAN"):
        _write_eod(root, sym, _bars_from_triples([(100.0, 100.0, 1_000_000.0)] * 25, start="2026-09-01"))
        _write_splits(root, sym, [])
    # Delisted bankrupt major ended earlier
    _write_eod(root, "LEHMQ", _bars_from_triples([(50.0, 50.0, 2_000_000.0)] * 25, start="2025-01-02"))
    _write_splits(root, "LEHMQ", [])

    wh.write_json_atomic([
        {"Code": "AAPL", "Exchange": "NASDAQ", "Name": "Apple Inc.", "Type": "Common Stock"},
        {"Code": "WYE", "Exchange": "OTCMKTS", "Name": "Wyeth", "Type": "Common Stock"},
        {"Code": "HLAN", "Exchange": "PINK", "Name": "Heartland Banccorp", "Type": "Common Stock"},
    ], os.path.join(root, "meta", "symbol-list", "US-active.json"))
    wh.write_json_atomic([
        {"Code": "LEHMQ", "Exchange": "PINK", "Name": "Lehman Brothers", "Type": "Common Stock"},
    ], os.path.join(root, "meta", "symbol-list", "US-delisted.json"))

    assert universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-25"]) == 0
    ranked = wh.read_parquet(os.path.join(root, "universe", "ranked_2026-11-25.parquet"))
    assert set(ranked["symbol"]) == {"AAPL.US", "WYE.US", "LEHMQ.US"}
    manifest = wh.read_json(os.path.join(root, "universe", "manifest.json"))
    assert manifest["exchange_filter"]["include_otc"] is False
    assert manifest["exchange_filter"]["otc_excluded_active_only"] is True
    assert "PINK" in manifest["exchange_filter"]["excluded_otc_exchanges"]


# --------------------------------------------------------------------------
# C4: Internal dormancy / ticker-reuse >90d gap virtual segmentation
# --------------------------------------------------------------------------
def test_internal_trading_gap_virtual_segmentation_and_zero_lookahead(tmp_path, monkeypatch):
    monkeypatch.setenv("SIFT_ENV", "test")
    root = str(tmp_path / "wh")
    days_pre = _us_trading_days("2018-01-02", "2018-04-30")[:60]
    days_post = _us_trading_days("2020-01-02", "2021-06-30")[:300]
    reused_rows = (
        [{"date": d.date().isoformat(), "open": 50.0 + 0.1 * k, "high": 50.0 + 0.1 * k,
          "low": 50.0 + 0.1 * k, "close": 50.0 + 0.1 * k,
          "adjusted_close": 50.0 + 0.1 * k, "volume": 1_000_000}
         for k, d in enumerate(days_pre)]
        + [{"date": d.date().isoformat(), "open": 80.0 + 0.05 * k, "high": 80.0 + 0.05 * k,
            "low": 80.0 + 0.05 * k, "close": 80.0 + 0.05 * k,
            "adjusted_close": 80.0 + 0.05 * k, "volume": 1_200_000}
           for k, d in enumerate(days_post)]
    )
    normal_rows = [
        {"date": d.date().isoformat(), "open": 60.0 + 0.02 * k, "high": 60.0 + 0.02 * k,
         "low": 60.0 + 0.02 * k, "close": 60.0 + 0.02 * k,
         "adjusted_close": 60.0 + 0.02 * k, "volume": 1_000_000}
        for k, d in enumerate(_us_trading_days("2019-06-03", "2021-06-30")[:450])
    ]
    _write_eod(root, "REUSED", reused_rows)
    _write_splits(root, "REUSED", [])
    _write_eod(root, "NORMAL", normal_rows)
    _write_splits(root, "NORMAL", [])

    # Direct evaluate_symbol_dollar_volume on raw stitched series still flags gap
    raw_df = pd.DataFrame(reused_rows)
    ev_raw = dv.evaluate_symbol_dollar_volume(raw_df, splits=[])
    assert "internal_trading_gap" in ev_raw["reason_codes"]

    # Zero lookahead: asof before second segment starts -> NO __seg1 virtual suffix!
    r_early, q_early = universe.build_ranked_table(
        universe.load_all_bars(root), "2019-06-01",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert q_early.empty
    assert list(r_early["symbol"]) == ["REUSED.US"]

    # After second segment exists: BOTH pre-gap REUSED__seg1.US & trailing REUSED.US preserved
    asof_late = days_post[-1].date().isoformat()
    assert universe.main(["--warehouse", root, "--n", "10", "--asof", asof_late]) == 0
    r_late = wh.read_parquet(os.path.join(root, "universe", f"ranked_{asof_late}.parquet"))
    assert set(r_late["symbol"]) == {"REUSED__seg1.US", "REUSED.US", "NORMAL.US"}
    seg1 = r_late[r_late["symbol"] == "REUSED__seg1.US"].iloc[0]
    assert bool(seg1["ended_before_asof"]) is True
    assert str(seg1["last_date"]) == days_pre[-1].date().isoformat()

    # Downstream PairCatalog loads segmented panel bounded to segment dates & blocks self-pair
    cat = PairCatalog(warehouse_dir=root, allow_synthetic_examples=False)
    assert set(cat._wh_symbols) == {"REUSED__SEG1", "REUSED", "NORMAL"}
    with pytest.raises(MiningError):
        cat.resolve_slots(
            slot_a={"kind": "symbol", "value": "REUSED__seg1"},
            slot_b={"kind": "symbol", "value": "REUSED"},
            scope_id="horizon_5y_top1k",
            formation=60,
            open_z=2.0,
            close_z=0.5,
            draw_seed=11,
            commitment_secret=b"secret",
        )


# --------------------------------------------------------------------------
# H1: Duplicate clusters (bin+/-1, noisy prefix, holdout-excluded, full ranked),
#     panel_corr dedup, PairCatalog.resolve_slots(), and first_run.py fail-closed
# --------------------------------------------------------------------------
def test_duplicate_history_clusters_and_resolve_slots_and_first_run(tmp_path, monkeypatch):
    monkeypatch.setenv("SIFT_ENV", "test")
    root = tmp_path / "wh"
    rng = np.random.default_rng(42)
    days = _us_trading_days("2019-06-03", "2026-06-01")[:1520]
    asof = days[-1].strftime("%Y-%m-%d")

    r_raw = rng.normal(0.0, 0.015, len(days))
    # Force non-zero discovery prefix returns onto the 0.5e-4 rounding boundary
    # so r_parent & r_child differ by 5e-7 (< match_tol=1e-6) yet land in adjacent bins!
    r_parent = r_raw.copy()
    r_parent[:180] = np.where(np.abs(r_raw[:180]) > 2e-4, r_raw[:180], 0.005)
    r_parent[:180] = np.round(r_parent[:180], 4) + 0.0000497
    p_parent = 100.0 * np.exp(np.cumsum(r_parent))
    # Child copies discovery prefix with bin +/- 1 boundary offset AND 1 isolated glitch bar
    r_child = r_parent.copy()
    r_child[:180] = r_parent[:180] + 6e-7   # crosses .00005 boundary -> every bar lands in bin + 1
    r_child[80] = 0.03                       # 1 isolated glitch inside prefix (< 3 consec)
    r_child[180:] = rng.normal(0.0, 0.015, len(days) - 180)
    p_child = 100.0 * np.exp(np.cumsum(r_child))
    # Clean third equity (correlated, not copied)
    p_other = 80.0 * np.exp(np.cumsum(0.65 * r_parent + rng.normal(0.0, 0.008, len(days))))
    # Holdout-only clones: diverge during discovery window, copy ONLY in trailing 252 holdout bars
    r_h1 = rng.normal(0.0, 0.012, len(days))
    r_h2 = rng.normal(0.0, 0.012, len(days))
    r_h2[-252:] = r_h1[-252:]
    p_h1 = 90.0 * np.exp(np.cumsum(r_h1))
    p_h2 = 90.0 * np.exp(np.cumsum(r_h2))
    # Ranked-outside-topN clone pair (lower ADV -> outside top 5 when n=5, still in ranked)
    r_low = rng.normal(0.0, 0.014, len(days))
    p_low_a = 40.0 * np.exp(np.cumsum(r_low))
    p_low_b = 40.0 * np.exp(np.cumsum(r_low))

    def _rows(px, vol=500_000):
        return [
            {"date": d.date().isoformat(), "open": float(c), "high": float(c),
             "low": float(c), "close": float(c), "adjusted_close": float(c), "volume": vol}
            for d, c in zip(days, px)
        ]

    for sym, px, vol in (
        ("PARENT", p_parent, 800_000),
        ("CHILD", p_child, 800_000),
        ("OTHER", p_other, 800_000),
        ("HOLDONE", p_h1, 800_000),
        ("HOLDTWO", p_h2, 800_000),
        ("LOWCLNA", p_low_a, 100_000),
        ("LOWCLNB", p_low_b, 100_000),
    ):
        _write_eod(str(root), sym, _rows(px, vol=vol))
        _write_splits(str(root), sym, [])

    assert universe.main(["--warehouse", str(root), "--n", "5", "--asof", asof]) == 0
    manifest = wh.read_json(str(root / "universe" / "manifest.json"))
    dup_meta = manifest["duplicate_history_clusters"]
    assert dup_meta["clusters_count"] == 2  # {CHILD, PARENT} & {LOWCLNA, LOWCLNB}; NOT HOLDONE/HOLDTWO
    dup_doc = wh.read_json(dup_meta["path"])
    assert dup_doc["scanned_scope"] == "ranked"
    assert dup_doc["clusters"] == [["CHILD.US", "PARENT.US"], ["LOWCLNA.US", "LOWCLNB.US"]]

    # Rebuild full top-10 so PairCatalog sees all symbols & tests resolve_slots + panel_corr dedup
    assert universe.main(["--warehouse", str(root), "--n", "10", "--asof", asof]) == 0
    cat = PairCatalog(warehouse_dir=root, allow_synthetic_examples=False)
    # 7 symbols, 2 duplicate clusters of size 2 -> 5 unique representative series in panel_corr
    assert cat._wh_panel_corr.shape == (5, 5)
    assert cat._wh_demeaned_panel_corr.shape == (5, 5)
    assert cat._wh_m_screened == (7 * 6 // 2) - 2
    assert cat._wh_m_screened_directed == (7 * 6) - 4

    # Direct slot check (both pairs and lead_lag) rejects clones on horizon_5y_top1k
    for fam in ("pairs", "lead_lag"):
        with pytest.raises(MiningError):
            cat.resolve_slots(
                slot_a={"kind": "symbol", "value": "PARENT"},
                slot_b={"kind": "symbol", "value": "CHILD"},
                scope_id="horizon_5y_top1k",
                formation=60,
                open_z=2.0,
                close_z=0.5,
                draw_seed=7,
                commitment_secret=b"sec",
                family=fam,
            )

    # Anchored search never picks CHILD when anchored on PARENT & reports exact size 5
    for seed in range(1, 20):
        res_a, pin_a = cat.resolve_slots(
            slot_a={"kind": "symbol", "value": "PARENT"},
            slot_b={"kind": "random", "subspace": "all"},
            scope_id="horizon_5y_top1k",
            formation=60,
            open_z=2.0,
            close_z=0.5,
            draw_seed=seed,
            commitment_secret=b"sec",
            family="pairs",
        )
        assert res_a.subspace_size == 5
        assert set(pin_a.params["pair"]) != {"CHILD", "PARENT"}

    # Uniform random never pairs clones across pairs or lead_lag; exact non-dup cardinality 21-2=19 / 42-4=38
    for seed in range(1, 25):
        res_p, pin_p = cat.resolve_slots(
            slot_a={"kind": "random", "subspace": "all"},
            slot_b={"kind": "random", "subspace": "all"},
            scope_id="horizon_5y_top1k",
            formation=60,
            open_z=2.0,
            close_z=0.5,
            draw_seed=seed,
            commitment_secret=b"sec",
            family="pairs",
        )
        assert res_p.subspace_size == 19
        assert set(pin_p.params["pair"]) not in ({"PARENT", "CHILD"}, {"LOWCLNA", "LOWCLNB"})

        res_u, pin_u = cat.resolve_slots(
            slot_a={"kind": "random", "subspace": "all"},
            slot_b={"kind": "random", "subspace": "all"},
            scope_id="horizon_5y_top1k",
            formation=60,
            open_z=2.0,
            close_z=0.5,
            draw_seed=seed,
            commitment_secret=b"sec",
            family="lead_lag",
        )
        assert res_u.subspace_size == 38
        assert {pin_u.params["leader"], pin_u.params["follower"]} not in (
            {"PARENT", "CHILD"},
            {"LOWCLNA", "LOWCLNB"},
        )

    # first_run.py skips duplicate pairs, deduplicates panel_corr, and fails closed on mismatched asof
    uni_path = str(root / "universe" / f"top10_pit_{asof}.parquet")
    bad_dup = dict(dup_doc)
    bad_dup["asof"] = "1999-01-01"
    wh.write_json_atomic(bad_dup, dup_meta["path"])
    with pytest.raises(SystemExit):
        first_run.run_pairs(
            str(root), uni_path, str(tmp_path / "ledger_bad.db"),
            max_pairs=20, formation=60, s2_B=20, measurements_path=str(tmp_path / "meas_bad.json"),
            horizon="5y",
        )
    wh.write_json_atomic(dup_doc, dup_meta["path"])

    meas = first_run.run_pairs(
        str(root), uni_path, str(tmp_path / "ledger.db"),
        max_pairs=20, formation=60, s2_B=20, measurements_path=str(tmp_path / "meas.json"),
        horizon="5y",
    )
    tried_sets = {frozenset(r["pair"]) for r in meas["rows"]}
    assert frozenset({"PARENT.US", "CHILD.US"}) not in tried_sets
    assert frozenset({"LOWCLNA.US", "LOWCLNB.US"}) not in tried_sets
    assert frozenset({"PARENT.US", "OTHER.US"}) in tried_sets
    assert meas["n_pairs"] == 19


# --------------------------------------------------------------------------
# H2 & H3: UK substitute Boxing Days + VE Day + $1B spike & roll_med==0 fallback
# --------------------------------------------------------------------------
def test_uk_substitute_boxing_day_ve_day_and_hardened_spike_screen(tmp_path):
    # Check calendar helper accuracy for substitute Boxing Days & VE Day May 8
    assert dv._uk_early_may_holiday(2020) == date(2020, 5, 8)
    assert dv._uk_early_may_holiday(2024) == date(2024, 5, 6)
    assert dv._uk_boxing_day_us_open(2021) == [date(2021, 12, 27), date(2021, 12, 28)]
    assert dv._uk_boxing_day_us_open(2022) == [date(2022, 12, 27)]
    assert dv._uk_boxing_day_us_open(2020) == [date(2020, 12, 28)]

    root = str(tmp_path / "wh")
    # 2020 UK stock: misses VE Day (2020-05-08), Easter Mon, Summer Bank Hol, substitute Boxing Day Dec 28
    days_2020 = pd.bdate_range("2020-01-02", "2020-12-31")
    uk_2020_hols = {
        dv._easter_sunday(2020) + timedelta(days=1),
        date(2020, 5, 8),
        dv._last_monday(2020, 8),
        date(2020, 12, 28),
    }
    uk_rows = [
        {"date": d.date().isoformat(), "open": 100.0, "high": 100.0, "low": 100.0,
         "close": 100.0, "adjusted_close": 100.0, "volume": 1_000_000}
        for d in days_2020 if d.date() not in uk_2020_hols
    ]
    # $1.5B spike (> $1B floor, < old $25B cap, > 500x $1M median) on bar 30 (>= 20 IPO grace)
    spike_1b = [(10.0, 10.0, 100_000.0)] * 50
    spike_1b[30] = (10.0, 10.0, 150_000_000.0)
    # Dormant zero-volume series where roll_med == 0, then single $2B print on bar 30
    zero_med = [(50.0, 50.0, 0.0)] * 29 + [(50.0, 50.0, 40_000_000.0)] + [(50.0, 50.0, 1_000_000.0)] * 10
    # Legitimate IPO surge on bar 10 (< 20-bar IPO grace) & S&P 500 200x inclusion pass cleanly
    ipo_ok = [(50.0, 50.0, 100_000_000.0)] * 11 + [(50.0, 50.0, 1_000_000.0)] * 39

    _write_eod(root, "UKVEDAY", uk_rows)
    _write_splits(root, "UKVEDAY", [])
    _write_eod(root, "SPIKE1B", _bars_from_triples(spike_1b, start="2024-01-02"))
    _write_splits(root, "SPIKE1B", [])
    _write_eod(root, "ZEROMED", _bars_from_triples(zero_med, start="2024-01-02"))
    _write_splits(root, "ZEROMED", [])
    _write_eod(root, "IPOOK", _bars_from_triples(ipo_ok, start="2024-01-02"))
    _write_splits(root, "IPOOK", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2025-01-15",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert list(ranked["symbol"]) == ["IPOOK.US"]
    by_sym = dict(zip(quarantine["symbol"], quarantine["reason_codes"]))
    assert "foreign_calendar_mismatch" in by_sym["UKVEDAY.US"]
    assert "single_bar_volume_spike" in by_sym["SPIKE1B.US"]
    assert "single_bar_volume_spike" in by_sym["ZEROMED.US"]


# --------------------------------------------------------------------------
# Decision A4: Per-symbol Currency subunit + USD FX conversion + --exchange
# --------------------------------------------------------------------------
def test_per_symbol_currency_fx_and_exchange_filter(tmp_path):
    assert wh.symbol_currency_and_scale("LSE", {"Currency": "GBX"}) == ("GBP", 0.01)
    assert wh.symbol_currency_and_scale("LSE", {"Currency": "GBP"}) == ("GBP", 1.0)
    assert wh.symbol_currency_and_scale("US", {"Currency": "USD"}) == ("USD", 1.0)
    assert wh.price_subunit_scale("LSE") == pytest.approx(0.01)

    root = str(tmp_path / "wh")
    days = pd.bdate_range("2024-01-02", "2024-03-01")
    uk_rows = [
        {"date": d.date().isoformat(), "open": 700.0, "high": 700.0, "low": 700.0,
         "close": 700.0, "adjusted_close": 700.0, "volume": 1_000_000,
         "dollar_volume": 0.0, "symbol": "HSBA.LSE", "exchange": "LSE"}
        for d in days
    ]
    lse_gbp_rows = [
        {"date": d.date().isoformat(), "open": 20.0, "high": 20.0, "low": 20.0,
         "close": 20.0, "adjusted_close": 20.0, "volume": 1_000_000,
         "dollar_volume": 0.0, "symbol": "ASTN.LSE", "exchange": "LSE"}
        for d in days
    ]
    jp_rows = [
        {"date": d.date().isoformat(), "open": 2000.0, "high": 2000.0, "low": 2000.0,
         "close": 2000.0, "adjusted_close": 2000.0, "volume": 1_000_000,
         "dollar_volume": 0.0, "symbol": "TOYO.TSE", "exchange": "TSE"}
        for d in days
    ]
    unk_rows = [
        {"date": d.date().isoformat(), "open": 100.0, "high": 100.0, "low": 100.0,
         "close": 100.0, "adjusted_close": 100.0, "volume": 1_000_000,
         "dollar_volume": 0.0, "symbol": "MYST.XUNK", "exchange": "XUNK"}
        for d in days
    ]
    wh.write_parquet_atomic(pd.DataFrame(uk_rows)[wh.EOD_COLUMNS], wh.eod_parquet_path(root, "LSE", "HSBA"))
    wh.write_parquet_atomic(pd.DataFrame(lse_gbp_rows)[wh.EOD_COLUMNS], wh.eod_parquet_path(root, "LSE", "ASTN"))
    wh.write_parquet_atomic(pd.DataFrame(jp_rows)[wh.EOD_COLUMNS], wh.eod_parquet_path(root, "TSE", "TOYO"))
    wh.write_parquet_atomic(pd.DataFrame(unk_rows)[wh.EOD_COLUMNS], wh.eod_parquet_path(root, "XUNK", "MYST"))
    for ex, sym in (("LSE", "HSBA"), ("LSE", "ASTN"), ("TSE", "TOYO"), ("XUNK", "MYST")):
        _write_splits(root, sym, []) if ex == "US" else wh.write_json_atomic([], wh.splits_json_path(root, ex, sym))

    wh.write_json_atomic([
        {"Code": "HSBA", "Exchange": "LSE", "Name": "HSBC", "Type": "Common Stock", "Currency": "GBX"},
        {"Code": "ASTN", "Exchange": "LSE", "Name": "Aston GBP", "Type": "Common Stock", "Currency": "GBP"},
    ], os.path.join(root, "meta", "symbol-list", "LSE-active.json"))
    wh.write_json_atomic([
        {"Code": "TOYO", "Exchange": "TSE", "Name": "Toyota", "Type": "Common Stock", "Currency": "JPY"},
    ], os.path.join(root, "meta", "symbol-list", "TSE-active.json"))
    wh.write_json_atomic({"GBP": 1.25, "JPY": 0.01}, os.path.join(root, "meta", "fx_to_usd.json"))

    assert universe.main(["--warehouse", root, "--n", "10", "--asof", "2024-03-01", "--exchange", "LSE,TSE,XUNK"]) == 0
    ranked = wh.read_parquet(os.path.join(root, "universe", "ranked_2024-03-01.parquet"))
    quar = wh.read_parquet(os.path.join(root, "universe", "quarantined_2024-03-01.parquet"))
    by_sym = dict(zip(ranked["symbol"], ranked["avg_dollar_volume"]))
    # ASTN: 20 GBP * 1M * 1.25 = $25M; TOYO: 2000 JPY * 1M * 0.01 = $20M; HSBA: 700*0.01 GBP * 1M * 1.25 = $8.75M
    assert by_sym["ASTN.LSE"] == pytest.approx(25_000_000.0)
    assert by_sym["TOYO.TSE"] == pytest.approx(20_000_000.0)
    assert by_sym["HSBA.LSE"] == pytest.approx(8_750_000.0)
    assert list(ranked["symbol"]) == ["ASTN.LSE", "TOYO.TSE", "HSBA.LSE"]
    assert "missing_fx_rate" in dict(zip(quar["symbol"], quar["reason_codes"]))["MYST.XUNK"]

    # --exchange LSE filters out TSE
    assert universe.main(["--warehouse", root, "--n", "10", "--asof", "2024-03-01", "--exchange", "LSE"]) == 0
    r_lse = wh.read_parquet(os.path.join(root, "universe", "ranked_2024-03-01.parquet"))
    assert list(r_lse["exchange"].unique()) == ["LSE"]


# --------------------------------------------------------------------------
# H4: Calendar-bounded --adv-window-bars
# --------------------------------------------------------------------------
def test_trailing_adv_window_calendar_bounded(tmp_path):
    root = str(tmp_path / "wh")
    fading = (
        _bars_from_triples([(100.0, 100.0, 1_000_000.0)] * 30, start="2025-01-02")
        + _bars_from_triples([(100.0, 100.0, 50_000.0)] * 10, start="2025-02-13")
    )
    rising = (
        _bars_from_triples([(100.0, 100.0, 50_000.0)] * 30, start="2025-01-02")
        + _bars_from_triples([(100.0, 100.0, 800_000.0)] * 10, start="2025-02-13")
    )
    # Sparse illiquid ticker with old $500M bars spaced 45 days apart, final bar $2M
    sparse = [
        {"date": (date(2024, 1, 2) + timedelta(days=45 * k)).isoformat(),
         "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
         "adjusted_close": 100.0, "volume": 5_000_000 if k < 5 else 20_000}
        for k in range(6)
    ]
    _write_eod(root, "FADING", fading)
    _write_splits(root, "FADING", [])
    _write_eod(root, "RISING", rising)
    _write_splits(root, "RISING", [])
    _write_eod(root, "SPARSE", sparse)
    _write_splits(root, "SPARSE", [])

    r_10, _ = universe.build_ranked_table(
        universe.load_all_bars(root), "2025-04-01",
        splits_by_symbol=universe.load_all_splits(root),
        adv_window_bars=10,
    )
    by_s = dict(zip(r_10["symbol"], r_10["avg_dollar_volume"]))
    assert by_s["RISING.US"] == pytest.approx(80_000_000.0)
    assert by_s["FADING.US"] == pytest.approx(5_000_000.0)
    # Calendar bound excludes 45d-older $500M bars on SPARSE when adv_window_bars=10 (~15 cal days)
    assert by_s["SPARSE.US"] == pytest.approx(2_000_000.0)


# --------------------------------------------------------------------------
# C1: --bulk-update refetches splits AND dividends + fails closed on error
# --------------------------------------------------------------------------
def test_bulk_update_refetches_splits_dividends_and_fails_closed(tmp_path, monkeypatch):
    root = str(tmp_path / "wh")
    # Pre-split/pre-div parquets for AAPL (split) and DIVCO (dividend) and plain MSFT
    old_aapl = _bars_from_triples([(400.0, 400.0, 1_000_000.0)] * 5, start="2026-11-16")
    old_div = _bars_from_triples([(100.0, 100.0, 1_000_000.0)] * 5, start="2026-11-16")
    old_msft = _bars_from_triples([(300.0, 300.0, 1_000_000.0)] * 5, start="2026-11-16")
    _write_eod(root, "AAPL", old_aapl)
    _write_splits(root, "AAPL", [])
    _write_eod(root, "DIVCO", old_div)
    _write_splits(root, "DIVCO", [])
    _write_eod(root, "MSFT", old_msft)
    _write_splits(root, "MSFT", [])

    # Full restated histories returned by /eod/ on refetch (adjusted_close restated!)
    refetch_aapl = _bars_from_triples([(400.0, 100.0, 4_000_000.0)] * 5, start="2026-11-16") + [
        {"date": "2026-11-23", "open": 100.0, "high": 100.0, "low": 100.0,
         "close": 100.0, "adjusted_close": 100.0, "volume": 4_000_000}
    ]
    refetch_div = _bars_from_triples([(100.0, 95.0, 1_000_000.0)] * 5, start="2026-11-16") + [
        {"date": "2026-11-23", "open": 95.0, "high": 95.0, "low": 95.0,
         "close": 95.0, "adjusted_close": 95.0, "volume": 1_000_000}
    ]

    routes = [
        (lambda u, p: "/eod-bulk-last-day/US" in u and p.get("type") == "splits",
         FakeResponse(200, [{"code": "AAPL", "date": "2026-11-23", "split": "4.000000/1.000000"}])),
        (lambda u, p: "/eod-bulk-last-day/US" in u and p.get("type") == "dividends",
         FakeResponse(200, [{"code": "DIVCO", "date": "2026-11-23", "dividend": "5.00"}])),
        (lambda u, p: "/splits/AAPL.US" in u,
         FakeResponse(200, [{"date": "2026-11-23", "split": "4.000000/1.000000"}])),
        (lambda u, p: "/eod/AAPL.US" in u, FakeResponse(200, refetch_aapl)),
        (lambda u, p: "/eod/DIVCO.US" in u, FakeResponse(200, refetch_div)),
        (lambda u, p: "/eod-bulk-last-day/US" in u and "type" not in p,
         FakeResponse(200, [
             {"code": "AAPL", "date": "2026-11-23", "open": 100.0, "high": 100.0, "low": 100.0,
              "close": 100.0, "adjusted_close": 100.0, "volume": 4_000_000},
             {"code": "DIVCO", "date": "2026-11-23", "open": 95.0, "high": 95.0, "low": 95.0,
              "close": 95.0, "adjusted_close": 95.0, "volume": 1_000_000},
             {"code": "MSFT", "date": "2026-11-23", "open": 305.0, "high": 306.0, "low": 304.0,
              "close": 305.0, "adjusted_close": 305.0, "volume": 1_000_000},
         ])),
    ]
    sess = FakeSession(routes=routes)
    monkeypatch.setattr(ingest_eodhd, "_SESSION", sess)
    monkeypatch.setenv("SIFT_TEST_TOKEN", "test-token")

    rc = ingest_eodhd.main([
        "--warehouse", root, "--plan", "paid", "--bulk-update", "--bulk-date", "2026-11-23",
    ])
    assert rc == 0
    aapl_df = wh.read_parquet(wh.eod_parquet_path(root, "US", "AAPL"))
    div_df = wh.read_parquet(wh.eod_parquet_path(root, "US", "DIVCO"))
    # Historical iloc[0] cleanly restated for both AAPL & DIVCO!
    assert float(aapl_df["adjusted_close"].iloc[0]) == pytest.approx(100.0)
    assert float(aapl_df["dollar_volume"].iloc[0]) == pytest.approx(400_000_000.0)
    assert float(div_df["adjusted_close"].iloc[0]) == pytest.approx(95.0)
    assert float(div_df["dollar_volume"].iloc[0]) == pytest.approx(100_000_000.0)
    # Universe ranking keeps AAPL & DIVCO unquarantined!
    ranked, quar = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-23",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert quar.empty
    assert set(ranked["symbol"]) == {"AAPL.US", "DIVCO.US", "MSFT.US"}
    calls = wh.read_json(os.path.join(root, "state", "calls.json"))
    assert calls["calls_today"] == 303  # 100*3 bulk + 2 AAPL + 1 DIVCO

    # Fail-closed when bulk_dividends_last_day fails (non-zero return, MSFT not partially mutated)
    fail_routes = [
        (lambda u, p: "/eod-bulk-last-day/US" in u and p.get("type") == "splits", FakeResponse(200, [])),
        (lambda u, p: "/eod-bulk-last-day/US" in u and p.get("type") == "dividends", FakeResponse(500, "err")),
    ]
    sess_fail = FakeSession(routes=fail_routes)
    with pytest.raises(EodhdError):
        ingest_eodhd.bulk_update_exchange(
            ingest_eodhd.EodhdClient(token="test", session=sess_fail, plan="paid"),
            root, "US", bulk_date="2026-11-24",
        )


# --------------------------------------------------------------------------
# H5a & H5b: Validation gate & Cross-source audit scripts hardening
# --------------------------------------------------------------------------
def test_validate_warehouse_and_crosscheck_hardening(tmp_path):
    root = tmp_path / "wh"
    days = pd.bdate_range("2025-01-02", periods=60)
    asof = days[-1].strftime("%Y-%m-%d")
    rng = np.random.default_rng(7)
    ref_rows = []
    # Two active (including BRK.B class share) + one delisted symbol
    specs = [("AAPL", 200.0, 60), ("BRK.B", 350.0, 60), ("DEADY", 80.0, 40)]
    for sym, base, n_b in specs:
        sub_days = days[:n_b]
        px = base * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(sub_days))))
        rows = [
            {"date": d.date().isoformat(), "open": float(c), "high": float(c),
             "low": float(c), "close": float(c), "adjusted_close": float(c), "volume": 1_000_000}
            for d, c in zip(sub_days, px)
        ]
        _write_eod(str(root), sym, rows)
        _write_splits(str(root), sym, [])
        ref_sym = sym.replace(".", "-")  # Sharadar uses BRK-B vs EODHD BRK.B
        for d, c in zip(sub_days, px):
            ref_rows.append({"ticker": ref_sym, "date": d.date().isoformat(), "closeadj": float(c)})

    wh.write_vintage(str(root), extra={"built_by": "ingest_eodhd", "plan": "paid", "vendor": "eodhd"})
    assert universe.main(["--warehouse", str(root), "--n", "10", "--asof", asof]) == 0

    rep = val_wh.validate_warehouse(str(root), min_selected=3, min_delisted=1, bellwethers=("AAPL", "BRK.B"))
    assert rep["ok"] is True

    # Stale manifest detected
    vjson_path = str(root / wh.VINTAGE_JSON)
    vjson = wh.read_json(vjson_path)
    bad_v = dict(vjson, built_by="ingest_eodhd --bulk-update")
    wh.write_json_atomic(bad_v, vjson_path)
    assert val_wh.validate_warehouse(str(root), min_selected=3, min_delisted=1, bellwethers=("AAPL",))["ok"] is False
    wh.write_json_atomic(vjson, vjson_path)

    # Zero delisted gate fails when min_delisted exceeds actual count
    assert val_wh.validate_warehouse(str(root), min_selected=3, min_delisted=5, bellwethers=("AAPL",))["ok"] is False

    # Escaping top_path fails containment gate
    m_path = str(root / "universe" / "manifest.json")
    manifest = wh.read_json(m_path)
    evil = tmp_path / "outside.parquet"
    wh.read_parquet(manifest["top_path"]).to_parquet(evil, index=False)
    wh.write_json_atomic(dict(manifest, top_path=str(evil)), m_path)
    assert val_wh.validate_warehouse(str(root), min_selected=3, min_delisted=1, bellwethers=("AAPL",), skip_vintage_rehash=True)["ok"] is False
    wh.write_json_atomic(manifest, m_path)

    # Cross-source audit normalizes BRK.B <-> BRK-B, checks coverage & terminal date agreement, emits per_symbol
    ref_df = pd.DataFrame(ref_rows)
    ref_df.columns = ["symbol", "date", "ref_adj"]
    ref_df["date"] = pd.to_datetime(ref_df["date"]).dt.date
    audit_ok = crosscheck.audit_against_reference(str(root), ref_df, n_active=10, n_delisted=10)
    assert audit_ok["ok"] is True
    assert audit_ok["symbols_compared"] == 3
    assert audit_ok["delisted_terminal_agree_frac"] == pytest.approx(1.0)
    assert any(r["symbol"] == "BRK-B" for r in audit_ok["per_symbol"])

    # Delisted terminal date mismatch > 5d fails gate
    extra_ref = pd.concat([
        ref_df,
        pd.DataFrame([{"symbol": "DEADY", "date": (days[39] + timedelta(days=30)).date(), "ref_adj": 80.0}]),
    ], ignore_index=True)
    audit_term_bad = crosscheck.audit_against_reference(str(root), extra_ref, n_active=10, n_delisted=10)
    assert audit_term_bad["ok"] is False
    assert len(audit_term_bad["terminal_date_mismatches"]) == 1

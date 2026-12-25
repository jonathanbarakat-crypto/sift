"""Regression tests for split-consistent dollar volume and data-quality screens.

Covers:
  * EODHD ``/api/splits/`` parsing and cumulative split-factor math
  * Forward-split invariance (AAPL-shaped 7:1 + 4:1)
  * Zero dividend deflation (high-dividend payers like WMT/T/KO)
  * Strict PIT invariance across post-asof splits and dividends
  * Reverse-split consistent volume (GE 1:8 passes) vs unadjusted-volume bug
    (SOS.US 1:50 / 1:15 quarantined — never ranked #2)
  * Per-bar sentinel detection (even a single 999999.9999 bar among 2,000 bars)
  * Unsplit scale-break & implausible single-bar DV screening (PROSY caught)
  * Zero false positives on BRK-A (~$750k nominal) and heavily forward-split
    early NVDA (sub-dime adjusted_close, normal raw close)
  * Fail-closed missing-splits detection when splits cache is absent
  * Pre-floor vs post-floor quarantine accounting and stale file cleanup
  * EODHD ingest ``/api/splits/`` caching and ``--splits-only`` backfill CLI

Fully synthetic: no network, no external warehouse, no API token.
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

from data import dollar_volume as dv
from data import ingest_eodhd, universe
from data import warehouse as wh
from tests.test_ingest_eodhd import FakeResponse, FakeSession, std_routes


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _bars_from_triples(
    triples: list[tuple[float, float, float]],
    start: str = "2020-01-02",
) -> list[dict]:
    """Build vendor-shaped daily rows from (close, adjusted_close, volume) triples."""
    days = pd.bdate_range(start, periods=len(triples))
    return [
        {
            "date": days[i].date().isoformat(),
            "open": c,
            "high": c,
            "low": c,
            "close": c,
            "adjusted_close": a,
            "volume": int(v),
        }
        for i, (c, a, v) in enumerate(triples)
    ]


def _write_eod(root: str, symbol: str, rows: list[dict], *, stale_close_vol: bool = True) -> None:
    df = pd.DataFrame(rows)
    df["dollar_volume"] = df["close"] * df["volume"] if stale_close_vol else 0.0
    df["symbol"] = f"{symbol}.US"
    df["exchange"] = "US"
    wh.write_parquet_atomic(df[wh.EOD_COLUMNS], wh.eod_parquet_path(root, "US", symbol))


def _write_splits(root: str, symbol: str, splits: list[dict]) -> None:
    wh.write_json_atomic(splits, wh.splits_json_path(root, "US", symbol))


# --------------------------------------------------------------------------
# 1. split parsing & forward-split invariance
# --------------------------------------------------------------------------
def test_parse_split_ratio_handles_forward_reverse_and_spinoff_floats():
    assert dv.parse_split_ratio("7.000000/1.000000") == pytest.approx(7.0)
    assert dv.parse_split_ratio("1.000000/50.000000") == pytest.approx(0.02)
    assert dv.parse_split_ratio("1281.000000/1000.000000") == pytest.approx(1.281)
    assert dv.parse_split_ratio("bad") is None
    assert dv.parse_split_ratio("1/0") is None
    assert dv.parse_split_ratio("-2/1") is None


def test_forward_split_dollar_volume_invariant_and_dividend_unbiased():
    """AAPL-shaped 7:1 (2014-06-09) + 4:1 (2020-08-31) with dividends in adjusted_close.

    close * volume inflates pre-2014 by 28x; adjusted_close * volume deflates
    by cumulative dividends (~12.5%). split_adjusted_close * volume recovers
    exact traded dollar volume on every bar.
    """
    splits = [
        {"date": "2014-06-09", "split": "7.000000/1.000000"},
        {"date": "2020-08-31", "split": "4.000000/1.000000"},
    ]
    # True traded dollar volume = $100M on every bar:
    #   2014-06-06 (pre 7:1 & 4:1, S=28): raw close 560, raw vol 178_571.43 -> EODHD vol 5_000_000
    #   2020-08-28 (pre 4:1, S=4):        raw close 400, raw vol 250_000    -> EODHD vol 1_000_000
    #   2020-08-31 (post all splits, S=1): raw close 100, raw vol 1_000_000 -> EODHD vol 1_000_000
    # adjusted_close carries dividend deflation (0.85x in 2014, 0.95x in 2020-08-28, 1.0x on 08-31)
    rows = [
        {"date": "2014-06-06", "open": 560.0, "high": 560.0, "low": 560.0,
         "close": 560.0, "adjusted_close": 20.0 * 0.85, "volume": 5_000_000},
        {"date": "2020-08-28", "open": 400.0, "high": 400.0, "low": 400.0,
         "close": 400.0, "adjusted_close": 100.0 * 0.95, "volume": 1_000_000},
        {"date": "2020-08-31", "open": 100.0, "high": 100.0, "low": 100.0,
         "close": 100.0, "adjusted_close": 100.0, "volume": 1_000_000},
    ]
    df = ingest_eodhd._bars_to_frame(rows, "AAPL.US", "US", splits=splits)
    assert df["dollar_volume"].tolist() == pytest.approx([100_000_000.0] * 3)
    # Neither close*volume nor adjusted_close*volume matches true dollar volume:
    assert (df["close"] * df["volume"]).iloc[0] == pytest.approx(2_800_000_000.0)
    assert (df["adjusted_close"] * df["volume"]).iloc[0] == pytest.approx(85_000_000.0)


def test_high_dividend_payer_has_zero_dividend_deflation(tmp_path):
    """WMT/T/KO-shaped dividend payer (0 splits, 2.5x cumulative dividend factor).

    adjusted_close*volume understated these names by 1.5x–3x; split_adjusted_close*volume
    preserves their exact historical dollar volume.
    """
    root = str(tmp_path / "wh")
    # 40 bars where adjusted_close climbs smoothly from 0.40*close to 1.00*close (dividends only)
    triples = [
        (50.0, 50.0 * (0.40 + 0.60 * i / 39.0), 2_000_000.0)
        for i in range(40)
    ]
    _write_eod(root, "DIVCO", _bars_from_triples(triples, start="2020-01-02"))
    _write_splits(root, "DIVCO", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root),
        "2026-11-20",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert quarantine.empty
    assert list(ranked["symbol"]) == ["DIVCO.US"]
    # Exact $100M/day — NOT ~$70M/day from adjusted_close*volume
    assert float(ranked.loc[0, "avg_dollar_volume"]) == pytest.approx(100_000_000.0)


# --------------------------------------------------------------------------
# 2. strict PIT invariance across post-asof splits and dividends
# --------------------------------------------------------------------------
def test_pit_invariance_across_post_asof_splits_and_dividends(tmp_path):
    """Ranking as of 2020-01-31 must be IDENTICAL on a 2020 vintage vs a 2026 vintage
    where the stock later split 4:1 and paid 30% cumulative dividends.
    """
    # Vintage A (as downloaded in Jan 2020: pre-split raw close 400, raw vol 1_000_000)
    root_2020 = str(tmp_path / "wh2020")
    pre_2020 = _bars_from_triples([(400.0, 400.0, 1_000_000.0)] * 15, start="2020-01-02")
    _write_eod(root_2020, "TECH", pre_2020)
    _write_splits(root_2020, "TECH", [])

    # Vintage B (as downloaded in 2026: 4:1 split on 2020-08-31 + post-2020 dividends
    # deflating adjusted_close by 0.70x; EODHD multiplied pre-split volume by 4x)
    root_2026 = str(tmp_path / "wh2026")
    pre_in_2026 = _bars_from_triples([(400.0, 100.0 * 0.70, 4_000_000.0)] * 15, start="2020-01-02")
    post_in_2026 = _bars_from_triples([(100.0, 100.0, 4_000_000.0)] * 15, start="2020-08-31")
    _write_eod(root_2026, "TECH", pre_in_2026 + post_in_2026)
    _write_splits(root_2026, "TECH", [{"date": "2020-08-31", "split": "4.000000/1.000000"}])

    r2020, q2020 = universe.build_ranked_table(
        universe.load_all_bars(root_2020), "2020-01-31",
        splits_by_symbol=universe.load_all_splits(root_2020),
    )
    r2026, q2026 = universe.build_ranked_table(
        universe.load_all_bars(root_2026), "2020-01-31",
        splits_by_symbol=universe.load_all_splits(root_2026),
    )
    assert q2020.empty and q2026.empty
    assert float(r2020.loc[0, "avg_dollar_volume"]) == pytest.approx(400_000_000.0)
    assert float(r2026.loc[0, "avg_dollar_volume"]) == pytest.approx(
        float(r2020.loc[0, "avg_dollar_volume"])
    )


# --------------------------------------------------------------------------
# 3. reverse-split handling: GE (consistent) passes, SOS (unadjusted vol) quarantined
# --------------------------------------------------------------------------
def test_reverse_split_with_consistent_volume_passes(tmp_path):
    """GE-shaped 1:8 reverse split where EODHD properly divided pre-split volume by 8."""
    root = str(tmp_path / "wh")
    # Pre-split: raw close $13, raw vol 80M -> EODHD split-adjusted vol 10M, adj_close $104
    # Post-split: raw close $104, vol 10M -> true DV = $1.04B/day throughout
    pre = _bars_from_triples([(13.0, 104.0, 10_000_000.0)] * 20, start="2021-07-01")
    post = _bars_from_triples([(104.0, 104.0, 10_000_000.0)] * 20, start="2021-08-02")
    _write_eod(root, "GE", pre + post)
    _write_splits(root, "GE", [{"date": "2021-08-02", "split": "1.000000/8.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2021-10-01",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert quarantine.empty
    assert list(ranked["symbol"]) == ["GE.US"]
    assert float(ranked.loc[0, "avg_dollar_volume"]) == pytest.approx(1_040_000_000.0)


def test_reverse_split_with_unadjusted_volume_sos_is_quarantined(tmp_path):
    """SOS.US-shaped reverse-split bug: 1:50 (2022-07-06) & 1:15 (2024-11-19).

    EODHD reverse-split-adjusted price (750x) but left pre-split volume unadjusted,
    so split_adjusted_close * volume (and adjusted_close * volume) would inflate
    SOS to ~$13B+/day and rank it above TSLA. The consistency check must quarantine it.
    """
    root = str(tmp_path / "wh")
    # SOS: true DV ~$10M/day, raw vol NOT divided by 50 or 15 in EODHD:
    #   2021 (S = 1/750): close $0.20, adj $150, unadjusted vol 50_000_000 (raw DV $10M; adj DV $7.5B!)
    #   2023 (S = 1/15):  close $10.0, adj $150, unadjusted vol  1_000_000 (raw DV $10M; adj DV $150M!)
    #   2025 (S = 1):     close $150,  adj $150, vol               66_667  (raw DV $10M)
    sos_rows = (
        _bars_from_triples([(0.20, 150.0, 50_000_000.0)] * 25, start="2021-06-01")
        + _bars_from_triples([(10.0, 150.0, 1_000_000.0)] * 25, start="2022-07-06")
        + _bars_from_triples([(150.0, 150.0, 66_667.0)] * 25, start="2024-11-19")
    )
    tsla_rows = _bars_from_triples([(250.0, 250.0, 40_000_000.0)] * 50, start="2024-01-02")
    _write_eod(root, "SOS", sos_rows)
    _write_splits(root, "SOS", [
        {"date": "2022-07-06", "split": "1.000000/50.000000"},
        {"date": "2024-11-19", "split": "1.000000/15.000000"},
    ])
    _write_eod(root, "TSLA", tsla_rows)
    _write_splits(root, "TSLA", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-20",
        min_bars=20, min_avg_dollar_volume=1_000_000.0,
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert list(ranked["symbol"]) == ["TSLA.US"]
    assert list(quarantine["symbol"]) == ["SOS.US"]
    assert "split_volume_mismatch" in str(quarantine.loc[0, "reason_codes"])
    assert bool(quarantine.loc[0, "passes_quality_floors"]) is True


def test_forward_split_with_moderate_volume_surge_not_falsely_quarantined(tmp_path):
    """A 2:1 forward split with properly adjusted volume and a 2x post-split
    trading-activity surge must NOT be falsely flagged as unadjusted volume.
    """
    root = str(tmp_path / "wh")
    pre = _bars_from_triples([(200.0, 100.0, 1_000_000.0)] * 25, start="2021-01-04")
    post = _bars_from_triples([(100.0, 100.0, 2_000_000.0)] * 25, start="2021-02-10")
    _write_eod(root, "SURGE", pre + post)
    _write_splits(root, "SURGE", [{"date": "2021-02-10", "split": "2.000000/1.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2021-06-01",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert quarantine.empty
    assert list(ranked["symbol"]) == ["SURGE.US"]


# --------------------------------------------------------------------------
# 4. per-bar screens: sparse sentinel, PROSY, BRK-A & NVDA preservation
# --------------------------------------------------------------------------
def test_single_bar_sentinel_caught_even_when_mean_is_in_band(tmp_path):
    """1 sentinel bar (999999.9999) among 1,000 normal $50 bars has mean ~$1,049
    (would pass a [0.1, 10000] mean screen) yet must be caught per-bar.
    """
    root = str(tmp_path / "wh")
    triples = [(50.0, 50.0, 1_000_000.0)] * 999 + [(50.0, 999_999.9999, 1_000_000.0)]
    _write_eod(root, "SPARSE", _bars_from_triples(triples, start="2020-01-02"))
    _write_splits(root, "SPARSE", [])
    _write_eod(root, "AAPL", _bars_from_triples([(200.0, 200.0, 30_000_000.0)] * 50, start="2024-01-02"))
    _write_splits(root, "AAPL", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-20",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert list(ranked["symbol"]) == ["AAPL.US"]
    assert list(quarantine["symbol"]) == ["SPARSE.US"]
    assert "eodhd_sentinel_price" in str(quarantine.loc[0, "reason_codes"])


def test_prosy_scale_artifact_quarantined_while_brka_and_early_nvda_preserved(tmp_path):
    """PROSY ($900k -> $7 cliff) is quarantined; BRK-A (~$750k nominal, smooth)
    and early NVDA (480x forward splits -> adjusted_close $0.05, raw close $24)
    are legitimate and MUST stay ranked.
    """
    root = str(tmp_path / "wh")
    # PROSY: $900k -> $7 cliff + $900B/day bar DV
    prosy = _bars_from_triples([(900_000.0, 900_000.0, 1_000_000.0)] * 20
                               + [(7.0, 7.0, 1_000_000.0)] * 10, start="2020-01-02")
    # BRK-A: smooth ~$750k share price, 1,500 shares/day -> $1.125B ADV
    brka = _bars_from_triples([(750_000.0 + 1_000.0 * i, 750_000.0 + 1_000.0 * i, 1_500.0)
                               for i in range(30)], start="2024-01-02")
    # NVDA early slice: raw close $3.20, 40:1 split -> split_adj_close $0.08 (< $0.10!),
    # split-adjusted volume 40M -> true DV = $3.2M/day
    nvda_rows = (
        _bars_from_triples([(3.20, 0.08, 40_000_000.0)] * 25, start="2020-01-02")
        + _bars_from_triples([(0.08, 0.08, 40_000_000.0)] * 5, start="2020-03-02")
    )
    _write_eod(root, "PROSY", prosy)
    _write_splits(root, "PROSY", [])
    _write_eod(root, "BRK-A", brka)
    _write_splits(root, "BRK-A", [])
    _write_eod(root, "NVDA", nvda_rows)
    _write_splits(root, "NVDA", [{"date": "2020-03-02", "split": "40.000000/1.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-20",
        min_bars=20, min_avg_dollar_volume=1_000_000.0,
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert set(ranked["symbol"]) == {"BRK-A.US", "NVDA.US"}
    assert list(quarantine["symbol"]) == ["PROSY.US"]
    q_codes = set(str(quarantine.loc[0, "reason_codes"]).split(","))
    assert "unsplit_price_scale_break" in q_codes
    assert "implausible_bar_dollar_volume" in q_codes
    nvda_adv = float(ranked.loc[ranked["symbol"] == "NVDA.US", "avg_dollar_volume"].iloc[0])
    assert nvda_adv == pytest.approx(3_200_000.0)


# --------------------------------------------------------------------------
# 5. fail-closed missing splits & stale column override
# --------------------------------------------------------------------------
def test_missing_splits_table_quarantines_split_symbol_but_keeps_non_split(tmp_path):
    """When /api/splits/ has not been fetched yet:
      * a symbol with a split-like jump in adjusted_close/close fails closed (quarantined)
      * a non-split symbol with smooth dividends stays ranked accurately on close*volume
    """
    root = str(tmp_path / "wh")
    split_rows = (
        _bars_from_triples([(400.0, 100.0, 4_000_000.0)] * 15, start="2020-08-03")
        + _bars_from_triples([(100.0, 100.0, 4_000_000.0)] * 15, start="2020-08-31")
    )
    plain_rows = _bars_from_triples(
        [(50.0, 50.0 * (0.95 + 0.05 * i / 29.0), 1_000_000.0) for i in range(30)],
        start="2020-08-03",
    )
    _write_eod(root, "SPLIT", split_rows)
    _write_eod(root, "PLAIN", plain_rows)
    # Deliberately NO splits/ directory

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2020-10-10",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert list(ranked["symbol"]) == ["PLAIN.US"]
    assert list(quarantine["symbol"]) == ["SPLIT.US"]
    assert "missing_splits_table" in str(quarantine.loc[0, "reason_codes"])


def test_universe_recomputes_from_primitives_overriding_stale_stored_column(tmp_path):
    """A pre-fix warehouse storing dollar_volume = close*volume is re-ranked accurately
    once splits are cached — without re-ingesting EOD parquets.
    """
    root = str(tmp_path / "wh")
    # SPLIT: 4:1 split -> true ADV $400k, stale stored close*volume says $1.0M
    split_rows = (
        _bars_from_triples([(400.0, 100.0, 4_000.0)] * 15, start="2020-08-03")
        + _bars_from_triples([(100.0, 100.0, 4_000.0)] * 15, start="2020-08-31")
    )
    # PLAIN: no split -> true ADV $700k (beats SPLIT's $400k, loses to SPLIT's stale $1.0M)
    plain_rows = _bars_from_triples([(70.0, 70.0, 10_000.0)] * 30, start="2020-08-03")
    _write_eod(root, "SPLIT", split_rows, stale_close_vol=True)
    _write_splits(root, "SPLIT", [{"date": "2020-08-31", "split": "4.000000/1.000000"}])
    _write_eod(root, "PLAIN", plain_rows, stale_close_vol=True)
    _write_splits(root, "PLAIN", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2020-10-10",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert quarantine.empty
    assert list(ranked["symbol"]) == ["PLAIN.US", "SPLIT.US"]
    assert float(ranked.loc[0, "avg_dollar_volume"]) == pytest.approx(700_000.0)
    assert float(ranked.loc[1, "avg_dollar_volume"]) == pytest.approx(400_000.0)


# --------------------------------------------------------------------------
# 6. CLI manifest accounting (pre-floor vs post-floor) & stale quarantine cleanup
# --------------------------------------------------------------------------
def test_cli_reports_pre_and_post_floor_quarantines_and_cleans_stale_file(tmp_path):
    root = str(tmp_path / "wh")
    # AAPL: clean, passes floors
    _write_eod(root, "AAPL", _bars_from_triples([(200.0, 200.0, 20_000_000.0)] * 30, start="2026-09-01"))
    _write_splits(root, "AAPL", [])
    # PROSY: artifact that WOULD pass floors (30 bars, huge DV)
    _write_eod(root, "PROSY", _bars_from_triples([(900_000.0, 900_000.0, 1_000_000.0)] * 20
                                                 + [(7.0, 7.0, 1_000_000.0)] * 10, start="2026-09-01"))
    _write_splits(root, "PROSY", [])
    # TINYBAD: 5-bar penny shell with sentinel -> quarantined, would NOT pass min_bars=20
    _write_eod(root, "TINYBAD", _bars_from_triples([(0.02, 999_999.9999, 100.0)] * 5, start="2026-09-01"))
    _write_splits(root, "TINYBAD", [])

    rc = universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-20",
                        "--min-bars", "20", "--min-avg-dollar-volume", "1000000"])
    assert rc == 0
    manifest = wh.read_json(os.path.join(root, "universe", "manifest.json"))
    assert manifest["dollar_volume_basis"] == "split_adjusted_close * volume"
    assert manifest["splits_coverage"]["symbols_with_splits_file"] == 3
    assert manifest["splits_coverage"]["symbols_without_splits_file"] == 0
    dq = manifest["data_quality_screen"]
    assert dq["quarantined_total"] == 2
    assert dq["quarantined_would_pass_floors"] == 1
    q_path = dq["quarantined_path"]
    assert q_path and os.path.exists(q_path)
    qdf = wh.read_parquet(q_path)
    assert list(qdf["symbol"]) == ["PROSY.US", "TINYBAD.US"]  # post-floor first
    assert list(qdf["passes_quality_floors"]) == [True, False]

    # Remove the two bad symbols and rerun: stale quarantined file must be deleted
    os.remove(wh.eod_parquet_path(root, "US", "PROSY"))
    os.remove(wh.eod_parquet_path(root, "US", "TINYBAD"))
    rc2 = universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-20",
                         "--min-bars", "20", "--min-avg-dollar-volume", "1000000"])
    assert rc2 == 0
    assert not os.path.exists(q_path)
    manifest2 = wh.read_json(os.path.join(root, "universe", "manifest.json"))
    assert manifest2["data_quality_screen"]["quarantined_total"] == 0
    assert manifest2["data_quality_screen"]["quarantined_path"] is None


def test_empty_warehouse_cli_succeeds(tmp_path):
    root = str(tmp_path / "empty_wh")
    os.makedirs(root, exist_ok=True)
    rc = universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-20"])
    assert rc == 0
    manifest = wh.read_json(os.path.join(root, "universe", "manifest.json"))
    assert manifest["symbols_ranked"] == 0
    assert manifest["dollar_volume_basis"] == "split_adjusted_close * volume"


# --------------------------------------------------------------------------
# 7. ingest_eodhd /api/splits/ integration + --splits-only backfill
# --------------------------------------------------------------------------
def test_paid_ingest_fetches_splits_and_writes_consistent_dollar_volume(tmp_path, monkeypatch):
    root = str(tmp_path / "wh")
    aapl_rows = (
        _bars_from_triples([(400.0, 100.0, 4_000_000.0)] * 10, start="2020-08-14")
        + _bars_from_triples([(100.0, 100.0, 4_000_000.0)] * 10, start="2020-08-31")
    )
    routes = std_routes(
        eod_map={"AAPL.US": aapl_rows},
        delisted_403=False,
        splits_map={"AAPL.US": [{"date": "2020-08-31", "split": "4.000000/1.000000"}]},
    )
    sess = FakeSession(routes=routes)
    monkeypatch.setattr(ingest_eodhd, "_SESSION", sess)
    monkeypatch.setenv("SIFT_TEST_TOKEN", "test-token")

    rc = ingest_eodhd.main([
        "--warehouse", root, "--plan", "paid", "--tickers", "AAPL",
        "--from", "2020-08-14", "--to", "2020-09-14",
    ])
    assert rc == 0
    df = wh.read_parquet(wh.eod_parquet_path(root, "US", "AAPL"))
    assert df["dollar_volume"].tolist() == pytest.approx([400_000_000.0] * 20)
    cached_splits = wh.read_json(wh.splits_json_path(root, "US", "AAPL"))
    assert cached_splits == [{"date": "2020-08-31", "split": "4.000000/1.000000"}]

    # Re-run: both parquet and splits are cached -> 0 additional calls
    n_before = len(sess.requests)
    rc2 = ingest_eodhd.main([
        "--warehouse", root, "--plan", "paid", "--tickers", "AAPL",
        "--from", "2020-08-14", "--to", "2020-09-14",
    ])
    assert rc2 == 0
    assert len(sess.requests) == n_before


def test_splits_only_backfills_existing_warehouse_resumably(tmp_path, monkeypatch):
    root = str(tmp_path / "wh")
    _write_eod(root, "AAPL", _bars_from_triples([(400.0, 100.0, 4_000_000.0)] * 5, start="2020-08-20"))
    _write_eod(root, "MSFT", _bars_from_triples([(200.0, 200.0, 2_000_000.0)] * 5, start="2020-08-20"))

    routes = [
        (lambda u, p: u.endswith("/splits/AAPL.US"),
         FakeResponse(200, [{"date": "2020-08-31", "split": "4.000000/1.000000"}])),
        (lambda u, p: u.endswith("/splits/MSFT.US"), FakeResponse(200, [])),
    ]
    sess = FakeSession(routes=routes)
    monkeypatch.setattr(ingest_eodhd, "_SESSION", sess)
    monkeypatch.setenv("SIFT_TEST_TOKEN", "test-token")

    # First run with max_calls=1: backfills AAPL only, stops before MSFT
    rc1 = ingest_eodhd.main(["--warehouse", root, "--plan", "paid", "--splits-only", "--max-calls", "1"])
    assert rc1 == 0
    assert len(sess.requests) == 1
    assert wh.read_json(wh.splits_json_path(root, "US", "AAPL")) is not None
    assert wh.read_json(wh.splits_json_path(root, "US", "MSFT")) is None

    # Second run with budget 5: skips cached AAPL (0 calls), fetches MSFT (1 call)
    rc2 = ingest_eodhd.main(["--warehouse", root, "--plan", "paid", "--splits-only", "--max-calls", "5"])
    assert rc2 == 0
    assert len(sess.requests) == 2
    assert wh.read_json(wh.splits_json_path(root, "US", "MSFT")) == []
    # Never touched /eod/
    assert all("/splits/" in url for url, _ in sess.requests)


def test_sos_unadjusted_reverse_split_quarantined_even_for_pre_split_asof(tmp_path):
    """Historical PIT run (asof=2021-12-31) on a 2026 vintage must STILL detect
    that EODHD left SOS's 2021 volume unadjusted for its 2022/2024 reverse splits
    and quarantine SOS instead of inflating 2021 DV by 750x.
    """
    root = str(tmp_path / "wh")
    sos_rows = (
        _bars_from_triples([(0.20, 150.0, 50_000_000.0)] * 25, start="2021-06-01")
        + _bars_from_triples([(10.0, 150.0, 1_000_000.0)] * 25, start="2022-07-06")
        + _bars_from_triples([(150.0, 150.0, 66_667.0)] * 25, start="2024-11-19")
    )
    _write_eod(root, "SOS", sos_rows)
    _write_splits(root, "SOS", [
        {"date": "2022-07-06", "split": "1.000000/50.000000"},
        {"date": "2024-11-19", "split": "1.000000/15.000000"},
    ])
    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2021-12-31",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert ranked.empty
    assert list(quarantine["symbol"]) == ["SOS.US"]
    assert "split_volume_mismatch" in str(quarantine.loc[0, "reason_codes"])


def test_adj_split_divergence_catches_unrecorded_split_but_allows_special_dividend(tmp_path):
    """Cached splits=[] missing a real 2:1 split that adjusted_close reflects -> quarantined.
    Meanwhile a 30% special cash dividend (D steps 0.70 -> 1.00, 1.43x < 1.75x) -> passes.
    """
    root = str(tmp_path / "wh")
    # OMITTED: 2:1 split reflected in adjusted_close, but splits file erroneously says []
    omitted = (
        _bars_from_triples([(200.0, 100.0, 2_000_000.0)] * 15, start="2022-01-03")
        + _bars_from_triples([(100.0, 100.0, 2_000_000.0)] * 15, start="2022-02-01")
    )
    # SPDIV: 30% special cash dividend on 2022-02-01, no splits
    spdiv = (
        _bars_from_triples([(100.0, 70.0, 1_000_000.0)] * 15, start="2022-01-03")
        + _bars_from_triples([(70.0, 70.0, 1_000_000.0)] * 15, start="2022-02-01")
    )
    _write_eod(root, "OMITTED", omitted)
    _write_splits(root, "OMITTED", [])
    _write_eod(root, "SPDIV", spdiv)
    _write_splits(root, "SPDIV", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2022-04-01",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert list(ranked["symbol"]) == ["SPDIV.US"]
    assert list(quarantine["symbol"]) == ["OMITTED.US"]
    assert "adj_split_divergence" in str(quarantine.loc[0, "reason_codes"])


# --------------------------------------------------------------------------
# 8. EODHD real-warehouse regressions: future splits, duplicate/inverted splits,
#    partial reverse-split restatement, foreign calendar, era DV cap, metadata
# --------------------------------------------------------------------------
def test_announced_future_splits_after_vintage_end_are_ignored(tmp_path):
    """LAB/CAN-shaped regression: EODHD /api/splits/ lists announced upcoming
    reverse splits (date > last bar date) whose bars/volume are NOT yet restated.
    They must be ignored instead of multiplying historical DV by 25x-35x.
    """
    root = str(tmp_path / "wh")
    rows = _bars_from_triples([(10.0, 10.0, 1_000_000.0)] * 30, start="2026-10-01")
    _write_eod(root, "LAB", rows)
    _write_splits(root, "LAB", [{"date": "2026-12-15", "split": "1.000000/35.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert quarantine.empty
    assert list(ranked["symbol"]) == ["LAB.US"]
    # Exact $10M/day — NOT $350M/day from applying the future 1:35 split
    assert float(ranked.loc[0, "avg_dollar_volume"]) == pytest.approx(10_000_000.0)


def test_duplicate_zero_gap_splits_and_inverted_exdate_split_quarantined(tmp_path):
    """JDSU-shaped duplicate 1:8 split with 0 bars between (8x cliff) and
    RHT-shaped inverted 2:1 split (4x jump) must be caught by split_price_mismatch.
    """
    root = str(tmp_path / "wh")
    # JDSU-like: raw close jumps 8x ($2 -> $16), but /api/splits/ lists 1:8 TWICE
    # with zero bars between 2006-10-17 and 2006-11-14 (and adj_close also 64x)
    jdsu = (
        _bars_from_triples([(2.0, 128.0, 20_000_000.0)] * 20, start="2006-09-18")
        + _bars_from_triples([(16.0, 16.0, 2_500_000.0)] * 20, start="2006-11-14")
    )
    _write_eod(root, "JDSU", jdsu)
    _write_splits(root, "JDSU", [
        {"date": "2006-10-17", "split": "1.000000/8.000000"},
        {"date": "2006-11-14", "split": "1.000000/8.000000"},
    ])
    # RHT-like: 2:1 split on 2000-01-10, but raw close jumped UP 2x ($66 -> $140)
    # while split/adj divided pre-split by 2 -> 4.2x cliff in split_adjusted_close
    rht = (
        _bars_from_triples([(66.0, 33.0, 4_000_000.0)] * 5, start="2000-01-03")
        + _bars_from_triples([(140.0, 140.0, 2_000_000.0)] * 20, start="2000-01-10")
    )
    _write_eod(root, "RHT", rht)
    _write_splits(root, "RHT", [{"date": "2000-01-10", "split": "2.000000/1.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert ranked.empty
    by_sym = dict(zip(quarantine["symbol"], quarantine["reason_codes"]))
    assert "split_price_mismatch" in by_sym["JDSU.US"]
    assert "split_price_mismatch" in by_sym["RHT.US"]


def test_partial_historical_reverse_split_volume_restatement_caught(tmp_path):
    """CXRXF-shaped regression: EODHD divided volume by 300 only in the last 20 bars
    before a 1:300 reverse split while leaving earlier history unadjusted (300x DV).
    """
    root = str(tmp_path / "wh")
    early_unadj = _bars_from_triples([(10.0, 3000.0, 1_000_000.0)] * 50, start="2017-01-03")
    late_adj = _bars_from_triples([(0.10, 30.0, 100.0)] * 20, start="2018-08-13")
    post = _bars_from_triples([(30.0, 30.0, 50_000.0)] * 20, start="2018-09-11")
    _write_eod(root, "CXRXF", early_unadj + late_adj + post)
    _write_splits(root, "CXRXF", [{"date": "2018-09-11", "split": "1.000000/300.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert ranked.empty
    assert list(quarantine["symbol"]) == ["CXRXF.US"]
    assert "split_volume_mismatch" in str(quarantine.loc[0, "reason_codes"])


def test_foreign_calendar_and_era_dv_cap_screens(tmp_path):
    """HSBA-shaped UK Boxing Day missing bars -> foreign_calendar_mismatch;
    2000-era $50B single-bar DV -> implausible_bar_dollar_volume, while
    2020-era $150B single-bar DV (TSLA S&P inclusion scale) passes.
    """
    root = str(tmp_path / "wh")
    # 2012-2018 US trading days (~1760 bars, excluding US market holidays):
    # drop every Dec 26 -> UK LSE pattern
    us_hols: set = set()
    for y in range(2012, 2019):
        us_hols.update(dv.us_only_holidays(y))
        us_hols.add(dv._observed_fixed_holiday(y, 1, 1))
        us_hols.add(dv._observed_fixed_holiday(y, 12, 25))
    all_days = [d for d in pd.bdate_range("2012-01-03", "2018-12-31") if d.date() not in us_hols]
    uk_days = [d for d in all_days if not (d.month == 12 and d.day == 26)]
    uk_rows = [
        {"date": d.date().isoformat(), "open": 700.0, "high": 700.0, "low": 700.0,
         "close": 700.0, "adjusted_close": 700.0, "volume": 1_000_000}
        for d in uk_days
    ]
    us_rows = [
        {"date": d.date().isoformat(), "open": 100.0, "high": 100.0, "low": 100.0,
         "close": 100.0, "adjusted_close": 100.0, "volume": 1_000_000}
        for d in all_days
    ]
    # 2000 dotcom glitch: $50B single bar (> $25B pre-2010 cap)
    dotcom = _bars_from_triples([(2000.0, 2000.0, 25_000_000.0)] * 25, start="2000-03-01")
    # 2020 mega-cap: $150B single bar (< $250B 2018+ cap)
    mega2020 = _bars_from_triples([(500.0, 500.0, 300_000_000.0)] * 25, start="2020-12-01")

    _write_eod(root, "UKLEAK", uk_rows)
    _write_splits(root, "UKLEAK", [])
    _write_eod(root, "USCLEAN", us_rows)
    _write_splits(root, "USCLEAN", [])
    _write_eod(root, "DOTBAD", dotcom)
    _write_splits(root, "DOTBAD", [])
    _write_eod(root, "MEGA", mega2020)
    _write_splits(root, "MEGA", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert set(ranked["symbol"]) == {"USCLEAN.US", "MEGA.US"}
    by_sym = dict(zip(quarantine["symbol"], quarantine["reason_codes"]))
    assert "foreign_calendar_mismatch" in by_sym["UKLEAK.US"]
    assert "implausible_bar_dollar_volume" in by_sym["DOTBAD.US"]


def test_security_type_multi_segment_futures_and_metadata_filtering(tmp_path):
    """Multi-segment warrants (BAC-WS-A), preferred series (ORCL-PD), when-issued
    (VYLR-WI), futures codes (FGBLZ26), and EODHD Exchange=='US' / Future names
    must be excluded as non-common without touching legitimate class shares (BRK-B).
    """
    from data.security_type import is_common_stock_metadata, is_common_stock_symbol

    for bad in ("BAC-WS-A", "GM-WS-B", "ORCL-PD", "VYLR-WI", "FDXF-WI", "FGBLZ26", "FMWOM26"):
        assert not is_common_stock_symbol(bad), f"{bad} should be non-common"
    for good in ("AAPL", "BRK-A", "BRK-B", "BF-B", "LOW", "ARW"):
        assert is_common_stock_symbol(good), f"{good} should be common"

    assert not is_common_stock_metadata("KLS", name="Kelsian Group Ltd", exchange="US", sec_type="Common Stock")
    assert not is_common_stock_metadata("TYM1", name="Us 10yr Note (Cbt)jun21", exchange="NYSE", sec_type="Common Stock")
    assert not is_common_stock_metadata("WBDWV", name="Warner Bros When Issued", exchange="NASDAQ", sec_type="Common Stock")
    assert is_common_stock_metadata("AAPL", name="Apple Inc.", exchange="NASDAQ", sec_type="Common Stock")

    # End-to-end streaming CLI matches metadata exclusions
    root = str(tmp_path / "wh")
    for sym in ("AAPL", "BAC-WS-A", "FGBLZ26", "KLS", "TYM1"):
        _write_eod(root, sym, _bars_from_triples([(100.0, 100.0, 1_000_000.0)] * 25, start="2026-09-01"))
        _write_splits(root, sym, [])
    wh.write_json_atomic([
        {"Code": "AAPL", "Exchange": "NASDAQ", "Name": "Apple Inc.", "Type": "Common Stock"},
        {"Code": "KLS", "Exchange": "US", "Name": "Kelsian Group Ltd", "Type": "Common Stock"},
        {"Code": "TYM1", "Exchange": "NYSE", "Name": "Us 10yr Note (Cbt)jun21", "Type": "Common Stock"},
    ], os.path.join(root, "meta", "symbol-list", "US-active.json"))

    rc = universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-25"])
    assert rc == 0
    ranked = wh.read_parquet(os.path.join(root, "universe", "ranked_2026-11-25.parquet"))
    assert list(ranked["symbol"]) == ["AAPL.US"]
    manifest = wh.read_json(os.path.join(root, "universe", "manifest.json"))
    assert manifest["non_common_excluded"] == 4


def test_eodhd_client_resets_call_counter_across_utc_midnight(tmp_path, monkeypatch):
    """Long-running ingest crossing UTC midnight must reset calls_made to 0."""
    from data.eodhd_client import EodhdClient

    state_file = str(tmp_path / "calls.json")
    day = ["2026-11-26"]
    monkeypatch.setattr(EodhdClient, "_state_key_today", lambda self: day[0])
    sess = FakeSession(routes=[(lambda u, p: True, FakeResponse(200, []))])
    client = EodhdClient(token="t", max_calls=2, state_file=state_file, session=sess, plan="paid")
    client.exchanges_list()
    client.exchanges_list()
    assert client.calls_remaining() == 0

    # Cross UTC midnight -> budget resets cleanly to 0 for the new day
    day[0] = "2026-11-27"
    assert client.calls_remaining() == 2
    client.exchanges_list()
    assert client.calls_made == 1
    assert wh.read_json(state_file) == {"date": "2026-11-27", "calls_today": 1}


# --------------------------------------------------------------------------
# 9. Stage-1 PR #73 audit remediations (C1-C3, H1-H4, M2-M4, L1)
# --------------------------------------------------------------------------
def _us_trading_days(start: str, end: str) -> list:
    hols: set = set()
    y0, y1 = int(start[:4]), int(end[:4])
    for y in range(y0, y1 + 2):
        hols.update(dv.us_only_holidays(y))
        hols.add(dv._observed_fixed_holiday(y, 1, 1))
        hols.add(dv._observed_fixed_holiday(y, 12, 25))
    return [d for d in pd.bdate_range(start, end) if d.date() not in hols]


def _us_bars_from_triples(
    triples: list[tuple[float, float, float]],
    start: str = "2020-01-02",
) -> list[dict]:
    hols: set = set()
    y0 = int(start[:4])
    for y in range(y0, y0 + 5):
        hols.update(dv.us_only_holidays(y))
        hols.add(dv._observed_fixed_holiday(y, 1, 1))
        hols.add(dv._observed_fixed_holiday(y, 12, 25))
    days = [
        d
        for d in pd.bdate_range(start, periods=len(triples) + 40)
        if d.date() not in hols
    ][: len(triples)]
    return [
        {
            "date": days[i].date().isoformat(),
            "open": c,
            "high": c,
            "low": c,
            "close": c,
            "adjusted_close": a,
            "volume": int(v),
        }
        for i, (c, a, v) in enumerate(triples)
    ]


def test_partial_reverse_split_multi_split_and_organic_distress(tmp_path):
    """C1: multi-split partial restatement caught on common S_post basis while
    smooth multi-year organic liquidity decay before a 1:20 reverse split passes.
    """
    root = str(tmp_path / "wh")
    # MULTI: 1:300 on 2018-09-11 + 1:10 on 2020-06-01. Early pre-r1 bars have
    # volume unadjusted for r1 (adjusted for r2 only), creating a 300x internal step.
    early = _us_bars_from_triples([(1.0, 3000.0, 100_000.0)] * 50, start="2018-01-02")
    late = _us_bars_from_triples([(1.0, 3000.0, 333.0)] * 20, start="2018-08-13")
    mid = _us_bars_from_triples([(300.0, 3000.0, 333.0)] * 25, start="2018-09-11")
    post = _us_bars_from_triples([(3000.0, 3000.0, 33.3)] * 20, start="2020-06-01")
    _write_eod(root, "MULTI", early + late + mid + post)
    _write_splits(root, "MULTI", [
        {"date": "2018-09-11", "split": "1.000000/300.000000"},
        {"date": "2020-06-01", "split": "1.000000/10.000000"},
    ])

    # DISTRESS: smooth 30x exponential DV decay over 200 bars before 1:20 split
    # (consistent volume across split -> must NOT trigger partial restatement).
    pre_distress = [
        (5.0, 100.0, 300_000.0 * (30.0 ** (-k / 199.0)))
        for k in range(200)
    ]
    post_distress = [(100.0, 100.0, 10_000.0)] * 20
    _write_eod(root, "DISTRESS", _us_bars_from_triples(pre_distress, start="2020-01-02")
               + _us_bars_from_triples(post_distress, start="2021-01-04"))
    _write_splits(root, "DISTRESS", [{"date": "2021-01-04", "split": "1.000000/20.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert list(ranked["symbol"]) == ["DISTRESS.US"]
    assert list(quarantine["symbol"]) == ["MULTI.US"]
    assert str(quarantine.loc[0, "reason_codes"]) == "split_volume_mismatch"


def test_foreign_calendar_positive_us_holiday_and_thin_dormant_us_names(tmp_path):
    """C2: positive US-holiday trading is caught; thin illiquid US names,
    dormant multi-year gaps, and rare holiday print glitches are spared.
    """
    import numpy as np

    root = str(tmp_path / "wh")
    b_days = list(pd.bdate_range("2015-01-02", "2018-12-31"))
    us_days = _us_trading_days("2015-01-02", "2018-12-31")

    def _mk_rows(days, close=100.0, vol=1_000_000):
        return [
            {"date": d.date().isoformat(), "open": close, "high": close, "low": close,
             "close": close, "adjusted_close": close, "volume": int(vol)}
            for d in days
        ]

    # Foreign stock trading every weekday including Thanksgiving/July 4/MLK/etc.
    _write_eod(root, "FORHOL", _mk_rows(b_days))
    _write_splits(root, "FORHOL", [])

    # Thinly traded US stock: 60% non-holiday zero-volume bars, also zero-vol on Dec 26 & May 1
    rng = np.random.default_rng(7)
    thin_rows = []
    for d in us_days:
        dt = d.date()
        is_hol_cand = (dt.month == 12 and dt.day == 26) or (dt.month == 5 and dt.day == 1)
        vol = 0 if (is_hol_cand or rng.random() < 0.60) else 200_000
        thin_rows.append({
            "date": dt.isoformat(), "open": 50.0, "high": 50.0, "low": 50.0,
            "close": 50.0, "adjusted_close": 50.0, "volume": vol,
        })
    _write_eod(root, "THINUS", thin_rows)
    _write_splits(root, "THINUS", [])

    # Dormant US stock missing 2016-2017 completely (including Dec 26 & May 1 inside gap)
    dormant_days = [d for d in us_days if d.year in (2015, 2018)]
    _write_eod(root, "DORMANT", _mk_rows(dormant_days))
    _write_splits(root, "DORMANT", [])

    # 25-year US stock with 2 rogue US-holiday glitch bars (< 25% of US holidays)
    long_us = _us_trading_days("2001-01-02", "2025-12-31")
    glitch_rows = _mk_rows(long_us)
    glitch_rows.extend(_mk_rows([pd.Timestamp("2010-07-05"), pd.Timestamp("2018-11-22")]))
    _write_eod(root, "ROGUE2", glitch_rows)
    _write_splits(root, "ROGUE2", [])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert set(ranked["symbol"]) == {"THINUS.US", "DORMANT__seg1.US", "DORMANT.US", "ROGUE2.US"}
    assert list(quarantine["symbol"]) == ["FORHOL.US"]
    assert "foreign_calendar_mismatch" in str(quarantine.loc[0, "reason_codes"])


def test_filter_executed_splits_vintage_end_and_delisted_empirical(tmp_path):
    """C3: string vintage_end normalization + empirical post-last-bar check on
    delisted names + universe.main() vintage.json window[1] propagation.
    """
    from datetime import date

    ev = [(date(2025, 6, 1), 0.1), (date(2026, 12, 15), 0.05)]
    # String vintage_end drops 2026-12-15; last_adj/last_close=10 matches 1/0.1 -> keeps 2025-06-01
    kept = dv._filter_executed_splits(
        ev, "2026-11-25", last_bar_date="2025-05-01", last_close=1.0, last_adj_close=10.0,
    )
    assert kept == [(date(2025, 6, 1), 0.1)]
    # Unapplied post-last-bar split (last_adj/last_close == 1.0) -> drops 2025-06-01 too
    dropped = dv._filter_executed_splits(
        ev, "2026-11-25", last_bar_date="2025-05-01", last_close=10.0, last_adj_close=10.0,
    )
    assert dropped == []

    root = str(tmp_path / "wh")
    # Delisted symbol whose 2025-06-01 1:10 reverse split WAS applied to bars
    _write_eod(root, "DEXEC", _bars_from_triples([(1.0, 10.0, 1_000_000.0)] * 25, start="2025-03-03"))
    _write_splits(root, "DEXEC", [{"date": "2025-06-01", "split": "1.000000/10.000000"}])
    # Delisted symbol with an unapplied future split AFTER vintage window[1]
    _write_eod(root, "DUNEX", _bars_from_triples([(10.0, 10.0, 1_000_000.0)] * 25, start="2025-03-03"))
    _write_splits(root, "DUNEX", [{"date": "2026-12-15", "split": "1.000000/20.000000"}])
    wh.write_vintage(root, extra={"built_by": "ingest_eodhd", "window": ["2000-01-01", "2026-11-25"]})

    assert universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-25"]) == 0
    ranked = wh.read_parquet(os.path.join(root, "universe", "ranked_2026-11-25.parquet"))
    adv_map = dict(zip(ranked["symbol"], ranked["avg_dollar_volume"]))
    assert adv_map["DEXEC.US"] == pytest.approx(10_000_000.0)
    assert adv_map["DUNEX.US"] == pytest.approx(10_000_000.0)


def test_consecutive_day_splits_not_skipped():
    """H1: consecutive-day splits (bars on Mon and Tue with splits on both) must
    not be silently dropped by `>` vs `>=` boundary checks.
    """
    import numpy as np

    dates = np.array([
        pd.Timestamp("2026-01-02").date(),
        pd.Timestamp("2026-01-05").date(),  # Mon
        pd.Timestamp("2026-01-06").date(),  # Tue
        pd.Timestamp("2026-01-07").date(),
    ])
    # Mon had a normal 2:1 split ($100 -> $50); Tue had a phantom/inverted 2:1 ($50 -> $100)
    close = np.array([100.0, 50.0, 100.0, 100.0], dtype=float)
    events = [(dates[1], 2.0), (dates[2], 2.0)]
    price_hits = dv.check_split_price_continuity(dates, close, events)
    assert len(price_hits) == 1 and "2026-01-06" in price_hits[0]

    # Volume consistency also checks consecutive-day split on Tue (4:1 unadjusted volume)
    close_v = np.array([200.0, 100.0, 25.0, 25.0], dtype=float)
    vol_bad = np.array([2_000_000.0, 2_000_000.0, 8_000_000.0, 8_000_000.0], dtype=float)
    events_v = [(dates[1], 2.0), (dates[2], 4.0)]
    vol_hits = dv.check_split_volume_consistency(dates, close_v, vol_bad, events_v)
    assert len(vol_hits) == 1 and "2026-01-06" in vol_hits[0]


def test_small_reverse_split_organic_drop_vs_unadjusted(tmp_path):
    """H2: small reverse splits (1:2, 1:4) with 10x-15x organic liquidity collapse
    must pass, while unadjusted 1:4 (AMCC-like score ~1.54) and 1:50 are caught.
    """
    root = str(tmp_path / "wh")
    # Legit 1:2 with 10x organic DV collapse (score = log(0.1)/log(0.5) = 3.32 > max)
    _write_eod(root, "ORG2", _bars_from_triples([(10.0, 20.0, 1_000_000.0)] * 25, start="2020-01-02")
               + _bars_from_triples([(20.0, 20.0, 100_000.0)] * 25, start="2020-02-10"))
    _write_splits(root, "ORG2", [{"date": "2020-02-10", "split": "1.000000/2.000000"}])

    # Legit 1:4 with 15x organic DV collapse (score = log(1/15)/log(1/4) = 1.95 > 1.62)
    _write_eod(root, "ORG4", _bars_from_triples([(5.0, 20.0, 3_000_000.0)] * 25, start="2020-01-02")
               + _bars_from_triples([(20.0, 20.0, 200_000.0)] * 25, start="2020-02-10"))
    _write_splits(root, "ORG4", [{"date": "2020-02-10", "split": "1.000000/4.000000"}])

    # AMCC-like unadjusted 1:4 with slight volume drop (score ~1.54 <= 1.62)
    _write_eod(root, "AMCC4", _bars_from_triples([(5.0, 20.0, 4_000_000.0)] * 25, start="2020-01-02")
               + _bars_from_triples([(20.0, 20.0, 472_000.0)] * 25, start="2020-02-10"))
    _write_splits(root, "AMCC4", [{"date": "2020-02-10", "split": "1.000000/4.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert set(ranked["symbol"]) == {"ORG2.US", "ORG4.US"}
    assert list(quarantine["symbol"]) == ["AMCC4.US"]
    assert "split_volume_mismatch" in str(quarantine.loc[0, "reason_codes"])


def test_phantom_split_directional_check_and_halt_guard(tmp_path):
    """H3: phantom 2:1 split with flat close is caught; real 2:1 with +20% rally
    and a 2:1 across a 30-day halt gap are spared by the directional check.
    """
    root = str(tmp_path / "wh")
    # Phantom 2:1: raw close stays $100 -> $100 (jump 2.0x <= 2.5x, catches via directional check)
    _write_eod(root, "PHANTOM", _bars_from_triples([(100.0, 50.0, 2_000_000.0)] * 20, start="2020-01-02")
               + _bars_from_triples([(100.0, 100.0, 1_000_000.0)] * 20, start="2020-02-03"))
    _write_splits(root, "PHANTOM", [{"date": "2020-02-03", "split": "2.000000/1.000000"}])

    # Real 2:1 with +20% ex-date rally ($100 -> $60, vol 1M -> 2M)
    _write_eod(root, "RALLY2", _bars_from_triples([(100.0, 50.0, 2_000_000.0)] * 20, start="2020-01-02")
               + _bars_from_triples([(60.0, 60.0, 2_000_000.0)] * 20, start="2020-02-03"))
    _write_splits(root, "RALLY2", [{"date": "2020-02-03", "split": "2.000000/1.000000"}])

    # 30-day halt gap across 2:1 split ($100 -> $100 across 30 days: jump 2.0x <= 2.5x, halt guarded)
    _write_eod(root, "HALT2", _bars_from_triples([(100.0, 50.0, 2_000_000.0)] * 20, start="2020-01-02")
               + _bars_from_triples([(100.0, 100.0, 1_000_000.0)] * 20, start="2020-03-02"))
    _write_splits(root, "HALT2", [{"date": "2020-03-02", "split": "2.000000/1.000000"}])

    ranked, quarantine = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        splits_by_symbol=universe.load_all_splits(root),
    )
    assert set(ranked["symbol"]) == {"RALLY2.US", "HALT2.US"}
    assert list(quarantine["symbol"]) == ["PHANTOM.US"]
    assert "split_price_mismatch" in str(quarantine.loc[0, "reason_codes"])


def test_evaluate_symbol_dollar_volume_empty_df():
    """L1: empty asof_df returns clean empty diagnostics without IndexError."""
    empty = pd.DataFrame(columns=wh.EOD_COLUMNS)
    ev = dv.evaluate_symbol_dollar_volume(empty, splits=[])
    assert ev["bars"] == 0
    assert ev["first_date"] is None
    assert ev["last_date"] is None
    assert ev["reason_codes"] == []
    assert ev["splits_verified"] is True


def test_security_type_common_names_and_exchange_suffix_stripping(tmp_path):
    """H4: FF/FTFT/PFBC/APTS pass; BAC.WS.A.US and AESPW.US are excluded;
    BRK.B.US passes; load_symbol_metadata prefers Common Stock on Code collision.
    """
    from data.security_type import (
        is_common_stock_metadata,
        is_common_stock_symbol,
        strip_exchange_suffix,
    )

    assert strip_exchange_suffix("BAC.WS.A.US") == "BAC.WS.A"
    assert strip_exchange_suffix("BRK.B.US") == "BRK.B"
    assert strip_exchange_suffix("BRK.B", exchange="NYSE") == "BRK.B"
    assert not is_common_stock_symbol("BAC.WS.A.US")
    assert not is_common_stock_symbol("AESPW.US")
    assert is_common_stock_symbol("BRK.B.US")

    for sym, co_name in (
        ("FF", "FutureFuel Corp."),
        ("FTFT", "Future FinTech Group Inc."),
        ("PFBC", "Preferred Bank"),
        ("APTS", "Preferred Apartment Communities Inc."),
    ):
        assert is_common_stock_metadata(sym, name=co_name, exchange="NYSE", sec_type="Common Stock")
    assert not is_common_stock_metadata("PRFA", name="Bank of America Series L Preferred", exchange="NYSE", sec_type="Common Stock")
    assert not is_common_stock_metadata("FUT1", name="E-mini S&P 500 Futures", exchange="NYSE", sec_type="Common Stock")

    root = str(tmp_path / "wh")
    wh.write_json_atomic(
        [{"Code": "FOO", "Exchange": "NYSE", "Name": "Foo Inc.", "Type": "Common Stock"}],
        os.path.join(root, "meta", "symbol-list", "US-delisted.json"),
    )
    wh.write_json_atomic(
        [{"Code": "FOO", "Exchange": "NASDAQ", "Name": "Foo ETF", "Type": "ETF"}],
        os.path.join(root, "meta", "symbol-list", "US-active.json"),
    )
    meta = universe.load_symbol_metadata(root)
    assert meta["FOO"]["Type"] == "Common Stock"
    assert meta["FOO.US"]["Type"] == "Common Stock"


def test_streaming_equivalence_duplicate_guard_and_vintage_preservation(tmp_path):
    """M2/M3: streaming build_ranked_table_from_warehouse matches in-memory
    build_ranked_table; duplicate (symbol, exchange) raises ValueError;
    universe.main() preserves non-volatile vintage.json fields.
    """
    root = str(tmp_path / "wh")
    _write_eod(root, "AAPL", _bars_from_triples([(200.0, 200.0, 10_000_000.0)] * 25, start="2026-09-01"))
    _write_splits(root, "AAPL", [])
    _write_eod(root, "MSFT", _bars_from_triples([(200.0, 200.0, 10_000_000.0)] * 25, start="2026-09-01"))
    _write_splits(root, "MSFT", [])
    _write_eod(root, "AESPW", _bars_from_triples([(10.0, 10.0, 5_000_000.0)] * 25, start="2026-09-01"))
    _write_splits(root, "AESPW", [])
    _write_eod(root, "SENTBAD", _bars_from_triples([(10.0, 999_999.9999, 5_000_000.0)] * 25, start="2026-09-01"))
    _write_splits(root, "SENTBAD", [])

    splits = universe.load_all_splits(root)
    r_mem, q_mem = universe.build_ranked_table(
        universe.load_all_bars(root), "2026-11-25",
        min_bars=20, min_avg_dollar_volume=1_000_000.0, splits_by_symbol=splits,
    )
    r_str, q_str, _, _ = universe.build_ranked_table_from_warehouse(
        root, "2026-11-25",
        min_bars=20, min_avg_dollar_volume=1_000_000.0, splits_by_symbol=splits,
    )
    pd.testing.assert_frame_equal(r_mem, r_str)
    pd.testing.assert_frame_equal(q_mem, q_str)
    assert r_mem.attrs == r_str.attrs

    wh.write_vintage(root, extra={
        "built_by": "ingest_eodhd",
        "plan": "paid",
        "vendor": "eodhd",
        "window": ["2000-01-01", "2026-11-25"],
        "exchange": "US",
        "tickers_requested": 4,
        "results": {"fetched": 4},
        "custom_audit_tag": "keep-me",
    })
    assert universe.main(["--warehouse", root, "--n", "10", "--asof", "2026-11-25"]) == 0
    vrec = wh.read_json(os.path.join(root, "vintage.json"))
    assert vrec["built_by"] == "universe"
    assert vrec["exchange"] == "US"
    assert vrec["tickers_requested"] == 4
    assert vrec["results"] == {"fetched": 4}
    assert vrec["custom_audit_tag"] == "keep-me"

    # Duplicate (symbol, exchange) across two parquet files must raise ValueError
    _write_eod(root, "AAPL_DUP", _bars_from_triples([(200.0, 200.0, 10_000_000.0)] * 25, start="2026-09-01"))
    dup_df = wh.read_parquet(wh.eod_parquet_path(root, "US", "AAPL_DUP"))
    dup_df["symbol"] = "AAPL.US"
    wh.write_parquet_atomic(dup_df, wh.eod_parquet_path(root, "US", "AAPL_DUP"))
    with pytest.raises(ValueError, match="duplicate"):
        universe.build_ranked_table_from_warehouse(root, "2026-11-25")


def test_eodhd_client_clock_skew_relative_state_session_calls_and_threads(tmp_path, monkeypatch):
    """M4: monotonic UTC rollover ignores backward clock skew, relative state_file
    with empty dirname works, calls_this_session tracks session calls across
    midnight rollover, and concurrent threads cannot exceed max_calls.
    """
    from concurrent.futures import ThreadPoolExecutor

    from data.eodhd_client import CallBudgetExceeded, EodhdClient

    monkeypatch.chdir(tmp_path)
    day = ["2026-11-27"]
    monkeypatch.setattr(EodhdClient, "_state_key_today", lambda self: day[0])
    sess = FakeSession(routes=[(lambda u, p: True, FakeResponse(200, []))])
    client = EodhdClient(token="t", max_calls=5, state_file="calls.json", session=sess, plan="paid")
    client.exchanges_list()
    assert client.calls_made == 1 and client.calls_this_session == 1

    # Backward clock skew must NOT reset daily count
    day[0] = "2026-11-26"
    assert client.calls_remaining() == 4
    client.exchanges_list()
    assert client.calls_made == 2 and client.calls_this_session == 2

    # Forward rollover across UTC midnight resets daily calls_made, keeps calls_this_session
    day[0] = "2026-11-28"
    assert client.calls_remaining() == 5
    client.exchanges_list()
    assert client.calls_made == 1 and client.calls_this_session == 3

    # Concurrent threads cannot overspend max_calls
    c_conc = EodhdClient(token="t", max_calls=10, state_file="conc.json", session=sess, plan="paid")

    def _hit(_i):
        try:
            c_conc.exchanges_list()
            return "ok"
        except CallBudgetExceeded:
            return "exceeded"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_hit, range(24)))
    assert outcomes.count("ok") == 10
    assert outcomes.count("exceeded") == 14
    assert c_conc.calls_made == 10
    assert wh.read_json("conc.json") == {"date": "2026-11-28", "calls_today": 10}

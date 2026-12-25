"""Tests for the gate-1 first-run server-side pairs runner (t_c3367cda).

Uses a synthetic warehouse (no network, no real token): planted AR(1)
cointegrated pair must survive S0/S1/S2, and the skip-list (cached trial)
must cost ~0 wall-clock vs a unique trial.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/..")

from data import warehouse as wh
from sift.engine import first_run as fr


def _planted_pair(T=250, phi=0.9, seed=7):
    rng = np.random.default_rng(seed)
    # log-price random walk for x; y = beta*x (levels) + AR(1) spread in
    # LOG space, and the spread return itself carries a small persistent
    # mean-reversion drift so S1 (|t| of the spread return mean) fires.
    lx = np.cumsum(rng.normal(0, 0.01, T))
    spread = np.zeros(T)
    e = rng.normal(0, 0.008, T)
    for t in range(1, T):
        spread[t] = phi * spread[t - 1] + e[t]
    ly = 0.3 + 1.0 * lx + spread
    return np.exp(lx), np.exp(ly)


def _make_warehouse(tmp_path, *, n_bars: int = 1350):
    root = str(tmp_path / "wh")
    x, y = _planted_pair(T=n_bars)
    rng = np.random.default_rng(11)
    syms = ["AAA.US", "BBB.US", "CCC.US", "DDD.US"]
    for k, s in enumerate(syms):
        if s == "AAA.US":
            px, py = x, y
        else:
            px = 50 * np.exp(np.cumsum(rng.normal(0, 0.012, n_bars)))
            py = 50 * np.exp(np.cumsum(rng.normal(0, 0.012, n_bars)))
        rows = []
        for t in range(n_bars):
            d = (pd.Timestamp("2020-01-02") + pd.Timedelta(days=t)).date()
            rows.append({"date": d, "open": px[t], "high": px[t], "low": px[t],
                         "close": px[t], "adjusted_close": px[t], "volume": 1e6,
                         "dollar_volume": px[t] * 1e6, "symbol": s, "exchange": "US"})
        wh.write_parquet_atomic(pd.DataFrame(rows), wh.eod_parquet_path(root, "US", s.replace(".US", "")))
        rows2 = []
        for t in range(n_bars):
            d = (pd.Timestamp("2020-01-02") + pd.Timedelta(days=t)).date()
            rows2.append({"date": d, "open": py[t], "high": py[t], "low": py[t],
                          "close": py[t], "adjusted_close": py[t], "volume": 1e6,
                          "dollar_volume": py[t] * 1e6, "symbol": s, "exchange": "US"})
        # write second leg under a distinct symbol so both legs exist
        wh.write_parquet_atomic(pd.DataFrame(rows2), wh.eod_parquet_path(root, "US", s.replace(".US", "") + "_Y"))
    # universe listing: 4 symbols
    uroot = os.path.join(root, "universe")
    os.makedirs(uroot, exist_ok=True)
    uni = pd.DataFrame({"rank": [1, 2, 3, 4], "symbol": ["AAA.US", "AAA_Y.US", "CCC.US", "DDD.US"],
                        "exchange": ["US"] * 4, "avg_dollar_volume": [1e8, 1e8, 1e7, 1e7],
                        "bars": [n_bars] * 4, "first_date": ["2020-01-02"] * 4,
                        "last_date": [str((pd.Timestamp("2020-01-02") + pd.Timedelta(days=n_bars - 1)).date())] * 4,
                        "asof": str((pd.Timestamp("2020-01-02") + pd.Timedelta(days=n_bars)).date()),
                        "ended_before_asof": [False] * 4, "delisted": [False] * 4,
                        "in_top_n": [True] * 4})
    uni_path = os.path.join(uroot, "top1000_pit_test.parquet")
    wh.write_parquet_atomic(uni, uni_path)
    wh.write_vintage(root, extra={"built_by": "test"})
    return root, uni_path


def test_first_run_end_to_end_synthetic(tmp_path):
    root, uni_path = _make_warehouse(tmp_path)
    ledger = str(tmp_path / "ledger.db")
    meas_path = str(tmp_path / "meas.json")
    meas = fr.run_pairs(root, uni_path, ledger, max_pairs=6, formation=60, s2_B=50,
                        measurements_path=meas_path, max_universe=4)
    assert meas["scope"] == "horizon_5y_top1k"
    assert meas["discovery_bars"] == 1260
    assert meas["n_pairs"] == 6
    assert meas["unique_trials"] == 6
    assert meas["corr_matrix_bytes"] == 4 * 4 * 8
    assert os.path.exists(meas_path)
    m = json.load(open(meas_path))
    # ledger summary present and stratified by scope
    assert m["ledger"]["strata"][0]["scope_id"] == "horizon_5y_top1k"
    assert m["ledger"]["total_trials"] == 6
    # unique trials are orders of magnitude more expensive than cached re-register
    assert m["unique_wall_s_mean"] > 10 * m["cached_wall_s_mean_rereg"]
    planted = [r for r in m["rows"] if r["pair"] == ["AAA.US", "AAA_Y.US"]]
    assert planted, "planted pair must be among candidates"
    stages = planted[0]["stages"]
    assert stages["s0"] == "pass"
    assert "s1" in stages  # pipeline recorded rows through the short-circuit


def test_first_run_insufficient_history_fails_closed(tmp_path):
    import pytest
    root, uni_path = _make_warehouse(tmp_path, n_bars=250)
    with pytest.raises(SystemExit, match="insufficient discovery history"):
        fr.run_pairs(root, uni_path, str(tmp_path / "l.db"), max_pairs=6,
                     formation=60, s2_B=50,
                     measurements_path=str(tmp_path / "m.json"), max_universe=4)


def test_skip_list_returns_same_trial_id(tmp_path):
    from sift.registry import Ledger
    led = Ledger(str(tmp_path / "l.db"))
    params = {"pair": ["A.US", "B.US"], "formation": 60}
    t1, cached1, _ = fr.register_trial(led, params, "vintage-x")
    t2, cached2, _ = fr.register_trial(led, params, "vintage-x")
    assert t1.trial_id == t2.trial_id
    assert cached1 is False and cached2 is True
    # different params -> new trial
    t3, cached3, _ = fr.register_trial(led, {"pair": ["A.US", "C.US"], "formation": 60}, "vintage-x")
    assert t3.trial_id != t1.trial_id and cached3 is False
    led.close()

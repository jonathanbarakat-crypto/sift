#!/usr/bin/env python3
"""Real-data validation suite harness for SIFT (Track 2A).

Implements `sift-research/docs/validation-harness-spec.md`,
`sift-research/docs/validation-suite.md`, and v4.4 multi-horizon semantics
(`docs/cards-decks-amendment-v4.4.md`).

All runs use isolated SQLite ledgers under ``--out-dir``, deterministic PCG64
per-trial seeds, and zero external API calls. Raw price series are never
embedded in JSON or CSV outputs.

Usage:
    python scripts/run_validation_suite.py \\
        --warehouse data/warehouse \\
        --universe data/warehouse/universe/top1000_pit_2026-11-25.parquet \\
        --out-dir trials/validation \\
        --n-shuffled 200 --s2-B 1000 --holdout-bars 252
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data import warehouse as wh  # noqa: E402
from sift.cards import tier_from_stats  # noqa: E402
from sift.engine import first_run  # noqa: E402
from sift.gauntlet import config as cfg  # noqa: E402
from sift.gauntlet import lead_lag as ll  # noqa: E402
from sift.gauntlet import s5 as s5stats  # noqa: E402
from sift.gauntlet import stats, v42  # noqa: E402
from sift.gauntlet.runner import GauntletRunner  # noqa: E402
from sift.registry import Ledger  # noqa: E402
from sift.web import mining  # noqa: E402
from sift.web.telemetry import wilson_ci  # noqa: E402
from tests.fixtures.planted import (  # noqa: E402
    T_5Y,
    T_FULL,
    f_delist,
    f_null,
    f_null_spread_returns,
    f_pair,
    f_regime,
)

ENGINE_VERSION = "validation-suite-v4.4"
MIN_MARKET_BREADTH = 10
SHUFFLED_Q = 0.10
SHUFFLED_SCOPE = "horizon_5y_top1k"
SUBWINDOW_DIAGNOSTIC_SCOPE = "subwindow_diagnostic"

PAIRS_DEFAULTS = {
    "formation": 60,
    "open_z": 2.0,
    "close_z": 0.5,
    "step": 120,
}
LEAD_LAG_DEFAULTS = {
    "lag_bars": 1,
    "hold_bars": 1,
    "formation": 120,
    "open_z": 1.5,
    "step": 120,
}

CSV_COLUMNS = [
    "candidate",
    "cohort",
    "family",
    "window",
    "scope_id",
    "status",
    "expected_class",
    "missing_symbols",
    "s1_t",
    "s2_p_perm",
    "s3_dsr",
    "s3_q_bh",
    "s4_net_sr",
    "s4_t_net",
    "s4_t_net_robust",
    "s4_mintrl",
    "s4_pbo",
    "s4_consistency_ok",
    "tier",
    "s5_verdict",
    "survivor_class",
    "data_version_hash",
    "engine_commit",
    "seed",
]

# Pre-registered D2 explicit historical calendar sub-windows (validation-suite.md §1.2)
D2_SUBWINDOWS = (
    {
        "candidate": "D2-2013-2018",
        "start_date": "2013-01-01",
        "end_date": "2018-12-31",
        "label": "cointegrated_subperiod",
    },
    {
        "candidate": "D2-2016-2026",
        "start_date": "2016-01-01",
        "end_date": "2026-11-25",
        "label": "decade_window",
    },
    {
        "candidate": "D2-2023-2026",
        "start_date": "2023-01-01",
        "end_date": "2026-11-25",
        "label": "post_breakdown_oos",
    },
)

# Literature catalog entries outside KO/PEP (cohort="known_answer").
# NOTE: eod/US/WTI.parquet is W&T Offshore Inc (common stock), NOT crude oil.
# C1 therefore strictly looks under COMMODITIES/WTI (or ETF proxy US/USO).
CATALOG_OPTIONAL_ENTRIES = (
    {
        "candidate": "C1",
        "family": "lead_lag",
        "expected_class": "historic-only",
        "leg_a_options": (("COMMODITIES", "WTI"), ("US", "USO")),
        "leg_b_options": (("US", "XLE"),),
        "missing_labels": ("WTI", "XLE"),
        "note": (
            "Crude oil spot (COMMODITIES:WTI or ETF proxy US:USO) -> US:XLE; "
            "note eod/US/WTI.parquet is W&T Offshore Inc common stock, not crude oil."
        ),
    },
    {
        "candidate": "C2",
        "family": "lead_lag",
        "expected_class": "historic-only",
        "leg_a_options": (("US", "GLD"),),
        "leg_b_options": (("US", "GDX"),),
        "missing_labels": ("GLD", "GDX"),
        "note": "Gold ETF proxy (US:GLD) -> gold miners ETF (US:GDX).",
    },
    {
        "candidate": "C3",
        "family": "lead_lag",
        "expected_class": "confirmed-in-window",
        "leg_a_options": (("INDX", "SPSIOP"), ("US", "SPSIOP")),
        "leg_b_options": (("US", "EWG"),),
        "missing_labels": ("SPSIOP", "EWG"),
        "note": "US industry index (SPSIOP.INDX) -> non-US country ETF proxy (EWG.US).",
    },
    {
        "candidate": "C4",
        "family": "lead_lag",
        "expected_class": "frequency-mismatch-negative",
        "intraday_only": True,
        "leg_a_options": (),
        "leg_b_options": (),
        "missing_labels": ("ES_FUT_INTRADAY", "SPX_INTRADAY"),
        "note": "Intraday futures -> spot lead (5-45 min); absent from daily EOD warehouse.",
    },
    {
        "candidate": "D1",
        "family": "pairs",
        "expected_class": "expected-decay",
        "leg_a_options": (("US", "GLD"),),
        "leg_b_options": (("US", "GDX"),),
        "missing_labels": ("GLD", "GDX"),
        "note": "Gold ETF (US:GLD) <-> gold miners ETF (US:GDX); post-2008 expected decay.",
    },
    {
        "candidate": "D3",
        "family": "pairs",
        "expected_class": "expected-decay",
        "leg_a_options": (("US", "GLD"),),
        "leg_b_options": (("US", "SLV"),),
        "missing_labels": ("GLD", "SLV"),
        "note": "Gold/silver ratio ETFs (US:GLD <-> US:SLV); post-2020 expected decay.",
    },
)

# Pre-registered US common-stock economic-linkage control panel (12 candidates).
CONTROL_PANEL_PAIRS = (
    ("XOM", "CVX"),
    ("COP", "EOG"),
    ("SLB", "HAL"),
    ("HD", "LOW"),
    ("UPS", "FDX"),
    ("JPM", "BAC"),
    ("GS", "MS"),
    ("NEM", "AEM"),
    ("V", "MA"),
)
CONTROL_PANEL_LEAD_LAG = (
    ("XOM", "SLB"),
    ("JPM", "BAC"),
    ("NEM", "AEM"),
)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[validation {ts}] {msg}", flush=True)


def trial_seed(trial_id: str) -> int:
    """Deterministic per-trial seed matching validation-harness-spec.md §1,
    masked to 63 bits so it always fits in SQLite signed 64-bit INTEGER."""
    digest = hashlib.sha256(trial_id.encode("utf-8")).digest()[:8]
    return (int.from_bytes(digest, "little") ^ 0x5EED) & 0x7FFFFFFFFFFFFFFF


def git_engine_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def read_universe_asof(warehouse_root: str, universe_path: str) -> str:
    manifest = wh.read_json(os.path.join(warehouse_root, "universe", "manifest.json"))
    if isinstance(manifest, dict) and manifest.get("asof"):
        return str(manifest["asof"]).strip()[:10]
    m = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(universe_path))
    return m.group(1) if m else "unknown"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _fresh_ledger(path: Path) -> Ledger:
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        cand = Path(f"{path}{suffix}")
        if cand.exists():
            cand.unlink()
    return Ledger(path)


def _spread_returns(prices: np.ndarray) -> np.ndarray:
    rx = np.diff(np.log(prices[:, 0]))
    ry = np.diff(np.log(prices[:, 1]))
    return ry - rx


def _resolve_symbol_path(
    warehouse_root: str,
    options: tuple[tuple[str, str], ...],
) -> tuple[str, str, str] | None:
    for exchange, sym in options:
        p = wh.eod_parquet_path(warehouse_root, exchange, sym)
        if os.path.isfile(p):
            return exchange, sym, p
    return None


def _read_symbol_series(
    warehouse_root: str,
    exchange: str,
    symbol: str,
    *,
    date_bounds: tuple[str, str] | None = None,
) -> pd.Series | None:
    path = wh.eod_parquet_path(warehouse_root, exchange, symbol)
    df = wh.read_parquet(path)
    if df is None or df.empty or "date" not in df.columns or "adjusted_close" not in df.columns:
        return None
    dates = df["date"].astype(str).str.slice(0, 10)
    vals = pd.to_numeric(df["adjusted_close"], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=float), index=dates, name=symbol)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if date_bounds is not None:
        d_lo, d_hi = date_bounds
        s = s[(s.index >= d_lo) & (s.index <= d_hi)]
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s > 0.0]
    return s if not s.empty else None


def _load_pair_slice(
    warehouse_root: str,
    ex_a: str,
    sym_a: str,
    ex_b: str,
    sym_b: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    sa = _read_symbol_series(warehouse_root, ex_a, sym_a)
    sb = _read_symbol_series(warehouse_root, ex_b, sym_b)
    if sa is None or sb is None:
        return np.zeros((0, 2), dtype=float), []
    joined = pd.concat([sa.rename("a"), sb.rename("b")], axis=1, join="inner").sort_index()
    if start_date is not None:
        joined = joined[joined.index >= start_date]
    if end_date is not None:
        joined = joined[joined.index <= end_date]
    joined = joined.dropna()
    if joined.empty:
        return np.zeros((0, 2), dtype=float), []
    return joined[["a", "b"]].to_numpy(dtype=float), [str(d) for d in joined.index]


def _stem_upper(sym: str, exchange: str = "US") -> str:
    return first_run._stem_upper(sym, exchange)


def _build_pit_universe_panel(
    warehouse_root: str,
    universe_path: str,
    *,
    exchange: str = "US",
    max_universe: int = 1000,
    holdout_bars: int = 252,
    asof: str | None = None,
) -> dict[str, Any]:
    """Load Top-N PIT warehouse panel (retaining delisted trailing NaNs) for
    leave-two-out market returns and deduplicated A.3 `panel_corr`."""
    uni = pd.read_parquet(universe_path)
    uni_slice = uni.iloc[:max_universe]
    symbols = [str(s) for s in uni_slice["symbol"].tolist()]
    date_bounds: dict[str, tuple[str, str]] = {}
    if "first_date" in uni_slice.columns and "last_date" in uni_slice.columns:
        for sym, d_lo, d_hi in zip(
            uni_slice["symbol"], uni_slice["first_date"], uni_slice["last_date"]
        ):
            if sym is not None and not pd.isna(d_lo) and not pd.isna(d_hi):
                date_bounds[_stem_upper(str(sym), exchange)] = (
                    str(d_lo).strip()[:10],
                    str(d_hi).strip()[:10],
                )
    dup_pairs = first_run._load_duplicate_cluster_pairs(
        warehouse_root, exchange, asof=asof
    )
    series_map: dict[str, pd.Series] = {}
    for sym in symbols:
        stem = _stem_upper(sym, exchange)
        base = first_run._parquet_base_stem(stem)
        sb = date_bounds.get(stem)
        s = _read_symbol_series(warehouse_root, exchange, base, date_bounds=sb)
        if s is None and base != sym:
            s = _read_symbol_series(
                warehouse_root, exchange, first_run._parquet_base_stem(sym), date_bounds=sb
            )
        if s is not None:
            series_map[stem] = s

    if not series_map:
        return {
            "dates": [],
            "date_to_idx": {},
            "prices": np.zeros((0, 0), dtype=float),
            "full_rets": np.zeros((0, 0), dtype=float),
            "mkt_sum": np.zeros(0, dtype=float),
            "mkt_cnt": np.zeros(0, dtype=np.int64),
            "symbols": [],
            "sym_to_idx": {},
            "dup_pairs": dup_pairs,
            "holdout_start": 0,
        }

    panel = pd.DataFrame(series_map).sort_index()
    panel = mining._drop_rogue_calendar_dates(panel)
    dates = [str(d) for d in panel.index]
    date_to_idx = {d: idx for idx, d in enumerate(dates)}
    kept = list(panel.columns)
    prices = panel.to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        full_log_p = np.where(prices > 0.0, np.log(prices), np.nan)
    full_rets = np.full(prices.shape, np.nan, dtype=float)
    if prices.shape[0] >= 2:
        full_rets[1:] = np.diff(full_log_p, axis=0)
    fin_mask = np.isfinite(full_rets)
    mkt_sum = np.where(fin_mask, full_rets, 0.0).sum(axis=1)
    mkt_cnt = fin_mask.sum(axis=1).astype(np.int64)

    n_dates = prices.shape[0]
    if holdout_bars > 0 and n_dates > holdout_bars:
        holdout_start = n_dates - int(holdout_bars)
    else:
        holdout_start = n_dates

    return {
        "dates": dates,
        "date_to_idx": date_to_idx,
        "prices": prices,
        "full_rets": full_rets,
        "mkt_sum": mkt_sum,
        "mkt_cnt": mkt_cnt,
        "symbols": kept,
        "sym_to_idx": {s.upper(): idx for idx, s in enumerate(kept)},
        "dup_pairs": dup_pairs,
        "holdout_start": int(holdout_start),
    }


def _leave_two_out_market_returns(
    panel: dict[str, Any],
    sym_a: str,
    sym_b: str,
    *,
    min_active: int = MIN_MARKET_BREADTH,
) -> np.ndarray:
    """PIT leave-two-out equal-weight market return matching
    `sift/web/mining.py::_leave_two_out_market_returns`, NaN if active < 10."""
    mkt_sum = panel["mkt_sum"]
    mkt_cnt = panel["mkt_cnt"]
    full_rets = panel["full_rets"]
    sym_to_idx = panel["sym_to_idx"]
    if mkt_sum.size == 0:
        return np.zeros(0, dtype=float)
    s = mkt_sum.astype(float, copy=True)
    c = mkt_cnt.astype(np.int64, copy=True)
    seen: set[int] = set()
    for sym in (sym_a, sym_b):
        idx = sym_to_idx.get(sym.upper())
        if idx is not None and idx not in seen:
            seen.add(idx)
            col = full_rets[:, idx]
            fin = np.isfinite(col)
            s[fin] -= col[fin]
            c[fin] -= 1
    out = np.full(s.shape[0], np.nan, dtype=float)
    ok = c >= int(min_active)
    out[ok] = s[ok] / c[ok]
    return out


def _align_market_returns(
    panel: dict[str, Any],
    sym_a: str,
    sym_b: str,
    pair_dates: list[str],
    *,
    min_active: int = MIN_MARKET_BREADTH,
) -> np.ndarray:
    rm_all = _leave_two_out_market_returns(panel, sym_a, sym_b, min_active=min_active)
    dmap = panel["date_to_idx"]
    out = np.full(len(pair_dates), np.nan, dtype=float)
    for k, d in enumerate(pair_dates):
        idx = dmap.get(d)
        if idx is not None and idx < rm_all.size:
            out[k] = rm_all[idx]
    return out


def _dedup_panel_corr_for_horizon(
    panel: dict[str, Any],
    required_bars: int,
) -> np.ndarray | None:
    """Compute deduplicated A.3 panel correlation matrix on the trailing
    `required_bars` of the discovery window (strictly excluding holdout)."""
    prices = panel["prices"]
    holdout_start = int(panel["holdout_start"])
    if prices.shape[1] < 2 or holdout_start < required_bars or required_bars < 3:
        return None
    disc_slice = prices[holdout_start - required_bars : holdout_start]
    col_ok = np.all(np.isfinite(disc_slice) & (disc_slice > 0.0), axis=0)
    valid_idxs = np.flatnonzero(col_ok)
    if valid_idxs.size < 2:
        return None
    valid_stems = [panel["symbols"][int(i)] for i in valid_idxs]
    rep_rel = first_run._dedup_panel_indices(valid_stems, panel["dup_pairs"])
    rep_abs = valid_idxs[rep_rel]
    if rep_abs.size < 2:
        rep_abs = valid_idxs
    sub = disc_slice[:, rep_abs]
    rets = np.diff(np.log(sub), axis=0)
    if rets.shape[0] < 2:
        return None
    corr = np.corrcoef(rets, rowvar=False)
    if corr.ndim != 2 or corr.shape[0] < 2 or not np.all(np.isfinite(corr)):
        return None
    return corr


# ---------------------------------------------------------------------------
# S0 synthetic calibration (9 golden fixtures: 4 pairs + 5 lead_lag)
# ---------------------------------------------------------------------------

def run_s0_calibration(out_dir: Path, s2_B: int) -> list[dict[str, Any]]:
    """Run all 9 pre-registered synthetic golden fixtures once per run.

    Uses at least B=200 replicates (matching repo fixture tests) because
    `lead_lag`'s Bronze anti-flood floor requires `p_perm <= 0.01`, which is
    mathematically unattainable when `B < 99` (`1/(B+1) > 0.01`).
    """
    fx_B = max(200, min(int(s2_B), 200))
    led = _fresh_ledger(out_dir / "ledgers" / "s0_calibration.db")
    results: list[dict[str, Any]] = []
    try:
        # 1. F-PAIR
        fx = f_pair(T=T_5Y)
        prices = fx["prices"]
        excess = stats.pairs_strategy_returns(prices)["gross"][60:]
        t = led.register("pairs", "free_5y_top1k", {"fixture": "F-PAIR"}, "vintage-fx")
        res = GauntletRunner(led, seed=fx["seed"]).run_gauntlet(
            t.trial_id,
            fixture_x=prices[:, 0],
            fixture_y=prices[:, 1],
            beta_true=fx["beta_true"],
            half_life_true=fx["half_life_true"],
            excess_returns=excess,
            perm_series=_spread_returns(prices),
            perm_statistic_fn=stats.mean_reversion_stat,
            prices=prices,
            scope_id="free_5y_top1k",
            s2_B=fx_B,
        )
        stages = {s.stage: s.status for s in res["stages"]}
        ok = (
            res["verdict"] == "survivor"
            and all(stages.get(k) == "pass" for k in ("s0", "s1", "s2", "s3", "s4"))
        )
        results.append({
            "fixture": "F-PAIR",
            "family": "pairs",
            "ok": bool(ok),
            "detail": {"verdict": res["verdict"], "survivor_class": res["survivor_class"], "stages": stages},
        })

        # 2. F-REGIME
        fx = f_regime()
        ps, pf = fx["prices_scope"], fx["prices_full"]
        excess = stats.pairs_strategy_returns(ps)["gross"][60:]
        t = led.register("pairs", "free_5y_top1k", {"fixture": "F-REGIME"}, "vintage-fx")
        res = GauntletRunner(led, seed=fx["seed"]).run_gauntlet(
            t.trial_id,
            fixture_x=ps[:, 0],
            fixture_y=ps[:, 1],
            beta_true=fx["beta_true"],
            half_life_true=fx["half_life_true"],
            fixture_spread=fx["spread"][max(0, fx["t_edge"] - T_5Y) : fx["t_edge"]],
            excess_returns=excess,
            perm_series=_spread_returns(ps),
            perm_statistic_fn=stats.mean_reversion_stat,
            prices=ps,
            scope_id="free_5y_top1k",
            s2_B=fx_B,
            full_prices=pf,
            full_spread_returns=_spread_returns(pf),
        )
        s5_status = led.stage(t.trial_id, "s5")["status"]
        ok = (
            res["verdict"] == "survivor"
            and res["survivor_class"] == "on-watch-amber"
            and s5_status == "fail"
        )
        results.append({
            "fixture": "F-REGIME",
            "family": "pairs",
            "ok": bool(ok),
            "detail": {
                "verdict": res["verdict"],
                "survivor_class": res["survivor_class"],
                "s5_status": s5_status,
                "s5_t_net": _sanitize_json(res.get("s5", {}).get("t_net")),
            },
        })

        # 3. F-DELIST (pairs)
        fx = f_delist(T=T_FULL, n=50, delist_frac=0.20, seed=4242)
        mask = s5stats.delist_mask(fx["prices"], fx["delist_idx"])
        vr = s5stats.valid_returns(fx["prices"], fx["delist_idx"], mask)
        mask_ok = True
        for j in range(fx["n"]):
            d = int(fx["delist_idx"][j])
            if d < fx["T"]:
                if mask[d:, j].any() or np.any(np.isfinite(vr[d:, j])):
                    mask_ok = False
                    break
        p_del = fx["prices"].copy()
        di_del = fx["delist_idx"].copy()
        cut = T_FULL // 2
        di_del[1] = cut
        p_del[cut:, 1] = np.nan
        raw_sp = np.diff(np.log(p_del[:, 1])) - np.diff(np.log(p_del[:, 0]))
        t = led.register("pairs", "free_5y_top1k", {"fixture": "F-DELIST"}, "vintage-fx")
        s5 = GauntletRunner(led, seed=1).run_s5(
            t.trial_id,
            full_prices=p_del[:, :2],
            full_spread_returns=raw_sp,
            statistic_fn=stats.mean_reversion_stat,
            delist_idx=di_del[:2],
            s2_B=fx_B,
            seed=1,
        )
        t_used = int(s5.detail["T_window_used"])
        ok = bool(mask_ok and fx["n_delisted"] == 10 and t_used <= cut and math.isfinite(s5.detail["t_net"]))
        results.append({
            "fixture": "F-DELIST",
            "family": "pairs",
            "ok": ok,
            "detail": {
                "n_delisted": int(fx["n_delisted"]),
                "mask_ok": bool(mask_ok),
                "T_window_used": t_used,
                "cut": cut,
            },
        })

        # 4. F-NULL (pairs)
        _ = f_null(T=T_5Y, n=200, seed=99)
        null_led = _fresh_ledger(out_dir / "ledgers" / "s0_f_null.db")
        try:
            for i in range(200):
                null_led.register("null", "free_5y_top1k", {"i": i}, "vintage-fx")
            n_str, v_str = null_led.stratum_stats("free_5y_top1k", family="null")
            d_null = stats.dsr(0.01, T_5Y, n_str, max(v_str, 1.0 / T_5Y), skew=0.0, kurt=3.0)
            rs = f_null_spread_returns()
            p_null = np.column_stack([100.0 + np.cumsum(rs), 100.0 + np.cumsum(rs)])
            t_null = null_led.register("null", "free_5y_top1k", {"fixture": "F-NULL"}, "vintage-fx")
            v_null = GauntletRunner(null_led, seed=123).run_gauntlet(
                t_null.trial_id,
                fixture_x=p_null[:, 0],
                fixture_y=p_null[:, 1],
                beta_true=1.0,
                half_life_true=1.0,
                excess_returns=rs - rs.mean(),
                perm_series=rs,
                perm_statistic_fn=stats.mean_reversion_stat,
                prices=p_null,
                scope_id="free_5y_top1k",
                s2_B=fx_B,
            )
            ok = bool(v_null["verdict"] == "killed" and d_null["dsr"] < cfg.S3_DSR_MIN)
            results.append({
                "fixture": "F-NULL",
                "family": "pairs",
                "ok": ok,
                "detail": {
                    "verdict": v_null["verdict"],
                    "killed_at": v_null.get("killed_at"),
                    "dsr_noise_n200": _sanitize_json(d_null["dsr"]),
                },
            })
        finally:
            null_led.close()

        # 5. F-LEADLAG (forward passes S0-S5 validated-green; reverse killed)
        ll_led = _fresh_ledger(out_dir / "ledgers" / "s0_lead_lag.db")
        try:
            fx = ll.f_leadlag(T=T_FULL, gamma_true=0.30, lag_true=1, phi_b=-0.1, seed=102)
            s0_ll = ll.s0_lead_lag_sanity(
                fx["prices"], market_returns=fx["market_returns"], lag_bars=1, formation=120, gamma_true=0.30
            )
            t_fwd = ll_led.register("lead_lag", "free_5y_top1k", {"fx": "F-LEADLAG-fwd"}, "v-fx")
            res_fwd = GauntletRunner(ll_led, seed=7).run_lead_lag_gauntlet(
                t_fwd.trial_id,
                prices=fx["prices"][-T_5Y:],
                market_returns=fx["market_returns"][-T_5Y:],
                lag_bars=1,
                formation=120,
                open_z=1.5,
                scope_id="free_5y_top1k",
                s2_B=fx_B,
                full_prices=fx["prices"],
                full_market_returns=fx["market_returns"],
                gamma_true=0.30,
            )
            t_rev = ll_led.register("lead_lag", "free_5y_top1k", {"fx": "F-LEADLAG-rev"}, "v-fx")
            res_rev = GauntletRunner(ll_led, seed=7).run_lead_lag_gauntlet(
                t_rev.trial_id,
                prices=fx["prices"][-T_5Y:, [1, 0]],
                market_returns=fx["market_returns"][-T_5Y:],
                lag_bars=1,
                formation=120,
                open_z=1.5,
                scope_id="free_5y_top1k",
                s2_B=fx_B,
            )
            ok = bool(
                s0_ll["passed"]
                and res_fwd["verdict"] == "survivor"
                and res_fwd["survivor_class"] == "validated-green"
                and res_rev["verdict"] == "killed"
                and res_rev["killed_at"] in ("s1", "s2")
            )
            results.append({
                "fixture": "F-LEADLAG",
                "family": "lead_lag",
                "ok": ok,
                "detail": {
                    "s0_passed": bool(s0_ll["passed"]),
                    "fwd_class": res_fwd["survivor_class"],
                    "rev_verdict": res_rev["verdict"],
                    "rev_killed_at": res_rev.get("killed_at"),
                },
            })

            # 6. F-LEADLAG-CONTEMP
            fx = ll.f_leadlag_contemp(T=T_FULL, beta0=0.8, phi_a=0.25, phi_b=0.25, seed=202)
            s0_c = ll.s0_lead_lag_sanity(fx["prices"], lag_bars=1, formation=120, gamma_true=0.0)
            t_c = ll_led.register("lead_lag", "free_5y_top1k", {"fx": "F-LEADLAG-CONTEMP"}, "v-fx")
            res_c = GauntletRunner(ll_led, seed=7).run_lead_lag_gauntlet(
                t_c.trial_id,
                prices=fx["prices"][-T_5Y:],
                lag_bars=1,
                formation=120,
                open_z=1.5,
                scope_id="free_5y_top1k",
                s2_B=fx_B,
            )
            ok = bool(abs(s0_c["gamma_hat"]) <= cfg.LEAD_LAG_S0_GAMMA_TOL and res_c["verdict"] == "killed")
            results.append({
                "fixture": "F-LEADLAG-CONTEMP",
                "family": "lead_lag",
                "ok": ok,
                "detail": {
                    "abs_gamma_hat": _sanitize_json(abs(s0_c["gamma_hat"])),
                    "verdict": res_c["verdict"],
                    "killed_at": res_c.get("killed_at"),
                },
            })

            # 7. F-LEADLAG-REGIME
            fx = ll.f_leadlag_regime(T=T_FULL, split=T_5Y, gamma_active=0.30, lag_true=1, seed=303)
            t_r = ll_led.register("lead_lag", "free_5y_top1k", {"fx": "F-LEADLAG-REGIME"}, "v-fx")
            res_r = GauntletRunner(ll_led, seed=7).run_lead_lag_gauntlet(
                t_r.trial_id,
                prices=fx["prices"][:T_5Y],
                lag_bars=1,
                formation=120,
                open_z=1.5,
                scope_id="free_5y_top1k",
                s2_B=fx_B,
                full_prices=fx["prices"],
            )
            ok = bool(
                res_r["verdict"] == "survivor"
                and res_r["survivor_class"] != "validated-green"
                and "amber" in str(res_r["survivor_class"])
            )
            results.append({
                "fixture": "F-LEADLAG-REGIME",
                "family": "lead_lag",
                "ok": ok,
                "detail": {"verdict": res_r["verdict"], "survivor_class": res_r["survivor_class"]},
            })

            # 8. F-LEADLAG-DELIST
            del_ok = True
            del_detail: dict[str, Any] = {}
            for leg in ("follower", "leader"):
                fx = ll.f_leadlag_delist(T=T_FULL, delist_bar=1500, delist_leg=leg, seed=404)
                t_d = ll_led.register(
                    "lead_lag", "free_5y_top1k", {"fx": f"F-LEADLAG-DELIST-{leg}"}, "v-fx"
                )
                res_d = GauntletRunner(ll_led, seed=7).run_lead_lag_gauntlet(
                    t_d.trial_id,
                    prices=fx["prices"][:T_5Y],
                    lag_bars=1,
                    formation=120,
                    open_z=1.5,
                    scope_id="free_5y_top1k",
                    s2_B=min(fx_B, 100),
                    full_prices=fx["prices"],
                    delist_idx=fx["delist_idx"],
                )
                if "s5" in res_d:
                    leg_ok = (
                        int(res_d["s5"]["T_window_used"]) <= 1500
                        and math.isfinite(float(res_d["s5"]["t_net"]))
                    )
                    del_detail[leg] = {
                        "T_window_used": int(res_d["s5"]["T_window_used"]),
                        "verdict": res_d["verdict"],
                    }
                else:
                    leg_ok = True
                    del_detail[leg] = {"verdict": res_d["verdict"], "killed_at": res_d.get("killed_at")}
                del_ok = del_ok and leg_ok
            results.append({
                "fixture": "F-LEADLAG-DELIST",
                "family": "lead_lag",
                "ok": bool(del_ok),
                "detail": del_detail,
            })

            # 9. F-LEADLAG-NULL
            fx = ll.f_leadlag_null(T=T_5Y, seed=505)
            t_n = ll_led.register("lead_lag", "free_5y_top1k", {"fx": "F-LEADLAG-NULL"}, "v-fx")
            res_n = GauntletRunner(ll_led, seed=105).run_lead_lag_gauntlet(
                t_n.trial_id,
                prices=fx["prices"],
                lag_bars=1,
                formation=120,
                open_z=1.5,
                scope_id="free_5y_top1k",
                s2_B=min(fx_B, 100),
            )
            ok = bool(res_n["verdict"] == "killed" and res_n["survivor_class"] == "none")
            results.append({
                "fixture": "F-LEADLAG-NULL",
                "family": "lead_lag",
                "ok": ok,
                "detail": {"verdict": res_n["verdict"], "killed_at": res_n.get("killed_at")},
            })
        finally:
            ll_led.close()
    finally:
        led.close()

    return results


# ---------------------------------------------------------------------------
# Trial execution helpers (pairs & lead_lag)
# ---------------------------------------------------------------------------

def _stage_map(ledger: Ledger, trial_id: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in ledger.stages(trial_id):
        det = json.loads(row["detail_json"]) if row["detail_json"] else {}
        out[str(row["stage"])] = {
            "status": str(row["status"]),
            "statistic": _sanitize_json(row["statistic"]),
            "threshold": _sanitize_json(row["threshold"]),
            "p_value": _sanitize_json(row["p_value"]),
            "n_stratum": row["n_stratum"],
            "v_stratum": _sanitize_json(row["v_stratum"]),
            "dsr": _sanitize_json(row["dsr"]),
            "q_bh": _sanitize_json(row["q_bh"]),
            "seed": row["seed"],
            "n_eff": _sanitize_json(row["n_eff"]),
            "rho_bar": _sanitize_json(row["rho_bar"]),
            "epoch": row["epoch"],
            "detail": _sanitize_json(det),
        }
    return out


def _derive_tier(
    *,
    verdict: str,
    scope_id: str,
    stages: dict[str, dict[str, Any]],
) -> str:
    if verdict != "survivor":
        return "none"
    s2 = stages.get("s2", {})
    s3 = stages.get("s3", {})
    s4 = stages.get("s4", {})
    s5 = stages.get("s5", {})
    s3_pass = s3.get("status") == "pass"
    if not s3_pass:
        return "bronze"
    s4_det = s4.get("detail") or {}
    s4_bar_met = bool(v42.s4_passed(s4_det, scope_id)) if s4_det else False
    return tier_from_stats(
        dsr=s3.get("dsr"),
        t_net_full=s5.get("statistic") if s5.get("status") in ("pass", "fail") else s4_det.get("t_net"),
        p_perm=s2.get("p_value"),
        s4_pass=s4_bar_met,
        s5_pass=(s5.get("status") == "pass"),
        scope_id=scope_id,
        t_net=s4_det.get("t_net"),
        t_net_robust=s4_det.get("t_net_robust"),
        pbo=s4_det.get("pbo"),
        consistency_silver_ok=s4_det.get("consistency_silver_ok"),
        consistency_platinum_ok=s4_det.get("consistency_platinum_ok"),
    )


def _format_trial_row(
    *,
    candidate: str,
    cohort: str,
    family: str,
    window: str,
    scope_id: str,
    status: str,
    expected_class: str,
    missing_symbols: list[str] | tuple[str, ...] = (),
    data_version_hash: str,
    engine_commit: str,
    seed: int | None = None,
    trial_id: str | None = None,
    verdict: str | None = None,
    survivor_class: str | None = None,
    killed_at: str | None = None,
    stages: dict[str, dict[str, Any]] | None = None,
    s5_verdict: str | None = None,
    tier: str | None = None,
    available_bars: int | None = None,
    required_bars: int | None = None,
    horizon_provenance: dict[str, Any] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    st = stages or {}
    s1 = st.get("s1", {})
    s2 = st.get("s2", {})
    s3 = st.get("s3", {})
    s4 = st.get("s4", {})
    s4_det = s4.get("detail") or {}
    row: dict[str, Any] = {
        "trial_id": trial_id,
        "candidate": candidate,
        "cohort": cohort,
        "family": family,
        "window": window,
        "scope_id": scope_id,
        "status": status,
        "expected_class": expected_class,
        "missing_symbols": list(missing_symbols),
        "s1_t": s1.get("statistic"),
        "s2_p_perm": s2.get("p_value"),
        "s3_dsr": s3.get("dsr"),
        "s3_q_bh": s3.get("q_bh"),
        "s4_net_sr": s4_det.get("sr_ann"),
        "s4_t_net": s4_det.get("t_net"),
        "s4_t_net_robust": s4_det.get("t_net_robust"),
        "s4_mintrl": s4_det.get("min_trl"),
        "s4_pbo": s4_det.get("pbo"),
        "s4_consistency_ok": s4_det.get("consistency_silver_ok"),
        "tier": tier,
        "s5_verdict": s5_verdict,
        "verdict": verdict,
        "survivor_class": survivor_class,
        "killed_at": killed_at,
        "data_version_hash": data_version_hash,
        "engine_commit": engine_commit,
        "seed": seed,
        "available_bars": available_bars,
        "required_bars": required_bars,
        "horizon_provenance": horizon_provenance,
        "stages": st,
    }
    if note:
        row["note"] = note
    return _sanitize_json(row)


def _horizon_provenance(n_disc_bars: int, scope_id: str) -> dict[str, Any]:
    h_years = cfg.horizon_years(scope_id)
    avail = [h for h in (5, 10, 15, 25) if n_disc_bars >= h * cfg.BARS_PER_YEAR]
    if h_years == 25:
        h_status = "full_depth"
    elif h_years is not None and any(h > h_years for h in avail):
        h_status = "deeper_available"
    else:
        h_status = "listing_limited"
    return {
        "horizon_years": h_years,
        "available_horizons": avail,
        "history_status": h_status,
    }


def _execute_pair_trial(
    ledger: Ledger,
    *,
    candidate: str,
    cohort: str,
    sym_a: str,
    sym_b: str,
    prices: np.ndarray,
    dates: list[str],
    scope_id: str,
    expected_class: str,
    vintage: str,
    engine_commit: str,
    s2_B: int,
    holdout_bars: int,
    is_calendar_slice: bool = False,
    window_label: str | None = None,
    panel_corr: np.ndarray | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    is_h = cfg.is_horizon_scope(scope_id)
    required_bars = cfg.scope_T(scope_id) if is_h else max(PAIRS_DEFAULTS["formation"] + 20, 60)
    if not is_calendar_slice and holdout_bars > 0:
        disc_prices = prices[:-holdout_bars] if prices.shape[0] > holdout_bars else prices[:0]
        disc_dates = dates[:-holdout_bars] if len(dates) > holdout_bars else []
    else:
        disc_prices = prices
        disc_dates = dates

    win_str = window_label or (f"{disc_dates[0]}..{disc_dates[-1]}" if disc_dates else "empty")
    if disc_prices.shape[0] < required_bars:
        return _format_trial_row(
            candidate=candidate,
            cohort=cohort,
            family="pairs",
            window=win_str,
            scope_id=scope_id,
            status="insufficient_history",
            expected_class=expected_class,
            data_version_hash=vintage,
            engine_commit=engine_commit,
            available_bars=int(disc_prices.shape[0]),
            required_bars=int(required_bars),
            s5_verdict="n/a",
            note=note,
        )

    formation = PAIRS_DEFAULTS["formation"]
    if is_h:
        max_form = max(formation, max(int(v["formation"]) for v in cfg.s4_variant_grid(scope_id)))
        wb = min(disc_prices.shape[0] - required_bars, max_form)
        s4_pair = disc_prices[-(required_bars + wb) :]
        eval_pair = disc_prices[-required_bars:]
        eval_dates = disc_dates[-required_bars:]
        h_prov = _horizon_provenance(disc_prices.shape[0], scope_id)
        s5_verdict = str(h_prov["history_status"])
    else:
        wb = 0
        s4_pair = disc_prices
        eval_pair = disc_prices
        eval_dates = disc_dates
        h_prov = None
        s5_verdict = "n/a"

    if window_label is None and eval_dates:
        win_str = f"{eval_dates[0]}..{eval_dates[-1]}"

    params = {
        "candidate": candidate,
        "cohort": cohort,
        "pair": [sym_a, sym_b],
        "formation": formation,
        "open_z": PAIRS_DEFAULTS["open_z"],
        "close_z": PAIRS_DEFAULTS["close_z"],
        "step": PAIRS_DEFAULTS["step"],
        "s2_B": int(s2_B),
        "family": "pairs",
        "scope": scope_id,
        "window": win_str,
    }
    if not is_calendar_slice and holdout_bars > 0:
        params["holdout_bars"] = int(holdout_bars)
    trial = ledger.register(
        "pairs", scope_id, params, vintage, provenance="operator_sweep", engine_version=ENGINE_VERSION
    )
    seed = trial_seed(trial.trial_id)
    runner = GauntletRunner(ledger, seed=seed, panel_corr=panel_corr)
    ps = first_run.pair_series(eval_pair, 0, 1, formation)
    _, hl_hat = stats.estimate_ar1(ps["spread"])
    excess_s1 = stats.pairs_strategy_returns(
        eval_pair,
        formation=formation,
        open_z=PAIRS_DEFAULTS["open_z"],
        close_z=PAIRS_DEFAULTS["close_z"],
    )["gross"][formation:]
    res = runner.run_gauntlet(
        trial.trial_id,
        fixture_x=eval_pair[:, 0],
        fixture_y=eval_pair[:, 1],
        beta_true=ps["beta_levels"],
        half_life_true=hl_hat if math.isfinite(hl_hat) else 1e9,
        fixture_spread=ps["spread"],
        excess_returns=excess_s1,
        perm_series=ps["spread_returns"][1:],
        perm_statistic_fn=stats.mean_reversion_stat,
        prices=s4_pair,
        scope_id=scope_id,
        s2_B=int(s2_B),
        formation=formation,
        open_z=PAIRS_DEFAULTS["open_z"],
        close_z=PAIRS_DEFAULTS["close_z"],
        step=PAIRS_DEFAULTS["step"],
        warmup_bars=wb,
        horizon_provenance=h_prov,
    )
    stages = _stage_map(ledger, trial.trial_id)
    tier = _derive_tier(verdict=res["verdict"], scope_id=scope_id, stages=stages)
    return _format_trial_row(
        candidate=candidate,
        cohort=cohort,
        family="pairs",
        window=win_str,
        scope_id=scope_id,
        status="executed",
        expected_class=expected_class,
        data_version_hash=vintage,
        engine_commit=engine_commit,
        seed=seed,
        trial_id=trial.trial_id,
        verdict=res["verdict"],
        survivor_class=res["survivor_class"],
        killed_at=res.get("killed_at"),
        stages=stages,
        s5_verdict=s5_verdict,
        tier=tier,
        available_bars=int(disc_prices.shape[0]),
        required_bars=int(required_bars),
        horizon_provenance=h_prov,
        note=note,
    )


def _execute_lead_lag_trial(
    ledger: Ledger,
    *,
    candidate: str,
    cohort: str,
    sym_a: str,
    sym_b: str,
    prices: np.ndarray,
    dates: list[str],
    market_returns: np.ndarray,
    scope_id: str,
    expected_class: str,
    vintage: str,
    engine_commit: str,
    s2_B: int,
    holdout_bars: int,
    panel_corr: np.ndarray | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    is_h = cfg.is_horizon_scope(scope_id)
    required_bars = cfg.scope_T(scope_id) if is_h else max(LEAD_LAG_DEFAULTS["formation"] + 20, 120)
    if holdout_bars > 0:
        disc_prices = prices[:-holdout_bars] if prices.shape[0] > holdout_bars else prices[:0]
        disc_dates = dates[:-holdout_bars] if len(dates) > holdout_bars else []
        disc_rm = market_returns[:-holdout_bars] if market_returns.size > holdout_bars else market_returns[:0]
    else:
        disc_prices = prices
        disc_dates = dates
        disc_rm = market_returns

    win_str = f"{disc_dates[0]}..{disc_dates[-1]}" if disc_dates else "empty"
    if disc_prices.shape[0] < required_bars:
        return _format_trial_row(
            candidate=candidate,
            cohort=cohort,
            family="lead_lag",
            window=win_str,
            scope_id=scope_id,
            status="insufficient_history",
            expected_class=expected_class,
            data_version_hash=vintage,
            engine_commit=engine_commit,
            available_bars=int(disc_prices.shape[0]),
            required_bars=int(required_bars),
            s5_verdict="n/a",
            note=note,
        )

    formation = LEAD_LAG_DEFAULTS["formation"]
    lag_bars = LEAD_LAG_DEFAULTS["lag_bars"]
    hold_bars = LEAD_LAG_DEFAULTS["hold_bars"]
    if is_h:
        max_form = max(
            formation, max(int(v["formation"]) for v in cfg.s4_variant_grid_lead_lag(lag_bars, scope_id))
        )
        wb = min(disc_prices.shape[0] - required_bars, max_form)
        s4_pair = disc_prices[-(required_bars + wb) :]
        s4_rm = disc_rm[-(required_bars + wb) :]
        eval_dates = disc_dates[-required_bars:]
        h_prov = _horizon_provenance(disc_prices.shape[0], scope_id)
        s5_verdict = str(h_prov["history_status"])
    else:
        wb = 0
        s4_pair = disc_prices
        s4_rm = disc_rm
        eval_dates = disc_dates
        h_prov = None
        s5_verdict = "n/a"

    if eval_dates:
        win_str = f"{eval_dates[0]}..{eval_dates[-1]}"

    params = {
        "candidate": candidate,
        "cohort": cohort,
        "leader": sym_a,
        "follower": sym_b,
        "lag_bars": lag_bars,
        "hold_bars": hold_bars,
        "formation": formation,
        "open_z": LEAD_LAG_DEFAULTS["open_z"],
        "step": LEAD_LAG_DEFAULTS["step"],
        "s2_B": int(s2_B),
        "family": "lead_lag",
        "scope": scope_id,
        "window": win_str,
    }
    if holdout_bars > 0:
        params["holdout_bars"] = int(holdout_bars)
    trial = ledger.register(
        "lead_lag", scope_id, params, vintage, provenance="operator_sweep", engine_version=ENGINE_VERSION
    )
    seed = trial_seed(trial.trial_id)
    runner = GauntletRunner(ledger, seed=seed, panel_corr=panel_corr)
    res = runner.run_lead_lag_gauntlet(
        trial.trial_id,
        prices=s4_pair,
        market_returns=s4_rm,
        lag_bars=lag_bars,
        hold_bars=hold_bars,
        formation=formation,
        open_z=LEAD_LAG_DEFAULTS["open_z"],
        step=LEAD_LAG_DEFAULTS["step"],
        scope_id=scope_id,
        s2_B=int(s2_B),
        warmup_bars=wb,
        horizon_provenance=h_prov,
    )
    stages = _stage_map(ledger, trial.trial_id)
    tier = _derive_tier(verdict=res["verdict"], scope_id=scope_id, stages=stages)
    return _format_trial_row(
        candidate=candidate,
        cohort=cohort,
        family="lead_lag",
        window=win_str,
        scope_id=scope_id,
        status="executed",
        expected_class=expected_class,
        data_version_hash=vintage,
        engine_commit=engine_commit,
        seed=seed,
        trial_id=trial.trial_id,
        verdict=res["verdict"],
        survivor_class=res["survivor_class"],
        killed_at=res.get("killed_at"),
        stages=stages,
        s5_verdict=s5_verdict,
        tier=tier,
        available_bars=int(disc_prices.shape[0]),
        required_bars=int(required_bars),
        horizon_provenance=h_prov,
        note=note,
    )


def _freeze_epoch_if_possible(
    ledger: Ledger,
    scope_id: str,
    family: str,
    panel_corr: np.ndarray | None,
    m_trials: int,
    vintage: str,
) -> dict[str, Any] | None:
    if m_trials <= 0:
        return None
    runner = GauntletRunner(ledger, seed=0, panel_corr=panel_corr)
    if panel_corr is not None and panel_corr.shape[0] >= 2:
        ep = runner.set_admission_epoch(
            scope_id,
            epoch=1,
            panel_corr=panel_corr,
            m_trials=m_trials,
            family=family,
            detail={"vintage": vintage[:16], "m_trials": int(m_trials)},
        )
    else:
        ep = runner.set_admission_epoch(
            scope_id,
            epoch=1,
            n_eff=float(m_trials),
            rho_bar=0.0,
            m_trials=m_trials,
            method="raw_fallback",
            family=family,
            detail={
                "vintage": vintage[:16],
                "m_trials": int(m_trials),
                "reason": "insufficient_spanning_panel_assets",
            },
        )
    return _sanitize_json(ep)


# ---------------------------------------------------------------------------
# Shuffled real-data false-positive controls (validation-harness-spec.md §4)
# ---------------------------------------------------------------------------

def _pick_control_pair(
    warehouse_root: str,
    panel: dict[str, Any],
    holdout_bars: int,
) -> tuple[str, str, np.ndarray, list[str]]:
    required = cfg.scope_T(SHUFFLED_SCOPE)
    candidates: list[tuple[str, str]] = [("XOM", "CVX"), ("KO", "PEP")]
    panel_syms = panel["symbols"]
    if len(panel_syms) >= 2:
        candidates.append((panel_syms[0], panel_syms[1]))
    seen: set[tuple[str, str]] = set()
    for a, b in candidates:
        if (a, b) in seen or a == b:
            continue
        seen.add((a, b))
        prices, dates = _load_pair_slice(warehouse_root, "US", a, "US", b)
        disc_n = prices.shape[0] - holdout_bars if holdout_bars > 0 else prices.shape[0]
        if disc_n >= required:
            return a, b, prices, dates
    raise RuntimeError(
        f"no pair with >= {required} discovery bars found for shuffled controls"
    )


def _run_shuffled_family(
    out_dir: Path,
    *,
    family: str,
    sym_a: str,
    sym_b: str,
    prices: np.ndarray,
    dates: list[str],
    panel: dict[str, Any],
    n_shuffled: int,
    s2_B: int,
    holdout_bars: int,
    vintage: str,
) -> dict[str, Any]:
    required = cfg.scope_T(SHUFFLED_SCOPE)
    disc_prices = prices[:-holdout_bars] if holdout_bars > 0 else prices
    disc_dates = dates[:-holdout_bars] if holdout_bars > 0 else dates

    if family == "pairs":
        max_form = max(
            PAIRS_DEFAULTS["formation"],
            max(int(v["formation"]) for v in cfg.s4_variant_grid(SHUFFLED_SCOPE)),
        )
    else:
        max_form = max(
            LEAD_LAG_DEFAULTS["formation"],
            max(
                int(v["formation"])
                for v in cfg.s4_variant_grid_lead_lag(LEAD_LAG_DEFAULTS["lag_bars"], SHUFFLED_SCOPE)
            ),
        )
    wb = min(disc_prices.shape[0] - required, max_form)
    base_prices = disc_prices[-(required + wb) :]
    base_dates = disc_dates[-(required + wb) :]
    p0_a, p0_b = float(base_prices[0, 0]), float(base_prices[0, 1])

    r_a = np.diff(np.log(base_prices[:, 0]))
    r_b = np.diff(np.log(base_prices[:, 1]))
    if family == "lead_lag":
        rm = _align_market_returns(panel, sym_a, sym_b, base_dates)
        rm_step = rm[1:]
        fin_rm = np.isfinite(rm_step)
        r_a = np.where(fin_rm, r_a - rm_step, r_a)
        r_b = np.where(fin_rm, r_b - rm_step, r_b)
    b_len = stats.block_length(int(r_a.size))

    led = _fresh_ledger(out_dir / "ledgers" / f"shuffled_{family}.db")
    s0_pass = s1_pass = s2_pass = s3_pass = s4_pass = green_count = 0
    zero_rm = np.zeros(base_prices.shape[0], dtype=float)
    try:
        for i in range(int(n_shuffled)):
            tid_key = f"shuffled:{family}:{SHUFFLED_SCOPE}:{sym_a}:{sym_b}:{i}"
            seed = trial_seed(tid_key)
            rng = np.random.Generator(np.random.PCG64(seed))
            ra_s = stats._block_permute(r_a, b_len, rng)
            rb_s = stats._block_permute(r_b, b_len, rng)
            pa_s = np.concatenate([[p0_a], p0_a * np.exp(np.cumsum(ra_s))])
            pb_s = np.concatenate([[p0_b], p0_b * np.exp(np.cumsum(rb_s))])
            shuf_prices = np.column_stack([pa_s, pb_s])

            params = {
                "shuffled_index": int(i),
                "source_pair": [sym_a, sym_b],
                "block_len": int(b_len),
                "family": family,
                "scope": SHUFFLED_SCOPE,
                "s2_B": int(s2_B),
            }
            trial = led.register(
                family,
                SHUFFLED_SCOPE,
                params,
                vintage,
                provenance="operator_sweep",
                engine_version=ENGINE_VERSION,
            )
            # Honest growing stratum N (no frozen epoch in shuffled calibration ledger).
            runner = GauntletRunner(led, seed=seed)
            if family == "pairs":
                eval_pair = shuf_prices[-required:]
                ps = first_run.pair_series(eval_pair, 0, 1, PAIRS_DEFAULTS["formation"])
                _, hl_hat = stats.estimate_ar1(ps["spread"])
                res = runner.run_gauntlet(
                    trial.trial_id,
                    fixture_x=eval_pair[:, 0],
                    fixture_y=eval_pair[:, 1],
                    beta_true=ps["beta_levels"],
                    half_life_true=hl_hat if math.isfinite(hl_hat) else 1e9,
                    fixture_spread=ps["spread"],
                    excess_returns=ps["spread_returns"][1:],
                    perm_series=ps["spread_returns"][1:],
                    perm_statistic_fn=stats.mean_reversion_stat,
                    prices=shuf_prices,
                    scope_id=SHUFFLED_SCOPE,
                    s2_B=int(s2_B),
                    formation=PAIRS_DEFAULTS["formation"],
                    open_z=PAIRS_DEFAULTS["open_z"],
                    close_z=PAIRS_DEFAULTS["close_z"],
                    step=PAIRS_DEFAULTS["step"],
                    warmup_bars=wb,
                )
            else:
                res = runner.run_lead_lag_gauntlet(
                    trial.trial_id,
                    prices=shuf_prices,
                    market_returns=zero_rm,
                    lag_bars=LEAD_LAG_DEFAULTS["lag_bars"],
                    hold_bars=LEAD_LAG_DEFAULTS["hold_bars"],
                    formation=LEAD_LAG_DEFAULTS["formation"],
                    open_z=LEAD_LAG_DEFAULTS["open_z"],
                    step=LEAD_LAG_DEFAULTS["step"],
                    scope_id=SHUFFLED_SCOPE,
                    s2_B=int(s2_B),
                    warmup_bars=wb,
                )

            st_map = {s.stage: s.status for s in res["stages"]}
            if st_map.get("s0") == "pass":
                s0_pass += 1
            if st_map.get("s1") == "pass":
                s1_pass += 1
            if st_map.get("s2") == "pass":
                s2_pass += 1
            if st_map.get("s3") == "pass":
                s3_pass += 1
            if st_map.get("s4") == "pass":
                s4_pass += 1
            if res.get("survivor_class") == "validated-green":
                green_count += 1

            if (i + 1) % 25 == 0 or (i + 1) == int(n_shuffled):
                log(
                    f"shuffled {family}: {i + 1}/{n_shuffled} done "
                    f"(s1={s1_pass}, s2={s2_pass}, s3={s3_pass}, green={green_count})"
                )
    finally:
        led.close()

    m = int(n_shuffled)
    admit_rate = (s3_pass / m) if m > 0 else 0.0
    green_rate = (green_count / m) if m > 0 else 0.0
    admit_ci = wilson_ci(s3_pass, m)
    green_ci = wilson_ci(green_count, m)
    upper_bound = (
        SHUFFLED_Q + 3.0 * math.sqrt(SHUFFLED_Q * (1.0 - SHUFFLED_Q) / m)
        if m > 0
        else 0.0
    )
    return _sanitize_json({
        "family": family,
        "scope_id": SHUFFLED_SCOPE,
        "source_pair": [sym_a, sym_b],
        "block_len": int(b_len),
        "m": m,
        "s0_pass": int(s0_pass),
        "s1_pass": int(s1_pass),
        "s2_pass": int(s2_pass),
        "s3_pass": int(s3_pass),
        "s4_pass": int(s4_pass),
        "validated_green_count": int(green_count),
        "admit_rate": admit_rate,
        "admit_wilson_95_ci": [admit_ci[0], admit_ci[1]],
        "validated_green_rate": green_rate,
        "validated_green_wilson_95_ci": [green_ci[0], green_ci[1]],
        "q": SHUFFLED_Q,
        "upper_bound": upper_bound,
        "within_bound": bool(admit_rate <= upper_bound),
        "validated_green_within_bound": bool(green_rate <= upper_bound),
    })


def run_shuffled_controls(
    out_dir: Path,
    warehouse_root: str,
    panel: dict[str, Any],
    *,
    n_shuffled: int,
    s2_B: int,
    holdout_bars: int,
    vintage: str,
) -> dict[str, dict[str, Any]]:
    sym_a, sym_b, prices, dates = _pick_control_pair(warehouse_root, panel, holdout_bars)
    log(f"shuffled controls using {sym_a}/{sym_b} on {SHUFFLED_SCOPE} (m={n_shuffled}, s2_B={s2_B})")
    out: dict[str, dict[str, Any]] = {}
    for fam in ("pairs", "lead_lag"):
        out[fam] = _run_shuffled_family(
            out_dir,
            family=fam,
            sym_a=sym_a,
            sym_b=sym_b,
            prices=prices,
            dates=dates,
            panel=panel,
            n_shuffled=n_shuffled,
            s2_B=s2_B,
            holdout_bars=holdout_bars,
            vintage=vintage,
        )
    return out


# ---------------------------------------------------------------------------
# Byte-identical reproducibility check (Criterion E)
# ---------------------------------------------------------------------------

def _repro_signature(row: dict[str, Any]) -> str:
    keys = (
        "candidate",
        "scope_id",
        "status",
        "verdict",
        "survivor_class",
        "killed_at",
        "tier",
        "seed",
        "s1_t",
        "s2_p_perm",
        "s3_dsr",
        "s3_q_bh",
        "s4_net_sr",
        "s4_t_net",
        "s4_t_net_robust",
        "s4_mintrl",
        "s4_pbo",
        "s4_consistency_ok",
    )
    payload = {k: row.get(k) for k in keys}
    return json.dumps(_sanitize_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stage_core_sig(row: dict[str, Any], stages: tuple[str, ...]) -> str:
    sub = {}
    for st in stages:
        s = (row.get("stages") or {}).get(st)
        if s is None:
            continue
        sub[st] = {
            "status": s.get("status"),
            "statistic": s.get("statistic"),
            "threshold": s.get("threshold"),
            "p_value": s.get("p_value"),
            "seed": s.get("seed"),
        }
    return json.dumps(_sanitize_json(sub), sort_keys=True, separators=(",", ":"), allow_nan=False)


def run_reproducibility_check(
    warehouse_root: str,
    *,
    panel_corr_5y: np.ndarray | None,
    s2_B: int,
    holdout_bars: int,
    vintage: str,
    engine_commit: str,
    baseline_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-run D2 (horizon_5y_top1k) + 1 control pair (horizon_5y_top1k) twice
    in fresh temp ledgers and assert byte-identical stages, stats, and verdicts."""
    target_scope = "horizon_5y_top1k"
    subset = [
        ("D2", "known_answer", "KO", "PEP", "expected-decay"),
        ("CTRL-XOM-CVX", "common_stock_control", "XOM", "CVX", "control-common-stock"),
    ]
    base_by_key = {
        (r["candidate"], r["scope_id"]): r
        for r in baseline_rows
        if r.get("status") == "executed"
    }
    sigs_a: dict[str, str] = {}
    sigs_b: dict[str, str] = {}
    core_a: dict[str, str] = {}
    mismatches: list[str] = []
    checked: list[str] = []

    with tempfile.TemporaryDirectory(prefix="sift-repro-") as td:
        for run_idx, target_sigs in ((0, sigs_a), (1, sigs_b)):
            led = _fresh_ledger(Path(td) / f"repro_{run_idx}.db")
            try:
                _freeze_epoch_if_possible(
                    led, target_scope, "pairs", panel_corr_5y, m_trials=len(subset), vintage=vintage
                )
                for cand, cohort, sym_a, sym_b, exp_cls in subset:
                    prices, dates = _load_pair_slice(warehouse_root, "US", sym_a, "US", sym_b)
                    if prices.shape[0] == 0:
                        continue
                    row = _execute_pair_trial(
                        led,
                        candidate=cand,
                        cohort=cohort,
                        sym_a=sym_a,
                        sym_b=sym_b,
                        prices=prices,
                        dates=dates,
                        scope_id=target_scope,
                        expected_class=exp_cls,
                        vintage=vintage,
                        engine_commit=engine_commit,
                        s2_B=s2_B,
                        holdout_bars=holdout_bars,
                        panel_corr=panel_corr_5y,
                    )
                    key = f"{cand}:{target_scope}"
                    target_sigs[key] = _repro_signature(row)
                    if run_idx == 0:
                        core_a[key] = _stage_core_sig(row, ("s0", "s1", "s2", "s4"))
                        checked.append(key)
            finally:
                led.close()

    for key in checked:
        if sigs_a.get(key) != sigs_b.get(key):
            mismatches.append(f"rerun_mismatch:{key}")
        cand, sc = key.split(":", 1)
        if (cand, sc) in base_by_key:
            base_core = _stage_core_sig(base_by_key[(cand, sc)], ("s0", "s1", "s2", "s4"))
            if core_a.get(key) != base_core:
                mismatches.append(f"baseline_stage_mismatch:{key}")

    return {
        "ok": bool(len(checked) > 0 and len(mismatches) == 0),
        "checked": checked,
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# Main suite runner
# ---------------------------------------------------------------------------

def run_suite(
    warehouse_root: str,
    universe_path: str,
    out_dir: str,
    *,
    n_shuffled: int = 200,
    s2_B: int = cfg.S2_B,
    holdout_bars: int = 252,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    run_id = f"val-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    vintage = wh.read_vintage(warehouse_root) or wh.warehouse_vintage_hash(warehouse_root)
    asof = read_universe_asof(warehouse_root, universe_path)
    engine_commit = git_engine_commit()
    log(f"run_id={run_id} vintage={vintage[:16]}... asof={asof} commit={engine_commit[:12]}")

    # 1. S0 calibration (all 9 golden fixtures)
    log("running S0 synthetic calibration (9 golden fixtures)...")
    s0_cal = run_s0_calibration(out_path, s2_B=s2_B)
    n_s0_ok = sum(1 for r in s0_cal if r["ok"])
    log(f"S0 calibration: {n_s0_ok}/{len(s0_cal)} passed")

    # 2. Load PIT Top-1000 panel for leave-two-out market returns + A.3 panel_corr
    log("loading PIT universe panel...")
    panel = _build_pit_universe_panel(
        warehouse_root,
        universe_path,
        exchange="US",
        max_universe=1000,
        holdout_bars=holdout_bars,
        asof=asof,
    )
    log(f"panel loaded: {panel['prices'].shape[0]} dates x {panel['prices'].shape[1]} symbols (holdout_start={panel['holdout_start']})")

    panel_corrs: dict[str, np.ndarray | None] = {}
    for scope_id in cfg.HORIZON_SCOPES:
        panel_corrs[scope_id] = _dedup_panel_corr_for_horizon(panel, cfg.scope_T(scope_id))

    trials: list[dict[str, Any]] = []
    admission_epochs: dict[str, Any] = {"known_answer": {}, "control_panel": {}}

    # 3. Literature catalog (cohort="known_answer")
    log("running literature catalog (cohort=known_answer)...")
    ka_led = _fresh_ledger(out_path / "ledgers" / "known_answer.db")
    ka_sub_led = _fresh_ledger(out_path / "ledgers" / "known_answer_subwindows.db")
    try:
        # Resolve optional catalog entries first so we know m_trials per (family, scope_id).
        present_optional: list[dict[str, Any]] = []
        unavailable_rows: list[dict[str, Any]] = []
        for entry in CATALOG_OPTIONAL_ENTRIES:
            if entry.get("intraday_only"):
                unavailable_rows.append(
                    _format_trial_row(
                        candidate=entry["candidate"],
                        cohort="known_answer",
                        family=entry["family"],
                        window="catalog_check",
                        scope_id="unavailable",
                        status="unavailable_in_common_stock_vintage",
                        expected_class=entry["expected_class"],
                        missing_symbols=list(entry["missing_labels"]),
                        data_version_hash=vintage,
                        engine_commit=engine_commit,
                        s5_verdict="n/a",
                        note=entry["note"],
                    )
                )
                continue
            leg_a = _resolve_symbol_path(warehouse_root, entry["leg_a_options"])
            leg_b = _resolve_symbol_path(warehouse_root, entry["leg_b_options"])
            if leg_a is None or leg_b is None:
                missing: list[str] = []
                if leg_a is None:
                    missing.append(entry["missing_labels"][0])
                if leg_b is None:
                    missing.append(entry["missing_labels"][1])
                unavailable_rows.append(
                    _format_trial_row(
                        candidate=entry["candidate"],
                        cohort="known_answer",
                        family=entry["family"],
                        window="catalog_check",
                        scope_id="unavailable",
                        status="unavailable_in_common_stock_vintage",
                        expected_class=entry["expected_class"],
                        missing_symbols=missing,
                        data_version_hash=vintage,
                        engine_commit=engine_commit,
                        s5_verdict="n/a",
                        note=entry["note"],
                    )
                )
            else:
                present_optional.append({**entry, "leg_a": leg_a, "leg_b": leg_b})

        ka_m_pairs = 1 + sum(1 for e in present_optional if e["family"] == "pairs")
        ka_m_ll = sum(1 for e in present_optional if e["family"] == "lead_lag")
        for scope_id in cfg.HORIZON_SCOPES:
            ep_p = _freeze_epoch_if_possible(
                ka_led, scope_id, "pairs", panel_corrs[scope_id], ka_m_pairs, vintage
            )
            if ep_p is not None:
                admission_epochs["known_answer"][f"pairs:{scope_id}"] = ep_p
            if ka_m_ll > 0:
                ep_l = _freeze_epoch_if_possible(
                    ka_led, scope_id, "lead_lag", panel_corrs[scope_id], ka_m_ll, vintage
                )
                if ep_l is not None:
                    admission_epochs["known_answer"][f"lead_lag:{scope_id}"] = ep_l

        # D2 (KO <-> PEP) across all 4 v4.4 horizons
        d2_prices, d2_dates = _load_pair_slice(warehouse_root, "US", "KO", "US", "PEP")
        for scope_id in cfg.HORIZON_SCOPES:
            trials.append(
                _execute_pair_trial(
                    ka_led,
                    candidate="D2",
                    cohort="known_answer",
                    sym_a="KO",
                    sym_b="PEP",
                    prices=d2_prices,
                    dates=d2_dates,
                    scope_id=scope_id,
                    expected_class="expected-decay",
                    vintage=vintage,
                    engine_commit=engine_commit,
                    s2_B=s2_B,
                    holdout_bars=holdout_bars,
                    panel_corr=panel_corrs[scope_id],
                )
            )

        # D2 explicit calendar sub-windows (isolated ledger so canonical horizon M stays clean)
        for sw in D2_SUBWINDOWS:
            sw_prices, sw_dates = _load_pair_slice(
                warehouse_root,
                "US",
                "KO",
                "US",
                "PEP",
                start_date=sw["start_date"],
                end_date=sw["end_date"],
            )
            n_sw = sw_prices.shape[0]
            if n_sw >= cfg.scope_T("horizon_10y_top1k"):
                sw_scope = "horizon_10y_top1k"
                sw_pcorr = panel_corrs["horizon_10y_top1k"]
            elif n_sw >= cfg.scope_T("horizon_5y_top1k"):
                sw_scope = "horizon_5y_top1k"
                sw_pcorr = panel_corrs["horizon_5y_top1k"]
            else:
                sw_scope = SUBWINDOW_DIAGNOSTIC_SCOPE
                sw_pcorr = None
            sw_window = f"{sw['start_date']}..{sw['end_date']}"
            trials.append(
                _execute_pair_trial(
                    ka_sub_led,
                    candidate=sw["candidate"],
                    cohort="known_answer",
                    sym_a="KO",
                    sym_b="PEP",
                    prices=sw_prices,
                    dates=sw_dates,
                    scope_id=sw_scope,
                    expected_class="expected-decay",
                    vintage=vintage,
                    engine_commit=engine_commit,
                    s2_B=s2_B,
                    holdout_bars=0,
                    is_calendar_slice=True,
                    window_label=sw_window,
                    panel_corr=sw_pcorr,
                    note=f"explicit calendar sub-window ({sw['label']}, bars={n_sw})",
                )
            )

        # Optional catalog entries (execute automatically if parquets exist!)
        for entry in present_optional:
            ex_a, sym_a, _ = entry["leg_a"]
            ex_b, sym_b, _ = entry["leg_b"]
            ep_prices, ep_dates = _load_pair_slice(warehouse_root, ex_a, sym_a, ex_b, sym_b)
            for scope_id in cfg.HORIZON_SCOPES:
                if entry["family"] == "pairs":
                    trials.append(
                        _execute_pair_trial(
                            ka_led,
                            candidate=entry["candidate"],
                            cohort="known_answer",
                            sym_a=sym_a,
                            sym_b=sym_b,
                            prices=ep_prices,
                            dates=ep_dates,
                            scope_id=scope_id,
                            expected_class=entry["expected_class"],
                            vintage=vintage,
                            engine_commit=engine_commit,
                            s2_B=s2_B,
                            holdout_bars=holdout_bars,
                            panel_corr=panel_corrs[scope_id],
                            note=entry["note"],
                        )
                    )
                else:
                    rm_aligned = _align_market_returns(panel, sym_a, sym_b, ep_dates)
                    trials.append(
                        _execute_lead_lag_trial(
                            ka_led,
                            candidate=entry["candidate"],
                            cohort="known_answer",
                            sym_a=sym_a,
                            sym_b=sym_b,
                            prices=ep_prices,
                            dates=ep_dates,
                            market_returns=rm_aligned,
                            scope_id=scope_id,
                            expected_class=entry["expected_class"],
                            vintage=vintage,
                            engine_commit=engine_commit,
                            s2_B=s2_B,
                            holdout_bars=holdout_bars,
                            panel_corr=panel_corrs[scope_id],
                            note=entry["note"],
                        )
                    )

        trials.extend(unavailable_rows)
    finally:
        ka_sub_led.close()
        ka_led.close()

    # 4. US Common-Stock Economic-Linkage Control Panel (cohort="common_stock_control")
    log("running US common-stock control panel (12 candidates x 4 horizons)...")
    ctrl_led = _fresh_ledger(out_path / "ledgers" / "control_panel.db")
    try:
        for scope_id in cfg.HORIZON_SCOPES:
            ep_p = _freeze_epoch_if_possible(
                ctrl_led, scope_id, "pairs", panel_corrs[scope_id], len(CONTROL_PANEL_PAIRS), vintage
            )
            if ep_p is not None:
                admission_epochs["control_panel"][f"pairs:{scope_id}"] = ep_p
            ep_l = _freeze_epoch_if_possible(
                ctrl_led, scope_id, "lead_lag", panel_corrs[scope_id], len(CONTROL_PANEL_LEAD_LAG), vintage
            )
            if ep_l is not None:
                admission_epochs["control_panel"][f"lead_lag:{scope_id}"] = ep_l

        for sym_a, sym_b in CONTROL_PANEL_PAIRS:
            cand = f"CTRL-{sym_a}-{sym_b}"
            p_prices, p_dates = _load_pair_slice(warehouse_root, "US", sym_a, "US", sym_b)
            if p_prices.shape[0] == 0:
                missing = [
                    s
                    for s in (sym_a, sym_b)
                    if not os.path.isfile(wh.eod_parquet_path(warehouse_root, "US", s))
                ]
                for scope_id in cfg.HORIZON_SCOPES:
                    trials.append(
                        _format_trial_row(
                            candidate=cand,
                            cohort="common_stock_control",
                            family="pairs",
                            window="missing",
                            scope_id=scope_id,
                            status="unavailable_in_common_stock_vintage",
                            expected_class="control-common-stock",
                            missing_symbols=missing,
                            data_version_hash=vintage,
                            engine_commit=engine_commit,
                            s5_verdict="n/a",
                        )
                    )
                continue
            for scope_id in cfg.HORIZON_SCOPES:
                trials.append(
                    _execute_pair_trial(
                        ctrl_led,
                        candidate=cand,
                        cohort="common_stock_control",
                        sym_a=sym_a,
                        sym_b=sym_b,
                        prices=p_prices,
                        dates=p_dates,
                        scope_id=scope_id,
                        expected_class="control-common-stock",
                        vintage=vintage,
                        engine_commit=engine_commit,
                        s2_B=s2_B,
                        holdout_bars=holdout_bars,
                        panel_corr=panel_corrs[scope_id],
                    )
                )

        for sym_a, sym_b in CONTROL_PANEL_LEAD_LAG:
            cand = f"CTRL-LL-{sym_a}-{sym_b}"
            p_prices, p_dates = _load_pair_slice(warehouse_root, "US", sym_a, "US", sym_b)
            if p_prices.shape[0] == 0:
                missing = [
                    s
                    for s in (sym_a, sym_b)
                    if not os.path.isfile(wh.eod_parquet_path(warehouse_root, "US", s))
                ]
                for scope_id in cfg.HORIZON_SCOPES:
                    trials.append(
                        _format_trial_row(
                            candidate=cand,
                            cohort="common_stock_control",
                            family="lead_lag",
                            window="missing",
                            scope_id=scope_id,
                            status="unavailable_in_common_stock_vintage",
                            expected_class="control-common-stock",
                            missing_symbols=missing,
                            data_version_hash=vintage,
                            engine_commit=engine_commit,
                            s5_verdict="n/a",
                        )
                    )
                continue
            rm_aligned = _align_market_returns(panel, sym_a, sym_b, p_dates)
            for scope_id in cfg.HORIZON_SCOPES:
                trials.append(
                    _execute_lead_lag_trial(
                        ctrl_led,
                        candidate=cand,
                        cohort="common_stock_control",
                        sym_a=sym_a,
                        sym_b=sym_b,
                        prices=p_prices,
                        dates=p_dates,
                        market_returns=rm_aligned,
                        scope_id=scope_id,
                        expected_class="control-common-stock",
                        vintage=vintage,
                        engine_commit=engine_commit,
                        s2_B=s2_B,
                        holdout_bars=holdout_bars,
                        panel_corr=panel_corrs[scope_id],
                    )
                )
    finally:
        ctrl_led.close()

    # 5. Shuffled real-data false-positive controls
    shuffled_controls = run_shuffled_controls(
        out_path,
        warehouse_root,
        panel,
        n_shuffled=n_shuffled,
        s2_B=s2_B,
        holdout_bars=holdout_bars,
        vintage=vintage,
    )

    # 6. Byte-identical reproducibility check (Criterion E)
    log("running byte-identical reproducibility check...")
    repro = run_reproducibility_check(
        warehouse_root,
        panel_corr_5y=panel_corrs.get("horizon_5y_top1k"),
        s2_B=s2_B,
        holdout_bars=holdout_bars,
        vintage=vintage,
        engine_commit=engine_commit,
        baseline_rows=trials,
    )
    log(f"reproducibility check: ok={repro['ok']} checked={repro['checked']}")

    # 7. Acceptance criteria summary
    pos_rows = [r for r in trials if r["cohort"] == "known_answer" and r["candidate"] in ("C1", "C2", "C3")]
    pos_unavailable = all(r["status"] == "unavailable_in_common_stock_vintage" for r in pos_rows)
    confirmed_survivors = [
        r for r in pos_rows
        if r["expected_class"] == "confirmed-in-window"
        and r["status"] == "executed"
        and r.get("survivor_class") == "validated-green"
    ]
    if pos_unavailable:
        crit_a: Any = "na_etf_absent_in_common_stock_vintage"
    else:
        crit_a = {
            "ok": len(confirmed_survivors) >= 1,
            "confirmed_survivors": [
                {"candidate": r["candidate"], "scope_id": r["scope_id"]}
                for r in confirmed_survivors
            ],
        }

    d2_25y = next(
        (r for r in trials if r["candidate"] == "D2" and r["scope_id"] == "horizon_25y_top1k"),
        None,
    )
    d2_passed_25y = (
        d2_25y is not None
        and d2_25y.get("status") == "executed"
        and d2_25y.get("survivor_class") == "validated-green"
    )
    crit_b = {
        "ok": (d2_25y is not None) and (not d2_passed_25y),
        "d2_25y_status": d2_25y.get("status") if d2_25y else None,
        "d2_25y_verdict": d2_25y.get("verdict") if d2_25y else None,
        "d2_25y_survivor_class": d2_25y.get("survivor_class") if d2_25y else None,
        "note": "Criterion B passes iff D2 does NOT pass full-depth horizon_25y_top1k validated-green.",
    }

    crit_c = {
        "ok": all(bool(v["within_bound"]) for v in shuffled_controls.values()),
        "q": SHUFFLED_Q,
        "families": {
            fam: {
                "m": v["m"],
                "s3_pass": v["s3_pass"],
                "admit_rate": v["admit_rate"],
                "validated_green_count": v["validated_green_count"],
                "upper_bound": v["upper_bound"],
                "within_bound": v["within_bound"],
            }
            for fam, v in shuffled_controls.items()
        },
    }

    c1_rows = [r for r in trials if r["candidate"] == "C1"]
    c4_rows = [r for r in trials if r["candidate"] == "C4"]
    crit_d = {
        "C1_status": sorted({str(r["status"]) for r in c1_rows}) or ["missing"],
        "C4_status": sorted({str(r["status"]) for r in c4_rows}) or ["missing"],
        "note": "C1 requires commodity/sector ETFs (not common-stock WTI.US); C4 requires intraday futures bars.",
    }

    crit_e = {
        "ok": bool(repro["ok"]),
        "checked_count": len(repro["checked"]),
        "mismatches": repro["mismatches"],
    }

    acceptance_criteria = {
        "A_confirmed_in_window": crit_a,
        "B_decay_honesty": crit_b,
        "C_shuffled_controls": crit_c,
        "D_regime_and_frequency_mismatch": crit_d,
        "E_reproducibility": crit_e,
    }

    report = _sanitize_json({
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "wall_clock_s": time.perf_counter() - t0,
        "engine_commit": engine_commit,
        "data": {
            "vendor": "eodhd",
            "asof": asof,
            "data_version_hash": vintage,
            "warehouse_symbols_in_panel": len(panel["symbols"]),
            "holdout_bars": int(holdout_bars),
            "s2_B": int(s2_B),
            "n_shuffled": int(n_shuffled),
        },
        "rng": {
            "algo": "PCG64",
            "seed_policy": "(int.from_bytes(sha256(trial_id)[:8], 'little') ^ 0x5EED) & 0x7FFFFFFFFFFFFFFF",
        },
        "s0_calibration": s0_cal,
        "admission_epochs": admission_epochs,
        "trials": trials,
        "controls": {"shuffled_real": shuffled_controls},
        "reproducibility": repro,
        "acceptance_criteria": acceptance_criteria,
    })

    json_path = out_path / "validation_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=False, allow_nan=False)
        f.write("\n")

    csv_path = out_path / "validation_report.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in trials:
            out_row: dict[str, Any] = {}
            for col in CSV_COLUMNS:
                val = row.get(col)
                if col == "missing_symbols":
                    out_row[col] = ",".join(val) if isinstance(val, list) else (val or "")
                elif val is None:
                    out_row[col] = ""
                else:
                    out_row[col] = val
            writer.writerow(out_row)

    log(f"wrote {json_path} and {csv_path} ({len(trials)} trial rows, {report['wall_clock_s']:.1f}s)")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SIFT real-data validation suite harness (Track 2A)")
    ap.add_argument("--warehouse", required=True, help="Path to warehouse root (e.g. data/warehouse)")
    ap.add_argument("--universe", required=True, help="Path to PIT universe parquet")
    ap.add_argument("--out-dir", default="trials/validation", help="Output directory for reports and isolated ledgers")
    ap.add_argument("--n-shuffled", type=int, default=200, help="Number of block-shuffled real-data seeds per family")
    ap.add_argument("--s2-B", type=int, default=cfg.S2_B, help="Permutation replicates for S2")
    ap.add_argument("--holdout-bars", type=int, default=252, help="Trailing bars frozen out of discovery")
    args = ap.parse_args(argv)
    run_suite(
        args.warehouse,
        args.universe,
        args.out_dir,
        n_shuffled=args.n_shuffled,
        s2_B=args.s2_B,
        holdout_bars=args.holdout_bars,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Phase-Randomized Real-Data Null Calibration (Cards + S6 Decks).

Preserves each real equity's power spectrum / autocorrelation / marginal
volatility (via FFT phase randomization, plus a block-shuffle sanity check
preserving exact fat tails) while destroying cross-stock alignment.

Experiment A — Card-level null false-pass rate with honest growing stratum N.
Experiment B — S6 Deck gauntlet null false-pass rate directly testing
`sift-research/docs/null-calibration-plan-tau-3.0.md` (including observation-only
`tau_override=3.0` on 5Y alongside pre-registered 5Y and 25Y hurdles).

Writes an aggregate-only `null_calibration_report.json` (zero tickers, zero bars).

Usage:
    python3 scripts/run_null_calibration.py \
        --warehouse data/warehouse \
        --universe data/warehouse/universe/top1000_pit_2026-11-25.parquet \
        --out-dir trials/calibration
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data import universe as pit_universe  # noqa: E402
from data import warehouse as wh  # noqa: E402
from sift.decks import service as deck_service  # noqa: E402
from sift.engine import first_run  # noqa: E402
from sift.gauntlet import config as cfg  # noqa: E402
from sift.gauntlet import s5 as s5stats  # noqa: E402
from sift.gauntlet import s6 as s6stats  # noqa: E402
from sift.gauntlet import stats  # noqa: E402
from sift.gauntlet.runner import GauntletRunner  # noqa: E402
from sift.registry import Ledger  # noqa: E402
from sift.web import mining  # noqa: E402
from sift.web.telemetry import wilson_ci  # noqa: E402

ENGINE_VERSION = "v4.5-null-calibration"
GOVERNANCE_NOTE = (
    "Observation only — pre-registered v4.4 thresholds unchanged per docs/GOVERNANCE.md §4."
)
DEFAULT_PRIORS = (0.001, 0.005, 0.01, 0.05)
DEFAULT_POWERS = (0.50, 0.80)


def _log(msg: str) -> None:
    print(f"[null_calib {datetime.now(timezone.utc).strftime('%H:%M:%S')}Z] {msg}", flush=True)


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024.0 / 1e9


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Importable, unit-testable null-generation & FDR helpers
# ---------------------------------------------------------------------------

def phase_randomize_returns(
    returns_1d: np.ndarray,
    rng: np.random.Generator,
    *,
    zero_mean: bool = False,
    unpin_dc: bool = False,
) -> np.ndarray:
    """FFT phase randomization preserving exact power spectrum (autocorrelation
    and marginal variance) while destroying cross-series alignment.

    When ``zero_mean=True``:
    * ``unpin_dc=False`` (default): sets ``spec_rand[0] = 0.0`` (exact finite-sample
      zero mean).
    * ``unpin_dc=True`` (v4.5 §6 ECON-02): draws the Whittle population-zero-mean
      DC component ``F_0 ~ N(0, P_low)`` from the lowest interior frequencies so
      full-window sums are not deterministically bridge-pinned to 0.0 across
      CSCV IS/OOS splits.
    """
    r = np.asarray(returns_1d, dtype=float)
    if r.ndim != 1:
        raise ValueError("returns_1d must be 1-dimensional")
    n = r.size
    if n < 3:
        return (r - float(np.mean(r))) if zero_mean else r.copy()
    if not np.all(np.isfinite(r)):
        raise ValueError("returns_1d contains non-finite values")
    spec = np.fft.rfft(r)
    spec_rand = spec.copy()
    n_interior = (n - 1) // 2
    if zero_mean:
        if unpin_dc and n_interior > 0:
            m_low = min(5, n_interior)
            p_low = float(np.mean(np.abs(spec[1 : 1 + m_low]) ** 2))
            spec_rand[0] = float(rng.normal(0.0, math.sqrt(max(p_low, 0.0))))
        else:
            spec_rand[0] = 0.0
    if n_interior > 0:
        angles = rng.uniform(0.0, 2.0 * np.pi, size=n_interior)
        spec_rand[1 : 1 + n_interior] *= np.exp(1j * angles)
    if n % 2 == 0:
        # Keep Nyquist bin purely real with random sign (preserves power spectrum).
        sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        spec_rand[-1] = spec[-1].real * sign
    out = np.fft.irfft(spec_rand, n=n)
    return np.asarray(out, dtype=float)


def block_shuffle_returns(
    returns_1d: np.ndarray,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Non-overlapping block shuffle preserving short-run autocorrelation and
    exact marginal distribution (fat tails unchanged)."""
    r = np.asarray(returns_1d, dtype=float)
    if r.ndim != 1:
        raise ValueError("returns_1d must be 1-dimensional")
    n = r.size
    if n < 2:
        return r.copy()
    b = max(1, min(int(block_len), n))
    n_blocks = math.ceil(n / b)
    blocks = [r[i * b : min((i + 1) * b, n)] for i in range(n_blocks)]
    order = rng.permutation(n_blocks)
    return np.concatenate([blocks[int(idx)] for idx in order])


def fdr_band(
    p_null: float,
    *,
    priors: tuple[float, ...] = DEFAULT_PRIORS,
    powers: tuple[float, ...] = DEFAULT_POWERS,
) -> list[dict[str, float]]:
    """Compute FDR = (1-pi)*p_null / ((1-pi)*p_null + pi*power) table."""
    p = max(0.0, float(p_null))
    rows: list[dict[str, float]] = []
    for pi in priors:
        pi_f = float(pi)
        for pw in powers:
            pw_f = float(pw)
            num = (1.0 - pi_f) * p
            den = num + pi_f * pw_f
            fdr = (num / den) if den > 0.0 else 0.0
            rows.append({
                "prior": pi_f,
                "power": pw_f,
                "fdr": round(float(fdr), 6),
            })
    return rows


def null_panel_to_prices(null_rets: np.ndarray, p0: float = 100.0) -> np.ndarray:
    """Reconstruct strictly positive price series ``p0 * exp(cumsum(r))``."""
    r = np.asarray(null_rets, dtype=float)
    if r.ndim not in (1, 2):
        raise ValueError("null_rets must be 1D or 2D")
    return float(p0) * np.exp(np.cumsum(r, axis=0))


# ---------------------------------------------------------------------------
# Warehouse pool loading & sampling
# ---------------------------------------------------------------------------

def _load_real_return_pool(
    warehouse_root: str,
    universe_path: str,
    *,
    target_bars: int = 6300,
) -> tuple[list[np.ndarray], np.ndarray, list[str], dict[str, Any]]:
    is_research_wh, _ = pit_universe.vintage_is_research(warehouse_root)
    if is_research_wh:
        raise SystemExit("refusing to run on retired research-grade/yfinance warehouse vintage")
    uni = pd.read_parquet(universe_path)
    symbols = [str(s) for s in uni["symbol"].tolist()]
    uni_asof: str | None = None
    if "asof" in uni.columns and not uni["asof"].dropna().empty:
        uni_asof = str(uni["asof"].dropna().iloc[0]).strip()[:10]
    else:
        m_asof = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(universe_path))
        if m_asof:
            uni_asof = m_asof.group(1)

    date_bounds: dict[str, tuple[str, str]] = {}
    if "first_date" in uni.columns and "last_date" in uni.columns:
        for sym, d_lo, d_hi in zip(uni["symbol"], uni["first_date"], uni["last_date"]):
            if sym is not None and not pd.isna(d_lo) and not pd.isna(d_hi):
                date_bounds[first_run._stem_upper(str(sym), "US")] = (
                    str(d_lo).strip()[:10],
                    str(d_hi).strip()[:10],
                )

    prices, kept, delist_idx = mining._load_delist_preserving_panel(
        warehouse_root,
        symbols,
        exchange="US",
        asof=uni_asof,
        date_bounds=date_bounds,
    )
    if prices.shape[1] < 2 or prices.shape[0] < 20:
        raise SystemExit("need at least 2 symbols with valid warehouse bars")

    t_len, n_sym = prices.shape
    full_25y: list[np.ndarray] = []
    all_active: list[np.ndarray] = []
    max_len = 0
    for j in range(n_sym):
        d = np.array([min(int(delist_idx[j]), t_len)], dtype=int)
        m = s5stats.delist_mask(prices[:, j : j + 1], d) & (prices[:, j : j + 1] > 0.0)
        ws, we = s5stats.common_valid_window(m, require_active_end=True)
        seg_len = max(we - ws, 0)
        if seg_len < 10:
            continue
        col = prices[ws:we, j]
        r = np.diff(np.log(col))
        if not np.all(np.isfinite(r)):
            continue
        all_active.append(r)
        max_len = max(max_len, int(r.size))
        if r.size >= target_bars:
            full_25y.append(r[-target_bars:])

    synthetic_tiled = False
    if len(full_25y) >= 2:
        pool = full_25y
    elif len(all_active) >= 2:
        # Tiny synthetic warehouse fallback: keep longest full-length active stocks.
        pool = [r for r in all_active if r.size >= max(10, int(0.95 * max_len))]
        if len(pool) < 2:
            pool = sorted(all_active, key=lambda x: x.size, reverse=True)[: max(2, len(all_active))]
        synthetic_tiled = any(r.size < target_bars for r in pool)
    else:
        raise SystemExit("insufficient active stock series for null calibration")

    # Equal-weight market return proxy over aligned tail of the pool
    min_pool_len = min(int(r.size) for r in pool)
    mkt_mat = np.column_stack([r[-min_pool_len:] for r in pool])
    mkt_proxy = np.mean(mkt_mat, axis=1)

    meta = {
        "data_vintage": wh.read_vintage(warehouse_root) or "no-vintage",
        "asof": uni_asof,
        "n_pool_stocks": len(pool),
        "pool_min_bars": min_pool_len,
        "synthetic_tiled_fallback": synthetic_tiled,
    }
    return pool, mkt_proxy, symbols, meta


def _draw_null_returns(
    base: np.ndarray,
    length: int,
    rng: np.random.Generator,
    *,
    method: str = "phase_randomized",
    zero_mean: bool = False,
    unpin_dc: bool = False,
) -> np.ndarray:
    src = base[-length:] if base.size >= length else np.resize(base, length)
    if method == "block_shuffle":
        if zero_mean:
            src = src - float(np.mean(src))
        return block_shuffle_returns(src, stats.block_length(length), rng)
    return phase_randomize_returns(src, rng, zero_mean=zero_mean, unpin_dc=unpin_dc)


def _cleanup_db(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()


# ---------------------------------------------------------------------------
# Experiment A: Card-level null false-pass rate
# ---------------------------------------------------------------------------

def _run_card_null_config(
    out_dir: Path,
    *,
    name: str,
    family: str,
    scope_id: str,
    method: str,
    pool: list[np.ndarray],
    mkt_proxy: np.ndarray,
    B: int,
    s2_B: int,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    req_bars = cfg.scope_T(scope_id)
    max_form = (
        max(60, max(int(v["formation"]) for v in cfg.s4_variant_grid(scope_id)))
        if family == "pairs"
        else max(120, max(int(v["formation"]) for v in cfg.s4_variant_grid_lead_lag(1, scope_id)))
    )
    n_rets = req_bars + max_form - 1

    db_path = out_dir / f"calib_{name}.db"
    _cleanup_db(db_path)
    ledger = Ledger(db_path)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_pool = len(pool)

    s0_pass = s1_pass = s2_pass = s4_ok = s3_pass = 0
    bronze_kills = 0
    validated_green = 0
    try:
        for b in range(int(B)):
            ia = int(rng.integers(0, n_pool))
            ib_raw = int(rng.integers(0, n_pool - 1))
            ib = ib_raw if ib_raw < ia else ib_raw + 1

            ra = _draw_null_returns(pool[ia], n_rets, rng, method=method)
            rb = _draw_null_returns(pool[ib], n_rets, rng, method=method)
            # Reconstruct T = req_bars + max_form prices with initial p0=100.0
            pa = np.concatenate([[100.0], null_panel_to_prices(ra, p0=100.0)])
            pb = np.concatenate([[100.0], null_panel_to_prices(rb, p0=100.0)])
            s4_pair = np.column_stack([pa, pb])
            wb = int(max_form)
            eval_pair = s4_pair[-req_bars:]

            runner = GauntletRunner(ledger, seed=int(seed) + b * 31 + 7)
            if family == "pairs":
                params = {
                    "pair": [f"NULL_{b}_A", f"NULL_{b}_B"],
                    "formation": 60,
                    "open_z": 2.0,
                    "close_z": 0.5,
                    "s2_B": int(s2_B),
                    "family": "pairs",
                    "scope": scope_id,
                    "null_method": method,
                }
                trial = ledger.register(
                    "pairs",
                    scope_id,
                    params,
                    f"null-{name}",
                    provenance="operator_sweep",
                    engine_version=ENGINE_VERSION,
                    discoverer_handle="calibration",
                )
                ps = first_run.pair_series(eval_pair, 0, 1, 60)
                _, hl_hat = stats.estimate_ar1(ps["spread"])
                excess_s1 = stats.pairs_strategy_returns(
                    eval_pair, formation=60, open_z=2.0, close_z=0.5
                )["gross"][60:]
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
                    formation=60,
                    open_z=2.0,
                    close_z=0.5,
                    warmup_bars=wb,
                )
            else:
                rm_r = _draw_null_returns(mkt_proxy, n_rets, rng, method=method)
                s4_rm = np.concatenate([[np.nan], rm_r])
                params = {
                    "leader": f"NULL_{b}_A",
                    "follower": f"NULL_{b}_B",
                    "lag_bars": 1,
                    "hold_bars": 1,
                    "formation": 120,
                    "open_z": 1.5,
                    "step": 120,
                    "s2_B": int(s2_B),
                    "family": "lead_lag",
                    "scope": scope_id,
                    "null_method": method,
                }
                trial = ledger.register(
                    "lead_lag",
                    scope_id,
                    params,
                    f"null-{name}",
                    provenance="operator_sweep",
                    engine_version=ENGINE_VERSION,
                    discoverer_handle="calibration",
                )
                res = runner.run_lead_lag_gauntlet(
                    trial.trial_id,
                    prices=s4_pair,
                    market_returns=s4_rm,
                    lag_bars=1,
                    hold_bars=1,
                    formation=120,
                    open_z=1.5,
                    step=120,
                    scope_id=scope_id,
                    s2_B=int(s2_B),
                    warmup_bars=wb,
                    half_spreads="roll",
                )

            st_map = {s.stage: s.status for s in res["stages"]}
            s0_pass += int(st_map.get("s0") == "pass")
            s1_pass += int(st_map.get("s1") == "pass")
            s2_pass += int(st_map.get("s2") == "pass")
            s4_ok += int(st_map.get("s4") == "pass")
            s3_pass += int(st_map.get("s3") == "pass")
            if res.get("killed_at") == "bronze_floor_not_met":
                bronze_kills += 1
            if res.get("verdict") == "survivor" and res.get("survivor_class") == "validated-green":
                validated_green += 1

            if (b + 1) % 25 == 0 or (b + 1) == B:
                _log(
                    f"  ExpA {name}: {b + 1}/{B} | green={validated_green} s4_ok={s4_ok} "
                    f"elapsed={time.perf_counter() - t0:.1f}s"
                )
    finally:
        ledger.close()

    p_hat = validated_green / max(int(B), 1)
    p_s4 = s4_ok / max(int(B), 1)
    w_lo, w_hi = wilson_ci(validated_green, int(B))
    w_s4_lo, w_s4_hi = wilson_ci(s4_ok, int(B))
    tau = cfg.tau_cal(scope_id)
    iid_ref = 2.0 * (1.0 - stats._norm_cdf(tau))
    return {
        "name": name,
        "family": family,
        "scope_id": scope_id,
        "null_method": method,
        "B": int(B),
        "s2_B": int(s2_B),
        "tau": round(float(tau), 6),
        "s0_pass": s0_pass,
        "s1_pass": s1_pass,
        "s2_pass": s2_pass,
        "s4_ok": s4_ok,
        "s3_pass": s3_pass,
        "bronze_floor_not_met": bronze_kills,
        "validated_green": validated_green,
        "false_pass_rate": round(p_hat, 6),
        "wilson_95_ci": [round(w_lo, 6), round(w_hi, 6)],
        "s4_only_false_pass_rate": round(p_s4, 6),
        "s4_only_wilson_95_ci": [round(w_s4_lo, 6), round(w_s4_hi, 6)],
        "iid_t_bar_ref": round(iid_ref, 6),
        "fdr_bands": fdr_band(p_hat),
        "fdr_bands_wilson_hi": fdr_band(w_hi),
        "wall_clock_s": round(time.perf_counter() - t0, 3),
        "note": GOVERNANCE_NOTE,
    }


# ---------------------------------------------------------------------------
# Experiment B: S6 Deck gauntlet null false-pass rate
# ---------------------------------------------------------------------------

def _run_s6_null_config(
    *,
    name: str,
    scope_id: str,
    T: int,
    S: int,
    K: int,
    B: int,
    tau_override: float | None,
    pool: list[np.ndarray],
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_pool = len(pool)
    tau_eff = cfg.tau_cal(scope_id) if tau_override is None else float(tau_override)

    prior_sr_bars: list[float] = []
    passes = 0
    t_bar_only_passes = 0
    pbo_ok_count = 0
    dsr_ok_count = 0
    dsr_eff_n_ok_count = 0
    min_trl_ok_count = 0
    net_sr_pos_count = 0

    for b in range(int(B)):
        chosen = rng.choice(n_pool, size=int(K), replace=(n_pool < int(K)))
        cols = [
            _draw_null_returns(
                pool[int(idx)],
                int(T),
                rng,
                method="phase_randomized",
                zero_mean=True,
                unpin_dc=True,
            )
            for idx in chosen
        ]
        R = np.column_stack(cols)
        P = null_panel_to_prices(R, p0=100.0)
        est = s6stats.estimate_half_spread_bps(P)
        cost = s6stats.DeckCostModel(
            half_spread_bps=s6stats.effective_half_spread_bps(est),
            conservative_bound_bps=cfg.S6_HALF_SPREAD_BPS_CONSERVATIVE,
        )
        basket = s6stats.deck_basket_returns(R, cost_model=cost)
        net = basket["net"]
        pbo = deck_service._deck_pbo(R, S=int(S), seed=int(seed) + b)

        sr_ann = stats.sharpe_ratio(net) if net.size >= 2 else 0.0
        prior_sr_bars.append(sr_ann / math.sqrt(cfg.BARS_PER_YEAR))
        if len(prior_sr_bars) >= 2:
            m = sum(prior_sr_bars) / len(prior_sr_bars)
            v_stratum = sum((v - m) ** 2 for v in prior_sr_bars) / (len(prior_sr_bars) - 1)
        else:
            v_stratum = 0.0

        res = s6stats.deck_gauntlet(
            net,
            scope_id=scope_id,
            effective_scope_id=scope_id,
            n_stratum=b + 1,
            v_stratum=v_stratum,
            n_eff=float(K),
            pbo=pbo,
            n_cards=int(K),
        )
        checks = dict(res["checks"])
        t_ref = (
            float(res.get("t_net_robust", res["t_net"]))
            if cfg.is_horizon_scope(scope_id)
            else abs(float(res["t_net"]))
        )
        t_bar_ok = t_ref >= tau_eff
        checks["t_net"] = bool(t_bar_ok)
        joint_pass = all(checks.values())

        passes += int(joint_pass)
        t_bar_only_passes += int(t_bar_ok)
        pbo_ok_count += int(bool(checks["pbo"]))
        dsr_ok_count += int(bool(checks["dsr_stratum"]))
        dsr_eff_n_ok_count += int(bool(checks["dsr_eff_n"]))
        min_trl_ok_count += int(bool(checks["min_trl"]))
        net_sr_pos_count += int(bool(checks["net_sr_pos"]))

        if (b + 1) % 25 == 0 or (b + 1) == B:
            _log(
                f"  ExpB {name}: {b + 1}/{B} | passes={passes} t_only={t_bar_only_passes} "
                f"elapsed={time.perf_counter() - t0:.1f}s"
            )

    p_hat = passes / max(int(B), 1)
    w_lo, w_hi = wilson_ci(passes, int(B))
    iid_ref = 2.0 * (1.0 - stats._norm_cdf(tau_eff))
    sel_prem = (p_hat / iid_ref) if iid_ref > 0.0 else None

    return {
        "name": name,
        "scope_id": scope_id,
        "T": int(T),
        "S": int(S),
        "K": int(K),
        "B": int(B),
        "tau": round(float(tau_eff), 6),
        "zero_mean_components": True,
        "observation_only": tau_override is not None,
        "passes": passes,
        "t_bar_only_passes": t_bar_only_passes,
        "pbo_ok_count": pbo_ok_count,
        "dsr_ok_count": dsr_ok_count,
        "dsr_eff_n_ok_count": dsr_eff_n_ok_count,
        "min_trl_ok_count": min_trl_ok_count,
        "net_sr_pos_count": net_sr_pos_count,
        "false_pass_rate": round(p_hat, 6),
        "wilson_95_ci": [round(w_lo, 6), round(w_hi, 6)],
        "iid_t_bar_ref": round(iid_ref, 6),
        "selection_premium_vs_iid": round(sel_prem, 4) if sel_prem is not None else None,
        "fdr_bands": fdr_band(p_hat),
        "fdr_bands_wilson_hi": fdr_band(w_hi),
        "wall_clock_s": round(time.perf_counter() - t0, 3),
        "note": GOVERNANCE_NOTE,
    }


def _assert_no_universe_tickers(payload: Any, symbols: list[str]) -> None:
    upper_stems = {first_run._stem_upper(s, "US") for s in symbols if str(s).strip()}
    upper_syms = {str(s).strip().upper() for s in symbols if str(s).strip()}
    short_stems = {s for s in upper_stems if len(s) <= 2}
    long_stems = {s for s in upper_stems if len(s) >= 3}
    safe_vals = {
        "pairs",
        "lead_lag",
        "horizon_5y_top1k",
        "horizon_25y_top1k",
        "phase_randomized",
        "block_shuffle",
        "unknown",
        "no-vintage",
        GOVERNANCE_NOTE,
    }
    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ][0-9:.+-]+Z?)?$")
    hex_re = re.compile(r"^[0-9a-f]{7,64}$")
    cfg_re = re.compile(r"^(pairs|lead_lag|s6)_[a-z0-9_]+$")

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).strip().upper() in upper_syms and "." in str(k):
                    raise RuntimeError(f"ticker symbol leaked in JSON key at {path}")
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, str):
            val = obj.strip()
            if val in safe_vals or iso_re.match(val) or hex_re.match(val) or cfg_re.match(val):
                return
            for tok in re.findall(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", val):
                tu = tok.upper()
                if tu in upper_syms and "." in tok:
                    raise RuntimeError(f"ticker symbol leaked in JSON value at {path}")
                if tok.isupper() and tu in short_stems:
                    raise RuntimeError(f"ticker symbol leaked in JSON value at {path}")
                if tu in long_stems:
                    raise RuntimeError(f"ticker symbol leaked in JSON value at {path}")

    _walk(payload, "$")


def run_calibration(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    warehouse_root = os.path.abspath(args.warehouse)
    universe_path = os.path.abspath(args.universe)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool, mkt_proxy, symbols, meta = _load_real_return_pool(
        warehouse_root, universe_path, target_bars=6300
    )
    _log(
        f"loaded pool: {meta['n_pool_stocks']} active stocks (min_bars={meta['pool_min_bars']}, "
        f"tiled_fallback={meta['synthetic_tiled_fallback']}) | peak RSS {_peak_rss_gb():.2f} GB"
    )

    seed = int(args.seed)
    B_card = int(args.B_card)
    B_deck = int(args.B_deck)
    s2_B = int(args.s2_B)
    K_deck = int(args.K_deck)

    card_specs = [
        ("pairs_5y_phase_randomized", "pairs", "horizon_5y_top1k", "phase_randomized", 101),
        ("pairs_25y_phase_randomized", "pairs", "horizon_25y_top1k", "phase_randomized", 202),
        ("lead_lag_5y_phase_randomized", "lead_lag", "horizon_5y_top1k", "phase_randomized", 303),
        ("pairs_5y_block_shuffle", "pairs", "horizon_5y_top1k", "block_shuffle", 404),
    ]
    exp_a: list[dict[str, Any]] = []
    for name, family, scope_id, method, offset in card_specs:
        exp_a.append(
            _run_card_null_config(
                out_dir,
                name=name,
                family=family,
                scope_id=scope_id,
                method=method,
                pool=pool,
                mkt_proxy=mkt_proxy,
                B=B_card,
                s2_B=s2_B,
                seed=seed + offset,
            )
        )

    s6_specs: list[tuple[str, str, int, int, float | None, int]] = [
        ("s6_horizon_5y_preregistered", "horizon_5y_top1k", 1260, 10, None, 1001),
        ("s6_horizon_25y_preregistered", "horizon_25y_top1k", 6300, 16, None, 2002),
        ("s6_5y_exploratory_tau_3_0", "horizon_5y_top1k", 1260, 10, 3.0, 3003),
    ]
    exp_b: list[dict[str, Any]] = []
    for name, scope_id, T, S, tau_override, offset in s6_specs:
        exp_b.append(
            _run_s6_null_config(
                name=name,
                scope_id=scope_id,
                T=T,
                S=S,
                K=K_deck,
                B=B_deck,
                tau_override=tau_override,
                pool=pool,
                seed=seed + offset,
            )
        )

    payload: dict[str, Any] = {
        "engine_commit": _git_commit(),
        "engine_version": ENGINE_VERSION,
        "data_vintage": meta["data_vintage"],
        "asof": meta["asof"],
        "peak_rss_gb": round(_peak_rss_gb(), 4),
        "wall_clock_total_s": round(time.perf_counter() - t_all, 3),
        "seed": seed,
        "B_card": B_card,
        "B_deck": B_deck,
        "s2_B": s2_B,
        "K_deck": K_deck,
        "n_pool_stocks": meta["n_pool_stocks"],
        "pool_min_bars": meta["pool_min_bars"],
        "synthetic_tiled_fallback": meta["synthetic_tiled_fallback"],
        "experiment_a_cards": exp_a,
        "experiment_b_s6_decks": exp_b,
        "note": GOVERNANCE_NOTE,
        "ran_utc": datetime.now(timezone.utc).isoformat(),
    }
    _assert_no_universe_tickers(payload, symbols)
    out_path = out_dir / "null_calibration_report.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _log(f"wrote {out_path} in {payload['wall_clock_total_s']:.1f}s")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--warehouse", required=True)
    ap.add_argument("--universe", required=True)
    ap.add_argument("--out-dir", default="trials/calibration")
    ap.add_argument("--B-card", type=int, default=200)
    ap.add_argument("--B-deck", type=int, default=200)
    ap.add_argument("--s2-B", type=int, default=1000)
    ap.add_argument("--K-deck", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_calibration(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

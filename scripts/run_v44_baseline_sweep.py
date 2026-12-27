#!/usr/bin/env python3
"""v4.4 Multi-Horizon PIT Baseline Sweep (`pairs` + `lead_lag`) and S6 Deck Check.

Loads the PIT Top-1,000 warehouse price panel ONCE (retaining delisted names,
per-segment bounds, duplicate-cluster exclusions, and a frozen trailing holdout),
computes universe eligibility across 5Y/10Y/15Y/25Y, runs all requested
`(family, horizon)` strata into an isolated SQLite `Ledger` + `CardLayer` DB,
measures skip-list cached re-registration latency, evaluates eligible ranked S6
decks, and writes an aggregate-only `v44_baseline_summary.json` (zero tickers,
zero raw bars).

Usage:
    python3 scripts/run_v44_baseline_sweep.py \
        --warehouse data/warehouse \
        --universe data/warehouse/universe/top1000_pit_2026-11-25.parquet \
        --out-dir trials/v44_baseline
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
from collections import Counter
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
from sift.cards import CARD_TIERS  # noqa: E402
from sift.cards.service import CardLayer  # noqa: E402
from sift.decks import DeckError, bucket_config  # noqa: E402
from sift.decks.service import ranked_membership  # noqa: E402
from sift.engine import first_run  # noqa: E402
from sift.gauntlet import config as cfg  # noqa: E402
from sift.gauntlet import lead_lag as ll  # noqa: E402
from sift.gauntlet import s5 as s5stats  # noqa: E402
from sift.gauntlet import stats  # noqa: E402
from sift.gauntlet.runner import GauntletRunner  # noqa: E402
from sift.registry import Ledger, config_hash_of  # noqa: E402
from sift.web import mining  # noqa: E402
from sift.web.telemetry import wilson_ci  # noqa: E402

ENGINE_VERSION = "v4.5-baseline-sweep"
PAIRS_DEFAULTS = {"formation": 60, "open_z": 2.0, "close_z": 0.5}
LEAD_LAG_DEFAULTS = {"lag_bars": 1, "hold_bars": 1, "formation": 120, "open_z": 1.5, "step": 120}
MIN_MARKET_BREADTH = 10
HORIZON_ORDER = ("5y", "10y", "15y", "25y")
DECK_SIZES_SWEEP = (5, 10, 20)

_SAFE_ENUM_STRINGS = frozenset({
    "pairs",
    "lead_lag",
    "mixed",
    "5y",
    "10y",
    "15y",
    "25y",
    "5Y",
    "10Y",
    "15Y",
    "25Y",
    "bronze",
    "silver",
    "gold",
    "platinum",
    "none",
    "validated-green",
    "on-watch-amber",
    "on-watch-amber-s4-evidence",
    "on-watch-amber-s3-evidence",
    "s0",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "bronze_floor_not_met",
    "a3_avg_corr",
    "raw_fallback",
    "data_estimate",
    "adv_vol",
    "adv_vol_v1",
    "roll",
    "conservative_bound",
    "floor",
    "all",
    "F",
    "D",
    "C",
    "B",
    "A",
    "S",
    "horizon_5y_top1k",
    "horizon_10y_top1k",
    "horizon_15y_top1k",
    "horizon_25y_top1k",
    "operator_sweep",
    "unknown",
    "no-vintage",
})
_BUCKET_LABEL_RE = re.compile(r"^(mixed|5y|10y|15y|25y)\|k=\d+\|(pairs|lead_lag|\+)+$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ][0-9:.+-]+Z?)?$")
_HEX_RE = re.compile(r"^[0-9a-f]{7,64}$")


def _log(msg: str) -> None:
    print(f"[v44_sweep {datetime.now(timezone.utc).strftime('%H:%M:%S')}Z] {msg}", flush=True)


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


def _round_opt(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def _is_duplicate_pair(
    sa: str,
    sb: str,
    dup_pairs: frozenset[tuple[str, str]],
) -> bool:
    if first_run._parquet_base_stem(sa) == first_run._parquet_base_stem(sb):
        return True
    return bool(dup_pairs and ((sa, sb) in dup_pairs or (sb, sa) in dup_pairs))


def _leave_two_out_market(
    mkt_sum: np.ndarray,
    mkt_count: np.ndarray,
    full_rets: np.ndarray,
    ia: int,
    ib: int,
    *,
    min_active: int = MIN_MARKET_BREADTH,
) -> np.ndarray:
    s = mkt_sum.astype(float, copy=True)
    c = mkt_count.astype(np.int64, copy=True)
    for idx in (ia, ib):
        col = full_rets[:, idx]
        fin = np.isfinite(col)
        s[fin] -= col[fin]
        c[fin] -= 1
    out = np.full(s.shape[0], np.nan, dtype=float)
    ok = c >= int(min_active)
    out[ok] = s[ok] / c[ok]
    return out


def _lead_lag_holdout_baseline(
    holdout_prices: np.ndarray,
    holdout_rm: np.ndarray | None,
    *,
    lag_bars: int,
    formation: int,
    open_z: float,
    step: int,
    holdout_bars: int,
    holdout_start_bar: int,
) -> dict[str, Any] | None:
    finite_rows = np.all(np.isfinite(holdout_prices) & (holdout_prices > 0.0), axis=1)
    if int(finite_rows.sum()) < max(int(lag_bars) + 10, 20):
        return None
    form_eff = min(int(formation), max(holdout_prices.shape[0] // 2, 20))
    wf = ll.lead_lag_walk_forward(
        holdout_prices,
        market_returns=holdout_rm,
        lag_bars=int(lag_bars),
        hold_bars=int(lag_bars),
        formation=form_eff,
        open_z=float(open_z),
        step=int(step),
        half_spreads="roll",
    )
    net = wf["net_oos"]
    net = net[np.isfinite(net)]
    if net.size < 2:
        return None
    sr_ann = stats.sharpe_ratio(net)
    hac_lag = max(int(lag_bars) - 1, stats.nw_lag(net.size))
    t_net = float(stats.t_stat_sharpe_hac(net, lag=hac_lag)["t"])
    return {
        "t_net": float(t_net),
        "sr_ann": float(sr_ann),
        "holdout_bars": int(holdout_bars),
        "holdout_start_bar": int(holdout_start_bar),
        "holdout_net_bars": int(net.size),
    }


def _count_non_dup_pairs(
    indices: list[int],
    kept_stems: list[str],
    dup_pairs: frozenset[tuple[str, str]],
) -> int:
    n = len(indices)
    total = n * (n - 1) // 2
    if total == 0:
        return 0
    if not dup_pairs:
        by_base: dict[str, int] = {}
        for idx in indices:
            b = first_run._parquet_base_stem(kept_stems[idx]).upper()
            by_base[b] = by_base.get(b, 0) + 1
        same = sum(c * (c - 1) // 2 for c in by_base.values() if c >= 2)
        return max(total - same, 0)
    idx_set = set(indices)
    by_stem: dict[str, list[int]] = {}
    by_base_idx: dict[str, list[int]] = {}
    for idx in indices:
        st = kept_stems[idx]
        by_stem.setdefault(st, []).append(idx)
        by_base_idx.setdefault(first_run._parquet_base_stem(st).upper(), []).append(idx)
    blocked: set[tuple[int, int]] = set()
    for idxs in by_base_idx.values():
        if len(idxs) >= 2:
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    u, v = idxs[a], idxs[b]
                    blocked.add((u, v) if u < v else (v, u))
    for sa, sb in dup_pairs:
        ia_list = by_stem.get(sa)
        ib_list = by_stem.get(sb)
        if ia_list and ib_list:
            for u in ia_list:
                for v in ib_list:
                    if u != v and u in idx_set and v in idx_set:
                        blocked.add((u, v) if u < v else (v, u))
    return max(total - len(blocked), 0)


def _compute_universe_eligibility(
    prices: np.ndarray,
    disc_prices: np.ndarray,
    delist_idx: np.ndarray,
    kept_stems: list[str],
    dup_pairs: frozenset[tuple[str, str]],
    *,
    requested_n: int,
    holdout_bars: int,
    delisted_flags: list[bool],
) -> tuple[dict[str, dict[str, Any]], dict[int, np.ndarray]]:
    t_full, n_sym = prices.shape
    t_disc = disc_prices.shape[0]
    trailing_active_disc = np.zeros(n_sym, dtype=np.int64)
    contig_disc = np.zeros(n_sym, dtype=np.int64)
    trailing_active_full = np.zeros(n_sym, dtype=np.int64)
    contig_full = np.zeros(n_sym, dtype=np.int64)

    for j in range(n_sym):
        d_full = np.array([min(int(delist_idx[j]), t_full)], dtype=int)
        m_full = s5stats.delist_mask(prices[:, j : j + 1], d_full) & (
            prices[:, j : j + 1] > 0.0
        )
        ws, we = s5stats.common_valid_window(m_full, require_active_end=True)
        trailing_active_full[j] = max(we - ws, 0)
        ws_a, we_a = s5stats.common_valid_window(m_full, require_active_end=False)
        contig_full[j] = max(we_a - ws_a, 0)

        d_disc = np.array([min(int(delist_idx[j]), t_disc)], dtype=int)
        m_disc = s5stats.delist_mask(disc_prices[:, j : j + 1], d_disc) & (
            disc_prices[:, j : j + 1] > 0.0
        )
        wsd, wed = s5stats.common_valid_window(m_disc, require_active_end=True)
        trailing_active_disc[j] = max(wed - wsd, 0)
        wsd_a, wed_a = s5stats.common_valid_window(m_disc, require_active_end=False)
        contig_disc[j] = max(wed_a - wsd_a, 0)

    is_delisted = np.array(
        [bool(delisted_flags[j]) or int(delist_idx[j]) < t_full for j in range(n_sym)],
        dtype=bool,
    )
    elig_out: dict[str, dict[str, Any]] = {}
    elig_by_year: dict[int, np.ndarray] = {}
    denom_stocks = max(int(requested_n), 1)
    denom_pairs = max(denom_stocks * (denom_stocks - 1) // 2, 1)

    for h_key in HORIZON_ORDER:
        h_years = cfg.DECK_HORIZON_YEARS[h_key]
        t_req = h_years * cfg.BARS_PER_YEAR
        t_req_full = t_req + int(holdout_bars)

        active_disc_idx = [
            j
            for j in range(n_sym)
            if (not is_delisted[j]) and int(trailing_active_disc[j]) >= t_req
        ]
        # Any stock with trailing valid bars ending at disc_end (even if delisted
        # during the holdout window) is eligible for strict discovery-only runs.
        disc_end_valid_idx = [j for j in range(n_sym) if int(trailing_active_disc[j]) >= t_req]
        delisted_disc_idx = [
            j for j in range(n_sym) if is_delisted[j] and int(contig_disc[j]) >= t_req
        ]
        all_disc_contig_idx = sorted(set(active_disc_idx) | set(delisted_disc_idx))

        active_full_idx = [
            j
            for j in range(n_sym)
            if (not is_delisted[j]) and int(trailing_active_full[j]) >= t_req_full
        ]
        delisted_full_idx = [
            j for j in range(n_sym) if is_delisted[j] and int(contig_full[j]) >= t_req_full
        ]

        elig_aa_pairs = _count_non_dup_pairs(active_disc_idx, kept_stems, dup_pairs)
        elig_disc_end_pairs = _count_non_dup_pairs(disc_end_valid_idx, kept_stems, dup_pairs)
        elig_total_pairs = _count_non_dup_pairs(all_disc_contig_idx, kept_stems, dup_pairs)
        elig_aa_pairs_full = _count_non_dup_pairs(active_full_idx, kept_stems, dup_pairs)

        elig_out[h_key.upper()] = {
            "scope_id": cfg.horizon_scope_for_years(h_years),
            "discovery_bars": int(t_req),
            "discovery_plus_holdout_bars": int(t_req_full),
            "active_stocks_disc": len(active_disc_idx),
            "delisted_stocks_disc": len(delisted_disc_idx),
            "disc_end_valid_stocks": len(disc_end_valid_idx),
            "active_stocks_disc_pct_of_top_n": round(100.0 * len(active_disc_idx) / denom_stocks, 2),
            "total_stocks_disc_pct_of_top_n": round(100.0 * len(all_disc_contig_idx) / denom_stocks, 2),
            "active_stocks_disc_plus_holdout": len(active_full_idx),
            "delisted_stocks_disc_plus_holdout": len(delisted_full_idx),
            "active_stocks_disc_plus_holdout_pct_of_top_n": round(
                100.0 * len(active_full_idx) / denom_stocks, 2
            ),
            "eligible_pairs_active_active": elig_aa_pairs,
            "eligible_pairs_disc_end_valid": elig_disc_end_pairs,
            "eligible_pairs_total_contig": elig_total_pairs,
            "eligible_pairs_active_active_plus_holdout": elig_aa_pairs_full,
            "eligible_pairs_active_active_pct_of_top_n": round(
                100.0 * elig_aa_pairs / denom_pairs, 2
            ),
            "eligible_pairs_total_pct_of_top_n": round(
                100.0 * elig_total_pairs / denom_pairs, 2
            ),
            "eligible_pairs_active_active_plus_holdout_pct_of_top_n": round(
                100.0 * elig_aa_pairs_full / denom_pairs, 2
            ),
        }
        elig_by_year[h_years] = np.array(disc_end_valid_idx, dtype=np.int64)

    return elig_out, elig_by_year


def _pairwise_corr_safe(rets: np.ndarray) -> np.ndarray:
    if rets.shape[1] < 2 or rets.shape[0] < 2:
        return np.eye(max(rets.shape[1], 1), dtype=float)
    if np.all(np.isfinite(rets)):
        corr = np.corrcoef(rets, rowvar=False)
        corr = np.asarray(corr, dtype=float)
        np.fill_diagonal(corr, 1.0)
        return np.nan_to_num(corr, nan=0.0)
    return mining._pairwise_corr_matrix(rets)


def _select_pairs_candidates(
    disc_prices: np.ndarray,
    elig_idx: np.ndarray,
    kept_stems: list[str],
    dup_pairs: frozenset[tuple[str, str]],
    *,
    required_bars: int,
    max_pairs: int,
) -> tuple[list[tuple[int, int]], np.ndarray, int]:
    if elig_idx.size < 2:
        return [], np.eye(1, dtype=float), 0
    sub_prices = disc_prices[-required_bars:, elig_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.diff(np.log(sub_prices), axis=0)
    corr = _pairwise_corr_safe(rets)
    elig_stems = [kept_stems[int(idx)] for idx in elig_idx]
    rep_local = first_run._dedup_panel_indices(elig_stems, dup_pairs)
    panel_corr = (
        _pairwise_corr_safe(rets[:, rep_local])
        if len(rep_local) < len(elig_stems)
        else corr
    )
    n_elig = int(elig_idx.size)
    iu = np.triu_indices(n_elig, k=1)
    cvals = np.abs(np.nan_to_num(corr[iu], nan=0.0))
    order = np.argsort(-cvals, kind="mergesort")
    cand: list[tuple[int, int]] = []
    n_valid_universe = _count_non_dup_pairs(
        [int(x) for x in elig_idx], kept_stems, dup_pairs
    )
    for k in order:
        if len(cand) >= max_pairs:
            break
        gi = int(elig_idx[int(iu[0][k])])
        gj = int(elig_idx[int(iu[1][k])])
        if _is_duplicate_pair(kept_stems[gi], kept_stems[gj], dup_pairs):
            continue
        if kept_stems[gi] > kept_stems[gj]:
            gi, gj = gj, gi
        cand.append((gi, gj))
    return cand, panel_corr, n_valid_universe


def _select_lead_lag_candidates(
    disc_prices: np.ndarray,
    disc_mkt: np.ndarray,
    elig_idx: np.ndarray,
    kept_stems: list[str],
    dup_pairs: frozenset[tuple[str, str]],
    *,
    required_bars: int,
    max_pairs: int,
    seed: int,
) -> tuple[list[tuple[int, int]], np.ndarray, int]:
    if elig_idx.size < 2:
        return [], np.eye(1, dtype=float), 0
    sub_prices = disc_prices[-required_bars:, elig_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.diff(np.log(sub_prices), axis=0)
    mkt_tail = disc_mkt[-(required_bars - 1) :]
    demeaned = np.where(np.isfinite(mkt_tail)[:, None], rets - mkt_tail[:, None], rets)
    elig_stems = [kept_stems[int(idx)] for idx in elig_idx]
    rep_local = first_run._dedup_panel_indices(elig_stems, dup_pairs)
    panel_corr = _pairwise_corr_safe(demeaned[:, rep_local])

    n_elig = int(elig_idx.size)
    n_unordered = _count_non_dup_pairs(
        [int(x) for x in elig_idx], kept_stems, dup_pairs
    )
    n_directed_universe = 2 * n_unordered
    target = min(int(max_pairs), n_directed_universe)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    cand: list[tuple[int, int]] = []
    if target == 0:
        return cand, panel_corr, 0

    if n_elig <= 60 or target >= n_directed_universe // 2:
        pool = [
            (int(elig_idx[a]), int(elig_idx[b]))
            for a in range(n_elig)
            for b in range(n_elig)
            if a != b and not _is_duplicate_pair(
                kept_stems[int(elig_idx[a])], kept_stems[int(elig_idx[b])], dup_pairs
            )
        ]
        chosen = rng.choice(len(pool), size=min(target, len(pool)), replace=False)
        cand = [pool[int(idx)] for idx in chosen]
        return cand, panel_corr, n_directed_universe

    seen: set[tuple[int, int]] = set()
    max_attempts = max(target * 50, 1000)
    attempts = 0
    while len(cand) < target and attempts < max_attempts:
        attempts += 1
        a = int(rng.integers(0, n_elig))
        b_raw = int(rng.integers(0, n_elig - 1))
        b = b_raw if b_raw < a else b_raw + 1
        gi = int(elig_idx[a])
        gj = int(elig_idx[b])
        if (gi, gj) in seen:
            continue
        if _is_duplicate_pair(kept_stems[gi], kept_stems[gj], dup_pairs):
            continue
        seen.add((gi, gj))
        cand.append((gi, gj))
    return cand, panel_corr, n_directed_universe


def _build_params(
    family: str,
    scope_id: str,
    si: str,
    sj: str,
    *,
    s2_B: int,
    holdout_bars: int,
) -> dict[str, Any]:
    if family == "pairs":
        a, b = sorted((si.upper(), sj.upper()))
        params: dict[str, Any] = {
            "pair": [a, b],
            "formation": PAIRS_DEFAULTS["formation"],
            "open_z": PAIRS_DEFAULTS["open_z"],
            "close_z": PAIRS_DEFAULTS["close_z"],
            "s2_B": int(s2_B),
            "family": "pairs",
            "scope": scope_id,
        }
    else:
        params = {
            "leader": si.upper(),
            "follower": sj.upper(),
            "lag_bars": LEAD_LAG_DEFAULTS["lag_bars"],
            "hold_bars": LEAD_LAG_DEFAULTS["hold_bars"],
            "formation": LEAD_LAG_DEFAULTS["formation"],
            "open_z": LEAD_LAG_DEFAULTS["open_z"],
            "step": LEAD_LAG_DEFAULTS["step"],
            "s2_B": int(s2_B),
            "family": "lead_lag",
            "scope": scope_id,
        }
    if holdout_bars > 0:
        params["holdout_bars"] = int(holdout_bars)
    return params


def _horizon_provenance(scope_id: str, valid_len: int) -> dict[str, Any]:
    h_years = cfg.horizon_years(scope_id)
    avail = [h for h in (5, 10, 15, 25) if valid_len >= h * cfg.BARS_PER_YEAR]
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


def _register_trial(
    ledger: Ledger,
    family: str,
    scope_id: str,
    params: dict[str, Any],
    vintage: str,
) -> tuple[Any, bool, float]:
    ch = config_hash_of(params)
    existing = ledger.con.execute(
        "SELECT trial_id FROM trial WHERE family=? AND scope_id=? AND config_hash=? AND data_vintage_hash=?",
        (family, scope_id, ch, vintage),
    ).fetchone()
    t0 = time.perf_counter()
    trial = ledger.register(
        family,
        scope_id,
        params,
        vintage,
        provenance="operator_sweep",
        engine_version=ENGINE_VERSION,
        discoverer_handle="operator",
    )
    dt = time.perf_counter() - t0
    return trial, (existing is not None), dt


def _infer_killed_at(ledger: Ledger, trial_id: str) -> str | None:
    rows = ledger.con.execute(
        "SELECT stage, status FROM stage_result WHERE trial_id=?",
        (trial_id,),
    ).fetchall()
    by_stage = {str(r["stage"]): str(r["status"]) for r in rows}
    for st in ("s0", "s1", "s2"):
        if by_stage.get(st) == "fail":
            return st
    if "s4" in by_stage and "s3" not in by_stage:
        return "bronze_floor_not_met"
    return None


def _summarize_stratum(
    ledger: Ledger,
    layer: CardLayer,
    *,
    family: str,
    horizon: str,
    scope_id: str,
    n_eligible_stocks: int,
    n_eligible_pairs_universe: int,
    ep: dict[str, Any] | None,
    unique_t: list[float],
    cached_rereg_s_total: float,
    n_rereg: int,
    killed_by_stage: Counter[str],
    holdout_t_nets: list[float],
) -> dict[str, Any]:
    con = ledger.con
    t_rows = con.execute(
        "SELECT trial_id, verdict, survivor_class FROM trial WHERE family=? AND scope_id=?",
        (family, scope_id),
    ).fetchall()
    n_trials = len(t_rows)
    killed = sum(1 for r in t_rows if str(r["verdict"]) == "killed")
    survivors = sum(1 for r in t_rows if str(r["verdict"]) == "survivor")
    surv_classes: Counter[str] = Counter(
        str(r["survivor_class"]) for r in t_rows if str(r["verdict"]) == "survivor"
    )

    stage_rows = con.execute(
        "SELECT sr.stage, sr.status, COUNT(*) AS c "
        "FROM stage_result sr JOIN trial t ON sr.trial_id = t.trial_id "
        "WHERE t.family=? AND t.scope_id=? GROUP BY sr.stage, sr.status",
        (family, scope_id),
    ).fetchall()
    stage_pass: dict[str, int] = {}
    for r in stage_rows:
        if str(r["status"]) == "pass":
            stage_pass[str(r["stage"])] = int(r["c"])

    card_tiers: dict[str, int] = {tier: 0 for tier in CARD_TIERS}
    for c in layer.cards.all_cards():
        if c.kind == "regular" and c.family == family and c.scope_id == scope_id:
            card_tiers[c.tier] = card_tiers.get(c.tier, 0) + 1

    kill_rate = (killed / n_trials) if n_trials > 0 else 0.0
    w_lo, w_hi = wilson_ci(killed, n_trials)
    unique_mean = float(np.mean(unique_t)) if unique_t else 0.0
    cached_mean = (cached_rereg_s_total / n_rereg) if n_rereg > 0 else 0.0
    speedup = (unique_mean / cached_mean) if (unique_mean > 0.0 and cached_mean > 0.0) else None

    clean_ht = sorted(float(x) for x in holdout_t_nets if x is not None and math.isfinite(float(x)))
    if clean_ht:
        arr = np.array(clean_ht, dtype=float)
        holdout_summary: dict[str, Any] = {
            "count": int(arr.size),
            "t_net_median": _round_opt(np.median(arr), 4),
            "t_net_p25": _round_opt(np.percentile(arr, 25), 4),
            "t_net_p75": _round_opt(np.percentile(arr, 75), 4),
            "frac_positive": _round_opt(np.mean(arr > 0.0), 4),
        }
    else:
        holdout_summary = {
            "count": 0,
            "t_net_median": None,
            "t_net_p25": None,
            "t_net_p75": None,
            "frac_positive": None,
        }

    kbs = {
        "s0": int(killed_by_stage.get("s0", 0)),
        "s1": int(killed_by_stage.get("s1", 0)),
        "s2": int(killed_by_stage.get("s2", 0)),
        "bronze_floor_not_met": int(killed_by_stage.get("bronze_floor_not_met", 0)),
    }
    for key, val in killed_by_stage.items():
        if key not in kbs:
            kbs[key] = int(val)

    ep_out = None
    if ep is not None:
        ep_out = {
            "epoch": int(ep["epoch"]),
            "M": int(ep["n_eff_raw"]),
            "rho_bar": _round_opt(ep["rho_bar"], 6),
            "n_eff": _round_opt(ep["n_eff"], 3),
            "method": str(ep["method"]),
        }

    return {
        "family": family,
        "horizon": horizon,
        "scope_id": scope_id,
        "discovery_bars": int(cfg.scope_T(scope_id)),
        "n_eligible_stocks": int(n_eligible_stocks),
        "n_eligible_pairs_universe": int(n_eligible_pairs_universe),
        "n_trials": int(n_trials),
        "s0_pass": int(stage_pass.get("s0", 0)),
        "s1_pass": int(stage_pass.get("s1", 0)),
        "s2_pass": int(stage_pass.get("s2", 0)),
        "s4_score_pass": int(stage_pass.get("s4", 0)),
        "s3_pass": int(stage_pass.get("s3", 0)),
        "killed": int(killed),
        "survivors": int(survivors),
        "kill_rate": _round_opt(kill_rate, 6),
        "kill_rate_wilson_95": [round(w_lo, 6), round(w_hi, 6)],
        "killed_by_stage": kbs,
        "survivor_classes": {k: int(v) for k, v in sorted(surv_classes.items())},
        "card_tiers": card_tiers,
        "admission_epoch": ep_out,
        "unique_wall_s_mean": _round_opt(unique_mean, 6),
        "unique_wall_s_total": _round_opt(sum(unique_t), 4),
        "cached_rereg_s_mean": _round_opt(cached_mean, 8),
        "cache_speedup_x": _round_opt(speedup, 2),
        "holdout_summary": holdout_summary,
    }


def _reconstruct_deck_inputs(
    layer: CardLayer,
    member_card_ids: list[str],
    *,
    effective_horizon_years: int,
    disc_prices: np.ndarray,
    disc_dvs: np.ndarray | None,
    delist_idx: np.ndarray,
    full_rets_disc: np.ndarray,
    mkt_sum_disc: np.ndarray,
    mkt_count_disc: np.ndarray,
    sym_idx: dict[str, int],
) -> tuple[np.ndarray, list[set[str]], np.ndarray | None]:
    effective_scope = cfg.horizon_scope_for_years(effective_horizon_years)
    t_eff = cfg.scope_T(effective_scope)
    t_disc = disc_prices.shape[0]
    ret_cols: list[np.ndarray] = []
    comp_names: list[set[str]] = []
    price_cols: dict[str, np.ndarray] = {}
    prices_ok = True

    for cid in member_card_ids:
        card = layer.cards.get_card(str(cid))
        params = layer.ledger._trial_params_internal(card.trial_id)
        if card.family == "pairs":
            si, sj = str(params["pair"][0]).upper(), str(params["pair"][1]).upper()
            ia, ib = sym_idx[si], sym_idx[sj]
            form = int(params.get("formation", PAIRS_DEFAULTS["formation"]))
            open_z = float(params.get("open_z", PAIRS_DEFAULTS["open_z"]))
            close_z = float(params.get("close_z", PAIRS_DEFAULTS["close_z"]))
            max_form = max(form, max(int(v["formation"]) for v in cfg.s4_variant_grid(effective_scope)))
            full_pair = disc_prices[:, [ia, ib]]
            pair_delist = np.array([min(int(delist_idx[ia]), t_disc), min(int(delist_idx[ib]), t_disc)], dtype=int)
            mask = s5stats.delist_mask(full_pair, pair_delist) & (full_pair > 0.0)
            ws, we = s5stats.common_valid_window(mask, require_active_end=True)
            valid = full_pair[ws:we]
            if valid.shape[0] < t_eff:
                raise DeckError("insufficient valid history for deck component")
            wb = min(int(valid.shape[0] - t_eff), max_form)
            s4_pair = valid[-(t_eff + wb) :]
            s4_dv = (
                disc_dvs[ws:we, [ia, ib]][-(t_eff + wb) :]
                if disc_dvs is not None
                else None
            )
            wf = stats.walk_forward_returns(
                s4_pair,
                formation=form,
                open_z=open_z,
                close_z=close_z,
                half_spreads="adv_vol" if s4_dv is not None else "roll",
                dollar_volumes=s4_dv,
                continuous=True,
            )
            net = np.asarray(wf["net"], dtype=float)
            leg_keys = (si, sj)
        elif card.family == "lead_lag":
            s_lead, s_foll = str(params["leader"]).upper(), str(params["follower"]).upper()
            li, fi = sym_idx[s_lead], sym_idx[s_foll]
            lag_bars = int(params.get("lag_bars", LEAD_LAG_DEFAULTS["lag_bars"]))
            hold_bars = int(params.get("hold_bars", lag_bars))
            form = int(params.get("formation", LEAD_LAG_DEFAULTS["formation"]))
            open_z = float(params.get("open_z", LEAD_LAG_DEFAULTS["open_z"]))
            step = int(params.get("step", LEAD_LAG_DEFAULTS["step"]))
            max_form = max(
                form,
                max(int(v["formation"]) for v in cfg.s4_variant_grid_lead_lag(lag_bars, effective_scope)),
            )
            full_pair = disc_prices[:, [li, fi]]
            full_rm = _leave_two_out_market(mkt_sum_disc, mkt_count_disc, full_rets_disc, li, fi)
            pair_delist = np.array([min(int(delist_idx[li]), t_disc), min(int(delist_idx[fi]), t_disc)], dtype=int)
            mask = s5stats.delist_mask(full_pair, pair_delist) & (full_pair > 0.0)
            ws, we = s5stats.common_valid_window(mask, require_active_end=True)
            valid = full_pair[ws:we]
            if valid.shape[0] < t_eff:
                raise DeckError("insufficient valid history for lead_lag deck component")
            wb = min(int(valid.shape[0] - t_eff), max_form)
            s4_pair = valid[-(t_eff + wb) :]
            s4_dv = (
                disc_dvs[ws:we, [li, fi]][-(t_eff + wb) :]
                if disc_dvs is not None
                else None
            )
            s4_rm = full_rm[ws:we][-(t_eff + wb) :]
            wf = ll.lead_lag_walk_forward(
                s4_pair,
                market_returns=s4_rm,
                lag_bars=lag_bars,
                hold_bars=hold_bars,
                formation=form,
                open_z=open_z,
                step=step,
                half_spreads="adv_vol" if s4_dv is not None else "roll",
                dollar_volumes=s4_dv,
            )
            net = np.asarray(wf["net"], dtype=float)
            leg_keys = (s_lead, s_foll)
        else:
            raise DeckError("unsupported family")

        if net.ndim != 1 or net.size < t_eff:
            raise DeckError("short component net series")
        net_tail = net[-t_eff:]
        if not np.all(np.isfinite(net_tail)):
            raise DeckError("non-finite component net series")
        ret_cols.append(net_tail)
        comp_names.append(set(leg_keys))

        if prices_ok:
            p_tail = s4_pair[-t_eff:]
            for c_idx, key in enumerate(leg_keys):
                if key in price_cols:
                    continue
                col = p_tail[:, c_idx]
                if np.all(np.isfinite(col) & (col > 0.0)):
                    price_cols[key] = col
                else:
                    prices_ok = False
                    break

    R = np.column_stack(ret_cols)
    prices_panel = (
        np.column_stack(list(price_cols.values())) if (prices_ok and price_cols) else None
    )
    return R, comp_names, prices_panel


def _evaluate_s6_decks(
    layer: CardLayer,
    *,
    horizons: list[str],
    families: list[str],
    vintage: str,
    disc_prices: np.ndarray,
    disc_dvs: np.ndarray | None,
    delist_idx: np.ndarray,
    full_rets_disc: np.ndarray,
    mkt_sum_disc: np.ndarray,
    mkt_count_disc: np.ndarray,
    kept_syms: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    pool = [
        c for c in layer.cards.all_cards()
        if c.kind == "regular" and c.horizon_years is not None and cfg.is_horizon_scope(c.scope_id)
    ]
    if not pool:
        return []
    by_id = {c.card_id: c for c in pool}
    s4_sr_of = layer.deck_service.s4_sr_map(pool)
    sym_idx = {s.upper(): i for i, s in enumerate(kept_syms)}
    h_buckets = list(horizons) + ["mixed"]
    # Deduplicate while preserving order
    seen_hb: set[str] = set()
    ordered_hb: list[str] = []
    for hb in h_buckets:
        if hb not in seen_hb:
            seen_hb.add(hb)
            ordered_hb.append(hb)

    fam_mixes: list[list[str]] = []
    if "pairs" in families:
        fam_mixes.append(["pairs"])
    if "lead_lag" in families:
        fam_mixes.append(["lead_lag"])
    if "pairs" in families and "lead_lag" in families:
        fam_mixes.append(["pairs", "lead_lag"])

    results: list[dict[str, Any]] = []
    for hb in ordered_hb:
        for mix in fam_mixes:
            for size in DECK_SIZES_SWEEP:
                bucket = bucket_config(size=size, sector="all", family_mix=mix, horizon=hb)
                try:
                    members = ranked_membership(pool, bucket, s4_sr_of=s4_sr_of)
                except DeckError:
                    continue
                member_cards = [by_id[cid] for cid in members if cid in by_id]
                eff_h = min(int(c.horizon_years) for c in member_cards if c.horizon_years is not None)
                scope_id = cfg.horizon_scope_for_years(eff_h)
                try:
                    deck = layer.deck_service.register_ranked(
                        scope_id=scope_id,
                        bucket=bucket,
                        owner_handle="operator",
                        data_vintage_hash=vintage,
                        pool=pool,
                    )
                    R, comp_names, prices_panel = _reconstruct_deck_inputs(
                        layer,
                        members,
                        effective_horizon_years=eff_h,
                        disc_prices=disc_prices,
                        disc_dvs=disc_dvs,
                        delist_idx=delist_idx,
                        full_rets_disc=full_rets_disc,
                        mkt_sum_disc=mkt_sum_disc,
                        mkt_count_disc=mkt_count_disc,
                        sym_idx=sym_idx,
                    )
                    out = layer.deck_service.run_s6(
                        deck.deck_id,
                        component_returns=R,
                        component_names=comp_names,
                        prices=prices_panel,
                        owner_handle="operator",
                        seed=seed,
                    )
                except DeckError as exc:
                    _log(f"S6 skip {hb}|k={size}|{'+'.join(mix)}: {exc}")
                    continue
                s6 = out["s6"]
                rb = out["deck"]
                results.append({
                    "bucket": f"{hb}|k={size}|{'+'.join(mix)}",
                    "horizon": hb,
                    "family_mix": list(mix),
                    "effective_horizon_years": int(s6["effective_horizon_years"]),
                    "K": int(s6["K"]),
                    "n_eff": _round_opt(s6.get("n_eff"), 4),
                    "name_overlap_mean": _round_opt(s6.get("name_overlap_mean"), 6),
                    "pbo": _round_opt(s6.get("pbo"), 6),
                    "pbo_S": int(s6.get("pbo_S") or 0),
                    "half_spread_bps_used": _round_opt(s6.get("half_spread_bps_used"), 4),
                    "cost_source": str(s6.get("cost_source") or "conservative_bound"),
                    "dsr": _round_opt(s6.get("dsr"), 6),
                    "t_net": _round_opt(s6.get("t_net"), 4),
                    "min_trl_ok": bool(s6.get("min_trl_ok")),
                    "pass": bool(s6.get("pass")),
                    "rank": rb.rank,
                })
    return results


def _assert_no_universe_tickers(payload: Any, symbols: list[str]) -> None:
    """Fail-closed check guaranteeing zero universe ticker strings leak into JSON."""
    upper_stems = {first_run._stem_upper(s, "US") for s in symbols if str(s).strip()}
    upper_syms = {str(s).strip().upper() for s in symbols if str(s).strip()}
    short_stems = {s for s in upper_stems if len(s) <= 2}
    long_stems = {s for s in upper_stems if len(s) >= 3}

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
            if (
                val in _SAFE_ENUM_STRINGS
                or _BUCKET_LABEL_RE.match(val)
                or _ISO_DATE_RE.match(val)
                or _HEX_RE.match(val)
            ):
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


def _cleanup_db(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    warehouse_root = os.path.abspath(args.warehouse)
    universe_path = os.path.abspath(args.universe)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_research_wh, _ = pit_universe.vintage_is_research(warehouse_root)
    if is_research_wh:
        raise SystemExit("refusing to run on retired research-grade/yfinance warehouse vintage")

    vintage = wh.read_vintage(warehouse_root) or "no-vintage"
    horizons = [h.strip().lower() for h in args.horizons.split(",") if h.strip()]
    for h in horizons:
        if h not in cfg.DECK_HORIZON_YEARS:
            raise SystemExit(f"unsupported horizon {h!r}; expected subset of {HORIZON_ORDER}")
    families = [f.strip().lower() for f in args.families.split(",") if f.strip()]
    for f in families:
        if f not in ("pairs", "lead_lag"):
            raise SystemExit(f"unsupported family {f!r}; expected subset of ('pairs', 'lead_lag')")

    uni = pd.read_parquet(universe_path)
    uni_slice = uni.iloc[: int(args.max_universe)]
    symbols = [str(s) for s in uni_slice["symbol"].tolist()]
    uni_asof: str | None = None
    if "asof" in uni_slice.columns and not uni_slice["asof"].dropna().empty:
        uni_asof = str(uni_slice["asof"].dropna().iloc[0]).strip()[:10]
    else:
        m_asof = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(universe_path))
        if m_asof:
            uni_asof = m_asof.group(1)

    date_bounds: dict[str, tuple[str, str]] = {}
    delisted_by_sym: dict[str, bool] = {}
    has_del_col = "delisted" in uni_slice.columns
    has_end_col = "ended_before_asof" in uni_slice.columns
    for row_idx in range(len(uni_slice)):
        row = uni_slice.iloc[row_idx]
        sym_raw = str(row["symbol"])
        stem_u = first_run._stem_upper(sym_raw, "US")
        if "first_date" in uni_slice.columns and "last_date" in uni_slice.columns:
            d_lo, d_hi = row["first_date"], row["last_date"]
            if not pd.isna(d_lo) and not pd.isna(d_hi):
                date_bounds[stem_u] = (str(d_lo).strip()[:10], str(d_hi).strip()[:10])
        is_del = False
        if has_del_col and not pd.isna(row["delisted"]):
            is_del = is_del or bool(row["delisted"])
        if has_end_col and not pd.isna(row["ended_before_asof"]):
            is_del = is_del or bool(row["ended_before_asof"])
        delisted_by_sym[sym_raw.upper()] = is_del
        delisted_by_sym[stem_u] = is_del

    dup_pairs = first_run._load_duplicate_cluster_pairs(warehouse_root, "US", asof=uni_asof)
    _log(
        f"loading PIT panel ONCE: {len(symbols)} symbols, asof={uni_asof}, "
        f"dup_pairs={len(dup_pairs)}, vintage={vintage[:12]}"
    )
    prices, kept, delist_idx, dollar_volumes = mining._load_delist_preserving_panel(
        warehouse_root,
        symbols,
        exchange="US",
        asof=uni_asof,
        date_bounds=date_bounds,
        return_dollar_volumes=True,
    )
    if prices.shape[1] < 2 or prices.shape[0] < 10:
        raise SystemExit("need at least 2 symbols with valid warehouse bars")
    kept_stems = [first_run._stem_upper(s, "US") for s in kept]
    delisted_flags = [
        delisted_by_sym.get(s.upper(), delisted_by_sym.get(st, False))
        for s, st in zip(kept, kept_stems)
    ]

    holdout_bars = max(0, int(args.holdout_bars))
    if holdout_bars > 0:
        if holdout_bars >= prices.shape[0] - 10:
            raise SystemExit(
                f"--holdout-bars {holdout_bars} leaves too little discovery history ({prices.shape[0]} bars)"
            )
        holdout_start: int | None = prices.shape[0] - holdout_bars
        disc_prices = prices[:holdout_start]
        disc_dvs = dollar_volumes[:holdout_start]
        holdout_prices: np.ndarray | None = prices[holdout_start:]
    else:
        holdout_start = None
        disc_prices = prices
        disc_dvs = dollar_volumes
        holdout_prices = None

    _log(
        f"loaded panel {prices.shape[0]}x{prices.shape[1]} "
        f"(discovery={disc_prices.shape[0]}, holdout={holdout_bars}) | peak RSS {_peak_rss_gb():.2f} GB"
    )

    # Precompute discovery-only log returns & equal-weight market sums (zero holdout leakage)
    with np.errstate(divide="ignore", invalid="ignore"):
        disc_log_p = np.where(disc_prices > 0.0, np.log(disc_prices), np.nan)
    full_rets_disc = np.full(disc_prices.shape, np.nan, dtype=float)
    full_rets_disc[1:] = np.diff(disc_log_p, axis=0)
    fin_mask = np.isfinite(full_rets_disc)
    mkt_sum_disc = np.where(fin_mask, full_rets_disc, 0.0).sum(axis=1)
    mkt_count_disc = fin_mask.sum(axis=1)
    disc_mkt = np.full(disc_prices.shape[0], np.nan, dtype=float)
    ok_mkt = mkt_count_disc >= MIN_MARKET_BREADTH
    disc_mkt[ok_mkt] = mkt_sum_disc[ok_mkt] / mkt_count_disc[ok_mkt]

    if holdout_prices is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            h_log_p = np.where(prices > 0.0, np.log(prices), np.nan)
        full_rets_all = np.full(prices.shape, np.nan, dtype=float)
        full_rets_all[1:] = np.diff(h_log_p, axis=0)
        h_rets = full_rets_all[holdout_start:]
        h_fin = np.isfinite(h_rets)
        h_mkt_sum = np.where(h_fin, h_rets, 0.0).sum(axis=1)
        h_mkt_cnt = h_fin.sum(axis=1)
    else:
        h_rets = h_mkt_sum = h_mkt_cnt = None

    universe_eligibility, elig_by_year = _compute_universe_eligibility(
        prices,
        disc_prices,
        delist_idx,
        kept_stems,
        dup_pairs,
        requested_n=len(symbols),
        holdout_bars=holdout_bars,
        delisted_flags=delisted_flags,
    )

    db_path = out_dir / "v44_baseline.db"
    if args.fresh:
        _cleanup_db(db_path)

    layer = CardLayer.open(db_path)
    strata_out: list[dict[str, Any]] = []
    try:
        ledger = layer.ledger
        for family in families:
            for h_idx, h_key in enumerate(horizons):
                h_years = cfg.DECK_HORIZON_YEARS[h_key]
                scope_id = cfg.horizon_scope_for_years(h_years)
                req_bars = cfg.scope_T(scope_id)
                if disc_prices.shape[0] < req_bars:
                    raise SystemExit(
                        f"insufficient discovery history {disc_prices.shape[0]} < {req_bars} for {scope_id}"
                    )
                elig_idx = elig_by_year[h_years]
                if family == "pairs":
                    cand, panel_corr, n_univ_pairs = _select_pairs_candidates(
                        disc_prices,
                        elig_idx,
                        kept_stems,
                        dup_pairs,
                        required_bars=req_bars,
                        max_pairs=int(args.max_pairs),
                    )
                    max_form = max(
                        PAIRS_DEFAULTS["formation"],
                        max(int(v["formation"]) for v in cfg.s4_variant_grid(scope_id)),
                    )
                else:
                    ll_seed = int(args.seed) + h_idx * 1009 + 17
                    cand, panel_corr, n_univ_pairs = _select_lead_lag_candidates(
                        disc_prices,
                        disc_mkt,
                        elig_idx,
                        kept_stems,
                        dup_pairs,
                        required_bars=req_bars,
                        max_pairs=int(args.max_pairs),
                        seed=ll_seed,
                    )
                    max_form = max(
                        LEAD_LAG_DEFAULTS["formation"],
                        max(
                            int(v["formation"])
                            for v in cfg.s4_variant_grid_lead_lag(
                                LEAD_LAG_DEFAULTS["lag_bars"], scope_id
                            )
                        ),
                    )

                runner = GauntletRunner(
                    ledger,
                    seed=int(args.seed) + (0 if family == "pairs" else 10000) + h_idx * 101,
                    card_minter=layer.minter,
                    panel_corr=panel_corr,
                )
                ep = None
                if cand:
                    existing_ep = ledger.stratum_epoch_stats(scope_id, 1, family=family)
                    if existing_ep is not None:
                        runner.admission_epoch = 1
                        ep = existing_ep
                    else:
                        ep = runner.set_admission_epoch(
                            scope_id,
                            epoch=1,
                            m_trials=len(cand),
                            family=family,
                            detail={
                                "vintage": vintage[:16],
                                "n_candidate_pairs": len(cand),
                                "n_eligible_pairs_universe": n_univ_pairs,
                                "selection": (
                                    "top_abs_corr" if family == "pairs" else "uniform_random_pcg64"
                                ),
                            },
                        )

                _log(
                    f"stratum start: family={family} scope={scope_id} "
                    f"elig_stocks={len(elig_idx)} cand={len(cand)} "
                    f"n_eff={ep['n_eff']:.1f}" if ep else
                    f"stratum start: family={family} scope={scope_id} elig_stocks={len(elig_idx)} cand=0"
                )
                unique_t: list[float] = []
                killed_by_stage: Counter[str] = Counter()
                holdout_t_nets: list[float] = []
                params_run: list[dict[str, Any]] = []
                t_stratum = time.perf_counter()

                for k, (i, j) in enumerate(cand):
                    si, sj = kept[i], kept[j]
                    params = _build_params(
                        family,
                        scope_id,
                        si,
                        sj,
                        s2_B=int(args.s2_B),
                        holdout_bars=holdout_bars,
                    )
                    params_run.append(params)
                    pair_disc = disc_prices[:, [i, j]]
                    pair_delist = np.array(
                        [
                            min(int(delist_idx[i]), disc_prices.shape[0]),
                            min(int(delist_idx[j]), disc_prices.shape[0]),
                        ],
                        dtype=int,
                    )
                    disc_mask = s5stats.delist_mask(pair_disc, pair_delist) & (pair_disc > 0.0)
                    ws, we = s5stats.common_valid_window(disc_mask, require_active_end=True)
                    valid_disc = pair_disc[ws:we]
                    if valid_disc.shape[0] < req_bars:
                        continue
                    wb = min(int(valid_disc.shape[0] - req_bars), max_form)
                    eval_pair = valid_disc[-req_bars:]
                    s4_pair = valid_disc[-(req_bars + wb) :]
                    s4_dv = disc_dvs[ws:we, [i, j]][-(req_bars + wb) :]
                    prov = _horizon_provenance(scope_id, valid_disc.shape[0])

                    trial, cached, reg_dt = _register_trial(ledger, family, scope_id, params, vintage)
                    if cached:
                        t_row = ledger.get(trial.trial_id)
                        if t_row.verdict == "killed":
                            k_at = _infer_killed_at(ledger, trial.trial_id)
                            if k_at:
                                killed_by_stage[k_at] += 1
                        continue

                    # Holdout is strictly frozen out of discovery/walk-forward and
                    # only evaluated here for persistence on minted cards / summary.
                    holdout_baseline: dict[str, Any] | None = None
                    if holdout_prices is not None and holdout_start is not None:
                        hp = holdout_prices[:, [i, j]]
                        if family == "pairs":
                            finite_h = hp[np.all(np.isfinite(hp) & (hp > 0.0), axis=1)]
                            if finite_h.shape[0] >= 4:
                                holdout_baseline = first_run._holdout_baseline(
                                    finite_h,
                                    0,
                                    1,
                                    PAIRS_DEFAULTS["formation"],
                                    holdout_bars=holdout_bars,
                                    holdout_start_bar=holdout_start,
                                )
                        else:
                            h_rm = _leave_two_out_market(h_mkt_sum, h_mkt_cnt, h_rets, i, j)
                            holdout_baseline = _lead_lag_holdout_baseline(
                                hp,
                                h_rm,
                                lag_bars=LEAD_LAG_DEFAULTS["lag_bars"],
                                formation=LEAD_LAG_DEFAULTS["formation"],
                                open_z=LEAD_LAG_DEFAULTS["open_z"],
                                step=LEAD_LAG_DEFAULTS["step"],
                                holdout_bars=holdout_bars,
                                holdout_start_bar=holdout_start,
                            )

                    t0 = time.perf_counter()
                    if family == "pairs":
                        ps = first_run.pair_series(eval_pair, 0, 1, PAIRS_DEFAULTS["formation"])
                        _, hl_hat = stats.estimate_ar1(ps["spread"])
                        excess_s1 = stats.pairs_strategy_returns(
                            eval_pair,
                            formation=PAIRS_DEFAULTS["formation"],
                            open_z=PAIRS_DEFAULTS["open_z"],
                            close_z=PAIRS_DEFAULTS["close_z"],
                        )["gross"][PAIRS_DEFAULTS["formation"] :]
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
                            dollar_volumes=s4_dv,
                            scope_id=scope_id,
                            s2_B=int(args.s2_B),
                            formation=PAIRS_DEFAULTS["formation"],
                            open_z=PAIRS_DEFAULTS["open_z"],
                            close_z=PAIRS_DEFAULTS["close_z"],
                            warmup_bars=wb,
                            holdout_baseline=holdout_baseline,
                            horizon_provenance=prov,
                        )
                    else:
                        full_rm = _leave_two_out_market(
                            mkt_sum_disc, mkt_count_disc, full_rets_disc, i, j
                        )
                        s4_rm = full_rm[ws:we][-(req_bars + wb) :]
                        res = runner.run_lead_lag_gauntlet(
                            trial.trial_id,
                            prices=s4_pair,
                            dollar_volumes=s4_dv,
                            market_returns=s4_rm,
                            lag_bars=LEAD_LAG_DEFAULTS["lag_bars"],
                            hold_bars=LEAD_LAG_DEFAULTS["hold_bars"],
                            formation=LEAD_LAG_DEFAULTS["formation"],
                            open_z=LEAD_LAG_DEFAULTS["open_z"],
                            step=LEAD_LAG_DEFAULTS["step"],
                            scope_id=scope_id,
                            s2_B=int(args.s2_B),
                            warmup_bars=wb,
                            holdout_baseline=holdout_baseline,
                            horizon_provenance=prov,
                        )
                    dt = time.perf_counter() - t0 + reg_dt
                    unique_t.append(dt)

                    if res.get("verdict") == "killed":
                        k_at = str(res.get("killed_at") or "unknown")
                        killed_by_stage[k_at] += 1
                    elif res.get("card_id") is not None and holdout_baseline is not None:
                        t_h = holdout_baseline.get("t_net")
                        if t_h is not None and math.isfinite(float(t_h)):
                            holdout_t_nets.append(float(t_h))

                    if (k + 1) % 25 == 0 or (k + 1) == len(cand):
                        elapsed = time.perf_counter() - t_stratum
                        mean_s = float(np.mean(unique_t)) if unique_t else 0.0
                        _log(
                            f"  {family}/{h_key}: {k + 1}/{len(cand)} done | "
                            f"elapsed={elapsed:.1f}s | mean={mean_s:.3f}s/trial | "
                            f"peak_rss={_peak_rss_gb():.2f}GB"
                        )

                # Measure skip-list cached re-registration latency once per stratum
                t_re = time.perf_counter()
                for params in params_run:
                    _register_trial(ledger, family, scope_id, params, vintage)
                cached_rereg_s_total = time.perf_counter() - t_re

                summary = _summarize_stratum(
                    ledger,
                    layer,
                    family=family,
                    horizon=h_key,
                    scope_id=scope_id,
                    n_eligible_stocks=len(elig_idx),
                    n_eligible_pairs_universe=n_univ_pairs,
                    ep=ep,
                    unique_t=unique_t,
                    cached_rereg_s_total=cached_rereg_s_total,
                    n_rereg=len(params_run),
                    killed_by_stage=killed_by_stage,
                    holdout_t_nets=holdout_t_nets,
                )
                strata_out.append(summary)
                _log(
                    f"stratum done: {family}/{h_key} n={summary['n_trials']} "
                    f"kill={summary['killed']} surv={summary['survivors']} "
                    f"speedup={summary['cache_speedup_x']}x"
                )

        s6_decks = _evaluate_s6_decks(
            layer,
            horizons=horizons,
            families=families,
            vintage=vintage,
            disc_prices=disc_prices,
            disc_dvs=disc_dvs,
            delist_idx=delist_idx,
            full_rets_disc=full_rets_disc,
            mkt_sum_disc=mkt_sum_disc,
            mkt_count_disc=mkt_count_disc,
            kept_syms=kept,
            seed=int(args.seed),
        )
    finally:
        layer.close()

    payload: dict[str, Any] = {
        "engine_commit": _git_commit(),
        "engine_version": ENGINE_VERSION,
        "data_vintage": vintage,
        "asof": uni_asof,
        "peak_rss_gb": round(_peak_rss_gb(), 4),
        "wall_clock_total_s": round(time.perf_counter() - t_all, 3),
        "holdout_bars": int(holdout_bars),
        "s2_B": int(args.s2_B),
        "max_pairs": int(args.max_pairs),
        "max_universe": int(args.max_universe),
        "seed": int(args.seed),
        "universe_eligibility": universe_eligibility,
        "strata": strata_out,
        "s6_decks": s6_decks,
        "ran_utc": datetime.now(timezone.utc).isoformat(),
    }
    _assert_no_universe_tickers(payload, symbols)
    out_path = out_dir / "v44_baseline_summary.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _log(f"wrote {out_path} ({len(strata_out)} strata, {len(s6_decks)} S6 decks)")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--warehouse", required=True)
    ap.add_argument("--universe", required=True)
    ap.add_argument("--out-dir", default="trials/v44_baseline")
    ap.add_argument("--max-pairs", type=int, default=200)
    ap.add_argument("--max-universe", type=int, default=1000)
    ap.add_argument("--horizons", default="5y,10y,15y,25y")
    ap.add_argument("--families", default="pairs,lead_lag")
    ap.add_argument("--s2-B", type=int, default=1000)
    ap.add_argument("--holdout-bars", type=int, default=252)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fresh", action="store_true", help="delete existing v44_baseline.db before running")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_sweep(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Server-side runner for the SIFT gate-1 first personal trial run.

Scope: `free_1y_top1k` — top-1,000 PIT universe by dollar volume, window =
the last ~1 year of daily EOD (the ONLY window the EODHD free tier serves:
20 calls/day, past-1-year EOD, live quotes; deep history 403s — see
data/eodhd_client.py DeepHistoryBlocked). This run does NOT claim 5y/16y.

Pairs family: for each candidate pair (i, j) from the universe, the gauntlet
S0-S4 (+ automatic S5 at registry_depth when full-window data exists) runs
server-side against the warehouse parquet bars. Every trial is REGISTERED in
the append-only ledger (sift/registry) BEFORE any computation; re-registering
the identical (family, scope, params, data-vintage) is a skip-list hit that
reuses the trial_id and costs ~0 compute (measured and reported).

Measurements written to JSON (default trials/first-run-measurements.json):
  * wall-clock per unique trial vs per cached (skip-list) trial
  * EODHD API cost per unique vs cached trial (calls spent; cached = 0)
  * peak RSS and the corr-matrix allocation (N x N float64 bytes)
  * ledger dump summary (verdicts, survivor classes, stage pass/fail counts)

Hard rules (v3 scope doc section 12): server-side only, no raw data leaves the
server, scope is labeled honestly, 'SIFT does not trade'.

Usage:
    python3 -m sift.engine.first_run --warehouse <path> --universe <topN parquet>
        --ledger trials/ledger.db --max-pairs 2000 --measurements trials/first-run.json
        [--holdout-bars 252]

`--holdout-bars N` (default 252) locks the most recent N trading days out of
S0-S4 discovery/walk-forward; survivors are evaluated once on that frozen
holdout (the mint-time live-baseline, persisted on the minted card via
`--cards` — soundness #10). The holdout is never used for tuning.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/..")
    import importlib
    wh = importlib.import_module("data.warehouse")
    pit_universe = importlib.import_module("data.universe")
    from sift.cards import CardRegistry
    from sift.cards.minting import CardMinter
    from sift.gauntlet import config as cfg
    from sift.gauntlet import s5 as s5stats
    from sift.gauntlet import stats
    from sift.gauntlet.runner import GauntletRunner
    from sift.registry import Ledger
else:
    import importlib
    wh = importlib.import_module("data.warehouse")
    pit_universe = importlib.import_module("data.universe")
    from ..cards import CardRegistry  # type: ignore
    from ..cards.minting import CardMinter  # type: ignore
    from ..gauntlet import config as cfg  # type: ignore
    from ..gauntlet import s5 as s5stats  # type: ignore
    from ..gauntlet import stats  # type: ignore
    from ..gauntlet.runner import GauntletRunner  # type: ignore
    from ..registry import Ledger  # type: ignore

SCOPE_ID = "horizon_5y_top1k"
FAMILY = "pairs"
ENGINE_VERSION = "gate1-v4.4-first-run"

# v4.3 / v4.4: single production EODHD PIT vendor; yfinance/research_grade retired.
SOURCES = {
    "eodhd": {"vendor": "eodhd", "default_scope": "horizon_5y_top1k"},
}


def scope_id_for_source(source: str = "eodhd", window: str | None = None,
                        top_n: int | None = None,
                        horizon: str | None = "5y") -> str:
    """Derive the canonical v4.4 production scope id for EODHD PIT data."""
    del window, top_n
    if source not in SOURCES:
        raise ValueError(
            f"unsupported/retired --source {source!r}; expected one of {sorted(SOURCES)}"
        )
    if horizon is not None:
        h_key = str(horizon).strip().lower()
        if h_key not in cfg.DECK_HORIZON_YEARS:
            raise ValueError(
                f"unknown --horizon {horizon!r}; expected one of "
                f"{sorted(cfg.DECK_HORIZON_YEARS)}"
            )
        return cfg.horizon_scope_for_years(cfg.DECK_HORIZON_YEARS[h_key])
    return SOURCES[source]["default_scope"]


def log(msg: str) -> None:
    print(f"[first_run {datetime.now(timezone.utc).strftime('%H:%M:%S')}Z] {msg}", flush=True)


def peak_rss_bytes() -> int:
    # Linux: ru_maxrss is in kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


_SEG_SUFFIX_RE = re.compile(r"__seg\d+$", re.IGNORECASE)


def _parquet_base_stem(stem: str) -> str:
    return _SEG_SUFFIX_RE.sub("", str(stem or "").strip())


def load_price_matrix(
    warehouse_root: str,
    symbols: list[str],
    exchange: str = "US",
    *,
    date_bounds: dict[str, tuple[str, str]] | None = None,
) -> tuple[np.ndarray, list[str], dict]:
    """Load adjusted_close series for the given symbols from the warehouse,
    aligned on the union of trading dates (inner join on dates present for all
    symbols; missing cells are NaN and masked downstream). Returns
    (prices T x N, kept_symbols, info).

    Supports virtual internal-gap segment stems (``SYM__segN``) via
    ``date_bounds``.
    """
    frames = {}
    ex_suffix = f".{exchange.upper()}"
    bounds_map = {str(k).upper(): v for k, v in (date_bounds or {}).items()}
    for sym in symbols:
        raw_stem = sym[:-len(ex_suffix)] if sym.upper().endswith(ex_suffix) else sym
        base = _parquet_base_stem(raw_stem)
        df = wh.read_parquet(wh.eod_parquet_path(warehouse_root, exchange, base))
        if (df is None or df.empty) and base != sym:
            df = wh.read_parquet(wh.eod_parquet_path(warehouse_root, exchange, _parquet_base_stem(sym)))
        if df is None or df.empty:
            continue
        s = df.set_index("date")["adjusted_close"].astype(float)
        seg_bounds = bounds_map.get(sym.upper()) or bounds_map.get(raw_stem.upper())
        if seg_bounds is not None:
            b_lo, b_hi = seg_bounds
            idx_str = s.index.astype(str).str.slice(0, 10)
            s = s[(idx_str >= b_lo) & (idx_str <= b_hi)]
        if not s.empty:
            frames[sym] = s
    if not frames:
        return np.zeros((0, 0)), [], {"loaded": 0}
    panel = pd.DataFrame(frames).sort_index()
    # Align on the COMMON trading-date window of the kept symbols: a strict
    # full-panel dropna() is empty as soon as one of N names IPO'd later (or
    # has a single missing bar) inside the window, so instead drop the symbols
    # that do not span the window and inner-join on the dates all remaining
    # symbols share. Still no look-ahead: only dates every kept symbol has.
    min_bars = max(2, int(0.5 * panel.shape[0]))
    counts = panel.count()
    spanning = counts[counts >= min_bars].index.tolist()
    if len(spanning) < 2:
        # fall back to the top-2 by bar count so a degenerate universe still runs
        spanning = counts.sort_values(ascending=False).index.tolist()[:2]
    panel = panel[spanning]
    first_valid = panel.apply(lambda c: c.first_valid_index())
    last_valid = panel.apply(lambda c: c.last_valid_index())
    lo, hi = first_valid.max(), last_valid.min()
    if pd.isna(lo) or pd.isna(hi) or lo > hi:
        return np.zeros((0, 0)), [], {"loaded": len(frames), "dates": 0}
    panel = panel.loc[lo:hi].dropna()
    if panel.empty:
        return np.zeros((0, 0)), [], {"loaded": len(frames), "dates": 0}
    kept = list(panel.columns)
    return panel.to_numpy(dtype=float), kept, {"loaded": len(frames), "kept": len(kept), "dates": int(panel.shape[0])}


def corr_matrix(returns: np.ndarray) -> np.ndarray:
    """Full Pearson corr matrix of per-bar log returns (N x N float64).
    Memory measured explicitly: N*N*8 bytes."""
    return np.corrcoef(returns, rowvar=False)


def pair_series(prices: np.ndarray, i: int, j: int, formation: int) -> dict:
    """Build the per-bar series for pair (i, j) from a T x N price matrix:
    hedge via OLS on log prices over the formation window, spread = log(y) -
    beta*log(x), spread returns, and the walk-forward net returns used by S4.
    All no-look-ahead (estimates use only bars <= t)."""
    x = prices[:, i]
    y = prices[:, j]
    lx, ly = np.log(x), np.log(y)
    T = len(x)
    beta = stats.ols_hedge_ratio(lx[:formation], ly[:formation]) if formation <= T else float("nan")
    spread = ly - beta * lx
    rs = np.zeros(T)
    rs[1:] = np.diff(spread)
    # soundness #9: real warehouse prices -> per-name data-driven half-spreads
    # (Roll) instead of the flagged 100 bps placeholder; two-leg cost, fill-bar
    # timing and live slippage are applied inside walk_forward_returns.
    wf = stats.walk_forward_returns(prices[:, [i, j]], formation=formation,
                                    half_spreads="roll")
    return {"beta": beta, "beta_levels": stats.ols_hedge_ratio(x, y),
            "spread": spread, "spread_returns": rs, "net": wf["net"]}


def _holdout_baseline(holdout_prices: np.ndarray, i: int, j: int, formation: int,
                      *, holdout_bars: int, holdout_start_bar: int) -> dict | None:
    """Measure the frozen-holdout live-baseline for pair (i, j) ONCE
    (soundness #10): walk-forward net returns on the locked holdout bars
    -> t_net and annualized Sharpe. Returns None when the holdout has too
    few usable bars (never fabricates a baseline). Evaluation-only: the
    holdout never entered discovery/walk-forward."""
    if holdout_prices is None or holdout_prices.shape[0] < 4:
        return None
    # formation capped at a quarter of the holdout so at least one full
    # walk-forward block (formation + step) is traded inside the holdout —
    # a formation of half the holdout leaves only the formation window and
    # zero traded blocks (baseline would be a fabricated all-zero).
    form = min(formation, max(2, holdout_prices.shape[0] // 4))
    wf_h = stats.walk_forward_returns(holdout_prices[:, [i, j]], formation=form,
                                      half_spreads="roll")
    net_h = wf_h["net"]
    net_h = net_h[np.isfinite(net_h)]
    if net_h.size < 2:
        return None
    return {
        "t_net": float(stats.t_stat_sharpe(net_h)),
        "sr_ann": float(stats.sharpe_ratio(net_h)),
        "holdout_bars": int(holdout_bars),
        "holdout_start_bar": int(holdout_start_bar),
        "holdout_net_bars": int(net_h.size),
    }


def register_trial(ledger: Ledger, params: dict, vintage: str, provenance: str = "operator_sweep",
                   scope_id: str = SCOPE_ID) -> tuple:
    """Register BEFORE any computation (v3 section 5). Returns (trial, cached: bool)."""
    existing = ledger.con.execute(
        "SELECT trial_id FROM trial WHERE family=? AND scope_id=? AND config_hash=? AND data_vintage_hash=?",
        (FAMILY, scope_id, __import__("sift.registry", fromlist=["config_hash_of"]).config_hash_of(params), vintage),
    ).fetchone()
    t0 = time.perf_counter()
    trial = ledger.register(FAMILY, scope_id, params, vintage, provenance=provenance,
                            engine_version=ENGINE_VERSION, discoverer_handle="operator")
    dt = time.perf_counter() - t0
    return trial, (existing is not None), dt


def _stem_upper(sym: str, exchange: str = "US") -> str:
    ex_suffix = f".{exchange.upper()}"
    s = str(sym or "").strip().upper()
    return s[:-len(ex_suffix)] if s.endswith(ex_suffix) else s


def _resolve_asof_dup_file(uroot: str, raw_path: str) -> str:
    cand = raw_path if os.path.isabs(raw_path) else os.path.join(uroot, raw_path)
    resolved = os.path.realpath(cand)
    if not resolved.startswith(uroot + os.sep) or not os.path.isfile(resolved):
        raise SystemExit(
            f"refusing to run: declared duplicate-history cluster file missing or "
            f"outside universe directory ({raw_path!r})"
        )
    return resolved


def _load_duplicate_cluster_pairs(
    warehouse_root: str, exchange: str = "US", *, asof: str | None = None
) -> frozenset[tuple[str, str]]:
    """Load forbidden intra-cluster duplicate pairs keyed to ``asof`` (fail-closed)."""
    uroot = os.path.realpath(os.path.join(warehouse_root, "universe"))
    manifest = wh.read_json(os.path.join(uroot, "manifest.json"))
    dup_file: str | None = None
    expected_asof = str(asof)[:10] if asof else None

    if isinstance(manifest, dict):
        m_asof = str(manifest.get("asof") or "")[:10]
        if expected_asof is None or m_asof == expected_asof:
            dup_meta = manifest.get("duplicate_history_clusters")
            if isinstance(dup_meta, dict):
                dup_raw = dup_meta.get("path")
                dup_cnt = int(dup_meta.get("clusters_count") or 0)
                if dup_raw or dup_cnt > 0:
                    if not isinstance(dup_raw, str) or not dup_raw.strip():
                        raise SystemExit(
                            "refusing to run: manifest declares duplicate_history_clusters "
                            "without a valid path"
                        )
                    dup_file = _resolve_asof_dup_file(uroot, dup_raw)

    if dup_file is None and expected_asof is not None:
        direct_cand = os.path.join(uroot, f"duplicate_clusters_{expected_asof}.json")
        if os.path.exists(direct_cand):
            dup_file = _resolve_asof_dup_file(uroot, direct_cand)

    if dup_file is None:
        return frozenset()

    try:
        payload = wh.read_json(dup_file)
    except Exception as exc:
        raise SystemExit(
            f"refusing to run: unreadable duplicate-cluster file {dup_file!r}: {exc}"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("clusters"), list):
        raise SystemExit(f"refusing to run: malformed duplicate-cluster file {dup_file!r}")
    file_asof = payload.get("asof")
    if expected_asof and file_asof is not None and str(file_asof).strip()[:10] != expected_asof:
        raise SystemExit(
            f"refusing to run: duplicate-cluster file asof mismatch ({file_asof!r} != {expected_asof!r})"
        )

    pairs: set[tuple[str, str]] = set()
    for cluster in payload["clusters"]:
        if not isinstance(cluster, list):
            continue
        stems = sorted({_stem_upper(str(s), exchange) for s in cluster if str(s).strip()})
        for a in range(len(stems)):
            for b in range(a + 1, len(stems)):
                pairs.add((stems[a], stems[b]))
    return frozenset(pairs)


def _dedup_panel_indices(
    kept_stems: list[str],
    dup_pairs: frozenset[tuple[str, str]],
) -> list[int]:
    n = len(kept_stems)
    if n < 2:
        return list(range(n))
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    by_base: dict[str, list[int]] = {}
    by_stem: dict[str, list[int]] = {}
    for idx, st in enumerate(kept_stems):
        by_base.setdefault(_parquet_base_stem(st).upper(), []).append(idx)
        by_stem.setdefault(st, []).append(idx)
    for idxs in by_base.values():
        for k in range(1, len(idxs)):
            _union(idxs[0], idxs[k])
    for sa, sb in dup_pairs:
        idxs_a = by_stem.get(sa)
        idxs_b = by_stem.get(sb)
        if idxs_a and idxs_b:
            for ia in idxs_a:
                for ib in idxs_b:
                    _union(ia, ib)
    seen: set[int] = set()
    reps = []
    for idx in range(n):
        r = _find(idx)
        if r not in seen:
            seen.add(r)
            reps.append(idx)
    return reps if len(reps) >= 2 else list(range(n))


def run_pairs(warehouse_root: str, universe_path: str, ledger_path: str,
              max_pairs: int, formation: int, s2_B: int, measurements_path: str,
              exchange: str = "US", max_universe: int = 1000,
              source: str = "eodhd",
              horizon: str | None = "5y",
              holdout_bars: int = 0,
              cards_path: str | None = None) -> dict:
    t_start = time.perf_counter()
    vintage = wh.read_vintage(warehouse_root) or "no-vintage"
    is_research_wh, _ = pit_universe.vintage_is_research(warehouse_root)
    if is_research_wh:
        raise SystemExit("refusing to run on retired research-grade/yfinance warehouse vintage")
    scope_id = scope_id_for_source(source, horizon=horizon)
    required_bars = cfg.scope_T(scope_id)
    log(f"data vintage: {vintage[:16]}…  scope={scope_id} family={FAMILY} source={source}")

    uni = pd.read_parquet(universe_path)
    uni_slice = uni.iloc[:max_universe]
    symbols = [s for s in uni_slice["symbol"].tolist()]
    uni_asof: str | None = None
    if "asof" in uni_slice.columns and not uni_slice["asof"].dropna().empty:
        uni_asof = str(uni_slice["asof"].dropna().iloc[0]).strip()[:10]
    else:
        m_asof = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(universe_path))
        if m_asof:
            uni_asof = m_asof.group(1)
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
    log(f"universe: {len(symbols)} symbols from {os.path.basename(universe_path)}")

    dup_pairs = _load_duplicate_cluster_pairs(
        warehouse_root, exchange, asof=uni_asof
    )
    prices, kept, info = load_price_matrix(
        warehouse_root, symbols, exchange, date_bounds=date_bounds
    )
    log(f"price matrix: {prices.shape[0]} bars x {prices.shape[1]} symbols ({info})")
    if prices.shape[1] < 2:
        raise SystemExit("need at least 2 symbols with overlapping bars")

    # -- 12m HOLDOUT (locked, never used for tuning) --------------------------
    holdout_start = None
    holdout = None
    if holdout_bars and holdout_bars > 0:
        if holdout_bars >= prices.shape[0] - formation - 2:
            raise SystemExit(
                f"--holdout-bars {holdout_bars} leaves too little discovery window "
                f"({prices.shape[0]} bars, formation {formation})"
            )
        holdout_start = prices.shape[0] - holdout_bars
        holdout = prices[holdout_start:]
        discovery_prices = prices[:holdout_start]
        log(f"holdout locked: last {holdout_bars} bars frozen out of discovery/"
            f"walk-forward (discovery window {discovery_prices.shape[0]} bars, "
            f"holdout {holdout.shape[0]} bars) — holdout is evaluation-only, "
            f"never used for tuning")
    else:
        discovery_prices = prices
    if discovery_prices.shape[0] < required_bars:
        raise SystemExit(
            f"insufficient discovery history {discovery_prices.shape[0]} < required "
            f"{required_bars} for scope {scope_id}"
        )

    disc_slice = discovery_prices[-required_bars:]
    rets = np.zeros_like(disc_slice)
    rets[1:] = np.diff(np.log(disc_slice), axis=0)
    corr = corr_matrix(rets[1:])
    kept_stems = [_stem_upper(s, exchange) for s in kept]
    rep_idx = _dedup_panel_indices(kept_stems, dup_pairs)
    panel_corr = corr_matrix(rets[1:, rep_idx]) if len(rep_idx) < len(kept_stems) else corr
    n = corr.shape[0]
    corr_bytes = n * n * 8
    log(f"corr matrix: {n}x{n} float64 = {corr_bytes/1e6:.1f} MB (measured allocation); "
        f"peak RSS so far {peak_rss_bytes()/1e9:.2f} GB")

    # candidate pairs: rank by |corr| descending, take top max_pairs (screening
    # stage — the pairs family's discovery step), skipping any copied-history
    # duplicate cluster pairs or same-base segments.
    iu = np.triu_indices(n, k=1)
    cvals = corr[iu]
    order = np.argsort(-np.abs(np.nan_to_num(cvals)))
    cand = []
    skipped_dup = 0
    for k in order:
        if len(cand) >= max_pairs:
            break
        i_idx, j_idx = int(iu[0][k]), int(iu[1][k])
        a, b = kept_stems[i_idx], kept_stems[j_idx]
        if _parquet_base_stem(a) == _parquet_base_stem(b) or (
            dup_pairs and ((a, b) in dup_pairs or (b, a) in dup_pairs)
        ):
            skipped_dup += 1
            continue
        cand.append((i_idx, j_idx))
    log(f"candidate pairs: {len(cand)} (top by |corr|; skipped {skipped_dup} duplicate-history pair(s))")

    ledger = Ledger(ledger_path)
    # soundness #10: wire the card layer so survivors actually mint (the
    # engine previously wired no CardMinter at all) and the frozen-holdout
    # live-baseline computed below is persisted on the minted card.
    cards_reg = CardRegistry(cards_path) if cards_path else None
    card_minter = CardMinter(ledger, cards_reg) if cards_reg is not None else None
    runner = GauntletRunner(ledger, seed=20261115, card_minter=card_minter,
                            panel_corr=panel_corr)
    # sift #59: pre-register (freeze) the evaluation epoch's admission
    # denominator BEFORE any trial runs. The pairs stratum's trials share
    # the panel's assets, so they are correlated; the DSR benchmark must use
    # the A.3 implied independent N, not the raw candidate count. M is the
    # pre-registered candidate-pair count (len(cand)), so every trial in the
    # epoch faces the SAME frozen bar regardless of run order (previously N
    # was read at evaluation time: 17k/118k/135k/166k for the 4 survivors).
    ep = runner.set_admission_epoch(scope_id, epoch=1, m_trials=len(cand),
                                    detail={"vintage": vintage[:16],
                                            "n_candidate_pairs": len(cand)})
    log(f"sift #59: admission epoch frozen: scope={scope_id} epoch=1 "
        f"M={ep['n_eff_raw']} rho_bar={ep['rho_bar']:.6f} "
        f"n_eff={ep['n_eff']:.1f} method={ep['method']}")
    calls_before = 0
    calls_state = os.path.join(warehouse_root, "state", "calls.json")
    if os.path.exists(calls_state):
        calls_before = json.load(open(calls_state)).get("calls_today", 0)

    unique_t, cached_t = [], []
    unique_cost_calls, cached_cost_calls = [], []
    rows = []
    holdout_rows = []
    max_form = max(
        int(formation),
        max(int(v["formation"]) for v in cfg.s4_variant_grid(scope_id)),
    )
    h_years = cfg.horizon_years(scope_id)
    for k, (i, j) in enumerate(cand):
        si, sj = kept[i], kept[j]
        params = {"pair": [si, sj], "formation": formation, "s2_B": s2_B,
                  "open_z": 2.0, "close_z": 0.5, "family": FAMILY, "scope": scope_id}
        if holdout_start is not None:
            # the skip-list key carries the holdout so a holdout run can never
            # collide with a full-window run of the same pair
            params["holdout_bars"] = int(holdout_bars)
        pair_disc = discovery_prices[:, [i, j]]
        disc_mask = s5stats.delist_mask(pair_disc)
        w_start, w_end = s5stats.common_valid_window(
            disc_mask, require_active_end=True
        )
        valid_disc = pair_disc[w_start:w_end]
        if valid_disc.shape[0] < required_bars:
            continue
        wb = min(valid_disc.shape[0] - required_bars, max_form)
        s4_pair = valid_disc[-(required_bars + wb):]
        eval_pair = valid_disc[-required_bars:]
        avail_horizons = [
            h for h in (5, 10, 15, 25)
            if valid_disc.shape[0] >= h * cfg.BARS_PER_YEAR
        ]
        if h_years == 25:
            h_status = "full_depth"
        elif h_years is not None and any(h > h_years for h in avail_horizons):
            h_status = "deeper_available"
        else:
            h_status = "listing_limited"
        horizon_provenance = {
            "horizon_years": h_years,
            "available_horizons": avail_horizons,
            "history_status": h_status,
        }
        trial, cached, reg_dt = register_trial(ledger, params, vintage, scope_id=scope_id)
        t0 = time.perf_counter()
        if cached:
            # skip-list hit: identical trial already registered+run — no compute
            cached_t.append(time.perf_counter() - t0 + reg_dt)
            cached_cost_calls.append(0.0)
            rows.append({"pair": [si, sj], "trial_id": trial.trial_id, "cached": True,
                         "wall_s": cached_t[-1], "calls": 0.0,
                         "verdict": ledger.get(trial.trial_id).verdict})
            continue
        ps = pair_series(eval_pair, 0, 1, formation)
        # soundness #10: compute the frozen-holdout live-baseline BEFORE the
        # gauntlet runs so it can be persisted on the minted card (the holdout
        # is evaluation-only: it is measured once here, never read by S0-S4).
        holdout_baseline = None
        if holdout is not None:
            hb = _holdout_baseline(holdout, i, j, formation,
                                   holdout_bars=int(holdout_bars),
                                   holdout_start_bar=int(holdout_start))
            if hb is not None:
                holdout_baseline = hb
        _, hl_hat = stats.estimate_ar1(ps["spread"])
        excess_s1 = stats.pairs_strategy_returns(
            eval_pair, formation=formation, open_z=2.0, close_z=0.5
        )["gross"][formation:]
        res = runner.run_gauntlet(
            trial.trial_id,
            fixture_x=eval_pair[:, 0], fixture_y=eval_pair[:, 1],
            beta_true=ps["beta_levels"], half_life_true=hl_hat if math.isfinite(hl_hat) else 1e9,
            fixture_spread=ps["spread"],
            excess_returns=excess_s1,
            perm_series=ps["spread_returns"][1:],
            perm_statistic_fn=stats.mean_reversion_stat,
            prices=s4_pair,
            scope_id=scope_id,
            s2_B=s2_B,
            formation=formation,
            open_z=2.0,
            close_z=0.5,
            warmup_bars=wb,
            holdout_baseline=holdout_baseline,
            horizon_provenance=horizon_provenance,
        )
        dt = time.perf_counter() - t0 + reg_dt
        unique_t.append(dt)
        calls_state_now = json.load(open(calls_state)).get("calls_today", calls_before) if os.path.exists(calls_state) else calls_before
        unique_cost_calls.append(float(calls_state_now - calls_before))
        calls_before = calls_state_now
        v = res
        rows.append({"pair": [si, sj], "trial_id": trial.trial_id, "cached": False,
                     "wall_s": dt, "calls": 0.0,
                     "verdict": v["verdict"], "survivor_class": v["survivor_class"],
                     "killed_at": v.get("killed_at"),
                     "card_id": v.get("card_id"),
                     "s4_score": v.get("s4_score"),
                     "stages": {s.stage: s.status for s in v["stages"]}})
        # -- frozen-holdout evaluation of survivors (ONCE, evaluation only) --
        # The holdout bars never entered S0-S4 discovery/walk-forward above.
        # A survivor is measured exactly once on the frozen holdout; that
        # frozen-holdout result is the mint-time live-baseline, NOW persisted
        # on the minted card (soundness #10: previously it went to the
        # measurements JSON only). The holdout is never used for tuning.
        if holdout is not None and v["verdict"] == "survivor":
            hb = holdout_baseline or _holdout_baseline(
                holdout, i, j, formation,
                holdout_bars=int(holdout_bars), holdout_start_bar=int(holdout_start))
            if hb is not None:
                form_h = min(formation, max(2, holdout.shape[0] // 4))
                wf_h = stats.walk_forward_returns(holdout[:, [i, j]],
                                                  formation=form_h,
                                                  half_spreads="roll")
                net_h = wf_h["net"]
                net_h = net_h[np.isfinite(net_h)]
                t_net_h = stats.t_stat_sharpe(net_h) if net_h.size >= 2 else None
                sr_ann_h = stats.sharpe_ratio(net_h) if net_h.size >= 2 else None
                holdout_rows.append({
                    "pair": [si, sj], "trial_id": trial.trial_id,
                    "holdout_bars": int(holdout_bars),
                    "holdout_start_bar": int(holdout_start),
                    "holdout_net_bars": int(net_h.size),
                    "holdout_t_net": t_net_h,
                    "holdout_sr_ann": sr_ann_h,
                    "card_id": v.get("card_id"),
                    "baseline_persisted_on_card": bool(v.get("card_id")) and hb is not None,
                    "survivor_class": v["survivor_class"],
                    "note": "frozen-holdout evaluation of a survivor — mint-time "
                            "live-baseline, persisted on the card (soundness #10); "
                            "the holdout was never used for tuning",
                })
        if (k + 1) % 50 == 0:
            log(f"  {k+1}/{len(cand)} pairs done | unique mean {np.mean(unique_t):.3f}s | "
                f"cached mean {np.mean(cached_t) if cached_t else 0:.5f}s | peak RSS {peak_rss_bytes()/1e9:.2f} GB")

    t_total = time.perf_counter() - t_start
    # re-register every pair once more to measure the cached path honestly
    t0 = time.perf_counter()
    for r in rows:
        params = {"pair": r["pair"], "formation": formation, "s2_B": s2_B,
                  "open_z": 2.0, "close_z": 0.5, "family": FAMILY, "scope": scope_id}
        if holdout_start is not None:
            params["holdout_bars"] = int(holdout_bars)
        register_trial(ledger, params, vintage, scope_id=scope_id)
    cached_rereg_s = time.perf_counter() - t0

    calls_after = json.load(open(calls_state)).get("calls_today", calls_before) if os.path.exists(calls_state) else calls_before
    summary = ledger_summary(ledger)
    meas = {
        "scope": scope_id, "family": FAMILY, "data_vintage": vintage,
        "source": source,
        "window_bars": int(prices.shape[0]), "universe_size": int(prices.shape[1]),
        "discovery_bars": int(required_bars),
        "holdout_bars": int(holdout_bars) if holdout_start is not None else 0,
        "holdout_start_bar": int(holdout_start) if holdout_start is not None else None,
        "holdout_rows": holdout_rows,
        "n_pairs": len(cand),
        "wall_clock_total_s": t_total,
        "unique_trials": len(unique_t),
        "unique_wall_s_mean": float(np.mean(unique_t)) if unique_t else 0.0,
        "unique_wall_s_total": float(sum(unique_t)),
        "cached_trials": len(cached_t) + len(rows),  # all re-registered
        "cached_wall_s_mean_rereg": cached_rereg_s / max(1, len(rows)),
        "cached_wall_s_mean": float(np.mean(cached_t)) if cached_t else 0.0,
        "eodhd_calls_total": calls_after,
        "eodhd_calls_per_unique_trial_mean": float(np.mean(unique_cost_calls)) if unique_cost_calls else 0.0,
        "eodhd_calls_per_cached_trial": 0.0,
        "corr_matrix_bytes": int(corr_bytes), "corr_matrix_mb": corr_bytes / 1e6,
        "corr_matrix_n": int(n),
        "admission_epoch": ep,   # sift #59: frozen A.3 denominator (M, rho_bar, n_eff)
        "peak_rss_bytes": peak_rss_bytes(), "peak_rss_gb": peak_rss_bytes() / 1e9,
        "ledger": summary,
        "rows": rows,
        "ran_utc": datetime.now(timezone.utc).isoformat(),
        "note": f"v4.4 canonical EODHD PIT multi-horizon run ({scope_id}, {required_bars} discovery bars).",
    }
    os.makedirs(os.path.dirname(measurements_path), exist_ok=True)
    with open(measurements_path, "w") as f:
        json.dump(meas, f, indent=2, default=str)
    if cards_reg is not None:
        cards_reg.close()
    ledger.close()
    log(f"done in {t_total:.1f}s | unique mean {meas['unique_wall_s_mean']:.3f}s | "
        f"cached re-register mean {meas['cached_wall_s_mean_rereg']*1e3:.2f}ms | "
        f"corr {meas['corr_matrix_mb']:.1f}MB | peak RSS {meas['peak_rss_gb']:.2f}GB | "
        f"calls {calls_after}")
    return meas


def ledger_summary(ledger: Ledger) -> dict:
    con = ledger.con
    trials = con.execute("SELECT verdict, survivor_class, COUNT(*) c FROM trial GROUP BY verdict, survivor_class").fetchall()
    stages = con.execute("SELECT stage, status, COUNT(*) c FROM stage_result GROUP BY stage, status ORDER BY stage, status").fetchall()
    strata = con.execute(
        "SELECT family, scope_id, n_trials, var_stat FROM stratum_stats"
    ).fetchall()
    return {
        "by_verdict_class": [dict(r) for r in trials],
        "stages": [dict(r) for r in stages],
        "strata": [dict(r) for r in strata],
        "total_trials": con.execute("SELECT COUNT(*) FROM trial").fetchone()[0],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--warehouse", required=True)
    ap.add_argument("--universe", required=True, help="topN PIT parquet from data/universe.py")
    ap.add_argument("--ledger", default="trials/ledger.db")
    ap.add_argument("--measurements", default="trials/first-run-measurements.json")
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--max-universe", type=int, default=1000)
    ap.add_argument("--formation", type=int, default=60)
    ap.add_argument("--s2-B", type=int, default=cfg.S2_B)
    ap.add_argument("--source", default="eodhd", choices=sorted(SOURCES),
                    help="data source: 'eodhd' (production PIT vendor)")
    ap.add_argument("--horizon", default="5y", choices=["5y", "10y", "15y", "25y"],
                    help="v4.4 canonical EODHD multi-horizon scope (5y/10y/15y/25y -> horizon_<H>_top1k)")
    ap.add_argument("--holdout-bars", type=int, default=252,
                    help="lock the most recent N trading days out of S0-S4 "
                         "discovery/walk-forward; survivors are evaluated ONCE on "
                         "that frozen holdout (the mint-time live-baseline, "
                         "persisted on the card — soundness #10). The holdout is "
                         "NEVER used for tuning. "
                         "0 disables the holdout (full window, legacy behavior). "
                         "Default 252 (12 months of trading days).")
    ap.add_argument("--cards", default=None,
                    help="optional card-registry DB path (e.g. trials/cards.db): "
                         "when set, the engine wires a CardMinter so survivors "
                         "mint cards (cards_v4_1 flag) and the frozen-holdout "
                         "live-baseline is persisted on each minted card")
    args = ap.parse_args(argv)
    run_pairs(args.warehouse, args.universe, args.ledger, args.max_pairs,
              args.formation, args.s2_B, args.measurements, max_universe=args.max_universe,
              source=args.source, horizon=args.horizon,
              holdout_bars=args.holdout_bars, cards_path=args.cards)
    return 0


if __name__ == "__main__":
    sys.exit(main())

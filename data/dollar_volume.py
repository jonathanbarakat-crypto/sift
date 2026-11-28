"""Split-consistent, PIT-invariant dollar volume and per-bar data-quality screens.

EODHD EOD API convention (https://eodhd.com/help/methodology):
  * ``open, high, low, close`` are RAW traded prices (unadjusted for splits or
    dividends).
  * ``adjusted_close`` is adjusted for BOTH splits and dividends (CRSP method).
  * ``volume`` is adjusted for SPLITS ONLY.

EODHD explicitly warns: *"Multiply volume, which is split-adjusted, by a
split-adjusted price. Do not multiply it by raw close or by adjusted_close."*

  * ``close * volume`` mixes raw price with split-adjusted volume, inflating
    historical dollar volume by the cumulative forward-split factor (AAPL 28x
    pre-2014) and leaking post-asof splits into historical rankings.
  * ``adjusted_close * volume`` mixes dividend-deflated price with volume that
    is not dividend-adjusted — deflating dividend payers 1.5x–3x over deep
    history (WMT, T, MO, KO, VZ, XOM), leaking post-asof dividends into PIT
    rankings, AND blowing up reverse-split names whose EODHD volume series was
    not restated consistently (e.g. SOS.US ranked #2 at $13.8B/day).

Canonical basis implemented here:
  1. Fetch historical split events from ``GET /api/splits/{SYMBOL}`` (included
     in the ``EOD Historical Data — All World`` paid plan at 1 call/ticker,
     cached under ``warehouse/splits/<EX>/<SYMBOL>.json``).
  2. For each bar date ``t``, compute the cumulative split factor from ``t`` to
     the vintage end: ``S(t) = prod_{split_date > t} (new / old)``.
  3. Compute ``split_adjusted_close(t) = close(t) / S(t)`` and
     ``dollar_volume(t) = split_adjusted_close(t) * volume(t)``.
     When EODHD's ``volume`` is split-adjusted by ``S(t)``, ``S(t)`` cancels
     exactly and recovers true historical traded dollar volume
     ``P_raw(t) * V_raw(t)`` — dividend-unbiased and strictly PIT-invariant.
  4. Verify split-vs-volume continuity empirically across every meaningful split
     event (catching EODHD vendor bugs like SOS.US where reverse splits adjusted
     price but left volume unadjusted) and run per-bar data-quality screens
     (catching single-bar ``999999.9999`` sentinels, ``PROSY``-style unsplit
     scale breaks, and missing split tables) without falsely quarantining high
     nominal prices (``BRK-A``) or heavily forward-split historical winners
     (early ``NVDA``).
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

DOLLAR_VOLUME_BASIS = "split_adjusted_close * volume"

# Per-bar and split-consistency screen thresholds (pre-registered).
EODHD_SENTINEL_PRICE = 999_999.9999
EODHD_SENTINEL_TOL = 0.01
MAX_SINGLE_DAY_PRICE_MULT = 10.0
MAX_SINGLE_BAR_DV_PRE_2010_USD = 25_000_000_000.0   # $25B cap (2000-2009)
MAX_SINGLE_BAR_DV_2010_2017_USD = 45_000_000_000.0  # $45B cap (2010-2017)
MAX_SINGLE_BAR_DOLLAR_VOLUME_USD = 250_000_000_000.0  # $250B cap (2018+)
MIN_MEDIAN_RAW_CLOSE_USD = 0.10

# Split-vs-volume & split-price continuity check thresholds.
SPLIT_CHECK_MIN_RATIO = 1.5
SPLIT_CHECK_WINDOW_BARS = 20
SPLIT_VOLUME_MIN_JUMP_FWD = 2.5
SPLIT_VOLUME_MIN_JUMP_REV = 2.5
SPLIT_VOLUME_SCORE_TOL = 0.40
SPLIT_VOLUME_REV_MIN_SCORE = 0.50
SPLIT_VOLUME_REV_MAX_SCORE_SLOPE = 0.45
SPLIT_VOLUME_REV_MAX_SCORE_EXCESS = 0.85
SPLIT_PARTIAL_REV_MAX_RATIO = 0.10
SPLIT_PARTIAL_REV_MIN_PRE_BARS = 40
SPLIT_PARTIAL_REV_MIN_POST_BARS = 10
SPLIT_PARTIAL_REV_MIN_DV_MULT = 15.0
SPLIT_PARTIAL_REV_STEP_WINDOW = 10
SPLIT_PARTIAL_REV_MIN_INTERNAL_STEP = 5.0
MAX_SPLIT_EXDATE_PRICE_MULT = 2.5
SPLIT_PHANTOM_MIN_ALIGNED_FRAC = 0.35
SPLIT_PHANTOM_MAX_GAP_DAYS = 14

# Foreign-exchange calendar contamination thresholds (US trading days that are
# major non-US market holidays: Dec 26 Boxing Day & UK substitute Boxing Day,
# May 1 Labour Day, Easter Monday, UK Early May Bank Holiday + VE Day, UK
# Summer Bank Holiday, plus positive active trading on US-only holidays).
FOREIGN_CAL_MIN_HOLIDAYS = 3
FOREIGN_CAL_UK_MIN_HOLIDAYS = 4
FOREIGN_CAL_MIN_MISS_FRAC = 0.80
FOREIGN_CAL_MIN_US_HOLIDAYS = 3
FOREIGN_CAL_MIN_US_HOLIDAY_FRAC = 0.25
FOREIGN_CAL_MIN_EXCESS_MISS = 0.50
FOREIGN_CAL_LOCAL_ACTIVITY_DAYS = 3
FOREIGN_CAL_INTERIOR_SIDE_DAYS = 5
FOREIGN_CAL_BASELINE_WINDOW_DAYS = 10

# Internal dormancy / ticker-reuse gap threshold (calendar days between
# consecutive trading bars; catches recycled tickers like WORK/SLW/BFT while
# leaving wide margin above 9/11 (6d) and Hurricane Sandy (4d) closures).
MAX_INTERNAL_GAP_CALENDAR_DAYS = 90

# Isolated single-bar volume/DV print-glitch screen (causal rolling 60-bar
# median; skips initial 20 IPO bars aligned with min_periods so legitimate IPO
# surges never trip it).
# Calibrated above genuine S&P 500 inclusions (205x), M&A closes (76x), and
# meme squeezes (256x–328x) while catching microcap fat-finger prints >= $1B USD.
SINGLE_BAR_SPIKE_MULT = 500.0
SINGLE_BAR_SPIKE_MIN_DV_USD = 1_000_000_000.0
SINGLE_BAR_SPIKE_IPO_GRACE_BARS = 20
SINGLE_BAR_SPIKE_ROLLING_WINDOW = 60
SINGLE_BAR_SPIKE_MIN_PERIODS = 20

# Consistency between /api/splits/ and adjusted_close (dividend factor D(t)).
MAX_ADJ_TO_SPLIT_RATIO = 1.05
MAX_DAILY_DIVIDEND_STEP = 1.75
MISSING_SPLITS_STEP_RATIO = 1.25


def parse_split_ratio(raw: Any) -> float | None:
    """Parse an EODHD split ratio string ``"<new>/<old>"`` to ``new / old``.

    Per EODHD docs, ratios can be arbitrary floats (including spin-offs and
    stock dividends such as ``"1281.000000/1000.000000"``); always split on
    ``/`` and divide as floats. Returns ``None`` for invalid or non-positive
    inputs.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else None
    text = str(raw).strip()
    if not text:
        return None
    sep = "/" if "/" in text else (":" if ":" in text else None)
    try:
        if sep is None:
            val = float(text)
            return val if math.isfinite(val) and val > 0.0 else None
        parts = text.split(sep)
        if len(parts) != 2:
            return None
        num = float(parts[0].strip())
        den = float(parts[1].strip())
    except ValueError:
        return None
    if not (math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0):
        return None
    val = num / den
    return val if math.isfinite(val) and val > 0.0 else None


def _to_date(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, date) and not hasattr(val, "hour"):
        return val
    try:
        return date.fromisoformat(str(val)[:10])
    except ValueError:
        return None


def parse_split_events(splits: list[dict[str, Any]] | None) -> list[tuple[date, float]]:
    """Normalize raw EODHD ``/api/splits/`` records into sorted ``(date, ratio)`` pairs.

    Multiple events sharing the same ex-date are multiplied together. Identity
    ratios (``ratio == 1``) and malformed records are dropped.
    """
    if not splits:
        return []
    by_date: dict[date, float] = {}
    for rec in splits:
        if not isinstance(rec, dict):
            continue
        d = _to_date(rec.get("date"))
        ratio = parse_split_ratio(rec.get("split"))
        if d is None or ratio is None:
            continue
        by_date[d] = by_date.get(d, 1.0) * ratio
    events = [(d, r) for d, r in sorted(by_date.items()) if abs(r - 1.0) > 1e-12]
    return events


def cumulative_split_factors(dates: np.ndarray,
                             events: list[tuple[date, float]]) -> np.ndarray:
    """Compute cumulative future split factor ``S(t) = prod_{d_k > t} r_k``.

    For a bar on date ``t``, dividing raw ``close(t)`` by ``S(t)`` yields the
    split-only-adjusted price restated to the same post-split share basis as
    EODHD's ``volume(t)``. On the ex-date itself (``d_k == t``), raw ``close``
    is already post-split, so only splits strictly AFTER ``t`` enter ``S(t)``.
    """
    n = len(dates)
    if n == 0 or not events:
        return np.ones(n, dtype=np.float64)
    date_ords = np.fromiter(
        (d.toordinal() if isinstance(d, date) else _to_date(d).toordinal() for d in dates),
        dtype=np.int64,
        count=n,
    )
    split_ords = np.array([d.toordinal() for d, _ in events], dtype=np.int64)
    ratios = np.array([r for _, r in events], dtype=np.float64)
    # suffix[i] = prod_{j >= i} ratios[j]; suffix[K] = 1.0
    suffix = np.ones(len(ratios) + 1, dtype=np.float64)
    suffix[:-1] = np.cumprod(ratios[::-1])[::-1]
    idx = np.searchsorted(split_ords, date_ords, side="right")
    return suffix[idx]


def _as_date_array(series: pd.Series) -> np.ndarray:
    arr = series.to_numpy()
    if arr.size == 0:
        return arr
    first = arr[0]
    if isinstance(first, date) and not hasattr(first, "hour"):
        return arr
    return pd.to_datetime(series).dt.date.to_numpy()


def _filter_executed_splits(
    events: list[tuple[date, float]],
    vintage_end: date | str | None,
    *,
    last_bar_date: date | str | None = None,
    last_close: float | None = None,
    last_adj_close: float | None = None,
) -> list[tuple[date, float]]:
    """Drop announced future splits that have not yet been applied to bars/volume.

    Events strictly after ``vintage_end`` are always dropped. Events after
    ``last_bar_date`` (e.g. a delisted symbol with a subsequent corporate split
    recorded before ``vintage_end``) are kept ONLY when ``last_adj_close / last_close``
    empirically matches ``1 / r_post`` rather than ``1.0``.
    """
    if not events:
        return events
    v_end = _to_date(vintage_end)
    candidates = [(d, r) for d, r in events if v_end is None or d <= v_end]
    bar_end = _to_date(last_bar_date)
    if bar_end is None or not candidates:
        return candidates
    in_bars = [(d, r) for d, r in candidates if d <= bar_end]
    post_bars = [(d, r) for d, r in candidates if d > bar_end]
    if not post_bars:
        return in_bars
    if (
        last_close is not None
        and last_adj_close is not None
        and math.isfinite(last_close)
        and math.isfinite(last_adj_close)
        and last_close > 0.0
        and last_adj_close > 0.0
        and abs(last_close - EODHD_SENTINEL_PRICE) > EODHD_SENTINEL_TOL
        and abs(last_adj_close - EODHD_SENTINEL_PRICE) > EODHD_SENTINEL_TOL
    ):
        q_last = float(last_adj_close) / float(last_close)
        r_post = math.prod(r for _, r in post_bars)
        if r_post > 0.0 and abs(math.log(r_post)) > 1e-6:
            err_applied = abs(math.log(q_last * r_post))
            err_unapplied = abs(math.log(q_last))
            if err_applied < err_unapplied and err_applied < 0.5 * abs(math.log(r_post)):
                return in_bars + post_bars
    return in_bars


def _last_valid_close_adj(
    close: np.ndarray,
    adj_close: np.ndarray | None,
) -> tuple[float | None, float | None]:
    if adj_close is None or len(close) == 0 or len(adj_close) != len(close):
        return None, None
    valid = (
        np.isfinite(close)
        & np.isfinite(adj_close)
        & (close > 0.0)
        & (adj_close > 0.0)
        & (np.abs(close - EODHD_SENTINEL_PRICE) > EODHD_SENTINEL_TOL)
        & (np.abs(adj_close - EODHD_SENTINEL_PRICE) > EODHD_SENTINEL_TOL)
    )
    idxs = np.flatnonzero(valid)
    if idxs.size == 0:
        return None, None
    last_i = int(idxs[-1])
    return float(close[last_i]), float(adj_close[last_i])


def _group_split_events(
    dates: np.ndarray,
    events: list[tuple[date, float]],
) -> list[tuple[date, date, float]]:
    """Merge consecutive splits separated by 0 bars into ``(d_start, d_end, prod_ratio)``.

    Prevents phantom/duplicate vendor split entries with no bars between them
    (e.g. ``JDSU`` recording 1:8 on both ``2006-10-17`` and ``2006-11-14`` with
    0 bars in between) from silently bypassing continuity checks.
    """
    if not events or len(dates) == 0:
        return []
    first_d = dates[0]
    groups: list[list[Any]] = []
    for d, r in events:
        if not groups:
            groups.append([d, d, r])
            continue
        prev_end = groups[-1][1]
        if prev_end >= first_d and int(np.sum((dates >= prev_end) & (dates < d))) == 0:
            groups[-1][1] = d
            groups[-1][2] *= r
        else:
            groups.append([d, d, r])
    return [(g[0], g[1], float(g[2])) for g in groups if abs(g[2] - 1.0) > 1e-12]


def compute_split_adjusted_dollar_volume(
    df: pd.DataFrame,
    splits: list[dict[str, Any]] | None = None,
    *,
    vintage_end: date | str | None = None,
    price_scale: float = 1.0,
    fx_to_usd: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(split_factors, split_adjusted_close, dollar_volume)`` for ``df``.

    Always computes from the primitives ``close``, ``volume``, and ``splits``
    (never reads a stale stored ``dollar_volume`` column). Announced future
    splits strictly after ``vintage_end`` (default: ``max(df['date'])``) are
    ignored because the vintage's bars/volume have not yet been restated.
    ``price_scale`` converts sub-unit quotes (e.g. ``0.01`` for LSE GBX pence)
    into major currency units and ``fx_to_usd`` converts to USD before
    computing ``dollar_volume``.
    """
    if df.empty:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    dates = _as_date_array(df["date"])
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    volume = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
    order = np.argsort(dates, kind="mergesort")
    bar_end = dates[order[-1]]
    end_dt = _to_date(vintage_end) if vintage_end is not None else bar_end
    last_close: float | None = None
    last_adj: float | None = None
    if "adjusted_close" in df.columns:
        adj = pd.to_numeric(df["adjusted_close"], errors="coerce").to_numpy(dtype=np.float64)
        last_close, last_adj = _last_valid_close_adj(close[order], adj[order])
    events = _filter_executed_splits(
        parse_split_events(splits),
        end_dt,
        last_bar_date=bar_end,
        last_close=last_close,
        last_adj_close=last_adj,
    )
    factors = cumulative_split_factors(dates, events)
    split_adj_close = close / factors
    dollar_volume = split_adj_close * float(price_scale) * float(fx_to_usd) * volume
    return factors, split_adj_close, dollar_volume


def check_split_price_continuity(
    dates: np.ndarray,
    close: np.ndarray,
    events: list[tuple[date, float]],
) -> list[str]:
    """Verify that raw ``close`` jumps by roughly ``1 / ratio`` across each
    split (equivalently, ``split_adjusted_close`` is continuous across the ex-date).

    Catches duplicate/phantom splits (e.g. ``JDSU`` applying 1:8 twice -> 8.2x
    cliff), inverted/mis-dated splits (e.g. ``RHT`` 2000-01-10 -> 4.3x jump,
    ``AMCC`` 2007-12-11 -> 3.8x jump), and phantom 2:1 splits where raw close
    failed to move in direction ``1 / ratio``.
    """
    if len(dates) < 2 or not events:
        return []
    valid = np.isfinite(close) & (close > 0.0)
    if int(valid.sum()) < 2:
        return []
    groups = _group_split_events(dates[valid], events)
    if not groups:
        return []
    factors = cumulative_split_factors(dates, events)
    split_c = close / factors
    mismatches: list[str] = []
    n_groups = len(groups)
    for i, (d_start, d_end, ratio) in enumerate(groups):
        if max(ratio, 1.0 / ratio) < SPLIT_CHECK_MIN_RATIO:
            continue
        prev_bound = groups[i - 1][1] if i > 0 else date.min
        next_bound = groups[i + 1][0] if i + 1 < n_groups else date.max
        pre_idx = np.flatnonzero(valid & (dates >= prev_bound) & (dates < d_start))
        post_idx = np.flatnonzero(valid & (dates >= d_end) & (dates < next_bound))
        if pre_idx.size == 0 or post_idx.size == 0:
            continue
        sc_pre = float(split_c[pre_idx[-1]])
        sc_post = float(split_c[post_idx[0]])
        if sc_pre <= 0.0 or sc_post <= 0.0:
            continue
        jump = max(sc_post / sc_pre, sc_pre / sc_post)
        if jump > MAX_SPLIT_EXDATE_PRICE_MULT:
            mismatches.append(
                f"{d_start.isoformat()} split (r={ratio:g}): split_adjusted_close "
                f"jumped {jump:.2g}x across ex-date (> {MAX_SPLIT_EXDATE_PRICE_MULT:g}x)"
            )
            continue
        # Directional check catches phantom splits (e.g. 2:1 where close stays flat)
        # while ignoring multi-week halt gaps where fundamental moves dominate.
        d_pre = dates[pre_idx[-1]]
        d_post = dates[post_idx[0]]
        if (d_post - d_pre).days <= SPLIT_PHANTOM_MAX_GAP_DAYS:
            c_pre = float(close[pre_idx[-1]])
            c_post = float(close[post_idx[0]])
            expected_log_move = -math.log(ratio)
            raw_log_move = math.log(c_post / c_pre)
            aligned_move = raw_log_move * math.copysign(1.0, expected_log_move)
            if aligned_move < SPLIT_PHANTOM_MIN_ALIGNED_FRAC * abs(expected_log_move):
                mismatches.append(
                    f"{d_start.isoformat()} split (r={ratio:g}): phantom/unexecuted split — "
                    f"raw close moved {c_post / c_pre:.3g}x instead of ~{1.0 / ratio:.3g}x across ex-date"
                )
    return mismatches


def check_split_volume_consistency(
    dates: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    events: list[tuple[date, float]],
) -> list[str]:
    """Verify empirically whether EODHD restated ``volume`` across each split.

    Compares pre-split vs post-split median dollar volume on the common
    ``S_post`` basis (``dv_adj = (close / factors) * volume``):
      1. Local boundary cliff where split-adjusted DV collapses >= 2.5x and
         matches unadjusted volume (with ratio-scaled upper score bound to spare
         legitimate organic liquidity drops around small reverse splits).
      2. Partial historical restatement on large reverse splits (``r <= 0.10``)
         where EODHD restated only the final ~20 bars before the split while
         leaving earlier history unadjusted (detected via an internal step break
         inside ``pre_all`` rather than multi-year ``pre_all`` vs ``post_all``).

    Inputs must be sorted ascending by ``dates``. Returns human-readable
    mismatch descriptions (empty list when consistent).
    """
    if len(dates) < 2 or not events:
        return []
    valid = np.isfinite(close) & (close > 0.0) & np.isfinite(volume) & (volume > 0.0)
    if int(valid.sum()) < 2:
        return []
    groups = _group_split_events(dates[valid], events)
    if not groups:
        return []
    mismatches: list[str] = []

    factors = cumulative_split_factors(dates, events)
    dv_adj = (close / factors) * volume
    n_groups = len(groups)
    for i, (d_start, d_end, ratio) in enumerate(groups):
        mag = max(ratio, 1.0 / ratio)
        if mag < SPLIT_CHECK_MIN_RATIO:
            continue
        prev_dt = groups[i - 1][1] if i > 0 else date.min
        next_dt = groups[i + 1][0] if i + 1 < n_groups else date.max

        pre_all = np.flatnonzero(valid & (dates >= prev_dt) & (dates < d_start))
        post_all = np.flatnonzero(valid & (dates >= d_end) & (dates < next_dt))
        if pre_all.size == 0 or post_all.size == 0:
            continue
        pre_idx = pre_all[-SPLIT_CHECK_WINDOW_BARS:]
        post_idx = post_all[:SPLIT_CHECK_WINDOW_BARS]

        dv_pre_adj = float(np.median(dv_adj[pre_idx]))
        dv_post_adj = float(np.median(dv_adj[post_idx]))
        flagged_local = False
        if dv_pre_adj > 0.0 and dv_post_adj > 0.0:
            log_r = math.log(ratio)
            log_jump_adj = math.log(dv_post_adj / dv_pre_adj)
            unadj_score = log_jump_adj / log_r
            if ratio < 1.0:
                max_unadj_score = 1.0 + min(
                    SPLIT_VOLUME_REV_MAX_SCORE_EXCESS,
                    SPLIT_VOLUME_REV_MAX_SCORE_SLOPE * abs(log_r),
                )
                if (
                    log_jump_adj <= -math.log(SPLIT_VOLUME_MIN_JUMP_REV)
                    and SPLIT_VOLUME_REV_MIN_SCORE <= unadj_score <= max_unadj_score
                ):
                    mismatches.append(
                        f"{d_start.isoformat()} reverse split (r={ratio:g}): volume appears "
                        f"unadjusted (score={unadj_score:.2f}, adj dv jump={math.exp(log_jump_adj):.2g}x)"
                    )
                    flagged_local = True
            else:
                if (
                    abs(log_jump_adj) >= math.log(SPLIT_VOLUME_MIN_JUMP_FWD)
                    and abs(unadj_score - 1.0) <= SPLIT_VOLUME_SCORE_TOL
                ):
                    mismatches.append(
                        f"{d_start.isoformat()} forward split (r={ratio:g}): volume appears "
                        f"unadjusted (score={unadj_score:.2f}, adj dv jump={math.exp(log_jump_adj):.2g}x)"
                    )
                    flagged_local = True

        # Partial historical volume restatement check for large reverse splits:
        # evaluate entirely on S_post-consistent dv_adj (dv_early_unadj = dv_early_med * ratio)
        # and require an abrupt internal step inside pre_all so multi-year distress does not trigger.
        if (
            not flagged_local
            and ratio <= SPLIT_PARTIAL_REV_MAX_RATIO
            and pre_all.size >= SPLIT_PARTIAL_REV_MIN_PRE_BARS
            and post_all.size >= SPLIT_PARTIAL_REV_MIN_POST_BARS
        ):
            early_idx = pre_all[:-SPLIT_CHECK_WINDOW_BARS]
            late_idx = pre_all[-SPLIT_CHECK_WINDOW_BARS:]
            dv_early_med = float(np.median(dv_adj[early_idx]))
            dv_late_med = float(np.median(dv_adj[late_idx]))
            dv_post_med = float(np.median(dv_adj[post_all]))
            dv_early_unadj = dv_early_med * ratio
            if (
                dv_early_med > 0.0
                and dv_late_med > 0.0
                and dv_post_med > 0.0
                and dv_early_unadj > 0.0
            ):
                dv_p = pd.Series(dv_adj[pre_all])
                roll_med = dv_p.rolling(SPLIT_PARTIAL_REV_STEP_WINDOW).median().to_numpy()
                left_med = roll_med[SPLIT_PARTIAL_REV_STEP_WINDOW - 1 : -SPLIT_PARTIAL_REV_STEP_WINDOW]
                right_med = roll_med[2 * SPLIT_PARTIAL_REV_STEP_WINDOW - 1 :]
                valid_pair = np.isfinite(left_med) & np.isfinite(right_med) & (right_med > 0.0)
                max_internal_drop = (
                    float(np.max(left_med[valid_pair] / right_med[valid_pair]))
                    if bool(np.any(valid_pair))
                    else 1.0
                )
                min_mult = min(SPLIT_PARTIAL_REV_MIN_DV_MULT, 0.6 / ratio)
                internal_ratio = dv_early_med / dv_late_med
                unadj_fits_late = (
                    abs(math.log(dv_early_unadj / dv_late_med))
                    < 0.5 * abs(math.log(internal_ratio))
                )
                unadj_fits_post = (
                    (dv_early_med / dv_post_med) > min_mult
                    and abs(math.log(dv_early_unadj / dv_post_med))
                    < 0.5 * abs(math.log(dv_early_med / dv_post_med))
                )
                if (
                    internal_ratio > min_mult
                    and max_internal_drop >= SPLIT_PARTIAL_REV_MIN_INTERNAL_STEP
                    and (unadj_fits_late or unadj_fits_post)
                ):
                    mismatches.append(
                        f"{d_start.isoformat()} reverse split (r={ratio:g}): historical pre-split "
                        f"volume appears partially unadjusted ({internal_ratio:.2g}x early/late DV, "
                        f"step={max_internal_drop:.2g}x)"
                    )
    return mismatches


def _era_dollar_volume_caps(dates: np.ndarray) -> np.ndarray:
    """Era-aware per-bar dollar-volume caps reflecting US equity market scale."""
    d_2010 = date(2010, 1, 1)
    d_2018 = date(2018, 1, 1)
    return np.where(
        dates < d_2010,
        MAX_SINGLE_BAR_DV_PRE_2010_USD,
        np.where(dates < d_2018, MAX_SINGLE_BAR_DV_2010_2017_USD, MAX_SINGLE_BAR_DOLLAR_VOLUME_USD),
    )


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed_fixed_holiday(year: int, month: int, day: int) -> date:
    d = date(year, month, day)
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _easter_sunday(year: int) -> date:
    """Gregorian Easter Sunday (Meeus/Jones/Butcher algorithm)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    rem_l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * rem_l) // 451
    month = (h + rem_l - 7 * m + 114) // 31
    day = ((h + rem_l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _first_monday(year: int, month: int) -> date:
    return _nth_weekday(year, month, 0, 1)


def _last_monday(year: int, month: int) -> date:
    return _last_weekday(year, month, 0)


def _uk_early_may_holiday(year: int) -> date:
    """UK Early May Bank Holiday (VE Day anniversary Fri May 8 in 1995 & 2020)."""
    if year in (1995, 2020):
        return date(year, 5, 8)
    return _first_monday(year, 5)


def _uk_boxing_day_us_open(year: int) -> list[date]:
    """US-open UK Christmas/Boxing Day (including UK substitute days)."""
    d26 = date(year, 12, 26)
    wd26 = d26.weekday()
    if wd26 in (1, 2, 3, 4):
        return [d26]
    if wd26 == 0:
        return [date(year, 12, 27)]
    if wd26 == 5:
        return [date(year, 12, 28)]
    return [date(year, 12, 27), date(year, 12, 28)]


def us_only_holidays(year: int) -> list[date]:
    """US market holidays where non-US exchanges are typically open."""
    hols: list[date] = []
    if year >= 1998:
        hols.append(_nth_weekday(year, 1, 0, 3))  # MLK Day
    hols.extend([
        _nth_weekday(year, 2, 0, 3),               # Presidents' Day
        _last_weekday(year, 5, 0),                 # Memorial Day
        _observed_fixed_holiday(year, 7, 4),       # Independence Day
        _nth_weekday(year, 9, 0, 1),               # Labor Day
        _nth_weekday(year, 11, 3, 4),              # Thanksgiving
    ])
    return hols


def _us_non_trading_holidays(year: int) -> set[date]:
    hols = set(us_only_holidays(year))
    hols.add(_observed_fixed_holiday(year, 1, 1))
    hols.add(_observed_fixed_holiday(year, 12, 25))
    hols.add(_observed_fixed_holiday(year + 1, 1, 1))
    return hols


def _check_us_foreign_calendar(dates: np.ndarray, volume: np.ndarray) -> list[str]:
    """Detect non-US exchange series leaked into EODHD's US symbol list.

    Two complementary checks conditioned on active local trading:
      1. Positive US-holiday trading: volume > 0 on US-only holidays (MLK Day,
         Presidents' Day, Memorial Day, July 4, Labor Day, Thanksgiving).
      2. Conditioned foreign-holiday misses vs matched non-holiday baseline
         (Dec-26/UK substitute Boxing Day, May-1 Labour Day, Easter Monday,
         UK Early May + VE Day, UK Summer Bank Holiday).
    """
    if len(dates) < 20:
        return []
    lo, hi = dates[0], dates[-1]
    active_dates = set(dates[np.isfinite(volume) & (volume > 0.0)])
    if not active_dates:
        return []

    def _has_local_activity(d: date) -> bool:
        has_near = any(
            (d + timedelta(days=k)) in active_dates
            for k in range(-FOREIGN_CAL_LOCAL_ACTIVITY_DAYS, FOREIGN_CAL_LOCAL_ACTIVITY_DAYS + 1)
            if k != 0
        )
        if not has_near:
            return False
        has_left = any(
            (d - timedelta(days=k)) in active_dates
            for k in range(1, FOREIGN_CAL_INTERIOR_SIDE_DAYS + 1)
        )
        has_right = any(
            (d + timedelta(days=k)) in active_dates
            for k in range(1, FOREIGN_CAL_INTERIOR_SIDE_DAYS + 1)
        )
        return has_left and has_right

    hits: list[str] = []

    # 1. Positive US-holiday trading check.
    us_hols = [
        d
        for y in range(lo.year, hi.year + 1)
        for d in us_only_holidays(y)
        if lo <= d <= hi
    ]
    us_elig = [d for d in us_hols if (d in active_dates) or _has_local_activity(d)]
    us_active = [d for d in us_elig if d in active_dates]
    if (
        len(us_active) >= FOREIGN_CAL_MIN_US_HOLIDAYS
        and (len(us_active) / len(us_elig)) >= FOREIGN_CAL_MIN_US_HOLIDAY_FRAC
    ):
        hits.append(f"active volume on {len(us_active)}/{len(us_elig)} US market holidays")

    # 2. Conditioned foreign-holiday misses vs matched non-holiday baseline.
    dec26: list[date] = []
    may1: list[date] = []
    easter_mon: list[date] = []
    uk_all: list[date] = []
    us_non_trading: set[date] = set()

    for y in range(lo.year - 1, hi.year + 2):
        us_non_trading.update(_us_non_trading_holidays(y))
        d_d26 = date(y, 12, 26)
        d_m1 = date(y, 5, 1)
        d_em = _easter_sunday(y) + timedelta(days=1)
        d_uk_may = _uk_early_may_holiday(y)
        d_uk_aug = _last_monday(y, 8)
        box_days = _uk_boxing_day_us_open(y)

        if lo.year <= y <= hi.year:
            if lo <= d_d26 <= hi and d_d26.weekday() in (1, 2, 3, 4):
                dec26.append(d_d26)
            if lo <= d_m1 <= hi and d_m1.weekday() < 5:
                may1.append(d_m1)
            if lo <= d_em <= hi:
                easter_mon.append(d_em)
                uk_all.append(d_em)
            if lo <= d_uk_may <= hi:
                uk_all.append(d_uk_may)
            if lo <= d_uk_aug <= hi:
                uk_all.append(d_uk_aug)
            for bd in box_days:
                if lo <= bd <= hi:
                    uk_all.append(bd)

    eu_all = sorted(set(may1) | set(easter_mon))
    uk_unique = sorted(set(uk_all))

    def _eval_foreign_holiday_misses(
        cand_dates: list[date],
        label: str,
        *,
        min_holidays: int = FOREIGN_CAL_MIN_HOLIDAYS,
        extra_exclude: set[date] | None = None,
    ) -> None:
        elig = [d for d in cand_dates if (d in active_dates) or _has_local_activity(d)]
        if len(elig) < min_holidays:
            return
        miss = sum(1 for d in elig if d not in active_dates)
        miss_frac = miss / len(elig)
        if miss_frac < FOREIGN_CAL_MIN_MISS_FRAC:
            return
        excl = us_non_trading | set(cand_dates) | (extra_exclude or set())
        ref_days = [
            d + timedelta(days=k)
            for d in elig
            for k in range(-FOREIGN_CAL_BASELINE_WINDOW_DAYS, FOREIGN_CAL_BASELINE_WINDOW_DAYS + 1)
            if k != 0
            and lo <= (d + timedelta(days=k)) <= hi
            and (d + timedelta(days=k)).weekday() < 5
            and (d + timedelta(days=k)) not in excl
        ]
        ref_miss_frac = (
            sum(1 for r in ref_days if r not in active_dates) / len(ref_days)
            if ref_days
            else 0.0
        )
        excess_miss = miss_frac - ref_miss_frac
        if excess_miss >= FOREIGN_CAL_MIN_EXCESS_MISS:
            hits.append(
                f"missing/zero-vol on {miss}/{len(elig)} US {label} sessions "
                f"(baseline miss {ref_miss_frac:.0%}, excess {excess_miss:.0%})"
            )

    std_hols_excl = {
        d
        for y in range(lo.year - 1, hi.year + 2)
        for d in (date(y, 12, 26), date(y, 5, 1))
    }
    if hi.year - lo.year >= FOREIGN_CAL_MIN_HOLIDAYS - 1:
        _eval_foreign_holiday_misses(dec26, "Dec-26", extra_exclude=std_hols_excl)
        _eval_foreign_holiday_misses(may1, "May-1", extra_exclude=std_hols_excl)
    if not hits:
        _eval_foreign_holiday_misses(
            uk_unique, "US-open UK bank-holiday", min_holidays=FOREIGN_CAL_UK_MIN_HOLIDAYS
        )
    if not hits:
        _eval_foreign_holiday_misses(
            eu_all, "US-open EU holiday", min_holidays=FOREIGN_CAL_MIN_HOLIDAYS
        )
    return hits


def split_on_internal_gaps(
    df: pd.DataFrame,
    max_gap_days: int = MAX_INTERNAL_GAP_CALENDAR_DAYS,
) -> list[pd.DataFrame]:
    """Split a ticker's bar table into contiguous non-dormant segments at
    calendar gaps strictly exceeding ``max_gap_days``."""
    if df.empty:
        return []
    dates = _as_date_array(df["date"])
    order = np.argsort(dates, kind="mergesort")
    df_sorted = df.iloc[order].reset_index(drop=True)
    dates_sorted = dates[order]
    if len(dates_sorted) < 2:
        return [df_sorted]
    ords = np.fromiter(
        (d.toordinal() for d in dates_sorted), dtype=np.int64, count=len(dates_sorted)
    )
    gaps = np.diff(ords)
    split_pts = np.flatnonzero(gaps > int(max_gap_days)) + 1
    if split_pts.size == 0:
        return [df_sorted]
    bounds = [0, *[int(p) for p in split_pts], len(df_sorted)]
    return [
        df_sorted.iloc[bounds[i]: bounds[i + 1]].reset_index(drop=True)
        for i in range(len(bounds) - 1)
        if bounds[i + 1] > bounds[i]
    ]


def _has_sentinel(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    return bool(np.any(np.abs(finite - EODHD_SENTINEL_PRICE) <= EODHD_SENTINEL_TOL))


def evaluate_symbol_dollar_volume(
    asof_df: pd.DataFrame,
    *,
    full_df: pd.DataFrame | None = None,
    splits: list[dict[str, Any]] | None = None,
    check_us_calendar: bool = True,
    vintage_end: date | str | None = None,
    price_scale: float = 1.0,
    fx_to_usd: float | None = 1.0,
    adv_window_bars: int | None = None,
    check_internal_gap: bool = True,
) -> dict[str, Any]:
    """Compute split-adjusted dollar volume (in USD) and data-quality diagnostics for one symbol.

    ``asof_df`` contains only bars with ``date <= asof`` (all PIT aggregates and
    per-bar anomaly checks run strictly on ``asof_df``). ``full_df`` (optional)
    is the full loaded vintage series for the symbol and is used ONLY to decode
    the vendor's retroactive volume-adjustment encoding (vintage end date for
    filtering unexecuted future splits, split-vs-volume/price continuity, and
    missing-splits detection). When ``adv_window_bars`` is positive,
    ``avg_dollar_volume`` / ``median_dollar_volume`` summarize the calendar-bounded
    trailing window anchored at the symbol's ``last_date <= asof`` (never looking
    ahead past delist/asof) while all quality screens inspect the full history.
    """
    if adv_window_bars is not None and int(adv_window_bars) <= 0:
        raise ValueError("adv_window_bars must be positive when specified")
    if asof_df.empty:
        return {
            "avg_dollar_volume": float("nan"),
            "median_dollar_volume": float("nan"),
            "max_bar_dollar_volume": float("nan"),
            "bars": 0,
            "first_date": None,
            "last_date": None,
            "mean_close": float("nan"),
            "median_close": float("nan"),
            "mean_split_adjusted_close": float("nan"),
            "mean_adjusted_close": float("nan"),
            "splits_verified": splits is not None,
            "n_splits": 0,
            "reason_codes": [],
            "reason": "",
        }
    dates_raw = _as_date_array(asof_df["date"])
    order = np.argsort(dates_raw, kind="mergesort")
    dates = dates_raw[order]
    close = pd.to_numeric(asof_df["close"], errors="coerce").to_numpy(dtype=np.float64)[order]
    adj_close = pd.to_numeric(asof_df["adjusted_close"], errors="coerce").to_numpy(dtype=np.float64)[order]
    volume = pd.to_numeric(asof_df["volume"], errors="coerce").to_numpy(dtype=np.float64)[order]

    # Full vintage arrays for vendor encoding checks (vintage end date, split continuity, missing splits).
    if full_df is not None and not full_df.empty:
        f_dates_raw = _as_date_array(full_df["date"])
        f_order = np.argsort(f_dates_raw, kind="mergesort")
        f_dates = f_dates_raw[f_order]
        f_close = pd.to_numeric(full_df["close"], errors="coerce").to_numpy(dtype=np.float64)[f_order]
        f_adj = pd.to_numeric(full_df["adjusted_close"], errors="coerce").to_numpy(dtype=np.float64)[f_order]
        f_vol = pd.to_numeric(full_df["volume"], errors="coerce").to_numpy(dtype=np.float64)[f_order]
    else:
        f_dates, f_close, f_adj, f_vol = dates, close, adj_close, volume

    last_bar_date = f_dates[-1] if len(f_dates) else None
    last_close, last_adj = _last_valid_close_adj(f_close, f_adj)
    events = _filter_executed_splits(
        parse_split_events(splits),
        vintage_end,
        last_bar_date=last_bar_date,
        last_close=last_close,
        last_adj_close=last_adj,
    )
    factors = cumulative_split_factors(dates, events)
    split_adj_close = close / factors
    scale = float(price_scale)
    fx_valid = (
        fx_to_usd is not None
        and math.isfinite(float(fx_to_usd))
        and float(fx_to_usd) > 0.0
    )
    usd_scale = scale * float(fx_to_usd) if fx_valid else float("nan")
    dollar_vol = split_adj_close * usd_scale * volume

    reason_codes: list[str] = []
    details: list[str] = []

    def _flag(code: str, detail: str) -> None:
        if code not in reason_codes:
            reason_codes.append(code)
        details.append(f"{code}: {detail}")

    if not fx_valid:
        _flag("missing_fx_rate", f"missing or invalid USD FX rate ({fx_to_usd!r})")

    # 1. Per-bar EODHD sentinel check (999999.9999) — catches even a single bar.
    sent_close = _has_sentinel(close)
    sent_adj = _has_sentinel(adj_close)
    if sent_close or sent_adj:
        which = "/".join(
            name for name, hit in (("close", sent_close), ("adjusted_close", sent_adj)) if hit
        )
        _flag("eodhd_sentinel_price", f"{which} contains vendor sentinel {EODHD_SENTINEL_PRICE}")

    # 2. Per-bar validity check (NaN/inf, <= 0 price, negative volume).
    bad_close = (~np.isfinite(close)) | (close <= 0.0)
    bad_adj = (~np.isfinite(adj_close)) | (adj_close <= 0.0)
    bad_vol = (~np.isfinite(volume)) | (volume < 0.0)
    if bool(np.any(bad_close) or np.any(bad_adj) or np.any(bad_vol)):
        _flag(
            "non_finite_or_non_positive_price",
            f"bad bars: close={int(bad_close.sum())}, "
            f"adjusted_close={int(bad_adj.sum())}, volume={int(bad_vol.sum())}",
        )

    # 3. Split-vs-price & split-vs-volume consistency checks (when splits table is present).
    if splits is not None and events:
        price_mismatches = check_split_price_continuity(f_dates, f_close, events)
        if price_mismatches:
            _flag("split_price_mismatch", "; ".join(price_mismatches))
        mismatches = check_split_volume_consistency(f_dates, f_close, f_vol, events)
        if mismatches:
            _flag("split_volume_mismatch", "; ".join(mismatches))

    # 4. Missing-splits fail-closed check (when no /api/splits/ file is cached).
    if splits is None:
        f_ok = (
            np.isfinite(f_close) & (f_close > 0.0)
            & np.isfinite(f_adj) & (f_adj > 0.0)
            & (np.abs(f_close - EODHD_SENTINEL_PRICE) > EODHD_SENTINEL_TOL)
            & (np.abs(f_adj - EODHD_SENTINEL_PRICE) > EODHD_SENTINEL_TOL)
        )
        if int(f_ok.sum()) >= 1:
            q = f_adj[f_ok] / f_close[f_ok]
            max_q = float(np.max(q))
            max_step = 1.0
            if q.size >= 2:
                steps = q[1:] / q[:-1]
                max_step = float(np.max(np.maximum(steps, 1.0 / steps)))
            if max_q > MAX_ADJ_TO_SPLIT_RATIO or max_step > MISSING_SPLITS_STEP_RATIO:
                _flag(
                    "missing_splits_table",
                    f"no cached /api/splits/ file but adjusted_close/close indicates "
                    f"splits (max_ratio={max_q:.3g}, max_daily_step={max_step:.3g}x); "
                    f"run ingest_eodhd --splits-only",
                )

    # 5. Internal dormancy / ticker-reuse gap screen (> 90 calendar days).
    if check_internal_gap and len(dates) >= 2:
        ords = np.fromiter((d.toordinal() for d in dates), dtype=np.int64, count=len(dates))
        gaps = np.diff(ords)
        max_gap = int(np.max(gaps))
        if max_gap > MAX_INTERNAL_GAP_CALENDAR_DAYS:
            gap_i = int(np.argmax(gaps))
            _flag(
                "internal_trading_gap",
                f"internal trading gap of {max_gap} calendar days between "
                f"{dates[gap_i].isoformat()} and {dates[gap_i + 1].isoformat()} "
                f"(> {MAX_INTERNAL_GAP_CALENDAR_DAYS}d)",
            )

    # 6. Foreign-calendar / multi-year-gap check (catches LSE/MOEX/Euronext/B3
    #    series leaked into EODHD's US symbol list, plus multi-year ticker reuse).
    if check_us_calendar:
        cal_hits = _check_us_foreign_calendar(dates, volume)
        if cal_hits:
            _flag("foreign_calendar_mismatch", "; ".join(cal_hits))

    # Remaining per-bar checks on valid as-of bars.
    ok_bars = (~bad_close) & (~bad_adj) & (~bad_vol)
    if bool(np.any(ok_bars)):
        ok_dates = dates[ok_bars]
        ok_close = close[ok_bars]
        ok_split = split_adj_close[ok_bars]
        ok_adj = adj_close[ok_bars]
        ok_dv = dollar_vol[ok_bars]

        # 7. Consistency between /api/splits/ and adjusted_close (dividend factor D(t)).
        if splits is not None and not (sent_close or sent_adj):
            div_factor = ok_adj / ok_split
            max_div = float(np.max(div_factor))
            max_div_step = 1.0
            if div_factor.size >= 2:
                d_steps = div_factor[1:] / div_factor[:-1]
                max_div_step = float(np.max(np.maximum(d_steps, 1.0 / d_steps)))
            if max_div > MAX_ADJ_TO_SPLIT_RATIO or max_div_step > MAX_DAILY_DIVIDEND_STEP:
                _flag(
                    "adj_split_divergence",
                    f"adjusted_close/split_adjusted_close violates dividend-only bounds "
                    f"(max={max_div:.3g}, max_daily_step={max_div_step:.3g}x)",
                )

        # 8. Unsplit single-day price scale break (catches PROSY $900k -> $7 cliff,
        #    currency-unit flips, and unrecorded splits without touching BRK-A).
        if ok_split.size >= 2:
            p_steps = ok_split[1:] / ok_split[:-1]
            max_p_step = float(np.max(np.maximum(p_steps, 1.0 / p_steps)))
            if max_p_step > MAX_SINGLE_DAY_PRICE_MULT:
                _flag(
                    "unsplit_price_scale_break",
                    f"single-day split_adjusted_close jump {max_p_step:.2g}x "
                    f"(> {MAX_SINGLE_DAY_PRICE_MULT:g}x)",
                )

        # 9. Era-aware single-bar dollar volume cap ($25B pre-2010, $45B 2010-2017, $250B 2018+).
        if fx_valid:
            caps = _era_dollar_volume_caps(ok_dates)
            over = ok_dv > caps
            if bool(np.any(over)):
                worst_i = int(np.argmax(ok_dv / caps))
                _flag(
                    "implausible_bar_dollar_volume",
                    f"single-bar dollar volume ${float(ok_dv[worst_i]):,.0f} on "
                    f"{ok_dates[worst_i].isoformat()} exceeds era cap ${float(caps[worst_i]):,.0f}",
                )

            # 10. Isolated single-bar volume/DV print-glitch screen (causal 60-bar
            #     rolling median with positive-bar / $1 floor when trailing median is zero;
            #     skips initial 20 IPO bars).
            if ok_dv.size >= SINGLE_BAR_SPIKE_MIN_PERIODS + SINGLE_BAR_SPIKE_IPO_GRACE_BARS:
                dv_s = pd.Series(ok_dv)
                roll_med = (
                    dv_s.shift(1)
                    .rolling(
                        SINGLE_BAR_SPIKE_ROLLING_WINDOW,
                        min_periods=SINGLE_BAR_SPIKE_MIN_PERIODS,
                    )
                    .median()
                    .to_numpy(dtype=np.float64)
                )
                roll_med_pos = (
                    pd.Series(np.where(ok_dv > 0.0, ok_dv, np.nan))
                    .shift(1)
                    .rolling(SINGLE_BAR_SPIKE_ROLLING_WINDOW, min_periods=1)
                    .median()
                    .to_numpy(dtype=np.float64)
                )
                baseline = np.where(
                    np.isfinite(roll_med) & (roll_med > 0.0),
                    roll_med,
                    np.where(
                        np.isfinite(roll_med_pos) & (roll_med_pos > 0.0),
                        roll_med_pos,
                        1.0,
                    ),
                )
                spike_mask = (
                    (np.arange(ok_dv.size) >= SINGLE_BAR_SPIKE_IPO_GRACE_BARS)
                    & np.isfinite(roll_med)
                    & (ok_dv > SINGLE_BAR_SPIKE_MIN_DV_USD)
                    & (ok_dv > SINGLE_BAR_SPIKE_MULT * baseline)
                )
                if bool(np.any(spike_mask)):
                    ratios = np.where(spike_mask, ok_dv / np.maximum(baseline, 1.0), 0.0)
                    si = int(np.argmax(ratios))
                    _flag(
                        "single_bar_volume_spike",
                        f"single-bar dollar volume ${float(ok_dv[si]):,.0f} on "
                        f"{ok_dates[si].isoformat()} is {float(ratios[si]):.1f}x trailing "
                        f"60-bar baseline (${float(baseline[si]):,.0f})",
                    )

            # 11. Sub-dime raw close screen (evaluated in USD on RAW close * usd_scale,
            #     never adjusted_close, so forward-split winners like NVDA/AAPL are preserved).
            med_close = float(np.median(ok_close * usd_scale))
            if med_close < MIN_MEDIAN_RAW_CLOSE_USD:
                _flag(
                    "sub_dime_raw_price",
                    f"median raw close ${med_close:.4f} < ${MIN_MEDIAN_RAW_CLOSE_USD:g}",
                )

    finite_mask = np.isfinite(dollar_vol)
    finite_dv = dollar_vol[finite_mask]
    if adv_window_bars is not None and dates.size > 0 and finite_dv.size > 0:
        win_n = int(adv_window_bars)
        cal_days = math.ceil(win_n * 365.25 / 252.0)
        cutoff = dates[-1] - timedelta(days=cal_days)
        in_win = finite_mask & (dates >= cutoff)
        adv_slice = dollar_vol[in_win][-win_n:]
        if adv_slice.size == 0:
            adv_slice = finite_dv[-1:]
    else:
        adv_slice = finite_dv
    finite_close = close[np.isfinite(close)]
    finite_split = split_adj_close[np.isfinite(split_adj_close)]
    finite_adj = adj_close[np.isfinite(adj_close)]

    return {
        "avg_dollar_volume": float(np.mean(adv_slice)) if adv_slice.size else float("nan"),
        "median_dollar_volume": float(np.median(adv_slice)) if adv_slice.size else float("nan"),
        "max_bar_dollar_volume": float(np.max(finite_dv)) if finite_dv.size else float("nan"),
        "bars": int(len(dates)),
        "first_date": dates[0],
        "last_date": dates[-1],
        "mean_close": float(np.mean(finite_close)) if finite_close.size else float("nan"),
        "median_close": float(np.median(finite_close)) if finite_close.size else float("nan"),
        "mean_split_adjusted_close": float(np.mean(finite_split)) if finite_split.size else float("nan"),
        "mean_adjusted_close": float(np.mean(finite_adj)) if finite_adj.size else float("nan"),
        "splits_verified": splits is not None,
        "n_splits": len(events),
        "reason_codes": reason_codes,
        "reason": "; ".join(details),
    }

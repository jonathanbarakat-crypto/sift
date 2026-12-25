#!/usr/bin/env python3
"""SIFT point-in-time (PIT) universe builder — top-N by average dollar volume.

v3 scope doc: free tier searches the "top-1,000 liquid" universe (section 7.2)
and "survivorship-bias-free data is mandatory at every tier" (section 4.5 /
12.8). This module builds that universe from the ingested warehouse:

  * ranks every ingested common-stock symbol by average split-consistent dollar
    volume (``split_adjusted_close * volume`` using ``/api/splits/``) over the
    available window — point-in-time: the ranking is computed as of ``--asof``
    using only bars with ``date <= asof``, so no future information leaks into
    the listing;
  * NO survivorship bias: symbols whose series ends before ``asof``
    (delisted within the window) stay in the ranked table with their
    ``last_date`` and an explicit ``delisted``/``ended_before_asof`` flag —
    they are simply ranked by the dollar volume they actually had, and the
    top-N cut is labeled with the as-of date;
  * writes the full ranked table plus the top-N PIT listing as parquet under
    ``data/warehouse/universe/`` and updates the warehouse data-vintage hash.
    Symbols tripping per-bar data-quality or split-volume-consistency screens
    (vendor ``999999.9999`` sentinels, unadjusted reverse-split volume bugs
    such as ``SOS.US``, unsplit scale breaks such as ``PROSY``, or missing
    split tables on split symbols) are QUARANTINED to
    ``quarantined_<asof>.parquet`` for review — never silently ranked.

This is server-side only (v3 section 12): the universe table is an internal
input to the mining engine; clients never receive raw bars.

Usage:
    python3 -m data.universe --warehouse data/warehouse --n 1000
    python3 -m data.universe --asof 2026-11-13 --n 1000
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from datetime import date, datetime, timezone

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data import warehouse as wh  # type: ignore
    from data.dollar_volume import (  # type: ignore
        DOLLAR_VOLUME_BASIS,
        EODHD_SENTINEL_PRICE,
        MAX_INTERNAL_GAP_CALENDAR_DAYS,
        MAX_SINGLE_BAR_DOLLAR_VOLUME_USD,
        MAX_SINGLE_BAR_DV_2010_2017_USD,
        MAX_SINGLE_BAR_DV_PRE_2010_USD,
        MAX_SINGLE_DAY_PRICE_MULT,
        MAX_SPLIT_EXDATE_PRICE_MULT,
        MIN_MEDIAN_RAW_CLOSE_USD,
        SINGLE_BAR_SPIKE_MIN_DV_USD,
        SINGLE_BAR_SPIKE_MULT,
        _to_date,
        evaluate_symbol_dollar_volume,
        split_on_internal_gaps,
    )
    from data.sectors import (  # type: ignore
        UNCLASSIFIED_SECTOR,
        load_sector_map,
        lookup_sector,
    )
    from data.security_type import (  # type: ignore
        NOISY_OTC_EXCHANGES_BY_FEED,
        is_common_stock_metadata,
        strip_exchange_suffix,
    )
else:
    from . import warehouse as wh
    from .dollar_volume import (
        DOLLAR_VOLUME_BASIS,
        EODHD_SENTINEL_PRICE,
        MAX_INTERNAL_GAP_CALENDAR_DAYS,
        MAX_SINGLE_BAR_DOLLAR_VOLUME_USD,
        MAX_SINGLE_BAR_DV_2010_2017_USD,
        MAX_SINGLE_BAR_DV_PRE_2010_USD,
        MAX_SINGLE_DAY_PRICE_MULT,
        MAX_SPLIT_EXDATE_PRICE_MULT,
        MIN_MEDIAN_RAW_CLOSE_USD,
        SINGLE_BAR_SPIKE_MIN_DV_USD,
        SINGLE_BAR_SPIKE_MULT,
        _to_date,
        evaluate_symbol_dollar_volume,
        split_on_internal_gaps,
    )
    from .sectors import (
        UNCLASSIFIED_SECTOR,
        load_sector_map,
        lookup_sector,
    )
    from .security_type import (
        NOISY_OTC_EXCHANGES_BY_FEED,
        is_common_stock_metadata,
        strip_exchange_suffix,
    )

DEFAULT_WAREHOUSE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "data", "warehouse")

RESEARCH_VENDORS = {"yfinance", "yf", "yahoo"}
_VOLATILE_VINTAGE_KEYS = {"vintage", "algorithm", "excluded"}

# Pre-registered universe QUALITY FLOORS (hermes-tasks #182): 1-bar names and
# micro-caps must not be rankable into the top-N universe. Defaults assume a
# ~5y daily window (~1260 bars); scale --min-bars with a shorter window
# (escape hatch: explicit --min-bars 1 / --min-avg-dollar-volume 0 restores
# the old permissive behavior). Non-common symbols (warrants/units/rights/
# preferred) are ALWAYS excluded from ranking, regardless of floors.
DEFAULT_MIN_BARS = 20
DEFAULT_MIN_AVG_DOLLAR_VOLUME = 1_000_000.0  # $1M mean daily dollar volume

RANKED_COLUMNS = [
    "rank", "symbol", "exchange", "sector", "avg_dollar_volume", "bars", "first_date", "last_date",
    "asof", "ended_before_asof", "delisted", "delist_idx_available",
]
QUARANTINE_COLUMNS = [
    "symbol", "exchange", "bars", "avg_dollar_volume", "median_dollar_volume",
    "max_bar_dollar_volume", "mean_close", "median_close",
    "mean_split_adjusted_close", "mean_adjusted_close", "last_date",
    "passes_quality_floors", "reason_codes", "reason",
]


def log(msg: str) -> None:
    print(f"[universe {datetime.now(timezone.utc).strftime('%H:%M:%S')}Z] {msg}", flush=True)


def vintage_is_research(root: str) -> tuple[bool, dict]:
    """Read vintage.json and report whether this warehouse is a RESEARCH-grade
    vintage (e.g. yfinance/Yahoo — vendor 'yfinance', research_grade=true).

    Research vendors have NO delisted-name list, so the universe built from
    them is ACTIVE-ONLY and survivorship-biased by construction (v3 §4.5/§12.8).
    Returns (is_research, vintage_record).
    """
    rec = wh.read_json(os.path.join(root, wh.VINTAGE_JSON)) or {}
    vendor = str(rec.get("vendor", "")).lower()
    is_research = bool(rec.get("research_grade")) or vendor in RESEARCH_VENDORS
    return is_research, rec


def load_all_bars(root: str) -> pd.DataFrame:
    """Concatenate every eod parquet under the warehouse. Returns empty frame if none."""
    eod_root = os.path.join(root, "eod")
    frames = []
    if os.path.isdir(eod_root):
        for dirpath, dirnames, filenames in os.walk(eod_root):
            if os.path.abspath(dirpath) == os.path.abspath(eod_root):
                dirnames[:] = sorted(d for d in dirnames if d.upper() != "FOREX")
            else:
                dirnames.sort()
            for name in sorted(filenames):
                if name.endswith(".parquet"):
                    df = wh.read_parquet(os.path.join(dirpath, name))
                    if df is not None and not df.empty:
                        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=wh.EOD_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def load_all_splits(root: str) -> dict[str, list]:
    """Load cached ``/api/splits/`` files from ``<root>/splits/<EX>/<SYM>.json``.

    Returns a dict keyed by ``"<SYM>.<EX>"`` (e.g. ``"AAPL.US"`` or
    ``"BRK.B.US"``) and bare ``"<SYM>"``. Missing directory returns ``{}``.
    """
    splits_root = os.path.join(root, "splits")
    out: dict[str, list] = {}
    if not os.path.isdir(splits_root):
        return out
    for dirpath, _dirnames, filenames in os.walk(splits_root):
        ex = os.path.basename(dirpath).upper()
        for name in sorted(filenames):
            if not name.endswith(".json"):
                continue
            stem = name[:-len(".json")]
            data = wh.read_json(os.path.join(dirpath, name))
            if not isinstance(data, list):
                continue
            key = stem if stem.upper().endswith(f".{ex}") else f"{stem}.{ex}"
            out[key] = data
            out.setdefault(stem, data)
    return out


SEGMENT_SUFFIX_RE = re.compile(r"__seg\d+$", re.IGNORECASE)


def base_symbol_stem(symbol: str, exchange: str | None = None) -> str:
    """Strip exchange suffix and any virtual internal-gap ``__segN`` suffix."""
    stem = strip_exchange_suffix(str(symbol or ""), exchange=exchange)
    return SEGMENT_SUFFIX_RE.sub("", stem)


def _meta_priority(rec: dict, *, is_active: bool) -> tuple[int, int, int]:
    st = str(rec.get("Type") or "").strip()
    ex_val = str(rec.get("Exchange") or "").strip().upper()
    return (
        1 if st in ("Common Stock", "Stock") else 0,
        1 if is_active else 0,
        1 if ex_val not in ("", "US") else 0,
    )


def load_symbol_metadata(root: str) -> dict[str, dict]:
    """Load cached EODHD symbol-list metadata from ``<root>/meta/symbol-list/``.

    Reads ``*-delisted.json`` first, then ``*-active.json``; on duplicate
    ``Code`` collisions prefers ``Common Stock`` / ``Stock`` records first,
    then active over delisted, then named exchange over ``"US"``. Returns a
    dict keyed by both ``"<CODE>.<EX>"`` and bare ``"<CODE>"``, annotating each
    entry with ``_is_delisted``.
    """
    sl_root = os.path.join(root, "meta", "symbol-list")
    out: dict[str, dict] = {}
    prio: dict[str, tuple[int, int, int]] = {}
    if not os.path.isdir(sl_root):
        return out
    files = sorted(f for f in os.listdir(sl_root) if f.endswith(".json"))
    ordered = [f for f in files if "-delisted.json" in f] + [
        f for f in files if "-delisted.json" not in f
    ]
    for name in ordered:
        data = wh.read_json(os.path.join(sl_root, name))
        if not isinstance(data, list):
            continue
        is_active = "-delisted.json" not in name
        ex = name.split("-")[0].upper()
        for rec in data:
            if not isinstance(rec, dict):
                continue
            code = rec.get("Code")
            if not code:
                continue
            code_str = str(code).strip()
            if not code_str:
                continue
            p = _meta_priority(rec, is_active=is_active)
            annotated = {**rec, "_is_delisted": (not is_active)}
            for key in (f"{code_str}.{ex}", code_str):
                if key not in prio or p >= prio[key]:
                    out[key] = annotated
                    prio[key] = p
    return out


def _lookup_symbol_meta(
    symbol: str,
    symbol_metadata: dict[str, dict] | None,
    exchange: str | None = None,
) -> dict | None:
    if not symbol_metadata:
        return None
    if symbol in symbol_metadata:
        return symbol_metadata[symbol]
    bare = base_symbol_stem(str(symbol), exchange=exchange)
    if exchange:
        key = f"{bare}.{str(exchange).strip().upper()}"
        if key in symbol_metadata:
            return symbol_metadata[key]
    return symbol_metadata.get(bare)


def _symbol_is_common(
    symbol: str,
    symbol_metadata: dict[str, dict] | None = None,
    *,
    exchange: str | None = None,
    include_otc: bool = False,
) -> bool:
    bare = base_symbol_stem(str(symbol), exchange=exchange)
    meta = _lookup_symbol_meta(str(symbol), symbol_metadata, exchange=exchange)
    feed_ex = str(exchange or "US").strip().upper()
    if meta is None:
        return is_common_stock_metadata(
            bare, feed_exchange=feed_ex, include_otc=include_otc
        )
    is_del = bool(meta.get("_is_delisted") or meta.get("delisted") or meta.get("is_delisted"))
    return is_common_stock_metadata(
        bare,
        name=meta.get("Name"),
        exchange=meta.get("Exchange"),
        sec_type=meta.get("Type"),
        feed_exchange=feed_ex,
        include_otc=include_otc,
        is_delisted=is_del,
    )


def _empty_tables(n_non_common: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = pd.DataFrame(columns=RANKED_COLUMNS)
    ranked.attrs["non_common_excluded"] = n_non_common
    ranked.attrs["splits_verified_symbols"] = 0
    ranked.attrs["splits_missing_symbols"] = 0
    ranked.attrs["quarantined_by_reason"] = {}
    quarantine = pd.DataFrame(columns=QUARANTINE_COLUMNS)
    return ranked, quarantine


def _finalize_tables(
    ranked_rows: list[dict],
    quarantine_rows: list[dict],
    *,
    n_non_common: int,
    n_splits_verified: int,
    n_splits_missing: int,
    reason_counts: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if ranked_rows:
        out = pd.DataFrame(ranked_rows)
        out = out.sort_values(
            ["avg_dollar_volume", "symbol", "exchange"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        out.insert(0, "rank", range(1, len(out) + 1))
        out = out[RANKED_COLUMNS]
    else:
        out = pd.DataFrame(columns=RANKED_COLUMNS)

    if quarantine_rows:
        quarantine = pd.DataFrame(quarantine_rows)
        quarantine = quarantine.sort_values(
            ["passes_quality_floors", "avg_dollar_volume", "symbol", "exchange"],
            ascending=[False, False, True, True],
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
        quarantine = quarantine[QUARANTINE_COLUMNS]
        n_post = int(quarantine["passes_quality_floors"].sum())
        shown = ", ".join(quarantine["symbol"].head(10))
        log(
            f"data-quality screen: quarantined {len(quarantine)} common symbol(s) "
            f"({n_post} would pass quality floors): "
            f"{shown}{' …' if len(quarantine) > 10 else ''}"
        )
    else:
        quarantine = pd.DataFrame(columns=QUARANTINE_COLUMNS)

    out.attrs["non_common_excluded"] = n_non_common
    out.attrs["splits_verified_symbols"] = n_splits_verified
    out.attrs["splits_missing_symbols"] = n_splits_missing
    out.attrs["quarantined_by_reason"] = reason_counts
    return out, quarantine


def _parse_exchanges_arg(
    exchanges: list[str] | tuple[str, ...] | str | None,
) -> set[str] | None:
    if exchanges is None:
        return None
    items = [exchanges] if isinstance(exchanges, str) else list(exchanges)
    parsed = {
        tok.strip().upper()
        for item in items
        for tok in str(item or "").split(",")
        if tok.strip()
    }
    return parsed or None


def _evaluate_symbol_group(
    sym: str,
    ex: str,
    g_asof: pd.DataFrame,
    g_full: pd.DataFrame | None,
    *,
    asof: str,
    asof_date: date,
    min_bars: int,
    min_avg_dollar_volume: float,
    splits_by_symbol: dict[str, list] | None,
    symbol_metadata: dict[str, dict] | None,
    sectors_by_symbol: dict[str, str] | None,
    vintage_end: date | str | None,
    ranked_rows: list[dict],
    quarantine_rows: list[dict],
    reason_counts: dict[str, int],
    adv_window_bars: int | None = None,
    fx_rates_to_usd: dict[str, float] | None = None,
) -> bool:
    """Evaluate one ``(sym, ex)`` group, segmenting internal >90d gaps into
    independent virtual segments, and append to ``ranked_rows`` or ``quarantine_rows``.

    Returns ``True`` when the symbol had a verified cached splits file.
    """
    ex_u = str(ex).strip().upper()
    bare = base_symbol_stem(str(sym), exchange=ex_u)
    sym_splits: list | None = None
    if splits_by_symbol is not None:
        if sym in splits_by_symbol:
            sym_splits = splits_by_symbol[sym]
        elif f"{bare}.{ex_u}" in splits_by_symbol:
            sym_splits = splits_by_symbol[f"{bare}.{ex_u}"]
        elif bare in splits_by_symbol:
            sym_splits = splits_by_symbol[bare]

    meta = _lookup_symbol_meta(str(sym), symbol_metadata, exchange=ex_u)
    ex_spec = wh.exchange_spec(ex_u)
    currency, price_scale = wh.symbol_currency_and_scale(ex_u, meta)
    fx_rate = wh.resolve_fx_to_usd(currency, fx_rates_to_usd)

    base_df = g_full if (g_full is not None and not g_full.empty) else g_asof
    segments = split_on_internal_gaps(base_df, MAX_INTERNAL_GAP_CALENDAR_DAYS)
    seg_pairs: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for seg_full in segments:
        seg_dates = pd.to_datetime(seg_full["date"]).dt.date
        seg_asof = seg_full[seg_dates <= asof_date]
        if not seg_asof.empty:
            seg_pairs.append((seg_asof, seg_full))
    if not seg_pairs:
        return bool(sym_splits is not None)

    has_ex_suffix = str(sym).strip().upper().endswith(f".{ex_u}")
    sym_sector = (
        lookup_sector(sectors_by_symbol, f"{bare}.{ex_u}", exchange=ex_u)
        if sectors_by_symbol
        else UNCLASSIFIED_SECTOR
    )
    any_verified = False
    n_segs = len(seg_pairs)

    def _record_eval(target_sym: str, ev: dict) -> bool:
        adv = ev["avg_dollar_volume"]
        n_bars = ev["bars"]
        passes_floors = (
            (min_bars <= 0 or n_bars >= min_bars)
            and (
                min_avg_dollar_volume <= 0.0
                or (math.isfinite(adv) and adv >= min_avg_dollar_volume)
            )
        )
        if ev["reason_codes"]:
            for code in ev["reason_codes"]:
                reason_counts[code] = reason_counts.get(code, 0) + 1
            quarantine_rows.append({
                "symbol": target_sym,
                "exchange": ex,
                "bars": n_bars,
                "avg_dollar_volume": adv,
                "median_dollar_volume": ev["median_dollar_volume"],
                "max_bar_dollar_volume": ev["max_bar_dollar_volume"],
                "mean_close": ev["mean_close"],
                "median_close": ev["median_close"],
                "mean_split_adjusted_close": ev["mean_split_adjusted_close"],
                "mean_adjusted_close": ev["mean_adjusted_close"],
                "last_date": ev["last_date"],
                "passes_quality_floors": bool(passes_floors),
                "reason_codes": ",".join(ev["reason_codes"]),
                "reason": ev["reason"],
            })
            return bool(ev["splits_verified"])
        if not passes_floors:
            return bool(ev["splits_verified"])
        ended = ev["last_date"] < asof_date
        ranked_rows.append({
            "symbol": target_sym,
            "exchange": ex,
            "sector": sym_sector,
            "avg_dollar_volume": adv,
            "bars": n_bars,
            "first_date": ev["first_date"],
            "last_date": ev["last_date"],
            "asof": asof,
            "ended_before_asof": ended,
            "delisted": ended,
            "delist_idx_available": True,
        })
        return bool(ev["splits_verified"])

    _file_split_defects = {
        "split_price_mismatch",
        "split_volume_mismatch",
        "missing_splits_table",
    }
    if n_segs >= 2:
        full_ev = evaluate_symbol_dollar_volume(
            g_asof,
            full_df=g_full,
            splits=sym_splits,
            check_us_calendar=(ex_spec["calendar_profile"] == "US"),
            vintage_end=vintage_end,
            price_scale=price_scale,
            fx_to_usd=fx_rate,
            adv_window_bars=adv_window_bars,
            check_internal_gap=False,
        )
        if any(code in _file_split_defects for code in full_ev["reason_codes"]):
            return _record_eval(sym, full_ev)

    for k, (seg_asof, _seg_full) in enumerate(seg_pairs):
        if k == n_segs - 1:
            seg_sym = sym
        else:
            seg_sym = f"{bare}__seg{k + 1}.{ex_u}" if has_ex_suffix else f"{bare}__seg{k + 1}"

        ev = evaluate_symbol_dollar_volume(
            seg_asof,
            full_df=g_full,
            splits=sym_splits,
            check_us_calendar=(ex_spec["calendar_profile"] == "US"),
            vintage_end=vintage_end,
            price_scale=price_scale,
            fx_to_usd=fx_rate,
            adv_window_bars=adv_window_bars,
        )
        if _record_eval(seg_sym, ev):
            any_verified = True
    return any_verified


def _filter_common_rows(
    df: pd.DataFrame,
    common_pairs: set[tuple[str, str]],
    total_pairs: int,
) -> pd.DataFrame:
    if len(common_pairs) == total_pairs:
        return df
    mask = [
        (str(s), str(e)) in common_pairs
        for s, e in zip(df["symbol"], df["exchange"])
    ]
    return df[mask]


def build_ranked_table(
    bars: pd.DataFrame,
    asof: str,
    min_bars: int = 0,
    min_avg_dollar_volume: float = 0.0,
    splits_by_symbol: dict[str, list] | None = None,
    symbol_metadata: dict[str, dict] | None = None,
    sectors_by_symbol: dict[str, str] | None = None,
    vintage_end: date | str | None = None,
    include_otc: bool = False,
    adv_window_bars: int | None = None,
    exchanges: list[str] | tuple[str, ...] | str | None = None,
    fx_rates_to_usd: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point-in-time ranking as of ``asof`` (YYYY-MM-DD) in USD.

    Returns ``(ranked, quarantine)``:
      * ``ranked`` — clean, rankable common-stock symbols/segments sorted by
        average split-consistent USD dollar volume
        (``split_adjusted_close * price_scale * fx_to_usd * volume``),
        recomputed from primitives ``close``, ``volume``, and ``splits``.
      * ``quarantine`` — common-stock symbols excluded by the per-bar quality
        and split-volume-consistency screens.
    """
    if bars.empty:
        return _empty_tables()

    asof_date = date.fromisoformat(asof)
    df_all = bars.copy()
    allowed_ex = _parse_exchanges_arg(exchanges)
    if allowed_ex is not None and "exchange" in df_all.columns:
        ex_col = df_all["exchange"].astype(str).str.strip().str.upper()
        df_all = df_all[ex_col.isin(allowed_ex)]
        if df_all.empty:
            return _empty_tables()
    df_all["date"] = pd.to_datetime(df_all["date"]).dt.date

    df_asof = df_all[df_all["date"] <= asof_date]
    if df_asof.empty:
        return _empty_tables()

    unique_pairs = df_asof[["symbol", "exchange"]].drop_duplicates()
    common_pairs = {
        (str(sym), str(ex))
        for sym, ex in unique_pairs.itertuples(index=False, name=None)
        if _symbol_is_common(
            str(sym),
            symbol_metadata,
            exchange=str(ex),
            include_otc=include_otc,
        )
    }
    n_non_common = int(len(unique_pairs) - len(common_pairs))
    if not common_pairs:
        return _empty_tables(n_non_common=n_non_common)

    df_asof_common = _filter_common_rows(df_asof, common_pairs, len(unique_pairs))
    df_all_common = _filter_common_rows(df_all, common_pairs, len(unique_pairs))
    full_groups = {
        key: grp for key, grp in df_all_common.groupby(["symbol", "exchange"], sort=False)
    }

    ranked_rows: list[dict] = []
    quarantine_rows: list[dict] = []
    n_splits_verified = 0
    n_splits_missing = 0
    reason_counts: dict[str, int] = {}

    for (sym, ex), g_asof in df_asof_common.groupby(["symbol", "exchange"], sort=True):
        verified = _evaluate_symbol_group(
            sym,
            ex,
            g_asof,
            full_groups.get((sym, ex)),
            asof=asof,
            asof_date=asof_date,
            min_bars=min_bars,
            min_avg_dollar_volume=min_avg_dollar_volume,
            splits_by_symbol=splits_by_symbol,
            symbol_metadata=symbol_metadata,
            sectors_by_symbol=sectors_by_symbol,
            vintage_end=vintage_end,
            ranked_rows=ranked_rows,
            quarantine_rows=quarantine_rows,
            reason_counts=reason_counts,
            adv_window_bars=adv_window_bars,
            fx_rates_to_usd=fx_rates_to_usd,
        )
        if verified:
            n_splits_verified += 1
        else:
            n_splits_missing += 1

    return _finalize_tables(
        ranked_rows,
        quarantine_rows,
        n_non_common=n_non_common,
        n_splits_verified=n_splits_verified,
        n_splits_missing=n_splits_missing,
        reason_counts=reason_counts,
    )


def build_ranked_table_from_warehouse(
    root: str,
    asof: str,
    *,
    min_bars: int = 0,
    min_avg_dollar_volume: float = 0.0,
    splits_by_symbol: dict[str, list] | None = None,
    symbol_metadata: dict[str, dict] | None = None,
    sectors_by_symbol: dict[str, str] | None = None,
    vintage_end: date | str | None = None,
    include_otc: bool = False,
    adv_window_bars: int | None = None,
    exchanges: list[str] | tuple[str, ...] | str | None = None,
    fx_rates_to_usd: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Stream EOD parquets one file at a time to build ``(ranked, quarantine)``.

    Produces the exact same tables as :func:`build_ranked_table` while keeping
    peak memory bounded on full active+delisted warehouses (~90M+ rows).
    Returns ``(ranked, quarantine, total_bars, total_symbols)``.
    """
    eod_root = os.path.join(root, "eod")
    if not os.path.isdir(eod_root):
        ranked, quarantine = _empty_tables()
        return ranked, quarantine, 0, 0

    asof_date = date.fromisoformat(asof)
    allowed_ex = _parse_exchanges_arg(exchanges)
    eff_fx = (
        fx_rates_to_usd
        if fx_rates_to_usd is not None
        else wh.load_fx_rates_to_usd(root, asof=asof)
    )
    ranked_rows: list[dict] = []
    quarantine_rows: list[dict] = []
    n_splits_verified = 0
    n_splits_missing = 0
    reason_counts: dict[str, int] = {}
    seen_all_symbols: set[str] = set()
    seen_non_common_pairs: set[tuple[str, str]] = set()
    seen_groups: dict[tuple[str, str], str] = {}
    total_bars = 0

    for dirpath, dirnames, filenames in os.walk(eod_root):
        if os.path.abspath(dirpath) == os.path.abspath(eod_root):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d.upper() != "FOREX"
                and (allowed_ex is None or d.upper() in allowed_ex)
            )
        else:
            dirnames.sort()
        dir_ex = os.path.basename(dirpath).upper()
        for name in sorted(filenames):
            if not name.endswith(".parquet"):
                continue
            full_path = os.path.join(dirpath, name)
            rel_path = os.path.relpath(full_path, root)
            df = wh.read_parquet(full_path)
            if df is None or df.empty:
                continue
            if allowed_ex is not None and "exchange" in df.columns:
                df = df[df["exchange"].astype(str).str.strip().str.upper().isin(allowed_ex)]
                if df.empty:
                    continue
            total_bars += int(len(df))
            for sym in df["symbol"].dropna().unique():
                seen_all_symbols.add(str(sym))
            for sym, ex in df[["symbol", "exchange"]].drop_duplicates().itertuples(index=False, name=None):
                gk = (str(sym), str(ex or dir_ex))
                if gk in seen_groups:
                    raise ValueError(
                        f"duplicate (symbol, exchange) {gk!r} across parquet files "
                        f"{seen_groups[gk]!r} and {rel_path!r}"
                    )
                seen_groups[gk] = rel_path
            df["date"] = pd.to_datetime(df["date"]).dt.date
            df_asof = df[df["date"] <= asof_date]
            if df_asof.empty:
                continue

            unique_pairs = df_asof[["symbol", "exchange"]].drop_duplicates()
            common_pairs: set[tuple[str, str]] = set()
            for sym, ex in unique_pairs.itertuples(index=False, name=None):
                s_str = str(sym)
                ex_str = str(ex or dir_ex)
                if _symbol_is_common(
                    s_str,
                    symbol_metadata,
                    exchange=ex_str,
                    include_otc=include_otc,
                ):
                    common_pairs.add((s_str, ex_str))
                else:
                    seen_non_common_pairs.add((s_str, ex_str))
            if not common_pairs:
                continue

            df_asof_common = _filter_common_rows(df_asof, common_pairs, len(unique_pairs))
            df_all_common = _filter_common_rows(df, common_pairs, len(unique_pairs))
            full_groups = {
                key: grp for key, grp in df_all_common.groupby(["symbol", "exchange"], sort=False)
            }
            for (sym, ex), g_asof in df_asof_common.groupby(["symbol", "exchange"], sort=True):
                verified = _evaluate_symbol_group(
                    sym,
                    ex,
                    g_asof,
                    full_groups.get((sym, ex)),
                    asof=asof,
                    asof_date=asof_date,
                    min_bars=min_bars,
                    min_avg_dollar_volume=min_avg_dollar_volume,
                    splits_by_symbol=splits_by_symbol,
                    symbol_metadata=symbol_metadata,
                    sectors_by_symbol=sectors_by_symbol,
                    vintage_end=vintage_end,
                    ranked_rows=ranked_rows,
                    quarantine_rows=quarantine_rows,
                    reason_counts=reason_counts,
                    adv_window_bars=adv_window_bars,
                    fx_rates_to_usd=eff_fx,
                )
                if verified:
                    n_splits_verified += 1
                else:
                    n_splits_missing += 1

    ranked, quarantine = _finalize_tables(
        ranked_rows,
        quarantine_rows,
        n_non_common=len(seen_non_common_pairs),
        n_splits_verified=n_splits_verified,
        n_splits_missing=n_splits_missing,
        reason_counts=reason_counts,
    )
    return ranked, quarantine, total_bars, len(seen_all_symbols)


def detect_duplicate_history_clusters(
    root: str,
    symbols: list[str],
    *,
    exchange: str = "US",
    asof: str | None = None,
    exclude_holdout_bars: int = 252,
    date_bounds: dict[str, tuple[date, date]] | None = None,
    min_overlap_bars: int = 60,
    match_tol: float = 1e-6,
    min_match_frac: float = 0.90,
    min_nonzero_matches: int = 40,
    prefix_max_consec_mismatches: int = 3,
    prefix_min_match_frac: float = 0.95,
) -> list[list[str]]:
    """Detect clusters of tickers sharing copied pre-spinoff / dual-class history.

    Scans strictly the discovery window (excluding any trailing ``exclude_holdout_bars``
    so holdout divergence/coincidence never leaks into cluster detection), probes
    ``bin ± 1`` in the inverted return index, and accepts noise-tolerant
    shared prefixes (``<= prefix_max_consec_mismatches`` isolated glitch days
    with ``>= prefix_min_match_frac`` agreement). Returns sorted clusters of full
    symbol strings (e.g. ``[["IAC.US", "MTCH.US", "PPLI.US"]]``).
    """
    import numpy as np

    if len(symbols) < 2:
        return []
    ex = exchange.upper()
    asof_date = date.fromisoformat(asof) if asof else None
    ordered_syms = list(symbols)
    norm_bounds: dict[str, tuple[date, date]] = {}
    if date_bounds:
        for k, v in date_bounds.items():
            norm_bounds[str(k).upper()] = v

    raw_series: list[tuple[np.ndarray, np.ndarray] | None] = []
    union_dates: set[date] = set()
    for sym in ordered_syms:
        base = base_symbol_stem(sym, exchange=ex)
        df = wh.read_parquet(wh.eod_parquet_path(root, ex, base))
        if df is None or df.empty or "adjusted_close" not in df.columns:
            raw_series.append(None)
            continue
        dates = pd.to_datetime(df["date"]).dt.date.to_numpy()
        adj = pd.to_numeric(df["adjusted_close"], errors="coerce").to_numpy(dtype=np.float64)
        order = np.argsort(dates, kind="mergesort")
        dates = dates[order]
        adj = adj[order]
        if asof_date is not None:
            mask = dates <= asof_date
            dates = dates[mask]
            adj = adj[mask]
        bounds = norm_bounds.get(sym.upper())
        if bounds is not None and dates.size:
            b_lo, b_hi = bounds
            b_mask = (dates >= b_lo) & (dates <= b_hi)
            dates = dates[b_mask]
            adj = adj[b_mask]
        valid = np.isfinite(adj) & (adj > 0.0)
        dates = dates[valid]
        adj = adj[valid]
        if len(dates) < 2:
            raw_series.append(None)
            continue
        raw_series.append((dates, adj))
        union_dates.update(dates.tolist())

    disc_cutoff: date | None = None
    if exclude_holdout_bars and int(exclude_holdout_bars) > 0 and union_dates:
        sorted_union = sorted(union_dates)
        if len(sorted_union) > int(exclude_holdout_bars) + int(min_overlap_bars):
            disc_cutoff = sorted_union[-int(exclude_holdout_bars) - 1]

    sym_rets: list[dict[date, float]] = []
    buckets: dict[tuple[date, int], list[int]] = {}
    for idx, item in enumerate(raw_series):
        if item is None:
            sym_rets.append({})
            continue
        dates, adj = item
        if disc_cutoff is not None:
            m_disc = dates <= disc_cutoff
            dates = dates[m_disc]
            adj = adj[m_disc]
        if len(dates) < 2:
            sym_rets.append({})
            continue
        log_rets = np.diff(np.log(adj))
        ret_dates = dates[1:]
        rmap: dict[date, float] = {}
        for d, r in zip(ret_dates, log_rets):
            rf = float(r)
            if not math.isfinite(rf):
                continue
            rmap[d] = rf
            if abs(rf) > 1e-4:
                key = (d, int(round(rf * 10_000)))
                buckets.setdefault(key, []).append(idx)
        sym_rets.append(rmap)

    pair_hits: dict[tuple[int, int], int] = {}
    for (d, b), members in buckets.items():
        m_len = len(members)
        if m_len == 0 or m_len > 25:
            continue
        if m_len >= 2:
            for a in range(m_len):
                ia = members[a]
                for c in range(a + 1, m_len):
                    ib = members[c]
                    if ia != ib:
                        pair = (ia, ib) if ia < ib else (ib, ia)
                        pair_hits[pair] = pair_hits.get(pair, 0) + 1
        nb = buckets.get((d, b + 1))
        if nb and len(nb) <= 25:
            for ia in members:
                for ib in nb:
                    if ia != ib:
                        pair = (ia, ib) if ia < ib else (ib, ia)
                        pair_hits[pair] = pair_hits.get(pair, 0) + 1

    # Union-find over verified copied-history pairs
    parent = list(range(len(ordered_syms)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for (ia, ib), hits in pair_hits.items():
        if hits < min_nonzero_matches:
            continue
        ra = sym_rets[ia]
        rb = sym_rets[ib]
        common = ra.keys() & rb.keys()
        if len(common) < min_overlap_bars:
            continue
        n_match = 0
        n_nz_match = 0
        # Check either the full overlap OR a noise-tolerant shared prefix before
        # spinoff divergence.
        common_sorted = sorted(common)
        prefix_len = 0
        prefix_matches = 0
        prefix_nz = 0
        consec_miss = 0
        best_prefix_len = 0
        best_prefix_nz = 0
        scanning_prefix = True
        for d in common_sorted:
            same = abs(ra[d] - rb[d]) <= match_tol
            if same:
                n_match += 1
                if abs(ra[d]) > 1e-4:
                    n_nz_match += 1
            if scanning_prefix:
                prefix_len += 1
                if same:
                    consec_miss = 0
                    prefix_matches += 1
                    if abs(ra[d]) > 1e-4:
                        prefix_nz += 1
                    if (prefix_matches / prefix_len) >= prefix_min_match_frac:
                        best_prefix_len = prefix_len
                        best_prefix_nz = prefix_nz
                else:
                    consec_miss += 1
                    if consec_miss > prefix_max_consec_mismatches:
                        scanning_prefix = False
        full_dup = (n_nz_match >= min_nonzero_matches) and (n_match / len(common) >= min_match_frac)
        prefix_dup = (best_prefix_len >= min_overlap_bars) and (best_prefix_nz >= min_nonzero_matches)
        if full_dup or prefix_dup:
            _union(ia, ib)

    groups: dict[int, list[str]] = {}
    for idx, sym in enumerate(ordered_syms):
        root_id = _find(idx)
        groups.setdefault(root_id, []).append(sym)
    clusters = [sorted(v) for v in groups.values() if len(v) >= 2]
    clusters.sort(key=lambda c: c[0])
    return clusters


def build_pit_listing(ranked: pd.DataFrame, n: int) -> pd.DataFrame:
    """Top-N by rank. Delisted/ended names that made the cut stay in the listing."""
    top = ranked.head(n).copy()
    top["in_top_n"] = True
    return top


def _vintage_ingest_date(vrec: dict) -> date | None:
    window = vrec.get("window")
    if isinstance(window, (list, tuple)) and len(window) >= 2:
        dt = _to_date(window[1])
        if dt is not None:
            return dt
    for key in ("ingested_utc", "built_utc"):
        dt = _to_date(vrec.get(key))
        if dt is not None:
            return dt
    return None


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--warehouse", default=DEFAULT_WAREHOUSE)
    ap.add_argument("--n", type=int, default=1000, help="universe size (default 1000, free tier)")
    ap.add_argument("--asof", default=None,
                    help="point-in-time as-of date YYYY-MM-DD (default: today)")
    ap.add_argument("--min-bars", type=int, default=DEFAULT_MIN_BARS,
                    help=f"minimum number of bars up to asof to be rankable "
                         f"(default {DEFAULT_MIN_BARS}; pre-registered quality floor, "
                         "hermes-tasks #182 — pass 1 to restore the old permissive mode)")
    ap.add_argument("--min-avg-dollar-volume", type=float, default=DEFAULT_MIN_AVG_DOLLAR_VOLUME,
                    help=f"minimum mean daily dollar volume ({DOLLAR_VOLUME_BASIS}) to be "
                         f"rankable, in USD (default {DEFAULT_MIN_AVG_DOLLAR_VOLUME:.0f} = $1M; "
                         "pre-registered floor — pass 0 to disable)")
    ap.add_argument(
        "--exchange",
        default=None,
        help="optional comma-separated exchange filter (e.g. 'US' or 'US,LSE'; default: all non-FX exchanges)",
    )
    ap.add_argument("--include-otc", action="store_true",
                    help="include noisy OTC tiers on active symbols (PINK/OTCGREY/OTCCE/OTCBB); "
                         "default excludes active noisy OTC while retaining delisted=1 issues "
                         "and OTCMKTS/OTCQX/OTCQB")
    ap.add_argument("--adv-window-bars", type=int, default=None,
                    help="optional trailing bar window anchored to each symbol's calendar "
                         "last_date <= asof (up to ceil(N*365.25/252) calendar days; default: full history)")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.warehouse)
    asof = args.asof or date.today().isoformat()
    research, vrec = vintage_is_research(root)
    if research:
        log(
            f"REFUSED: legacy research-grade/yfinance vintage detected "
            f"(vendor={vrec.get('vendor')!r}, research_grade={vrec.get('research_grade')}) — "
            f"retired under v4.3 sole-vendor EODHD PIT policy."
        )
        return 2
    vintage_end = _vintage_ingest_date(vrec)
    allowed_ex = _parse_exchanges_arg(args.exchange)
    log(f"streaming bars from {root}/eod …")
    splits_by_symbol = load_all_splits(root)
    symbol_metadata = load_symbol_metadata(root)
    sector_exchanges = sorted(allowed_ex) if allowed_ex else ["US"]
    sectors_by_symbol: dict[str, str] = {}
    for s_ex in sector_exchanges:
        sectors_by_symbol.update(load_sector_map(root, exchange=s_ex))
    fx_rates_to_usd = wh.load_fx_rates_to_usd(root, asof=asof)
    ranked, quarantine, total_bars, total_symbols = build_ranked_table_from_warehouse(
        root,
        asof,
        min_bars=args.min_bars,
        min_avg_dollar_volume=args.min_avg_dollar_volume,
        splits_by_symbol=splits_by_symbol,
        symbol_metadata=symbol_metadata,
        sectors_by_symbol=sectors_by_symbol,
        vintage_end=vintage_end,
        include_otc=bool(args.include_otc),
        adv_window_bars=args.adv_window_bars,
        exchanges=allowed_ex,
        fx_rates_to_usd=fx_rates_to_usd,
    )
    log(f"scanned {total_bars} bars, {total_symbols} symbols, "
        f"{len(splits_by_symbol)} cached splits file(s), "
        f"{len(symbol_metadata)} symbol metadata entry(ies), "
        f"{len(sectors_by_symbol)} sector mapping(s)")
    n_non_common = int(ranked.attrs.get("non_common_excluded", 0))
    n_splits_verified = int(ranked.attrs.get("splits_verified_symbols", 0))
    n_splits_missing = int(ranked.attrs.get("splits_missing_symbols", 0))
    reason_counts = dict(ranked.attrs.get("quarantined_by_reason", {}))

    if n_non_common:
        log(f"quality filter: excluded {n_non_common} non-common-stock symbols "
            f"(warrants/units/rights/preferred) from ranking")
    n_quarantined_total = int(len(quarantine))
    n_quarantined_post = (
        int(quarantine["passes_quality_floors"].sum()) if n_quarantined_total else 0
    )
    if args.min_bars > 0 or args.min_avg_dollar_volume > 0:
        log(f"quality floors: min_bars>={args.min_bars}, "
            f"min_avg_dollar_volume>=${args.min_avg_dollar_volume:,.0f} "
            f"(hermes-tasks #182 pre-registered floors)")
    log(f"dollar-volume basis: {DOLLAR_VOLUME_BASIS} "
        f"(splits verified={n_splits_verified}, missing={n_splits_missing})")

    if "rank" in ranked.columns:
        ranked = ranked.drop(columns=["rank"]).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    top = build_pit_listing(ranked, args.n)

    uroot = os.path.join(root, "universe")
    ranked_path = os.path.join(uroot, f"ranked_{asof}.parquet")
    top_path = os.path.join(uroot, f"top{args.n}_pit_{asof}.parquet")
    wh.write_parquet_atomic(ranked, ranked_path)
    wh.write_parquet_atomic(top, top_path)

    candidate_q_path = os.path.join(uroot, f"quarantined_{asof}.parquet")
    quarantined_path: str | None = None
    if n_quarantined_total:
        quarantined_path = candidate_q_path
        wh.write_parquet_atomic(quarantine, quarantined_path)
        log(f"quarantine table written: {quarantined_path} "
            f"({n_quarantined_total} total, {n_quarantined_post} post-floors)")
    elif os.path.exists(candidate_q_path):
        # Remove stale quarantine file from an earlier run so vintage hash stays clean.
        os.remove(candidate_q_path)

    # Detect copied pre-spinoff / dual-class histories across the FULL ranked
    # table (strictly inside the discovery window, excluding trailing 252-bar
    # holdout) so neither top-N swaps nor random draws pair copied histories.
    top_ex = str(top["exchange"].iloc[0]).upper() if not top.empty else (sorted(allowed_ex)[0] if allowed_ex else "US")
    ranked_exchanges = (
        sorted({str(x).upper() for x in ranked["exchange"].dropna().unique()})
        if not ranked.empty
        else [top_ex]
    )
    dup_clusters: list[list[str]] = []
    if not ranked.empty:
        date_bounds: dict[str, tuple[date, date]] = {}
        for row in ranked[["symbol", "first_date", "last_date"]].itertuples(index=False, name=None):
            d_lo = _to_date(row[1])
            d_hi = _to_date(row[2])
            if d_lo is not None and d_hi is not None:
                date_bounds[str(row[0]).upper()] = (d_lo, d_hi)
        for ex_item in ranked_exchanges:
            ex_syms = ranked[ranked["exchange"].astype(str).str.upper() == ex_item]["symbol"].tolist()
            dup_clusters.extend(
                detect_duplicate_history_clusters(
                    root,
                    ex_syms,
                    exchange=ex_item,
                    asof=asof,
                    exclude_holdout_bars=252,
                    date_bounds=date_bounds,
                )
            )
    dup_clusters.sort(key=lambda c: c[0])
    candidate_dup_path = os.path.join(uroot, f"duplicate_clusters_{asof}.json")
    dup_path: str | None = None
    if dup_clusters:
        dup_path = candidate_dup_path
        wh.write_json_atomic(
            {
                "asof": asof,
                "exchange": top_ex,
                "exchanges": ranked_exchanges,
                "exclude_holdout_bars": 252,
                "scanned_scope": "ranked",
                "clusters": dup_clusters,
            },
            dup_path,
        )
        log(
            f"duplicate-history guard: detected {len(dup_clusters)} cluster(s) "
            f"({sum(len(c) for c in dup_clusters)} symbols) -> {dup_path}"
        )
    elif os.path.exists(candidate_dup_path):
        os.remove(candidate_dup_path)

    n_ended = int(ranked["ended_before_asof"].sum())
    n_ended_top = int(top["ended_before_asof"].sum())
    top_sector_counts = (
        {str(k): int(v) for k, v in top["sector"].value_counts().items()}
        if (not top.empty and "sector" in top.columns)
        else {}
    )
    survivorship = ("none — names whose series ended before asof stay in the "
                    "ranking with ended_before_asof/delisted flags and their last_date")
    window_note = (
        f"EODHD PIT window {vrec.get('window')}"
        if vrec.get("window") is not None
        else "EODHD PIT warehouse"
    )
    manifest = {
        "asof": asof,
        "n": args.n,
        "min_bars": args.min_bars,
        "min_avg_dollar_volume": args.min_avg_dollar_volume,
        "adv_window_bars": args.adv_window_bars,
        "adv_window_anchor": "symbol_last_date_calendar",
        "exchanges": sorted(allowed_ex) if allowed_ex is not None else ranked_exchanges,
        "dollar_volume_basis": DOLLAR_VOLUME_BASIS,
        "exchange_filter": {
            "include_otc": bool(args.include_otc),
            "otc_excluded_active_only": not bool(args.include_otc),
            "excluded_otc_exchanges": (
                [] if args.include_otc else sorted(NOISY_OTC_EXCHANGES_BY_FEED.get(top_ex, ()))
            ),
        },
        "splits_coverage": {
            "symbols_with_splits_file": n_splits_verified,
            "symbols_without_splits_file": n_splits_missing,
        },
        "sector_counts": top_sector_counts,
        "non_common_excluded": n_non_common,
        "ranked_path": ranked_path,
        "top_path": top_path,
        "duplicate_history_clusters": {
            "clusters_count": len(dup_clusters),
            "symbols_in_clusters": sum(len(c) for c in dup_clusters),
            "path": dup_path,
        },
        "data_quality_screen": {
            "quarantined_total": n_quarantined_total,
            "quarantined_would_pass_floors": n_quarantined_post,
            "quarantined_by_reason": reason_counts,
            "quarantined_path": quarantined_path,
            "thresholds": {
                "eodhd_sentinel_price": EODHD_SENTINEL_PRICE,
                "max_internal_gap_calendar_days": MAX_INTERNAL_GAP_CALENDAR_DAYS,
                "max_single_day_price_mult": MAX_SINGLE_DAY_PRICE_MULT,
                "max_split_exdate_price_mult": MAX_SPLIT_EXDATE_PRICE_MULT,
                "max_single_bar_dv_pre_2010_usd": MAX_SINGLE_BAR_DV_PRE_2010_USD,
                "max_single_bar_dv_2010_2017_usd": MAX_SINGLE_BAR_DV_2010_2017_USD,
                "max_single_bar_dollar_volume_usd": MAX_SINGLE_BAR_DOLLAR_VOLUME_USD,
                "single_bar_spike_mult": SINGLE_BAR_SPIKE_MULT,
                "single_bar_spike_min_dv_usd": SINGLE_BAR_SPIKE_MIN_DV_USD,
                "min_median_raw_close_usd": MIN_MEDIAN_RAW_CLOSE_USD,
            },
        },
        "symbols_ranked": int(len(ranked)),
        "symbols_ended_before_asof": n_ended,
        "top_n_contains_ended_names": n_ended_top,
        "research_grade": False,
        "vendor": vrec.get("vendor"),
        "delist_idx_available": True,
        "survivorship_bias": survivorship,
        "window_note": window_note,
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }
    wh.write_json_atomic(manifest, os.path.join(uroot, "manifest.json"))
    vintage_extra: dict = {
        k: v for k, v in vrec.items() if k not in _VOLATILE_VINTAGE_KEYS
    }
    vintage_extra["built_by"] = "universe"
    vintage_extra["universe"] = manifest
    rec = wh.write_vintage(root, extra=vintage_extra)

    log(f"ranked {len(ranked)} symbols as of {asof} ({n_ended} ended before asof — kept, flagged); "
        f"top {len(top)} written ({n_ended_top} ended names inside top-N)")
    if not top.empty:
        head = top.head(5)[["rank", "symbol", "avg_dollar_volume", "last_date", "ended_before_asof"]]
        log("top-5:\n" + head.to_string(index=False))
    log(f"vintage {rec['vintage'][:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())

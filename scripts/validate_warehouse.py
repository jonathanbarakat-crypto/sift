#!/usr/bin/env python3
"""Automated post-ingest validation and vintage-promotion gate for SIFT warehouses.

Checks five production invariants fail-closed before promoting a rebuilt or
incrementally updated warehouse vintage:
  1. ``VINTAGE`` matches recomputed ``warehouse_vintage_hash(root)``
  2. ``universe/manifest.json`` is valid, non-research-grade, and ``delist_idx_available``
  3. ``splits_coverage.symbols_without_splits_file == 0``
  4. ``sift.web.mining._resolve_warehouse_universe(root, env="production", require_pit_universe=True)``
     resolves cleanly with ``mode == "pit_manifest"`` and at least ``--min-selected`` symbols
  5. Pre-registered bellwether equities (e.g. ``AAPL,MSFT,NVDA,AMZN,BRK-A``) remain
     ranked and non-quarantined, and (when ``--prior-manifest`` is passed) the
     quarantine count did not jump unexpectedly.

Usage:
    python3 scripts/validate_warehouse.py --warehouse data/warehouse
    python3 scripts/validate_warehouse.py --warehouse data/warehouse --prior-manifest /path/prev_manifest.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data import universe as pit_universe  # noqa: E402
from data import warehouse as wh  # noqa: E402
from sift.web.mining import _parquet_base_stem, _resolve_warehouse_universe  # noqa: E402

DEFAULT_BELLWETHERS = ("AAPL", "MSFT", "NVDA", "AMZN", "BRK-A")


def _resolve_inside_universe(wh_root: Path, raw_path: Any) -> Path | None:
    """Resolve a manifest-referenced file strictly inside ``<wh_root>/universe/``."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    uroot = (wh_root / "universe").resolve()
    if not uroot.is_dir():
        return None
    cand = Path(raw_path.strip())
    if not cand.is_absolute():
        cand = uroot / cand
    try:
        resolved = cand.resolve()
    except (OSError, ValueError):
        return None
    if not resolved.is_relative_to(uroot) or not resolved.is_file():
        return None
    return resolved


def _check_calendar_breadth(
    wh_root: Path,
    resolved: Any,
    *,
    exchange: str = "US",
    max_rogue_dates: int = 0,
) -> tuple[bool, dict[str, Any]]:
    """Count finite positive bars per YYYY-MM-DD across resolved PIT symbols
    using a compact Counter (no dense matrix allocation), strictly ticker-free."""
    ex_suffix = f".{exchange.upper()}"
    asof_cut = str(resolved.asof)[:10] if resolved.asof else None
    bounds_map = {str(k).upper(): v for k, v in (resolved.date_bounds or {}).items()}
    date_counts: Counter[str] = Counter()
    symbols_loaded = 0

    for sym in resolved.symbols:
        raw_stem = sym[: -len(ex_suffix)] if sym.upper().endswith(ex_suffix) else sym
        base = _parquet_base_stem(raw_stem)
        df = wh.read_parquet(wh.eod_parquet_path(str(wh_root), exchange, base))
        if (df is None or df.empty) and base != sym:
            df = wh.read_parquet(
                wh.eod_parquet_path(str(wh_root), exchange, _parquet_base_stem(sym))
            )
        if df is None or df.empty or "date" not in df.columns or "adjusted_close" not in df.columns:
            continue
        dates = df["date"].astype(str).str.slice(0, 10)
        adj = pd.to_numeric(df["adjusted_close"], errors="coerce")
        s = pd.Series(adj.to_numpy(dtype=float, copy=False), index=dates.to_numpy())
        s = s[~s.index.duplicated(keep="last")]
        idx_str = s.index
        if asof_cut is not None:
            s = s[idx_str <= asof_cut]
            idx_str = s.index
        seg_bounds = bounds_map.get(sym.upper()) or bounds_map.get(raw_stem.upper())
        if seg_bounds is not None:
            b_lo, b_hi = seg_bounds
            s = s[(idx_str >= b_lo) & (idx_str <= b_hi)]
        if s.notna().sum() < 2:
            continue
        symbols_loaded += 1
        vals = s.to_numpy(dtype=float, copy=False)
        valid_mask = np.isfinite(vals) & (vals > 0.0)
        for d in s.index[valid_mask]:
            date_counts[str(d)] += 1

    if len(resolved.symbols) < 10 or symbols_loaded < 10:
        return True, {
            "skipped_small_panel": True,
            "symbols_checked": symbols_loaded,
            "dates_checked": len(date_counts),
            "median_breadth": None,
            "min_breadth_threshold": None,
            "rogue_dates": [],
            "max_rogue_dates": int(max_rogue_dates),
        }

    if not date_counts:
        return True, {
            "symbols_checked": symbols_loaded,
            "dates_checked": 0,
            "median_breadth": 0.0,
            "min_breadth_threshold": 0,
            "rogue_dates": [],
            "max_rogue_dates": int(max_rogue_dates),
        }

    pos_counts = np.fromiter(date_counts.values(), dtype=int)
    median_breadth = float(np.median(pos_counts))
    min_breadth = max(2, int(math.ceil(0.05 * median_breadth)))
    rogue_dates = [
        {"date": d, "active_count": int(c)}
        for d, c in sorted(date_counts.items())
        if c < min_breadth
    ]
    passed = len(rogue_dates) <= int(max_rogue_dates)
    return passed, {
        "symbols_checked": symbols_loaded,
        "dates_checked": len(date_counts),
        "median_breadth": median_breadth,
        "min_breadth_threshold": min_breadth,
        "rogue_dates": rogue_dates,
        "max_rogue_dates": int(max_rogue_dates),
    }


def validate_warehouse(
    root: str,
    *,
    exchange: str = "US",
    min_selected: int = 1000,
    min_delisted: int = 1,
    bellwethers: tuple[str, ...] = DEFAULT_BELLWETHERS,
    prior_manifest_path: str | None = None,
    max_quarantine_delta_pct: float = 10.0,
    skip_vintage_rehash: bool = False,
    check_calendar_breadth: bool = False,
    max_rogue_dates: int = 0,
) -> dict[str, Any]:
    """Run all production gates and return a structured report with ``ok: bool``."""
    wh_root = Path(root).resolve()
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def _record(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"ok": bool(passed), "detail": detail}
        if not passed:
            failures.append(f"{name}: {detail}")

    # 1. VINTAGE integrity
    stored_v = wh.read_vintage(str(wh_root))
    vjson = wh.read_json(str(wh_root / wh.VINTAGE_JSON)) or {}
    if skip_vintage_rehash:
        v_ok = bool(stored_v) and stored_v == vjson.get("vintage")
        _record("vintage_integrity", v_ok, {"stored": stored_v, "vintage_json": vjson.get("vintage"), "rehashed": False})
    else:
        computed_v = wh.warehouse_vintage_hash(str(wh_root))
        v_ok = bool(stored_v) and stored_v == vjson.get("vintage") == computed_v
        _record(
            "vintage_integrity",
            v_ok,
            {"stored": stored_v, "vintage_json": vjson.get("vintage"), "computed": computed_v, "rehashed": True},
        )

    # 2. Manifest validity, path containment, freshness, & survivorship flags
    manifest = wh.read_json(str(wh_root / "universe" / "manifest.json"))
    ranked_file = _resolve_inside_universe(
        wh_root, manifest.get("ranked_path") if isinstance(manifest, dict) else None
    )
    top_file = _resolve_inside_universe(
        wh_root, manifest.get("top_path") if isinstance(manifest, dict) else None
    )
    vjson_uni = vjson.get("universe") if isinstance(vjson, dict) else None
    fresh_ok = (
        isinstance(manifest, dict)
        and isinstance(vjson_uni, dict)
        and vjson.get("built_by") == "universe"
        and bool(manifest.get("built_utc"))
        and vjson_uni.get("built_utc") == manifest.get("built_utc")
        and vjson_uni.get("asof") == manifest.get("asof")
    )
    m_ok = (
        isinstance(manifest, dict)
        and fresh_ok
        and manifest.get("research_grade") is False
        and manifest.get("delist_idx_available") is True
        and ranked_file is not None
        and top_file is not None
    )
    _record(
        "manifest_contract",
        m_ok,
        {
            "exists": isinstance(manifest, dict),
            "asof": manifest.get("asof") if isinstance(manifest, dict) else None,
            "fresh_vintage_match": fresh_ok,
            "built_by": vjson.get("built_by") if isinstance(vjson, dict) else None,
            "research_grade": manifest.get("research_grade") if isinstance(manifest, dict) else None,
            "delist_idx_available": manifest.get("delist_idx_available") if isinstance(manifest, dict) else None,
            "ranked_path_contained": ranked_file is not None,
            "top_path_contained": top_file is not None,
        },
    )

    # 3. Splits coverage == 100%
    sc = (manifest or {}).get("splits_coverage") if isinstance(manifest, dict) else None
    missing_splits = sc.get("symbols_without_splits_file") if isinstance(sc, dict) else None
    verified_splits = sc.get("symbols_with_splits_file") if isinstance(sc, dict) else None
    _record(
        "splits_coverage",
        isinstance(sc, dict) and missing_splits == 0 and (verified_splits or 0) > 0,
        {"verified": verified_splits, "missing": missing_splits},
    )

    # 4. Production PairCatalog universe resolution
    resolved = _resolve_warehouse_universe(
        wh_root, env="production", require_pit_universe=True, exchange=exchange
    )
    cat_ok = (
        resolved is not None
        and resolved.mode == "pit_manifest"
        and len(resolved.symbols) >= min_selected
    )
    _record(
        "pair_catalog_resolution",
        cat_ok,
        {
            "mode": resolved.mode if resolved else None,
            "selected": len(resolved.symbols) if resolved else 0,
            "min_selected": min_selected,
            "forbidden": len(resolved.all_symbols) if resolved else 0,
            "quarantined_excluded": resolved.quarantined_excluded if resolved else None,
            "duplicate_pairs_blocked": len(resolved.duplicate_pairs) if resolved else None,
        },
    )

    # 5. Bellwether & delisted-survivorship checks (using contained ranked parquet)
    ranked_syms: set[str] = set()
    ranked_delisted_count = 0
    if ranked_file is not None:
        rdf = wh.read_parquet(str(ranked_file))
        if rdf is not None and "symbol" in rdf.columns:
            ranked_syms = {
                pit_universe.base_symbol_stem(str(s), exchange=exchange).upper()
                for s in rdf["symbol"].dropna()
            }
            if "ended_before_asof" in rdf.columns:
                ranked_delisted_count = int(rdf["ended_before_asof"].fillna(False).astype(bool).sum())
    manifest_delisted = (
        int(manifest.get("symbols_ended_before_asof") or 0)
        if isinstance(manifest, dict)
        else 0
    )
    delisted_ok = (manifest_delisted >= min_delisted) and (ranked_delisted_count >= min_delisted)
    _record(
        "delisted_coverage",
        delisted_ok,
        {
            "manifest_delisted": manifest_delisted,
            "ranked_delisted": ranked_delisted_count,
            "min_delisted": min_delisted,
        },
    )

    missing_bellwethers = [b for b in bellwethers if b.upper() not in ranked_syms]
    _record(
        "bellwethers_ranked",
        len(missing_bellwethers) == 0,
        {"checked": list(bellwethers), "missing": missing_bellwethers},
    )

    # 6. Optional quarantine delta check vs prior manifest
    if prior_manifest_path:
        prior = wh.read_json(prior_manifest_path) or {}
        prev_q = int(((prior.get("data_quality_screen") or {}).get("quarantined_total")) or 0)
        curr_q = int((((manifest or {}).get("data_quality_screen") or {}).get("quarantined_total")) or 0)
        delta_pct = (abs(curr_q - prev_q) / max(prev_q, 1)) * 100.0
        _record(
            "quarantine_delta",
            delta_pct <= max_quarantine_delta_pct,
            {"prior": prev_q, "current": curr_q, "delta_pct": round(delta_pct, 2), "max_pct": max_quarantine_delta_pct},
        )

    # 7. Optional calendar-breadth rogue closure-date check (ticker-free)
    if check_calendar_breadth and resolved is not None:
        cb_ok, cb_detail = _check_calendar_breadth(
            wh_root,
            resolved,
            exchange=exchange,
            max_rogue_dates=max_rogue_dates,
        )
        _record("calendar_breadth", cb_ok, cb_detail)

    return {
        "ok": len(failures) == 0,
        "warehouse": str(wh_root),
        "vintage": stored_v,
        "checks": checks,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--warehouse", required=True, help="warehouse root directory")
    ap.add_argument("--exchange", default="US")
    ap.add_argument("--min-selected", type=int, default=1000)
    ap.add_argument("--min-delisted", type=int, default=1)
    ap.add_argument(
        "--bellwethers",
        default=",".join(DEFAULT_BELLWETHERS),
        help="comma-separated symbols that must be ranked and non-quarantined",
    )
    ap.add_argument("--prior-manifest", default=None, help="optional prior manifest.json for delta check")
    ap.add_argument("--max-quarantine-delta-pct", type=float, default=10.0)
    ap.add_argument("--skip-vintage-rehash", action="store_true", help="skip full sha256 walk (fast check)")
    ap.add_argument("--check-calendar-breadth", action="store_true", help="check active symbol breadth per date for rogue closure bars")
    ap.add_argument("--max-rogue-dates", type=int, default=0, help="maximum allowed rogue low-breadth calendar dates (default: 0)")
    args = ap.parse_args(argv)

    bellwethers = tuple(s.strip().upper() for s in args.bellwethers.split(",") if s.strip())
    report = validate_warehouse(
        args.warehouse,
        exchange=args.exchange,
        min_selected=args.min_selected,
        min_delisted=args.min_delisted,
        bellwethers=bellwethers,
        prior_manifest_path=args.prior_manifest,
        max_quarantine_delta_pct=args.max_quarantine_delta_pct,
        skip_vintage_rehash=args.skip_vintage_rehash,
        check_calendar_breadth=args.check_calendar_breadth,
        max_rogue_dates=args.max_rogue_dates,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

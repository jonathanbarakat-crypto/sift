"""Multi-Horizon Decks (S6) FastAPI router (v4.2 §4–§5 + v4.4 §5–§6).

Hard rules enforced here:
- Fail-closed flag gate: every endpoint checks `flags.decks_v4_2_enabled(user_id)`
  and returns HTTP 503 when disabled (kill-switches: `SIFT_DECKS_V4_2=0` or
  `SIFT_CARDS_V4_1=0`).
- Zero raw data / tickers / returns / `sr_ann` / `params_json` leaks:
  * `params_json` is read ONLY inside `compute_deck_s6_inputs` and
    `_resolve_card_gics_sector` on `_engine_pool`, and NEVER leaves those helpers.
  * Every JSON response flows through `json_responder` (`guard_api_payload`).
  * Error messages are static, compliance-clean phrases — never raw exception
    strings or user-supplied IDs/tickers.
- Beta isolation & non-transferability:
  * Ranked deck pools are strictly scoped to `cards_for_owner(user.user_id)`.
  * Foreign or unknown deck/card IDs return uniform 404 (no existence oracle).
  * Custom decks stay informational only (`rank=None`, unshareable, HTTP 403 on
    `/face` with `deck_copy.deck_custom_warning()`).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from data import sectors as sector_meta
from sift import flags
from sift.cards import CardError
from sift.decks import GICS_SECTORS, Deck, DeckError, bucket_config
from sift.decks import copy as deck_copy
from sift.gauntlet import config as cfg
from sift.gauntlet import lead_lag as ll
from sift.gauntlet import stats
from sift.web.compliance import ComplianceError
from sift.web.mining import MiningError

# Reconcile `data/sectors.py::SECTOR_BUCKETS` (warehouse metadata & compliance
# enum) with `sift/decks/__init__.py::GICS_SECTORS` (fixed bucket grid).
# `"consumer"` is intentionally omitted from `_WAREHOUSE_TO_GICS` because it
# cannot be unambiguously mapped to discretionary vs. staples without fabricating
# metadata; such cards resolve honestly to `"unclassified"`.
_WAREHOUSE_TO_GICS: dict[str, str] = {
    "energy": "energy",
    "materials": "materials",
    "industrials": "industrials",
    "financials": "financials",
    "utilities": "utilities",
    "real_estate": "real_estate",
    "technology": "information_technology",
    "healthcare": "health_care",
    "communication": "communication_services",
}

_GICS_TO_PUBLIC_SECTOR: dict[str, str] = {
    "all": "all",
    "unclassified": "unclassified",
    "energy": "energy",
    "materials": "materials",
    "industrials": "industrials",
    "financials": "financials",
    "utilities": "utilities",
    "real_estate": "real_estate",
    "information_technology": "technology",
    "health_care": "healthcare",
    "communication_services": "communication",
    "consumer_discretionary": "consumer",
    "consumer_staples": "consumer",
}

# Strict allowlist for S6 telemetry exposed via JSON / deck face stage_stats.
# Excludes `sr_ann`, raw returns, gross/net series, `total_cost_bps`, and any
# parameter dictionary.
_S6_SUMMARY_KEYS: tuple[str, ...] = (
    "pass",
    "t_net",
    "dsr",
    "pbo",
    "pbo_computed",
    "pbo_S",
    "min_trl",
    "min_trl_ok",
    "T_scope",
    "n_eff",
    "name_overlap_mean",
    "half_spread_bps_used",
    "cost_source",
    "half_spread_proxy",
    "rebalance_cadence",
    "effective_scope_id",
    "effective_horizon_years",
    "informational_only",
)

_MAX_CUSTOM_DECK_CARDS = 200


class _DeckConflictError(Exception):
    """Internal sentinel when a ranked bucket is already owned by another user."""


class _CustomFaceRefusedError(Exception):
    """Internal sentinel when `/face` is requested for an unshareable custom deck."""


class _NotOwnedOrMissingError(Exception):
    """Internal sentinel mapped to uniform 404 (no foreign-ID existence oracle)."""


def _clean_s6_value(val: Any) -> Any:
    if isinstance(val, bool) or val is None or isinstance(val, int) or isinstance(val, str):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return round(val, 6)
    return None


def _extract_s6_summary(raw_detail: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw_detail, dict):
        return None
    return {k: _clean_s6_value(raw_detail.get(k)) for k in _S6_SUMMARY_KEYS if k in raw_detail}


def _load_s6_detail(con, deck_id: str) -> dict[str, Any] | None:
    row = con.execute(
        "SELECT s6_detail_json FROM deck WHERE deck_id=?", (deck_id,)
    ).fetchone()
    if row is None or not row["s6_detail_json"]:
        return None
    try:
        parsed = json.loads(row["s6_detail_json"])
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _deck_summary(deck: Deck, *, handle: str, con) -> dict[str, Any]:
    raw_detail = _load_s6_detail(con, deck.deck_id)
    is_custom = deck.kind == "custom"
    pub_rank = None if is_custom else deck.rank
    try:
        fams = json.loads(deck.family_mix)
        if not isinstance(fams, list):
            fams = []
    except (json.JSONDecodeError, TypeError, ValueError):
        fams = []
    try:
        members = json.loads(deck.member_card_ids)
        if not isinstance(members, list):
            members = []
    except (json.JSONDecodeError, TypeError, ValueError):
        members = []
    return {
        "deck_id": deck.deck_id,
        "kind": deck.kind,
        "scope_id": deck.scope_id,
        "size": int(deck.size),
        "sector": _GICS_TO_PUBLIC_SECTOR.get(deck.sector, "unclassified"),
        "family_mix": [str(f) for f in fams],
        "horizon": deck.horizon,
        "effective_horizon_years": deck.effective_horizon_years,
        "horizon_label": deck_copy.deck_horizon_label(
            deck.horizon,
            effective_horizon_years=deck.effective_horizon_years,
            handle=handle,
        ),
        "rank": pub_rank,
        "rank_label": deck_copy.deck_rank_label(
            pub_rank,
            kind=deck.kind,
            handle=handle,
        ),
        "s6_pass": None if deck.s6_pass is None else bool(deck.s6_pass),
        "member_card_ids": [str(m) for m in members],
        "created_at": float(deck.created_at),
        "shareable": not is_custom,
        "s6_summary": _extract_s6_summary(raw_detail),
    }


def _lookup_wh_idx(catalog, sym: str) -> int | None:
    sym_idx = getattr(catalog, "_wh_symbol_idx", None)
    if not sym_idx:
        return None
    raw_u = str(sym or "").strip().upper()
    if raw_u in sym_idx:
        return int(sym_idx[raw_u])
    for var in sector_meta.symbol_stem_variants(raw_u, exchange="US"):
        if var in sym_idx:
            return int(sym_idx[var])
    return None


def _load_trial_params(runtime, trial_id: str) -> dict[str, Any]:
    row = runtime.ledger.con.execute(
        "SELECT params_json FROM trial WHERE trial_id=?",
        (trial_id,),
    ).fetchone()
    if row is None or not row["params_json"]:
        raise DeckError("missing trial record for deck member card")
    try:
        params = json.loads(row["params_json"])
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise DeckError("unreadable trial record for deck member card") from exc
    if not isinstance(params, dict):
        raise DeckError("invalid trial specification for deck member card")
    return params


def _resolve_card_gics_sector(runtime, card) -> str:
    """Resolve one card's GICS bucket label strictly server-side.

    ALWAYS returns a non-`None` string (`"unclassified"` when unknown, mixed,
    synthetic, or ambiguous) so `ranked_membership` never lets an unknown-sector
    card sneak into a sector-specific bucket.
    """
    try:
        params = _load_trial_params(runtime, card.trial_id)
    except DeckError:
        return "unclassified"
    if params.get("preset"):
        return "unclassified"
    legs: tuple[str, str] | None = None
    if card.family == "pairs":
        pair = params.get("pair")
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            legs = (str(pair[0]), str(pair[1]))
    elif card.family == "lead_lag":
        lead, foll = params.get("leader"), params.get("follower")
        if lead and foll:
            legs = (str(lead), str(foll))
    if legs is None:
        return "unclassified"
    sec_a = _WAREHOUSE_TO_GICS.get(runtime.catalog._sector_for_symbol(legs[0]))
    sec_b = _WAREHOUSE_TO_GICS.get(runtime.catalog._sector_for_symbol(legs[1]))
    if sec_a and sec_b and sec_a == sec_b:
        return sec_a
    return "unclassified"


def _build_sector_of(runtime, cards: list[Any]) -> dict[str, str]:
    return {c.card_id: _resolve_card_gics_sector(runtime, c) for c in cards}


def _normalize_requested_sector(raw_sector: Any) -> str:
    if raw_sector is None or raw_sector == "":
        return cfg.DECK_SECTOR_ALL
    if not isinstance(raw_sector, str):
        raise ValueError("Invalid sector.")
    sec = raw_sector.strip().lower()
    if sec == cfg.DECK_SECTOR_ALL or sec in GICS_SECTORS:
        return sec
    if sec in _WAREHOUSE_TO_GICS:
        return _WAREHOUSE_TO_GICS[sec]
    if sec == "consumer":
        raise ValueError("Sector cannot be disambiguated in the fixed grid.")
    raise ValueError("Invalid sector.")


def _validate_scope_id(runtime, raw_scope: Any) -> str:
    if not isinstance(raw_scope, str):
        raise ValueError("Invalid scope_id.")
    scope_id = raw_scope.strip()
    if not cfg.is_horizon_scope(scope_id):
        raise ValueError("Invalid scope_id.")
    if scope_id.startswith("synthetic_") and not runtime.catalog.allow_synthetic_examples:
        raise ValueError("Synthetic scope is not enabled.")
    return scope_id


def _vintage_for_scope(runtime, scope_id: str) -> str:
    if scope_id.startswith("synthetic_"):
        return "synthetic-example-v1"
    return str(getattr(runtime.catalog, "_wh_vintage", "no-vintage") or "no-vintage")


def compute_deck_s6_inputs(
    runtime, deck: Deck
) -> tuple[np.ndarray, list[set[str]], np.ndarray | None]:
    """Reconstruct S6 walk-forward component returns, name sets, and a
    deduplicated price panel strictly server-side inside `runtime.aengine`.

    `params_json` and raw symbol identifiers never leave this helper.
    """
    try:
        member_card_ids = json.loads(deck.member_card_ids)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise DeckError("invalid deck membership") from exc
    if not isinstance(member_card_ids, list) or not member_card_ids:
        raise DeckError("deck has no member cards")

    member_cards = []
    for cid in member_card_ids:
        try:
            member_cards.append(runtime.card_layer.cards.get_card(str(cid)))
        except CardError as exc:
            raise DeckError("deck member card missing") from exc

    eff_h = deck.effective_horizon_years
    if eff_h is None:
        hs = [int(c.horizon_years) for c in member_cards if c.horizon_years is not None]
        eff_h = min(hs) if hs else None
    if eff_h is None or int(eff_h) not in cfg.HORIZON_SCOPE_FOR_YEARS:
        raise DeckError("deck effective horizon could not be resolved")
    eff_h = int(eff_h)

    if str(deck.scope_id).startswith("synthetic_"):
        effective_scope_id = f"synthetic_horizon_{eff_h}y"
    else:
        effective_scope_id = cfg.horizon_scope_for_years(eff_h)
    t_eff = cfg.scope_T(effective_scope_id)

    catalog = runtime.catalog
    ret_cols: list[np.ndarray] = []
    component_names: list[set[str]] = []
    price_cols: dict[str, np.ndarray] = {}
    prices_ok = True

    for card in member_cards:
        params = _load_trial_params(runtime, card.trial_id)
        try:
            if params.get("preset"):
                preset = str(params["preset"])
                default_form = (
                    cfg.LEAD_LAG_DEFAULT_FORMATION if card.family == "lead_lag" else 60
                )
                default_oz = (
                    cfg.LEAD_LAG_DEFAULT_OPEN_Z if card.family == "lead_lag" else 2.0
                )
                formation = int(params.get("formation", default_form))
                open_z = float(params.get("open_z", default_oz))
                close_z = float(params.get("close_z", 0.5))
                lag_bars = int(params.get("lag_bars", cfg.LEAD_LAG_DEFAULT_LAG))
                _, pin = catalog.build_input(
                    preset,
                    scope_id=effective_scope_id,
                    formation=formation,
                    open_z=open_z,
                    close_z=close_z,
                    lag_bars=lag_bars,
                )
                leg_keys = (f"synth:{preset}:a", f"synth:{preset}:b")
                names = set(leg_keys)
            elif card.family == "pairs" and params.get("pair"):
                pair = params["pair"]
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise DeckError("invalid pairs specification for deck component")
                si, sj = str(pair[0]), str(pair[1])
                if catalog._wh_prices is None:
                    raise DeckError("warehouse data unavailable for deck evaluation")
                i = _lookup_wh_idx(catalog, si)
                j = _lookup_wh_idx(catalog, sj)
                if i is None or j is None:
                    raise DeckError("deck component unavailable in active warehouse")
                formation = int(params.get("formation", 60))
                open_z = float(params.get("open_z", 2.0))
                close_z = float(params.get("close_z", 0.5))
                pin = catalog._build_warehouse_pair_input(
                    i,
                    j,
                    scope_id=effective_scope_id,
                    formation=formation,
                    open_z=open_z,
                    close_z=close_z,
                )
                leg_keys = (si.upper(), sj.upper())
                names = set(leg_keys)
            elif (
                card.family == "lead_lag"
                and params.get("leader")
                and params.get("follower")
            ):
                s_lead, s_foll = str(params["leader"]), str(params["follower"])
                if catalog._wh_prices is None:
                    raise DeckError("warehouse data unavailable for deck evaluation")
                li = _lookup_wh_idx(catalog, s_lead)
                fi = _lookup_wh_idx(catalog, s_foll)
                if li is None or fi is None:
                    raise DeckError("deck component unavailable in active warehouse")
                lag_bars = int(params.get("lag_bars", cfg.LEAD_LAG_DEFAULT_LAG))
                formation = int(params.get("formation", cfg.LEAD_LAG_DEFAULT_FORMATION))
                open_z = float(params.get("open_z", cfg.LEAD_LAG_DEFAULT_OPEN_Z))
                pin = catalog._build_warehouse_lead_lag_input(
                    li,
                    fi,
                    scope_id=effective_scope_id,
                    lag_bars=lag_bars,
                    formation=formation,
                    open_z=open_z,
                )
                leg_keys = (s_lead.upper(), s_foll.upper())
                names = set(leg_keys)
            else:
                raise DeckError("unsupported card family specification")
        except MiningError as exc:
            raise DeckError("unable to reconstruct deck component input") from exc

        pin_dv = getattr(pin, "dollar_volumes", None)
        hs_deck = "adv_vol" if pin_dv is not None else "roll"
        if card.family == "pairs":
            wf = stats.walk_forward_returns(
                pin.prices,
                formation=pin.formation,
                open_z=pin.open_z,
                close_z=pin.close_z,
                half_spreads=hs_deck,
                dollar_volumes=pin_dv,
                continuous=cfg.is_horizon_scope(effective_scope_id),
            )
            net = np.asarray(wf["net"], dtype=float)
        elif card.family == "lead_lag":
            wf = ll.lead_lag_walk_forward(
                pin.prices,
                market_returns=pin.market_returns,
                lag_bars=pin.lag_bars,
                hold_bars=pin.hold_bars,
                formation=pin.formation,
                open_z=pin.open_z,
                step=pin.step,
                half_spreads=hs_deck,
                dollar_volumes=pin_dv,
            )
            net = np.asarray(wf["net"], dtype=float)
        else:
            raise DeckError("unsupported card family")

        if net.ndim != 1 or net.size < t_eff:
            raise DeckError("insufficient component history for effective horizon")
        net_tail = net[-t_eff:]
        if not np.all(np.isfinite(net_tail)):
            raise DeckError("non-finite values in component history")
        ret_cols.append(net_tail)
        component_names.append(names)

        if prices_ok:
            p_mat = np.asarray(pin.prices, dtype=float)
            if p_mat.ndim == 2 and p_mat.shape[0] >= t_eff and p_mat.shape[1] == 2:
                p_tail = p_mat[-t_eff:]
                for col_idx, col_key in enumerate(leg_keys):
                    if col_key in price_cols:
                        continue
                    col = p_tail[:, col_idx]
                    if np.all(np.isfinite(col)) and np.all(col > 0.0):
                        price_cols[col_key] = col
                    else:
                        prices_ok = False
                        break
            else:
                prices_ok = False

    R = np.column_stack(ret_cols)
    prices_panel = (
        np.column_stack(list(price_cols.values())) if (prices_ok and price_cols) else None
    )
    return R, component_names, prices_panel


def _eligible_counts(cards: list[Any]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for horizon in cfg.DECK_HORIZONS:
        req_years = cfg.DECK_HORIZON_YEARS.get(horizon)
        counts: dict[str, int] = {}
        for family in cfg.DECK_FAMILIES:
            seen_conn: set[str] = set()
            n = 0
            for c in cards:
                if c.kind != "regular" or c.family != family:
                    continue
                if req_years is not None and c.horizon_years != req_years:
                    continue
                if c.connection_key is not None:
                    if c.connection_key in seen_conn:
                        continue
                    seen_conn.add(c.connection_key)
                n += 1
            counts[family] = n
        # Unique-connection count across mixed families
        seen_all: set[str] = set()
        n_mixed = 0
        for c in cards:
            if c.kind != "regular" or c.family not in cfg.DECK_FAMILIES:
                continue
            if req_years is not None and c.horizon_years != req_years:
                continue
            if c.connection_key is not None:
                if c.connection_key in seen_all:
                    continue
                seen_all.add(c.connection_key)
            n_mixed += 1
        counts["mixed_families"] = n_mixed
        out[horizon] = counts
    return out


def _map_deck_error(exc: DeckError, *, default_msg: str) -> tuple[str, int]:
    msg = str(exc)
    if "flag_off" in msg:
        return "Deck layer is disabled.", 503
    if "not satisfiable" in msg:
        return "Not enough eligible unique-connection cards for this bucket.", 400
    if "does not align with scope_id" in msg:
        return "Selected horizon bucket does not align with scope.", 400
    if "duplicate underlying connection" in msg:
        return "Duplicate underlying connection across horizons is not allowed in the same deck.", 400
    if "cannot mix synthetic and warehouse" in msg:
        return "Cannot mix synthetic and warehouse cards in the same deck.", 400
    if "belongs to" in msg or "non-transferable" in msg or "unknown deck_id" in msg:
        return "Deck not found.", 404
    return default_msg, 400


def build_decks_router(
    runtime,
    *,
    require_user,
    json_responder,
    require_json_ct,
) -> APIRouter:
    """Create the `/api/decks` FastAPI router bound to `runtime`."""
    router = APIRouter(prefix="/api/decks")

    def _flag_off_resp() -> JSONResponse:
        return json_responder({"ok": False, "error": "Deck layer is disabled."}, status_code=503)

    @router.get("/buckets")
    async def api_deck_buckets(request: Request) -> JSONResponse:
        user = await require_user(request)
        if not flags.decks_v4_2_enabled(user.user_id):
            return _flag_off_resp()

        def _load():
            pool = runtime.card_layer.cards.cards_for_owner(user.user_id)
            scopes = list(cfg.HORIZON_SCOPES)
            if runtime.catalog.allow_synthetic_examples:
                scopes.extend(sorted(cfg.SYNTHETIC_HORIZON_YEARS))
            return {
                "ok": True,
                "sizes": list(cfg.DECK_BUCKET_SIZES),
                "sectors": [cfg.DECK_SECTOR_ALL, *GICS_SECTORS],
                "families": list(cfg.DECK_FAMILIES),
                "horizons": list(cfg.DECK_HORIZONS),
                "scopes": scopes,
                "eligible_counts": _eligible_counts(pool),
                "telemetry_caveat": deck_copy.deck_telemetry_caveat(handle=user.user_id),
                "custom_warning": deck_copy.deck_custom_warning(handle=user.user_id),
                "cards_are_candidates": deck_copy.cards_are_candidates_line(handle=user.user_id),
                "decks_glossary": deck_copy.deck_glossary(handle=user.user_id),
            }

        try:
            return json_responder(await runtime.aengine(_load))
        except deck_copy.DeckCopyError as exc:
            if "flag_off" in str(exc):
                return _flag_off_resp()
            return json_responder(
                {"ok": False, "error": ComplianceError.public_message}, status_code=500
            )

    @router.get("")
    async def api_list_decks(request: Request) -> JSONResponse:
        user = await require_user(request)
        if not flags.decks_v4_2_enabled(user.user_id):
            return _flag_off_resp()

        def _load():
            decks = runtime.card_layer.decks.decks_for_owner(user.user_id)
            decks.sort(key=lambda d: (-float(d.created_at), d.deck_id))
            return {
                "ok": True,
                "decks": [
                    _deck_summary(d, handle=user.user_id, con=runtime.card_layer.decks.con)
                    for d in decks
                ],
                "telemetry_caveat": deck_copy.deck_telemetry_caveat(handle=user.user_id),
            }

        try:
            return json_responder(await runtime.aengine(_load))
        except deck_copy.DeckCopyError as exc:
            if "flag_off" in str(exc):
                return _flag_off_resp()
            return json_responder(
                {"ok": False, "error": ComplianceError.public_message}, status_code=500
            )

    @router.post("/ranked")
    async def api_register_ranked_deck(request: Request) -> JSONResponse:
        require_json_ct(request)
        user = await require_user(request)
        if not flags.decks_v4_2_enabled(user.user_id):
            return _flag_off_resp()
        if not runtime.limiter.check("decks", user.user_id, limit=20, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Too many deck requests. Please wait a moment."},
                status_code=429,
            )

        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)

        try:
            scope_id = _validate_scope_id(runtime, body.get("scope_id"))
        except ValueError as exc:
            return json_responder({"ok": False, "error": str(exc)}, status_code=400)

        raw_size = body.get("size")
        if isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size not in cfg.DECK_BUCKET_SIZES:
            return json_responder({"ok": False, "error": "Invalid bucket size."}, status_code=400)

        try:
            gics_sector = _normalize_requested_sector(body.get("sector"))
        except ValueError as exc:
            return json_responder({"ok": False, "error": str(exc)}, status_code=400)

        raw_mix = body.get("family_mix", ["pairs"])
        if not isinstance(raw_mix, (list, tuple)) or not raw_mix:
            return json_responder({"ok": False, "error": "Invalid family_mix."}, status_code=400)
        clean_mix: list[str] = []
        for f in raw_mix:
            if not isinstance(f, str):
                return json_responder({"ok": False, "error": "Invalid family_mix."}, status_code=400)
            fn = f.strip().lower()
            if fn not in cfg.DECK_FAMILIES:
                return json_responder({"ok": False, "error": "Invalid family_mix."}, status_code=400)
            clean_mix.append(fn)
        family_mix = sorted(set(clean_mix))

        raw_horizon = body.get("horizon", cfg.DECK_HORIZON_MIXED)
        if not isinstance(raw_horizon, str):
            return json_responder({"ok": False, "error": "Invalid horizon."}, status_code=400)
        horizon = raw_horizon.strip().lower()
        if horizon not in cfg.DECK_HORIZONS:
            return json_responder({"ok": False, "error": "Invalid horizon."}, status_code=400)

        run_s6_flag = body.get("run_s6", False)
        if not isinstance(run_s6_flag, bool):
            return json_responder({"ok": False, "error": "run_s6 must be a boolean."}, status_code=400)

        def _do():
            pool = runtime.card_layer.cards.cards_for_owner(user.user_id)
            sector_of = _build_sector_of(runtime, pool)
            bucket = bucket_config(
                size=raw_size,
                sector=gics_sector,
                family_mix=family_mix,
                horizon=horizon,
            )
            vintage = _vintage_for_scope(runtime, scope_id)
            deck = runtime.card_layer.deck_service.register_ranked(
                scope_id=scope_id,
                bucket=bucket,
                owner_handle=user.user_id,
                data_vintage_hash=vintage,
                sector_of=sector_of,
                pool=pool,
            )
            if deck.owner_handle != user.user_id:
                raise _DeckConflictError()
            s6_out = None
            if run_s6_flag:
                R, comp_names, prices_panel = compute_deck_s6_inputs(runtime, deck)
                res = runtime.card_layer.deck_service.run_s6(
                    deck.deck_id,
                    component_returns=R,
                    component_names=comp_names,
                    prices=prices_panel,
                    owner_handle=user.user_id,
                )
                deck = res["deck"]
                s6_out = _extract_s6_summary(res["s6"])
            out: dict[str, Any] = {
                "ok": True,
                "deck": _deck_summary(
                    deck, handle=user.user_id, con=runtime.card_layer.decks.con
                ),
            }
            if run_s6_flag:
                out["s6"] = s6_out
            return out

        try:
            return json_responder(await runtime.aengine(_do))
        except _DeckConflictError:
            return json_responder(
                {"ok": False, "error": "This bucket is already registered for the current vintage."},
                status_code=409,
            )
        except DeckError as exc:
            msg, code = _map_deck_error(exc, default_msg="Ranked deck request refused.")
            return json_responder({"ok": False, "error": msg}, status_code=code)
        except deck_copy.DeckCopyError as exc:
            if "flag_off" in str(exc):
                return _flag_off_resp()
            return json_responder(
                {"ok": False, "error": ComplianceError.public_message}, status_code=500
            )

    @router.post("/custom")
    async def api_register_custom_deck(request: Request) -> JSONResponse:
        require_json_ct(request)
        user = await require_user(request)
        if not flags.decks_v4_2_enabled(user.user_id):
            return _flag_off_resp()
        if not runtime.limiter.check("decks", user.user_id, limit=20, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Too many deck requests. Please wait a moment."},
                status_code=429,
            )

        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)

        try:
            scope_id = _validate_scope_id(runtime, body.get("scope_id"))
        except ValueError as exc:
            return json_responder({"ok": False, "error": str(exc)}, status_code=400)

        raw_members = body.get("member_card_ids")
        if (
            not isinstance(raw_members, list)
            or not raw_members
            or len(raw_members) > _MAX_CUSTOM_DECK_CARDS
            or any(not isinstance(cid, str) or not cid.strip() for cid in raw_members)
        ):
            return json_responder(
                {"ok": False, "error": "member_card_ids must be a non-empty list of card IDs."},
                status_code=400,
            )
        member_card_ids = [cid.strip() for cid in raw_members]

        run_s6_flag = body.get("run_s6", False)
        if not isinstance(run_s6_flag, bool):
            return json_responder({"ok": False, "error": "run_s6 must be a boolean."}, status_code=400)

        def _do():
            vintage = _vintage_for_scope(runtime, scope_id)
            deck = runtime.card_layer.deck_service.register_custom(
                scope_id=scope_id,
                member_card_ids=member_card_ids,
                owner_handle=user.user_id,
                data_vintage_hash=vintage,
            )
            if deck.owner_handle != user.user_id:
                raise _DeckConflictError()
            s6_out = None
            if run_s6_flag:
                R, comp_names, prices_panel = compute_deck_s6_inputs(runtime, deck)
                res = runtime.card_layer.deck_service.run_s6(
                    deck.deck_id,
                    component_returns=R,
                    component_names=comp_names,
                    prices=prices_panel,
                    owner_handle=user.user_id,
                )
                deck = res["deck"]
                s6_out = _extract_s6_summary(res["s6"])
            out: dict[str, Any] = {
                "ok": True,
                "deck": _deck_summary(
                    deck, handle=user.user_id, con=runtime.card_layer.decks.con
                ),
                "custom_warning": deck_copy.deck_custom_warning(handle=user.user_id),
            }
            if run_s6_flag:
                out["s6"] = s6_out
            return out

        try:
            return json_responder(await runtime.aengine(_do))
        except _DeckConflictError:
            return json_responder(
                {"ok": False, "error": "Custom deck already registered for this vintage."},
                status_code=409,
            )
        except CardError:
            # Uniform 404 (no foreign card_id existence oracle).
            return json_responder({"ok": False, "error": "Card not found."}, status_code=404)
        except DeckError as exc:
            msg, code = _map_deck_error(exc, default_msg="Custom deck request refused.")
            return json_responder({"ok": False, "error": msg}, status_code=code)
        except deck_copy.DeckCopyError as exc:
            if "flag_off" in str(exc):
                return _flag_off_resp()
            return json_responder(
                {"ok": False, "error": ComplianceError.public_message}, status_code=500
            )

    @router.post("/{deck_id}/run-s6")
    async def api_run_deck_s6(deck_id: str, request: Request) -> JSONResponse:
        user = await require_user(request)
        if not flags.decks_v4_2_enabled(user.user_id):
            return _flag_off_resp()
        if not runtime.limiter.check("decks_s6", user.user_id, limit=15, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Too many deck evaluation requests. Please wait a moment."},
                status_code=429,
            )

        def _do():
            try:
                deck = runtime.card_layer.decks.assert_owned(deck_id, user.user_id)
            except DeckError as exc:
                if "flag_off" in str(exc):
                    raise
                raise _NotOwnedOrMissingError() from exc
            R, comp_names, prices_panel = compute_deck_s6_inputs(runtime, deck)
            res = runtime.card_layer.deck_service.run_s6(
                deck.deck_id,
                component_returns=R,
                component_names=comp_names,
                prices=prices_panel,
                owner_handle=user.user_id,
            )
            return {
                "ok": True,
                "deck": _deck_summary(
                    res["deck"], handle=user.user_id, con=runtime.card_layer.decks.con
                ),
                "s6": _extract_s6_summary(res["s6"]),
            }

        try:
            return json_responder(await runtime.aengine(_do))
        except _NotOwnedOrMissingError:
            return json_responder({"ok": False, "error": "Deck not found."}, status_code=404)
        except DeckError as exc:
            msg, code = _map_deck_error(
                exc, default_msg="Unable to evaluate this deck with S6."
            )
            return json_responder({"ok": False, "error": msg}, status_code=code)
        except deck_copy.DeckCopyError as exc:
            if "flag_off" in str(exc):
                return _flag_off_resp()
            return json_responder(
                {"ok": False, "error": ComplianceError.public_message}, status_code=500
            )

    @router.get("/{deck_id}/face")
    async def api_deck_face(deck_id: str, request: Request) -> JSONResponse:
        user = await require_user(request)
        if not flags.decks_v4_2_enabled(user.user_id):
            return _flag_off_resp()

        def _do():
            try:
                deck = runtime.card_layer.decks.assert_owned(deck_id, user.user_id)
            except DeckError as exc:
                if "flag_off" in str(exc):
                    raise
                raise _NotOwnedOrMissingError() from exc
            if deck.kind == "custom":
                raise _CustomFaceRefusedError()
            try:
                fams = sorted(str(f) for f in json.loads(deck.family_mix))
            except (json.JSONDecodeError, TypeError, ValueError):
                fams = ["pairs"]
            bucket_label = f"n{int(deck.size)}_{deck.sector.lower()}_{'_'.join(fams)}_{deck.horizon}"
            raw_detail = _load_s6_detail(runtime.card_layer.decks.con, deck.deck_id)
            stage_stats = _extract_s6_summary(raw_detail) or {}
            artifact = deck_copy.build_deck_artifact(
                deck_id=deck.deck_id,
                bucket=bucket_label,
                rank=deck.rank,
                horizon_bucket=deck.horizon,
                effective_horizon_years=deck.effective_horizon_years,
                stage_stats=stage_stats,
                watermark_handle=user.user_id,
                now=time.time(),
                handle=user.user_id,
            )
            return {
                "ok": True,
                "face": artifact,
                "telemetry_caveat": deck_copy.deck_telemetry_caveat(handle=user.user_id),
            }

        try:
            return json_responder(await runtime.aengine(_do))
        except _NotOwnedOrMissingError:
            return json_responder({"ok": False, "error": "Deck not found."}, status_code=404)
        except _CustomFaceRefusedError:
            return json_responder(
                {
                    "ok": False,
                    "error": deck_copy.deck_custom_warning(handle=user.user_id),
                },
                status_code=403,
            )
        except DeckError as exc:
            msg, code = _map_deck_error(exc, default_msg="Deck face unavailable.")
            return json_responder({"ok": False, "error": msg}, status_code=code)
        except deck_copy.DeckCopyError as exc:
            if "flag_off" in str(exc):
                return _flag_off_resp()
            return json_responder(
                {"ok": False, "error": ComplianceError.public_message}, status_code=500
            )

    return router


__all__ = ["build_decks_router", "compute_deck_s6_inputs"]

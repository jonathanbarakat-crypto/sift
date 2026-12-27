"""v4.2 deck layer — S6 runner: bucket membership + portfolio gauntlet (spec v4.2 §4, #166).

Composition (server-side only, behind `decks_v4_2` + `cards_v4_1`):

- `ranked_membership(cards, bucket)` — deterministic membership: top-K by
  card tier within the bucket (K = bucket size), ties broken by card_id
  (stable, deterministic). Family mix filters by card.family; the sector
  split filters by the card's sector bucket label (passed in per card —
  the registry stores labels, never tickers).
- `run_s6(deck, component_returns, ...)` — the S6 portfolio gauntlet:
  equal-weight basket, fixed rebalance cadence (S6_REBALANCE_CADENCE),
  cost-aware walk-forward with realistic per-name half-spreads computed
  from the data (sift/gauntlet/s6.py — replaces the 100 bps placeholder,
  keeps 100 bps as the conservative bound), PBO via CSCV at depth, and the
  pass bar net SR>0 / |t_net|>=tau_cal(scope) / MinTRL<=T / PBO<=0.5
  multiplicity-corrected over the deck stratum (N = all registered deck
  trials in scope across all users, kills included; EFFECTIVE N for the
  within-deck correlation — components sharing names correlate).
- Custom decks are scored identically but stay INFORMATIONAL ONLY (amber,
  unranked, unshareable) — `run_s6` never sets a rank for kind='custom'.

Read-back discipline (hard rule): every registration/trial returns the
deck re-read from the registry, and every event is read back via
events(). Flag off -> DeckError(flag_off), fail-closed.

Hard rules (v3 §12 + v4.2 §5): membership is card IDs only; component
returns are supplied server-side by the engine (raw data never leaves the
server); no tickers/direction/P&L in any artifact or log payload.
"""

from __future__ import annotations

import math
import time

import numpy as np

from sift import flags
from sift.cards import CARD_TIERS, Card, CardRegistry
from sift.decks import Deck, DeckError, DeckRegistry
from sift.gauntlet import config as gcfg
from sift.gauntlet import s6 as s6stats
from sift.gauntlet import stats

# Card-tier strength order for top-K membership, derived from CARD_TIERS
# (bronze < silver < gold < platinum; higher index = stronger). Deck ranks
# F-S are separate (see decks/__init__).
_CARD_TIER_ORDER = {tier: idx for idx, tier in enumerate(CARD_TIERS)}


def _require_flag(handle: str | None = None) -> None:
    if not flags.decks_v4_2_enabled(handle):
        raise DeckError(
            "flag_off: decks_v4_2 is disabled (kill-switch SIFT_DECKS_V4_2=0"
            " or SIFT_CARDS_V4_1=0) — the deck layer is inert"
        )


def ranked_membership(
    cards: list[Card],
    bucket: dict,
    sector_of: dict[str, str] | None = None,
    *,
    s4_sr_of: dict[str, float | None] | None = None,
) -> list[str]:
    """Deterministic ranked-deck membership (v4.2 §4 + v4.4 §5.1-§5.2 + v4.5 §3.2):
    top-K by card tier within the bucket, K = bucket size.

    Filters:
    - regular cards only (ghosts excluded);
    - family mix (pairs / lead_lag);
    - optional sector split ("all" or exact GICS label);
    - horizon ("mixed" accepts any horizon; "5y"/"10y"/"15y"/"25y" accepts
      only cards with matching `horizon_years`);
    - v4.5 §3.2 positive S4 OOS net Sharpe: when `s4_sr_of` records a card's
      S4 walk-forward `sr_ann`, cards with non-positive `sr_ann <= 0` are
      excluded so cost-negative Bronze cointegration records cannot contaminate
      S6 Ranked Decks.

    No-duplicate-connection rule (v4.4 §5.1, ALWAYS enforced): at most one
    card per non-null `connection_key` may enter a deck. Among cards sharing
    the same `connection_key`, the single winner is chosen deterministically
    by: (1) highest tier, (2) deepest horizon (25y > 15y > 10y > 5y),
    (3) smallest card_id.

    Returns the selected list of member card ids (length == K). Raises
    DeckError if the bucket has fewer than K eligible unique-connection cards."""
    K = int(bucket["size"])
    sector = bucket.get("sector", gcfg.DECK_SECTOR_ALL)
    fams = set(bucket.get("family_mix") or ["pairs"])
    fam_map = {"pairs": "pairs", "lead_lag": "lead_lag", "lead-lag": "lead_lag"}
    horizon = str(bucket.get("horizon", gcfg.DECK_HORIZON_MIXED)).strip().lower()
    if horizon not in gcfg.DECK_HORIZONS:
        raise DeckError(f"horizon {horizon!r} not in the fixed grid {gcfg.DECK_HORIZONS}")
    req_years = gcfg.DECK_HORIZON_YEARS.get(horizon)

    eligible: list[Card] = []
    for c in cards:
        if c.kind != "regular":
            continue
        if fam_map.get(c.family, c.family) not in fams and c.family not in fams:
            continue
        if sector != gcfg.DECK_SECTOR_ALL:
            lbl = (sector_of or {}).get(c.card_id)
            if lbl is not None and lbl != sector:
                continue
        if req_years is not None and c.horizon_years != req_years:
            continue
        if s4_sr_of is not None and c.card_id in s4_sr_of:
            sr_val = s4_sr_of[c.card_id]
            if sr_val is not None and (
                not math.isfinite(float(sr_val)) or float(sr_val) <= 0.0
            ):
                continue
        eligible.append(c)

    def _rank_key(c: Card) -> tuple[int, int, str]:
        return (
            -_CARD_TIER_ORDER.get(c.tier, 0),
            -(int(c.horizon_years) if c.horizon_years is not None else 0),
            c.card_id,
        )

    eligible.sort(key=_rank_key)

    # Deduplicate by opaque connection_key (v4.4 §5.1): first seen wins
    # because `eligible` is already sorted by (_rank_key).
    deduped: list[Card] = []
    seen_conn: set[str] = set()
    for c in eligible:
        if c.connection_key is not None:
            if c.connection_key in seen_conn:
                continue
            seen_conn.add(c.connection_key)
        deduped.append(c)

    if len(deduped) < K:
        raise DeckError(
            f"bucket size {K} not satisfiable: only {len(deduped)} eligible unique-connection cards"
        )
    return [c.card_id for c in deduped[:K]]


def _effective_horizon_for_cards(member_cards: list[Card]) -> int | None:
    """Common overlap horizon in years = min(horizon_years) across member
    cards that carry a canonical horizon (v4.4 §5.3). None when no member
    card has a canonical horizon."""
    hs = [int(c.horizon_years) for c in member_cards if c.horizon_years is not None]
    return min(hs) if hs else None


class DeckService:
    """Server-side deck layer: bucket registry + S6 gauntlet runs."""

    def __init__(
        self,
        cards: CardRegistry,
        decks: DeckRegistry,
        *,
        ledger=None,
    ):
        self.cards = cards
        self.decks = decks
        self.ledger = ledger

    def close(self) -> None:
        pass  # registries are closed by their owners

    def s4_sr_map(self, pool: list[Card]) -> dict[str, float | None]:
        """Resolve recorded S4 walk-forward `sr_ann` by `card_id` from `self.ledger`.

        Cards without a recorded non-pending S4 stage row (e.g. synthetic unit-test
        cards minted directly via `CardRegistry.mint`) are omitted so they are not
        spuriously dropped, while any real trial card with recorded `sr_ann <= 0`
        is mapped and filtered out by `ranked_membership` (v4.5 §3.2).
        """
        if self.ledger is None or not pool:
            return {}
        trial_to_cards: dict[str, list[str]] = {}
        for c in pool:
            if c.trial_id:
                trial_to_cards.setdefault(str(c.trial_id), []).append(c.card_id)
        if not trial_to_cards:
            return {}
        out: dict[str, float | None] = {}
        tids = list(trial_to_cards.keys())
        chunk_size = 400
        for start in range(0, len(tids), chunk_size):
            chunk = tids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.ledger.con.execute(
                f"SELECT trial_id, statistic, detail_json FROM stage_result "
                f"WHERE stage='s4' AND status != 'pending' AND trial_id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            for r in rows:
                sr_val: float | None = None
                raw_det = r["detail_json"] if "detail_json" in r.keys() else None
                if raw_det:
                    try:
                        det = json_loads(raw_det)
                        if isinstance(det, dict) and det.get("sr_ann") is not None:
                            sr_val = float(det["sr_ann"])
                    except Exception:  # noqa: BLE001
                        sr_val = None
                if sr_val is None and r["statistic"] is not None:
                    sr_val = float(r["statistic"])
                if sr_val is not None:
                    for cid in trial_to_cards.get(str(r["trial_id"]), ()):
                        out[cid] = sr_val
        return out

    # -- registration ---------------------------------------------------------
    def register_ranked(self, *, scope_id: str, bucket: dict, owner_handle: str,
                        data_vintage_hash: str,
                        sector_of: dict[str, str] | None = None,
                        s4_sr_of: dict[str, float | None] | None = None,
                        pool: list[Card] | None = None,
                        now: float | None = None) -> Deck:
        """Register a ranked deck: deterministic top-K unique-connection
        membership in the bucket, dedupe on (scope, bucket config, vintage)."""
        _require_flag(owner_handle)
        hb = str(bucket.get("horizon", gcfg.DECK_HORIZON_MIXED)).strip().lower()
        is_h_scope = gcfg.is_horizon_scope(scope_id)
        if hb in gcfg.DECK_HORIZON_YEARS and is_h_scope:
            exp_h = gcfg.horizon_years(scope_id)
            if exp_h != gcfg.DECK_HORIZON_YEARS[hb]:
                raise DeckError(
                    f"pure horizon bucket {hb!r} does not align with scope_id {scope_id!r}"
                )
        if pool is None:
            pool = self.cards.all_cards()
        if is_h_scope:
            is_synth_deck = str(scope_id).startswith("synthetic_")
            pool = [
                c for c in pool
                if c.horizon_years is not None
                and gcfg.is_horizon_scope(c.scope_id)
                and (str(c.scope_id).startswith("synthetic_") == is_synth_deck)
            ]
        if s4_sr_of is None and self.ledger is not None:
            s4_sr_of = self.s4_sr_map(pool)
        members = ranked_membership(
            pool, bucket, sector_of=sector_of, s4_sr_of=s4_sr_of
        )
        by_id = {c.card_id: c for c in pool}
        member_cards = [by_id[cid] for cid in members if cid in by_id]
        eff_h = _effective_horizon_for_cards(member_cards)
        if is_h_scope and eff_h is None:
            raise DeckError("horizon-scoped deck requires member cards with non-null horizon_years")
        return self.decks.register_ranked(
            scope_id=scope_id, config=bucket, member_card_ids=members,
            owner_handle=owner_handle, data_vintage_hash=data_vintage_hash,
            effective_horizon_years=eff_h, now=now,
        )

    def register_custom(self, *, scope_id: str, member_card_ids: list[str],
                        owner_handle: str, data_vintage_hash: str,
                        now: float | None = None) -> Deck:
        """Custom hand-picked deck: INFORMATIONAL ONLY (amber, unranked,
        unshareable). Enforces v4.4 §5.1 no-duplicate-connection across
        horizons (fail closed with DeckError)."""
        _require_flag(owner_handle)
        is_h_scope = gcfg.is_horizon_scope(scope_id)
        is_synth_deck = str(scope_id).startswith("synthetic_")
        seen_conn: set[str] = set()
        member_cards: list[Card] = []
        for cid in sorted(set(member_card_ids)):
            card = self.cards.assert_owned(cid, owner_handle)  # non-transferable
            if is_h_scope:
                if card.horizon_years is None or not gcfg.is_horizon_scope(card.scope_id):
                    raise DeckError(
                        f"horizon-scoped deck requires horizon_years on member card {cid!r}"
                    )
                if str(card.scope_id).startswith("synthetic_") != is_synth_deck:
                    raise DeckError(
                        f"cannot mix synthetic and warehouse cards in deck {scope_id!r}"
                    )
            if card.connection_key is not None:
                if card.connection_key in seen_conn:
                    raise DeckError(
                        "duplicate underlying connection across horizons is not "
                        "allowed in the same deck"
                    )
                seen_conn.add(card.connection_key)
            member_cards.append(card)
        eff_h = _effective_horizon_for_cards(member_cards)
        if is_h_scope and eff_h is None:
            raise DeckError("horizon-scoped deck requires member cards with non-null horizon_years")
        return self.decks.register_custom(
            scope_id=scope_id, member_card_ids=member_card_ids,
            owner_handle=owner_handle, data_vintage_hash=data_vintage_hash,
            effective_horizon_years=eff_h, now=now,
        )

    # -- S6 -------------------------------------------------------------------
    def run_s6(self, deck_id: str, *, component_returns: np.ndarray,
               component_names: list[set] | None = None,
               prices: np.ndarray | None = None,
               p_perm: float | None = None,
               owner_handle: str | None = None,
               seed: int = 0, now: float | None = None) -> dict:
        """Run the S6 portfolio gauntlet on one deck and record the trial.

        - equal-weight basket, fixed rebalance cadence, cost-aware
          walk-forward with realistic per-name half-spreads from the data
          (`prices`, when supplied — else the conservative 100 bps bound);
          `prices` may be a 1D single-name series or a 2D (T, K) per-name
          panel (bars x names, one column per name); 2D panels are
          estimated per name, never flattened across symbol boundaries;
        - PBO via CSCV at depth over the basket's rebalance blocks;
        - pass bar: net SR>0, |t_net|>=tau_cal(scope), MinTRL<=T_scope,
          PBO<=0.5 — multiplicity-corrected over the deck stratum
          (N = decks.stratum_n(scope) = all registered deck trials in scope
          across ALL users, kills included);
        - EFFECTIVE N from the components' name sets (components sharing
          names correlate; 50 mixed cards != 50 independent bets);
        - custom decks: scored identically but the result is recorded as
          informational_only and NO rank is set (unranked, unshareable).

        Returns the S6 evidence dict; the deck row + deck_trial event are
        read back before returning."""
        _require_flag(owner_handle)
        deck = self.decks.get_deck(deck_id)
        if owner_handle is not None:
            self.decks.assert_owned(deck_id, owner_handle)
        now = time.time() if now is None else now

        R = np.asarray(component_returns, float)
        member_ids = json_loads(deck.member_card_ids)
        if R.ndim != 2 or R.shape[1] != len(member_ids):
            raise DeckError(
                f"component_returns must be (T, K={len(member_ids)})"
            )
        if not np.all(np.isfinite(R)):
            raise DeckError("component_returns contains non-finite cells")
        orig_R_T = int(R.shape[0])
        if prices is not None:
            p_arr = np.asarray(prices, float)
            if p_arr.ndim not in (1, 2) or p_arr.shape[0] != orig_R_T:
                raise DeckError(
                    f"prices row count {p_arr.shape[0] if p_arr.ndim >= 1 else 0} "
                    f"does not match component_returns {orig_R_T}"
                )
            if not np.all(np.isfinite(p_arr)):
                raise DeckError("prices contains non-finite cells")
            prices_use: np.ndarray | None = p_arr
        else:
            prices_use = None
        # v4.4 §5.3: resolve effective common horizon across member cards.
        # For mixed decks (or pure-horizon decks), align R (and prices) to the
        # trailing common overlap window T_eff and evaluate S6 against that
        # effective horizon's exact credibility-scaled hurdle and CSCV S.
        eff_h = deck.effective_horizon_years
        if eff_h is None:
            mcards: list[Card] = []
            for cid in member_ids:
                try:
                    mcards.append(self.cards.get_card(cid))
                except Exception:  # noqa: BLE001
                    pass
            eff_h = _effective_horizon_for_cards(mcards)
        if gcfg.is_horizon_scope(deck.scope_id) and eff_h is None:
            raise DeckError("horizon-scoped deck cannot run S6 with effective_horizon_years=None")
        effective_scope_id = (
            gcfg.horizon_scope_for_years(eff_h)
            if eff_h in gcfg.HORIZON_SCOPE_FOR_YEARS
            else None
        )
        if effective_scope_id is not None and gcfg.is_horizon_scope(deck.scope_id):
            if str(deck.scope_id).startswith("synthetic_"):
                effective_scope_id = f"synthetic_horizon_{int(eff_h)}y"
        cscv_s = (
            gcfg.horizon_cscv_s(effective_scope_id)
            if effective_scope_id is not None
            else 16
        )
        if effective_scope_id is not None:
            t_eff = gcfg.scope_T(effective_scope_id)
            if R.shape[0] < t_eff:
                raise DeckError(
                    f"insufficient component_returns depth {R.shape[0]} < required "
                    f"{t_eff} for {effective_scope_id}"
                )
            if R.shape[0] > t_eff:
                R = R[-t_eff:]
                if prices_use is not None:
                    prices_use = prices_use[-t_eff:]
        # realistic per-name half-spreads from the data (two pre-registered
        # proxies: max(liquidity_concentration, dispersion, floor); keep the
        # 100 bps conservative bound as fallback when no usable evidence)
        if prices_use is not None:
            est = s6stats.estimate_half_spread_bps(prices_use)
        else:
            est = {"median_bps": gcfg.S6_HALF_SPREAD_BPS_CONSERVATIVE,
                   "source": "conservative_bound",
                   "proxy": gcfg.S6_HALF_SPREAD_PROXY}
        cost = s6stats.DeckCostModel(
            half_spread_bps=s6stats.effective_half_spread_bps(est),
            conservative_bound_bps=gcfg.S6_HALF_SPREAD_BPS_CONSERVATIVE,
        )
        basket = s6stats.deck_basket_returns(R, cost_model=cost)
        net = basket["net"]

        # PBO at depth via CSCV over the deck's OWN component returns.
        pbo = _deck_pbo(R, S=cscv_s, seed=seed)

        # deck stratum N (all registered deck trials in scope, kills included)
        n_stratum = self.decks.stratum_n(deck.scope_id)
        # effective N from component name sets (independent bets)
        if component_names is not None and len(component_names) == R.shape[1]:
            neff = s6stats.effective_n(component_names)
            n_eff = neff["n_eff"]
            overlap = neff["overlap"]
        else:
            n_eff = float(R.shape[1])
            overlap = 0.0
        # stratum variance of S6 net-SR statistics across deck trials
        v_stratum = _deck_stratum_variance(self.decks, deck.scope_id)

        verdict = s6stats.deck_gauntlet(
            net, scope_id=deck.scope_id,
            effective_scope_id=effective_scope_id,
            p_perm=p_perm,
            n_stratum=n_stratum, v_stratum=v_stratum, n_eff=n_eff, pbo=pbo,
            n_cards=int(R.shape[1]),
        )
        detail = dict(verdict)
        detail.update({
            "cost_source": est.get("source", "conservative_bound"),
            "half_spread_proxy": est.get("proxy", gcfg.S6_HALF_SPREAD_PROXY),
            "half_spread_bps_used": cost.half_spread_bps,
            "conservative_bound_bps": cost.conservative_bound_bps,
            "total_cost_bps": basket["total_cost_bps"],
            "rebalance_cadence": basket["rebalance_cadence"],
            "K": int(R.shape[1]),
            "n_eff": n_eff, "name_overlap_mean": overlap,
            "pbo_computed": pbo is not None,
            "pbo_S": cscv_s,
            "horizon_bucket": deck.horizon,
            "effective_horizon_years": eff_h,
            "effective_scope_id": effective_scope_id or deck.scope_id,
            "min_trl_ok": bool(verdict["min_trl"] <= verdict["T_scope"]),
            "informational_only": deck.kind == "custom",
        })
        rb = self.decks.record_s6(deck_id, passed=bool(verdict["pass"]),
                                  detail=detail, handle=owner_handle, now=now)
        # read-back of the event too (hard rule)
        evs = self.decks.events("deck_trial", deck_id=deck_id)
        return {"deck": rb, "s6": detail, "deck_trial_events": len(evs)}


def json_loads(s: str):
    import json
    return json.loads(s)


def _deck_pbo(component_returns: np.ndarray, S: int = 16, seed: int = 0) -> float | None:
    """PBO at depth via CSCV (S=16) over the DECK'S OWN component returns.

    The (T, K) component matrix IS a genuine multi-configuration returns
    matrix: each column is one component card's strategy return series, so
    the CSCV combinatorial splits run over K >= 2 real configurations —
    no synthetic perturbations, no hardcoded 0.0 (soundness #2-deck: the
    previous body always returned 0.0 while S6_PBO_MAX=0.5 was advertised,
    making the gate vacuous).

    Returns None when the design is undefined (K < 2 components or T < S
    blocks) — callers must fail the pbo check closed on None, never pass
    a fabricated 0.0. Uses stats.cscv_pbo with the corrected sign
    (mean(lambda >= 0), rank 0 = best; the sign fix is shared with pull/52
    — if that PR has not merged, this local copy of the convention is
    identical and will consolidate when it lands).
    """
    R = np.asarray(component_returns, float)
    if R.ndim != 2:
        # a single net-basket series carries no configuration dimension:
        # CSCV is undefined -> None (fail closed)
        return None
    R = R[np.all(np.isfinite(R), axis=1)] if R.size else R
    return stats.cscv_pbo(R, S=S, seed=seed)


def _deck_stratum_variance(decks: DeckRegistry, scope_id: str) -> float:
    """Sample variance of the scope's recorded S6 net-SR statistics
    (floored at 1/T by dsr()); computed strictly within the scope."""
    import json as _json
    vals = []
    for d in decks.decks_in_scope(scope_id):
        row = decks.con.execute(
            "SELECT s6_detail_json FROM deck WHERE deck_id=?", (d.deck_id,)
        ).fetchone()
        if row and row["s6_detail_json"]:
            try:
                det = _json.loads(row["s6_detail_json"])
                if det.get("sr_ann") is not None:
                    vals.append(float(det["sr_ann"]) / 252.0 ** 0.5)
            except Exception:
                continue
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return sum((v - m) ** 2 for v in vals) / (len(vals) - 1)


__all__ = ["DeckService", "ranked_membership"]

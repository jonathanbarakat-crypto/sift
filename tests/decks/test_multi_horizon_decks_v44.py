"""v4.4 Multi-Horizon Deck tests (cards-decks-amendment-v4.4.md §5).

Covers:
- No-duplicate-connection rule in ranked_membership (highest tier wins;
  deeper horizon breaks ties) AND in register_custom (raises DeckError);
- Pure-horizon ranked deck buckets (5y, 10y, 15y, 25y) filter strictly to
  matching horizon;
- Mixed ranked deck bucket admits cards across horizons without duplicate
  underlying connections, aligns S6 returns to effective_horizon_years =
  min(member horizons), and evaluates S6 against the effective horizon's
  exact credibility-scaled hurdle;
- Deck horizon copy labels pass banned-phrase & ticker guards.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sift import flags
from sift.cards import CardRegistry
from sift.decks import DeckError, DeckRegistry, bucket_config
from sift.decks.copy import DeckCopyError, deck_horizon_label
from sift.decks.service import DeckService, ranked_membership
from sift.gauntlet import config as gcfg

SECRET = b"v44-deck-test-secret"
VINTAGE = "v-2026-11"


@pytest.fixture(autouse=True)
def _reset_flags():
    flags.reset()
    yield
    flags.reset()


def _mint_horizon_card(
    cards: CardRegistry,
    *,
    idx: int,
    conn_name: str,
    horizon_years: int,
    tier_target: str = "gold",
    owner: str = "alice",
):
    scope_id = gcfg.horizon_scope_for_years(horizon_years)
    tau_sg = gcfg.horizon_t_hurdle(3.0, scope_id)
    tau_pl = gcfg.horizon_t_hurdle(4.0, scope_id)
    if tier_target == "platinum":
        t_net, p_perm, cons_plat = tau_pl + 0.3, 0.004, True
    elif tier_target == "gold":
        t_net, p_perm, cons_plat = tau_sg + 0.3, 0.005, False
    elif tier_target == "silver":
        t_net, p_perm, cons_plat = tau_sg + 0.3, 0.03, False
    else:
        t_net, p_perm, cons_plat = 1.5, 0.04, False
    ckey = cards.connection_key_for({"family": "pairs", "name": conn_name})
    card = cards.mint(
        trial_id=f"trial-{conn_name}-{horizon_years}y-{idx}",
        family="pairs",
        scope_id=scope_id,
        config_hash=f"cfg-{conn_name}-{horizon_years}y-{idx}",
        data_vintage_hash=VINTAGE,
        survivor_class="validated-green",
        owner_handle=owner,
        dsr=0.98,
        t_net_full=None,
        p_perm=p_perm,
        s4_pass=(tier_target != "bronze"),
        connection_key=ckey,
        horizon_years=horizon_years,
        t_net=t_net,
        pbo=0.2,
        consistency_silver_ok=(tier_target != "bronze"),
        consistency_platinum_ok=cons_plat,
        now=1000.0 + idx,
    )
    assert card.tier == tier_target
    return card


def test_ranked_membership_forbids_duplicate_connections_and_respects_precedence(tmp_path):
    cards = CardRegistry(tmp_path / "cards.db", secret=SECRET)
    # Connection A minted on 4 horizons: 5Y platinum beats 25Y gold
    a_5y_plat = _mint_horizon_card(cards, idx=1, conn_name="connA", horizon_years=5, tier_target="platinum")
    _mint_horizon_card(cards, idx=2, conn_name="connA", horizon_years=10, tier_target="gold")
    _mint_horizon_card(cards, idx=3, conn_name="connA", horizon_years=15, tier_target="gold")
    _mint_horizon_card(cards, idx=4, conn_name="connA", horizon_years=25, tier_target="gold")

    # Connection B minted on 2 horizons at SAME tier (gold): 25Y beats 10Y tie-break
    _mint_horizon_card(cards, idx=5, conn_name="connB", horizon_years=10, tier_target="gold")
    b_25y_gold = _mint_horizon_card(cards, idx=6, conn_name="connB", horizon_years=25, tier_target="gold")

    # Connections C, D, E on distinct horizons
    c_15y = _mint_horizon_card(cards, idx=7, conn_name="connC", horizon_years=15, tier_target="gold")
    d_10y = _mint_horizon_card(cards, idx=8, conn_name="connD", horizon_years=10, tier_target="silver")
    e_25y = _mint_horizon_card(cards, idx=9, conn_name="connE", horizon_years=25, tier_target="silver")

    pool = cards.all_cards()
    assert len(pool) == 9

    mixed_bucket = bucket_config(size=5, sector="all", family_mix=("pairs",), horizon="mixed")
    members = ranked_membership(pool, mixed_bucket)
    assert len(members) == 5
    # Exact 5 unique connections: A(5Y plat), B(25Y gold), C(15Y gold), E(25Y silver), D(10Y silver)
    assert members[0] == a_5y_plat.card_id
    assert b_25y_gold.card_id in members
    assert c_15y.card_id in members
    assert d_10y.card_id in members
    assert e_25y.card_id in members
    # No duplicate connection_key in result
    c_keys = [cards.get_card(cid).connection_key for cid in members]
    assert len(set(c_keys)) == 5

    # Pure 25Y bucket only sees the 3 cards at 25Y -> K=5 must fail closed
    pure_25y = bucket_config(size=5, sector="all", family_mix=("pairs",), horizon="25y")
    with pytest.raises(DeckError, match="not satisfiable"):
        ranked_membership(pool, pure_25y)
    cards.close()


def test_custom_deck_rejects_duplicate_connection_across_horizons(tmp_path):
    cards = CardRegistry(tmp_path / "cards.db", secret=SECRET)
    decks = DeckRegistry(con=cards.con, secret=SECRET)
    svc = DeckService(cards, decks)

    c5 = _mint_horizon_card(cards, idx=1, conn_name="connX", horizon_years=5, tier_target="gold")
    c25 = _mint_horizon_card(cards, idx=2, conn_name="connX", horizon_years=25, tier_target="gold")
    c_other = _mint_horizon_card(cards, idx=3, conn_name="connY", horizon_years=15, tier_target="gold")

    # Duplicate connection across horizons -> DeckError
    with pytest.raises(DeckError, match="duplicate underlying connection"):
        svc.register_custom(
            scope_id="horizon_5y_top1k",
            member_card_ids=[c5.card_id, c25.card_id],
            owner_handle="alice",
            data_vintage_hash=VINTAGE,
        )

    # Distinct connections across different horizons -> allowed, effective_horizon_years = min(5, 15) = 5
    dk = svc.register_custom(
        scope_id="horizon_5y_top1k",
        member_card_ids=[c5.card_id, c_other.card_id],
        owner_handle="alice",
        data_vintage_hash=VINTAGE,
    )
    assert dk.effective_horizon_years == 5
    cards.close()


def test_mixed_deck_s6_aligns_to_effective_common_horizon_and_uses_exact_hurdle(tmp_path):
    cards = CardRegistry(tmp_path / "cards.db", secret=SECRET)
    decks = DeckRegistry(con=cards.con, secret=SECRET)
    svc = DeckService(cards, decks)

    # 4 cards at 25Y + 1 card at 10Y -> mixed deck effective horizon = 10Y (2520 bars, tau = 3.296)
    for idx in range(4):
        _mint_horizon_card(cards, idx=idx, conn_name=f"old{idx}", horizon_years=25, tier_target="gold")
    _mint_horizon_card(cards, idx=4, conn_name="mid4", horizon_years=10, tier_target="platinum")

    bucket = bucket_config(size=5, sector="all", family_mix=("pairs",), horizon="mixed")
    deck = svc.register_ranked(
        scope_id="horizon_25y_top1k",
        bucket=bucket,
        owner_handle="alice",
        data_vintage_hash=VINTAGE,
    )
    assert deck.horizon == "mixed"
    assert deck.effective_horizon_years == 10
    assert len(json.loads(deck.member_card_ids)) == 5

    # Feed 4000-bar returns; S6 must truncate to trailing 2520 bars (10Y) and use 10Y hurdle + S=12
    rng = np.random.Generator(np.random.PCG64(42))
    R = rng.normal(0.0015, 0.006, size=(4000, 5))
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(4000, 5)), axis=0))
    res = svc.run_s6(
        deck.deck_id,
        component_returns=R,
        prices=prices,
        p_perm=0.005,
        owner_handle="alice",
        seed=42,
    )
    s6 = res["s6"]
    assert s6["horizon_bucket"] == "mixed"
    assert s6["effective_horizon_years"] == 10
    assert s6["effective_scope_id"] == "horizon_10y_top1k"
    assert s6["T_scope"] == 2520
    assert s6["T"] == 2520
    assert s6["pbo_S"] == 12
    assert s6["tau"] == pytest.approx(gcfg.horizon_t_hurdle(3.0, "horizon_10y_top1k"))
    cards.close()


def test_deck_horizon_labels_are_copy_clean():
    assert deck_horizon_label("mixed", 5) == "mixed deck — tested over 5Y"
    assert deck_horizon_label("25y", 25) == "pure 25Y deck"
    with pytest.raises(DeckCopyError):
        deck_horizon_label("3y", 3)

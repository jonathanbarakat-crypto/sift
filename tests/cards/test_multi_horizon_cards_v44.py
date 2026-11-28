"""v4.4 Multi-Horizon card minting, tiering, opaque connection_key & face tests.

Covers:
- All 4 tiers (bronze, silver, gold, platinum) achievable at every horizon
  (5Y, 10Y, 15Y, 25Y) with exact credibility-scaled hurdles;
- Same underlying connection mints up to 4 distinct regular cards (one per
  horizon), sharing an identical opaque HMAC `connection_key` (not ghosts);
- Re-minting the same connection at the SAME horizon produces FIFO ghost;
- Card face JSON + PNG pass _guard_face_artifact (zero tickers / zero "IPO"
  false-positive) and assert_copy_clean;
- default_re_evaluator reproduces v4.4 horizon tier from ledger stage_result.detail_json.
"""

from __future__ import annotations

import pytest

from sift import flags
from sift.cards import CardRegistry, tier_from_stats
from sift.cards.copy import assert_copy_clean, history_status_label, horizon_badge
from sift.cards.decay import default_re_evaluator
from sift.cards.face import CardFaceRenderer, _guard_face_artifact
from sift.cards.minting import CardMinter
from sift.gauntlet import config as cfg
from sift.registry import Ledger

SECRET = b"v44-card-test-secret"


@pytest.fixture(autouse=True)
def _reset_flags():
    flags.reset()
    yield
    flags.reset()


@pytest.mark.parametrize("scope_id", cfg.HORIZON_SCOPES)
def test_all_four_tiers_achievable_at_every_horizon(scope_id):
    tau_sg = cfg.horizon_t_hurdle(3.0, scope_id)
    tau_pl = cfg.horizon_t_hurdle(4.0, scope_id)

    # Bronze: below hurdle or failed PBO / consistency
    assert tier_from_stats(
        None, None, 0.005, s4_pass=True, scope_id=scope_id,
        t_net=tau_sg - 0.05, pbo=0.2,
        consistency_silver_ok=True, consistency_platinum_ok=True,
    ) == "bronze"
    assert tier_from_stats(
        None, None, 0.005, s4_pass=True, scope_id=scope_id,
        t_net=tau_pl + 0.5, pbo=0.6,
        consistency_silver_ok=True, consistency_platinum_ok=True,
    ) == "bronze"
    assert tier_from_stats(
        None, None, 0.005, s4_pass=True, scope_id=scope_id,
        t_net=tau_pl + 0.5, pbo=0.2,
        consistency_silver_ok=False, consistency_platinum_ok=False,
    ) == "bronze"

    # Silver: >= tau_sg, p_perm in (0.01, 0.05], pbo <= 0.5, silver consistency
    assert tier_from_stats(
        None, None, 0.03, s4_pass=True, scope_id=scope_id,
        t_net=tau_sg + 0.01, pbo=0.3,
        consistency_silver_ok=True, consistency_platinum_ok=False,
    ) == "silver"

    # Gold: >= tau_sg, p_perm <= 0.01, pbo <= 0.5, silver consistency (below plat t or plat consistency)
    assert tier_from_stats(
        None, None, 0.005, s4_pass=True, scope_id=scope_id,
        t_net=tau_sg + 0.05, pbo=0.3,
        consistency_silver_ok=True, consistency_platinum_ok=True,
    ) == "gold"
    assert tier_from_stats(
        None, None, 0.005, s4_pass=True, scope_id=scope_id,
        t_net=tau_pl + 0.5, pbo=0.3,
        consistency_silver_ok=True, consistency_platinum_ok=False,
    ) == "gold"

    # Platinum: >= tau_pl, p_perm <= 0.01, pbo <= 0.5, platinum consistency
    assert tier_from_stats(
        None, None, 0.005, s4_pass=True, scope_id=scope_id,
        t_net=tau_pl + 0.01, pbo=0.2,
        consistency_silver_ok=True, consistency_platinum_ok=True,
    ) == "platinum"


def _record_passing_horizon_trial(ledger: Ledger, scope_id: str, pair: list[str],
                                  *, t_net: float, p_perm: float = 0.005,
                                  pbo: float = 0.2, cons_plat: bool = True,
                                  dsr: float = 0.98) -> str:
    params = {"pair": pair, "formation": 60, "open_z": 2.0, "close_z": 0.5,
              "family": "pairs", "scope": scope_id}
    trial = ledger.register("pairs", scope_id, params, "v-2026", discoverer_handle="alice")
    ledger.record_stage(trial.trial_id, "s0", "pass", statistic=1.0, threshold=1.0)
    ledger.record_stage(trial.trial_id, "s1", "pass", statistic=3.5, threshold=2.0)
    ledger.record_stage(trial.trial_id, "s2", "pass", statistic=0.15, threshold=0.05, p_value=p_perm)
    ledger.record_stage(
        trial.trial_id, "s4", "pass",
        statistic=t_net / (cfg.horizon_years(scope_id) ** 0.5),
        threshold=cfg.tau_cal(scope_id), p_value=p_perm,
        detail={
            "t_net": t_net, "sr_ann": t_net / (cfg.horizon_years(scope_id) ** 0.5),
            "min_trl": 300.0, "T": cfg.scope_T(scope_id),
            "pbo": pbo, "pbo_S": cfg.horizon_cscv_s(scope_id),
            "horizon_years": cfg.horizon_years(scope_id),
            "subwindow_n_blocks": 5,
            "subwindow_n_positive": 5 if cons_plat else 3,
            "subwindow_max_share": 0.22 if cons_plat else 0.40,
            "consistency_silver_ok": True,
            "consistency_platinum_ok": cons_plat,
        },
    )
    ledger.record_stage(
        trial.trial_id, "s3", "pass",
        statistic=dsr, threshold=0.95, p_value=p_perm,
        n_stratum=10, v_stratum=0.001, dsr=dsr, q_bh=0.01,
        n_eff=5.0, rho_bar=0.2, epoch=1,
    )
    ledger.decide(trial.trial_id, "survivor", "validated-green")
    return trial.trial_id


def test_one_connection_mints_four_distinct_horizon_cards_with_shared_opaque_key(tmp_path):
    ledger = Ledger(tmp_path / "sift.db")
    cards = CardRegistry(con=ledger.con, secret=SECRET)
    minter = CardMinter(ledger, cards)
    face_renderer = CardFaceRenderer(ledger, cards)

    minted = {}
    # Different tiers at different horizons for the same underlying connection
    specs = [
        ("horizon_5y_top1k", 5.20, 0.004, True, "platinum", "deeper_available"),
        ("horizon_10y_top1k", 3.60, 0.005, False, "gold", "deeper_available"),
        ("horizon_15y_top1k", 3.25, 0.030, False, "silver", "deeper_available"),
        ("horizon_25y_top1k", 4.30, 0.002, True, "platinum", "full_depth"),
    ]
    for scope_id, t_net, p_perm, cons_plat, exp_tier, exp_status in specs:
        tid = _record_passing_horizon_trial(
            ledger, scope_id, ["AAPL", "MSFT"],
            t_net=t_net, p_perm=p_perm, cons_plat=cons_plat,
        )
        cid = minter.maybe_mint(
            tid, "alice", "survivor", "validated-green",
            horizon_provenance={
                "horizon_years": cfg.horizon_years(scope_id),
                "available_horizons": [5, 10, 15, 25],
                "history_status": exp_status,
            },
        )
        assert cid is not None
        card = cards.get_card(cid)
        assert card.kind == "regular"
        assert card.tier == exp_tier
        assert card.horizon_years == cfg.horizon_years(scope_id)
        assert card.history_status == exp_status
        assert card.available_horizons == (5, 10, 15, 25)
        assert card.connection_key is not None and card.connection_key.startswith("conn-v1-")
        # default_re_evaluator must reproduce the exact same tier from ledger detail_json
        assert default_re_evaluator(card, ledger) == exp_tier
        minted[scope_id] = card

        # Rendered face (JSON + PNG) must carry horizon metadata & pass all leak/copy guards
        face = face_renderer.render(
            cid, "alice", now=1700000000.0, with_image=True,
            diagram={"family": "pairs", "series": [0.1 * ((-1) ** i) * (i % 5) for i in range(40)]},
        )
        _guard_face_artifact(face)
        assert face["horizon_badge"] == f"{cfg.horizon_years(scope_id)}Y"
        assert face["history_status"] == exp_status
        assert "connection_key" not in face
        assert "available_horizons" not in face
        face_text = str({k: v for k, v in face.items() if k != "image"})
        assert "AAPL" not in face_text and "MSFT" not in face_text

    # All 4 cards have DISTINCT card_ids & spec_hashes, IDENTICAL connection_key
    assert len({c.card_id for c in minted.values()}) == 4
    assert len({c.spec_hash for c in minted.values()}) == 4
    conn_keys = {c.connection_key for c in minted.values()}
    assert len(conn_keys) == 1
    grouped = cards.cards_for_connection(next(iter(conn_keys)), owner_handle="alice")
    assert [c.horizon_years for c in grouped] == [5, 10, 15, 25]

    # Re-minting the SAME horizon (5Y) produces a FIFO ghost #1
    tid_5y = minted["horizon_5y_top1k"].trial_id
    ghost_id = minter.maybe_mint(tid_5y, "bob", "survivor", "validated-green")
    ghost = cards.get_card(ghost_id)
    assert ghost.kind == "ghost"
    assert ghost.ghost_no == 1
    assert ghost.connection_key == minted["horizon_5y_top1k"].connection_key

    ledger.close()


def test_copy_helpers_clean_and_no_ticker_false_positives():
    for y in (5, 10, 15, 25):
        assert horizon_badge(y) == f"{y}Y"
    for st in ("full_depth", "listing_limited", "deeper_available"):
        lbl = history_status_label(st)
        assert lbl is not None
        assert_copy_clean(lbl)
        assert "IPO" not in lbl

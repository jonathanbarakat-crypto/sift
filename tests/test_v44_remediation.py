"""Comprehensive regression suite for v4.4 multi-horizon remediations
(V44-C1..C9, V44-H1..H7, V44-M1..M4 and locked owner decisions 1..4)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sift import db, flags
from sift.cards import CardRegistry, _default_secret
from sift.cards.decay import (
    PLATINUM_T_NET,
    SILVER_T_NET,
    RegistryDecayJob,
    WindowStats,
    default_re_evaluator,
    meets_tier_bar,
    window_t_hurdle,
)
from sift.cards.face import CardFaceRenderer, _guard_face_artifact
from sift.cards.minting import CardMinter, _connection_identity
from sift.decks import DeckError, DeckRegistry, bucket_config, deck_rank_from_stats
from sift.decks.copy import _guard_deck_artifact, build_deck_artifact
from sift.decks.service import DeckService
from sift.gauntlet import config as cfg
from sift.gauntlet import lead_lag as ll
from sift.gauntlet import s5 as s5stats
from sift.gauntlet import s6 as s6stats
from sift.gauntlet import stats, v42
from sift.gauntlet.runner import GauntletRunner
from sift.registry import Ledger
from sift.web.app import BetaRuntime, create_app
from sift.web.compliance import ComplianceError, guard_api_payload
from sift.web.mining import _synth_regime, _synthetic_scope_for


@pytest.fixture(autouse=True)
def _reset_flags():
    flags.reset()
    yield
    flags.reset()


# ---------------------------------------------------------------------------
# V44-C1 / V44-C2 / V44-C3: catalog keys, secret persistence, DB-internal
# connection_key vs owner-scoped connection_group_key, stem normalization,
# and caller formation/open_z/close_z forwarding in runner.run_gauntlet.
# ---------------------------------------------------------------------------


def test_v44_c1_catalog_uses_window_bars_and_passes_compliance(tmp_path: Path):
    app = create_app(
        data_dir=tmp_path / "data",
        warehouse_dir=None,
        card_secret=b"v44-c1-secret",
        allow_synthetic_examples=True,
        s2_B=50,
    )
    with TestClient(app) as tc:
        rt = app.state.runtime
        inv = rt.fast_call(rt.auth.create_invite, wave="w1")["code"]
        su = tc.post(
            "/api/auth/signup",
            json={
                "email": "v44c1@quant.io",
                "password": "StrongPassword!123",
                "invite_code": inv,
                "tos_accepted": True,
            },
        )
        assert su.status_code == 201
        h = {"Authorization": f"Bearer {su.json()['session_token']}"}
        r = tc.get("/api/mining/catalog", headers=h)
        assert r.status_code == 200
        body = r.json()
        guard_api_payload(body)
        assert "subspaces_by_horizon" in body
        for item in body["horizons"]:
            assert "bars" not in item
            assert item["window_bars"] == cfg.SCOPE_T[item["scope_id"]]


def test_v44_c2_persistent_secret_and_owner_scoped_group_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SIFT_CARD_HMAC_SECRET", raising=False)
    monkeypatch.delenv("SIFT_CARD_HMAC_SECRET_FILE", raising=False)
    monkeypatch.setenv("SIFT_ENV", "dev")

    data_dir = tmp_path / "beta_data"
    s1 = _default_secret(data_dir=data_dir)
    s2 = _default_secret(data_dir=data_dir)
    assert s1 == s2
    sec_file = data_dir / ".card-hmac-secret"
    assert sec_file.exists()
    mode = stat.S_IMODE(os.stat(sec_file).st_mode)
    assert mode == 0o600

    # BetaRuntime shares the same persistent secret across restarts when data_dir matches
    rt1 = BetaRuntime(data_dir=data_dir, warehouse_dir=None, allow_synthetic_examples=True, s2_B=50)
    sec1 = rt1.card_secret
    rt1.close()
    rt2 = BetaRuntime(data_dir=data_dir, warehouse_dir=None, allow_synthetic_examples=True, s2_B=50)
    assert rt2.card_secret == sec1
    rt2.close()

    # Global connection_key stays DB-internal; owner_connection_group_key isolates across users
    led = Ledger(tmp_path / "c2.db")
    cards = CardRegistry(con=led.con, secret=s1)
    minter = CardMinter(led, cards)
    ck = cards.connection_key_for({"family": "pairs", "pair": ["AAPL", "MSFT"]})
    assert ck.startswith("conn-v1-")
    g_alice = cards.owner_connection_group_key(ck, "alice")
    g_bob = cards.owner_connection_group_key(ck, "bob")
    assert g_alice and g_alice.startswith("cgrp-v1-")
    assert g_bob and g_bob.startswith("cgrp-v1-")
    assert g_alice != g_bob
    assert g_alice != ck
    tr = led.register("pairs", "horizon_5y_top1k", {"pair": ["AAPL", "MSFT"], "formation": 60, "open_z": 2.0, "close_z": 0.5}, "v1", discoverer_handle="alice")
    led.record_stage(tr.trial_id, "s0", "pass")
    led.record_stage(tr.trial_id, "s1", "pass")
    led.record_stage(tr.trial_id, "s2", "pass", p_value=0.005)
    led.record_stage(tr.trial_id, "s4", "pass", statistic=2.0, detail={"t_net": 4.2, "t_net_robust": 4.2, "pbo": 0.1, "consistency_silver_ok": True, "consistency_platinum_ok": False})
    led.record_stage(tr.trial_id, "s3", "pass", dsr=0.98, n_stratum=5, n_eff=3.0, rho_bar=0.2, epoch=1)
    led.decide(tr.trial_id, "survivor", "validated-green")
    cid = minter.maybe_mint(tr.trial_id, "alice", "survivor", "validated-green", horizon_provenance={"horizon_years": 5, "available_horizons": [5, 10], "history_status": "deeper_available"})
    assert cid is not None
    face = CardFaceRenderer(led, cards).render(cid, "alice", now=1700000000.0)
    _guard_face_artifact(face)
    assert "connection_key" not in face
    assert "available_horizons" not in face
    with pytest.raises(ComplianceError):
        guard_api_payload({"connection_key": ck})
    led.close()


def test_v44_c3_stem_normalization_hyperparams_and_runner_forwarding(tmp_path: Path):
    id_us = _connection_identity(
        "pairs",
        {"pair": ["aapl.us ", "BRK.B.US"], "formation": 40, "open_z": 1.5, "close_z": 0.3, "scope": "horizon_5y_top1k"},
    )
    id_ex = _connection_identity(
        "pairs",
        {"pair": ["BRK.B", "AAPL.EX"], "formation": 40, "open_z": 1.5, "close_z": 0.3, "scope": "horizon_25y_top1k"},
    )
    id_diff_cfg = _connection_identity(
        "pairs",
        {"pair": ["AAPL", "BRK.B"], "formation": 80, "open_z": 2.5, "close_z": 0.8, "scope": "horizon_5y_top1k"},
    )
    assert id_us == id_ex
    assert id_us["pair"] == ["AAPL", "BRK.B"]
    assert id_diff_cfg != id_us

    # Verify runner.run_gauntlet honors caller formation/open_z/close_z instead of hardcoded defaults
    rng = np.random.Generator(np.random.PCG64(6))
    T = 1350
    lx = np.cumsum(rng.normal(0.0, 0.01, T))
    e = rng.normal(0.0, 1.0, T)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = 0.7 * s[t - 1] + 12.0 * e[t]
    px = 100.0 * np.exp(lx)
    py = px * np.exp(s / 100.0)
    prices = np.column_stack([px, py])
    x_eval, y_eval = prices[-1260:, 0], prices[-1260:, 1]
    xc, yc = x_eval - x_eval.mean(), y_eval - y_eval.mean()
    beta_lv = float(np.dot(xc, yc) / np.dot(xc, xc))
    sr_diff = np.diff(np.log(prices[:, 1])) - np.diff(np.log(prices[:, 0]))

    led = Ledger(tmp_path / "l.db")
    runner = GauntletRunner(led, seed=7)
    runner.set_admission_epoch("horizon_5y_top1k", epoch=1, n_eff=5.0, rho_bar=0.0, m_trials=5, method="a3_avg_corr")

    def _run_cfg(tag: str, form: int, oz: float, cz: float) -> float:
        tr = led.register(
            "pairs", "horizon_5y_top1k",
            {"pair": ["A", "B"], "tag": tag, "formation": form, "open_z": oz, "close_z": cz},
            "v1", discoverer_handle="alice",
        )
        ex = stats.pairs_strategy_returns(prices[-1260:], open_z=oz, close_z=cz)["gross"][form:]
        res = runner.run_gauntlet(
            tr.trial_id,
            fixture_x=x_eval, fixture_y=y_eval,
            beta_true=beta_lv, half_life_true=2.0, fixture_spread=s[-1260:],
            excess_returns=ex, perm_series=sr_diff[-1260:],
            perm_statistic_fn=stats.mean_reversion_stat,
            prices=prices, scope_id="horizon_5y_top1k", s2_B=50,
            formation=form, open_z=oz, close_z=cz, warmup_bars=90,
        )
        assert res["s4_score"]["T"] == 1260
        return float(res["s4_score"]["t_net"])

    t1 = _run_cfg("fast", 40, 1.5, 0.3)
    t2 = _run_cfg("slow", 80, 2.5, 0.8)
    assert t1 != t2
    led.close()


# ---------------------------------------------------------------------------
# V44-C4: S3 BH-FDR / DSR cap in mint + non-crashing default_re_evaluator.
# ---------------------------------------------------------------------------


def test_v44_c4_s3_bh_fail_caps_bronze_and_default_re_evaluator_does_not_crash(tmp_path: Path):
    led = Ledger(tmp_path / "l.db")
    cards = CardRegistry(con=led.con, secret=b"c4-secret")
    minter = CardMinter(led, cards)

    tr = led.register(
        "pairs", "horizon_5y_top1k",
        {"pair": ["A", "B"], "formation": 60, "open_z": 2.0, "close_z": 0.5},
        "v1", discoverer_handle="alice",
    )
    led.record_stage(tr.trial_id, "s0", "pass")
    led.record_stage(tr.trial_id, "s1", "pass")
    led.record_stage(tr.trial_id, "s2", "pass", p_value=0.002)
    led.record_stage(
        tr.trial_id, "s4", "pass", statistic=2.5,
        detail={
            "t_net": 5.5, "t_net_robust": 5.5, "pbo": 0.1,
            "consistency_silver_ok": True, "consistency_platinum_ok": True,
        },
    )
    # Even with high DSR >= 0.95, BH-FDR fail leaves s3 status == "fail"
    led.record_stage(
        tr.trial_id, "s3", "fail", statistic=0.98, dsr=0.98, q_bh=0.25,
        n_stratum=10, n_eff=5.0, rho_bar=0.2, epoch=1,
    )
    led.decide(tr.trial_id, "survivor", "on-watch-amber-s3-evidence")

    cid = minter.maybe_mint(tr.trial_id, "alice", "survivor", "on-watch-amber-s3-evidence")
    assert cid is not None
    card = cards.get_card(cid)
    assert card.tier == "bronze"
    assert default_re_evaluator(card, led) == "bronze"

    # RegistryDecayJob.run_pass() must not crash on S3-capped Bronze cards
    job = RegistryDecayJob(cards, led)
    results = job.run_pass(now=2000.0)
    assert len(results) == 1
    assert not results[0].upgraded and not results[0].downgraded
    assert cards.get_card(cid).tier == "bronze"
    led.close()


# ---------------------------------------------------------------------------
# V44-C5 / H5 / C6 / H1 / H2: warmup, common_valid_window, t_net_robust,
# subwindow_consistency, and Decision #4 (3b) horizon-matched live bars.
# ---------------------------------------------------------------------------


def test_v44_c5_h5_c6_warmup_step90_and_trailing_common_window(tmp_path: Path):
    grid5 = cfg.s4_variant_grid("horizon_5y_top1k")
    grid5_ll = cfg.s4_variant_grid_lead_lag(1, "horizon_5y_top1k")
    assert all(int(v["step"]) <= 126 for v in grid5)
    assert all(int(v["step"]) <= 126 for v in grid5_ll)
    assert all(int(v["step"]) != 252 for v in grid5)
    assert all(int(v["step"]) != 252 for v in grid5_ll)
    # Non-5Y grid digest matches canonical s5 digest verbatim
    assert cfg.s4_variant_grid_digest(None) == cfg.s5_variant_grid_digest()
    assert cfg.s4_variant_grid_lead_lag_digest(1, None) == cfg.s5_variant_grid_lead_lag_digest(1)

    # C6: late-listing overlap & active-end enforcement
    mask = np.ones((2000, 2), dtype=bool)
    mask[:300, 1] = False  # leg 1 listed at bar 300
    assert s5stats.common_valid_window(mask, require_active_end=True) == (300, 2000)
    mask_del = mask.copy()
    mask_del[1800:, 0] = False  # leg 0 delisted before discovery end
    assert s5stats.common_valid_window(mask_del, require_active_end=True) == (0, 0)
    assert s5stats.common_valid_window(mask_del, require_active_end=False) == (300, 1800)

    # Lead-lag 5Y with 252-bar warmup + formation=252 keeps full 1260 discovery bars
    fx = ll.f_leadlag(T=1512, gamma_true=0.35, lag_true=1, seed=101)
    led = Ledger(tmp_path / "ll.db")
    runner = GauntletRunner(led, seed=101)
    runner.set_admission_epoch("horizon_5y_top1k", epoch=1, n_eff=5.0, rho_bar=0.0, m_trials=5, method="a3_avg_corr")
    tr = led.register(
        "lead_lag", "horizon_5y_top1k",
        {"leader": "L", "follower": "F", "lag_bars": 1, "hold_bars": 1, "formation": 252, "open_z": 1.5, "step": 120},
        "v1", discoverer_handle="alice",
    )
    res = runner.run_lead_lag_gauntlet(
        tr.trial_id,
        prices=fx["prices"],
        market_returns=fx["market_returns"],
        lag_bars=1, formation=252, open_z=1.5, step=120,
        scope_id="horizon_5y_top1k", s2_B=100, warmup_bars=252,
    )
    assert res["s4_score"]["T"] == 1260
    assert res["s4_score"]["pbo"] is not None
    led.close()


def test_v44_h1_h2_nonnormal_hac_subwindow_and_3b_live_bars():
    # H1: subwindow_consistency fails on non-finite and negative cumulative sum
    bad_nan = np.concatenate([np.full(400, 0.001), [np.nan], np.full(100, 0.001)])
    assert stats.subwindow_consistency(bad_nan)["silver_ok"] is False
    bad_sum = np.concatenate([np.full(400, 0.0001), np.full(100, -0.005)])  # 4/5 positive blocks, negative sum!
    c_neg = stats.subwindow_consistency(bad_sum)
    assert c_neg["silver_ok"] is False and c_neg["platinum_ok"] is False

    # H1: sharpe_t_nonnormal_hac deflates AR(1) + fat tails and never inflates mean reversion
    rng = np.random.Generator(np.random.PCG64(7))
    x_pos = np.zeros(1260)
    innov = rng.standard_t(df=4, size=1260)
    for t in range(1, 1260):
        x_pos[t] = 0.4 * x_pos[t - 1] + innov[t]
    res_pos = stats.sharpe_t_nonnormal_hac(x_pos)
    assert abs(res_pos["t_robust"]) <= abs(res_pos["t_iid"])
    assert res_pos["hac_var_factor"] >= 1.5

    x_mr = np.zeros(1260)
    for t in range(1, 1260):
        x_mr[t] = -0.35 * x_mr[t - 1] + rng.normal(0.01, 1.0)
    res_mr = stats.sharpe_t_nonnormal_hac(x_mr)
    assert res_mr["hac_var_factor"] == 1.0  # one-sided: never < 1.0
    assert abs(res_mr["t_robust"]) <= abs(res_mr["t_iid"])

    # H2 / Decision 3b: exact 252-bar horizon-matched live hurdles
    expected = {
        "horizon_25y_top1k": (0.60, 0.80),
        "horizon_15y_top1k": (0.81, 1.08),
        "horizon_10y_top1k": (1.04, 1.39),
        "horizon_5y_top1k": (1.67, 2.23),
    }
    for sid, (exp_s, exp_p) in expected.items():
        assert round(window_t_hurdle(SILVER_T_NET, 252, scope_id=sid), 2) == exp_s
        assert round(window_t_hurdle(PLATINUM_T_NET, 252, scope_id=sid), 2) == exp_p

    # Gold requires Silver's Sharpe floor under horizon scope too
    assert not meets_tier_bar(WindowStats(0, 252, 0.99, 1.40, 0.005), "gold", scope_id="horizon_5y_top1k")
    assert meets_tier_bar(WindowStats(0, 252, 0.99, 1.68, 0.005), "gold", scope_id="horizon_5y_top1k")

    # v42.s4_passed checks t_net_robust on horizon scopes
    assert not v42.s4_passed(
        {
            "sr_ann": 1.2, "t_net": 5.0, "t_net_robust": 2.9, "min_trl": 300.0, "T": 1260,
            "t_eff": 1000.0, "pbo": 0.2, "consistency_silver_ok": True,
        },
        "horizon_5y_top1k",
    )


# ---------------------------------------------------------------------------
# V44-C8 / H3 / M1 / M2: Deck depth, non-finite, alignment & artifact copy
# ---------------------------------------------------------------------------


def test_v44_c8_h3_m1_m2_deck_fail_closed_and_artifact(tmp_path: Path):
    cards = CardRegistry(tmp_path / "cards.db", secret=b"deck-v44-secret")
    decks = DeckRegistry(con=cards.con, secret=b"deck-v44-secret")
    svc = DeckService(cards, decks)

    # M1: horizon_years=None card fails closed on horizon-scoped custom/ranked deck
    leg_card = cards.mint(
        trial_id="trial-leg", family="pairs", scope_id="free_5y_top1k",
        config_hash="cfg-leg", data_vintage_hash="v1",
        survivor_class="validated-green", owner_handle="alice",
        dsr=0.98, t_net_full=4.5, p_perm=0.005, s4_pass=True, s5_pass=True,
        horizon_years=None,
    )
    with pytest.raises(DeckError, match="horizon_years"):
        svc.register_custom(
            scope_id="horizon_5y_top1k",
            member_card_ids=[leg_card.card_id],
            owner_handle="alice", data_vintage_hash="v1",
        )

    # M2: pure horizon bucket misaligned with scope_id fails closed
    c5 = cards.mint(
        trial_id="trial-c5", family="pairs", scope_id="horizon_5y_top1k",
        config_hash="cfg-c5", data_vintage_hash="v1",
        survivor_class="validated-green", owner_handle="alice",
        dsr=0.98, t_net_full=None, p_perm=0.005, s4_pass=True,
        horizon_years=5, t_net=4.2, pbo=0.2, consistency_silver_ok=True,
    )
    with pytest.raises(DeckError, match="does not align"):
        svc.register_ranked(
            scope_id="horizon_25y_top1k",
            bucket=bucket_config(size=5, horizon="5y"),
            owner_handle="alice", data_vintage_hash="v1", pool=[c5],
        )

    # C8: run_s6 fails closed on R.shape[0] < t_eff, NaN, and prices mismatch
    dk = svc.register_custom(
        scope_id="horizon_5y_top1k", member_card_ids=[c5.card_id],
        owner_handle="alice", data_vintage_hash="v1",
    )
    with pytest.raises(DeckError, match="insufficient component_returns depth"):
        svc.run_s6(dk.deck_id, component_returns=np.ones((500, 1)) * 0.001, owner_handle="alice")
    R_nan = np.ones((1260, 1)) * 0.001
    R_nan[10, 0] = np.nan
    with pytest.raises(DeckError, match="non-finite"):
        svc.run_s6(dk.deck_id, component_returns=R_nan, owner_handle="alice")
    with pytest.raises(DeckError, match="does not match"):
        svc.run_s6(
            dk.deck_id, component_returns=np.ones((1260, 1)) * 0.001,
            prices=np.full((1000, 1), 100.0), owner_handle="alice",
        )

    # s6.deck_gauntlet direct fail-closed checks
    v_nan = s6stats.deck_gauntlet(np.array([0.01, np.nan, 0.01]), scope_id="horizon_5y_top1k")
    assert not v_nan["pass"] and not v_nan["checks"]["finite"]
    r_short = np.random.Generator(np.random.PCG64(7)).normal(0.002, 0.01, 500)
    v_short = s6stats.deck_gauntlet(r_short, scope_id="horizon_5y_top1k", effective_scope_id="horizon_5y_top1k")
    assert not v_short["pass"] and not v_short["checks"]["depth"]

    # deck_rank_from_stats scales by effective_scope_id (5Y Silver/B hurdle is 3.737, so t=3.2 < 3.737 -> C)
    assert deck_rank_from_stats(0.99, 3.2, 0.005, 0.2, scope_id="horizon_5y_top1k") == "C"
    assert deck_rank_from_stats(0.99, 5.1, 0.005, 0.2, scope_id="horizon_5y_top1k") == "S"

    # H3: build_deck_artifact emits horizon metadata and clears guard
    art = build_deck_artifact(
        deck_id="deck-abc123", bucket="k5-sall-fpairs-hmixed", rank="B",
        horizon_bucket="mixed", effective_horizon_years=5,
        watermark_handle="u-1234", now=1700000000.0,
    )
    _guard_deck_artifact(art)
    assert art["horizon_bucket"] == "mixed"
    assert art["effective_horizon_years"] == 5
    assert "5Y" in art["horizon_label"]
    cards.close()


# ---------------------------------------------------------------------------
# V44-H6 / M4: _synth_regime contrast across 5Y vs 25Y + atomic migration
# ---------------------------------------------------------------------------


def test_v44_h6_m4_synth_regime_contrast_and_atomic_migration(tmp_path: Path):
    for sid in cfg.HORIZON_SCOPES:
        assert _synthetic_scope_for(sid) == f"synthetic_horizon_{cfg.horizon_years(sid)}y"
        p_in = _synth_regime(sid, 60, 2.0, 0.5)
        assert p_in.prices.shape[0] == cfg.scope_T(sid) + p_in.warmup_bars

    # Verify _synth_regime survives S0-S2/S4 on 5Y and degrades on 25Y
    led_h6 = Ledger(tmp_path / "h6.db")
    runner = GauntletRunner(led_h6, seed=7)
    for sid in ("synthetic_horizon_5y", "synthetic_horizon_25y"):
        runner.set_admission_epoch(sid, epoch=1, n_eff=3.0, rho_bar=0.0, m_trials=3, method="a3_avg_corr")
    p5 = _synth_regime("horizon_5y_top1k", 60, 2.0, 0.5)
    tr5 = led_h6.register("pairs", "synthetic_horizon_5y", p5.params, "synthetic-example-v1", discoverer_handle="alice")
    r5 = runner.run_gauntlet(
        tr5.trial_id,
        fixture_x=p5.fixture_x, fixture_y=p5.fixture_y,
        beta_true=p5.beta_true, half_life_true=p5.half_life_true,
        fixture_spread=p5.fixture_spread, excess_returns=p5.excess_returns,
        perm_series=p5.perm_series, perm_statistic_fn=stats.mean_reversion_stat,
        prices=p5.prices, scope_id="synthetic_horizon_5y", s2_B=100,
        warmup_bars=p5.warmup_bars,
    )
    assert r5["verdict"] == "survivor" and r5["survivor_class"] == "validated-green"

    p25 = _synth_regime("horizon_25y_top1k", 60, 2.0, 0.5)
    tr25 = led_h6.register("pairs", "synthetic_horizon_25y", p25.params, "synthetic-example-v1", discoverer_handle="alice")
    r25 = runner.run_gauntlet(
        tr25.trial_id,
        fixture_x=p25.fixture_x, fixture_y=p25.fixture_y,
        beta_true=p25.beta_true, half_life_true=p25.half_life_true,
        fixture_spread=p25.fixture_spread, excess_returns=p25.excess_returns,
        perm_series=p25.perm_series, perm_statistic_fn=stats.mean_reversion_stat,
        prices=p25.prices, scope_id="synthetic_horizon_25y", s2_B=100,
        warmup_bars=p25.warmup_bars,
    )
    assert r25["verdict"] == "killed" or r25["survivor_class"] != "validated-green"
    led_h6.close()

    # M4: Opening registries inside an enclosing db.transaction works via SAVEPOINT cleanly
    con = db.connect(tmp_path / "shared.db")
    with db.transaction(con):
        led = Ledger(con=con)
        cr = CardRegistry(con=con, secret=b"m4-secret")
        dr = DeckRegistry(con=con, secret=b"m4-secret")
        assert cr.con is con and dr.con is con and led.con is con
    con.close()

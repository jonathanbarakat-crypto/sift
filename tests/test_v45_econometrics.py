"""Regression suite for SIFT v4.5 Track 4B Carbon econometrics amendment
(`docs/cards-decks-amendment-v4.5.md`: ECON-01, ECON-01b, ECON-02, ECON-03,
ECON-04, ECON-06, ECON-07, OPS-01b)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data import warehouse as wh
from scripts.run_null_calibration import phase_randomize_returns
from sift import flags
from sift.cards import CardRegistry, tier_from_stats
from sift.cards.decay import WindowStats, meets_tier_bar
from sift.cards.face import CardFaceRenderer, _guard_face_artifact
from sift.cards.minting import CardMinter
from sift.cards.service import CardLayer
from sift.decks import DeckError, bucket_config, deck_rank_from_stats
from sift.decks.service import ranked_membership
from sift.gauntlet import config as cfg
from sift.gauntlet import lead_lag as ll
from sift.gauntlet import s6 as s6stats
from sift.gauntlet import stats
from sift.gauntlet.runner import GauntletRunner
from sift.registry import Ledger
from sift.web.mining import _load_delist_preserving_panel

ROOT = Path(__file__).resolve().parent.parent
CALC_JS = ROOT / "web" / "dsr-calculator.js"
NODE_BIN = Path(shutil.which("node") or "/usr/bin/node")


@pytest.fixture(autouse=True)
def _reset_flags():
    flags.reset()
    yield
    flags.reset()


def test_econ01_roll_1x_one_way_half_spread():
    """Roll (1984): p_t = m_0 * exp(c_half * q_t) with q_t in {-1, +1} alternating
    has cov(dp_t, dp_{t-1}) = -c_half^2 (Wait: alternating q_t gives dp_t = +-2*c_half,
     whereas i.i.d. q_t in {-1, +1} gives E[dp_t * dp_{t-1}] = -c_half^2!)."""
    rng = np.random.Generator(np.random.PCG64(20261226))
    c_half = 0.0010  # 10.0 bps true one-way half-spread
    q = rng.choice([-1.0, 1.0], size=40_000)
    log_p = np.log(100.0) + c_half * q
    prices = np.exp(log_p)

    est = stats.estimate_half_spread_bps_roll(prices, floor_bps=0.0)
    assert est["source"] == "data_estimate"
    # True one-way half-spread is ~10.0 bps (NOT 20.0 bps round-trip spread)
    assert est["half_spread_bps"] == pytest.approx(10.0, rel=0.05)


def test_econ01_adv_vol_causality_monotonicity_and_roll_fallback():
    """v4.5 §1.2: adv_vol_half_spread_bps_window uses strictly [lo, hi) (zero
    look-ahead), decreases monotonically with ADV, increases with volatility,
    clips to [1.5, 100.0] bps, and falls back to 1x Roll when DV is absent."""
    rng = np.random.Generator(np.random.PCG64(42))
    T = 300
    rets = rng.normal(0.0, 0.015, size=T)
    prices = 100.0 * np.exp(np.cumsum(rets))

    dv_mega = np.full(T, 300_000_000.0)
    dv_large = np.full(T, 50_000_000.0)
    dv_mid = np.full(T, 5_000_000.0)
    dv_thin = np.full(T, 300_000.0)

    hs_mega, src_mega = stats.adv_vol_half_spread_bps_window(prices, dv_mega, 60, 180)
    hs_large, _ = stats.adv_vol_half_spread_bps_window(prices, dv_large, 60, 180)
    hs_mid, _ = stats.adv_vol_half_spread_bps_window(prices, dv_mid, 60, 180)
    hs_thin, _ = stats.adv_vol_half_spread_bps_window(prices, dv_thin, 60, 180)

    assert src_mega == "adv_vol_v1"
    assert cfg.S4_ADV_VOL_FLOOR_BPS <= hs_mega < hs_large < hs_mid < hs_thin <= cfg.S4_ADV_VOL_CAP_BPS

    # Strict causality: corrupting bars >= hi (and < lo) cannot alter [lo, hi)
    p_mut = prices.copy()
    dv_mut = dv_large.copy()
    p_mut[:60] = 1e-6
    p_mut[180:] = 1e9
    dv_mut[:60] = 1.0
    dv_mut[180:] = 1.0
    hs_mut, src_mut = stats.adv_vol_half_spread_bps_window(p_mut, dv_mut, 60, 180)
    assert src_mut == "adv_vol_v1"
    assert hs_mut == pytest.approx(hs_large, abs=1e-15)

    # Crisis / distress cap at 100.0 bps
    p_distress = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.25, size=T)))
    hs_cap, _ = stats.adv_vol_half_spread_bps_window(
        p_distress, np.full(T, 50_000.0), 60, 180
    )
    assert hs_cap == pytest.approx(100.0, abs=1e-12)

    # Automatic fallback to 1x Roll when dollar_volumes is None or < 5 positive bars
    hs_none, src_none = stats.adv_vol_half_spread_bps_window(prices, None, 60, 180)
    hs_roll, src_roll = stats.roll_half_spread_bps_window(prices, 60, 180)
    assert src_none == src_roll
    assert hs_none == pytest.approx(min(hs_roll, 100.0), abs=1e-12)

    dv_sparse = np.zeros(T)
    dv_sparse[70:73] = 10_000_000.0  # only 3 positive points (< 5 minimum)
    hs_sparse, src_sparse = stats.adv_vol_half_spread_bps_window(prices, dv_sparse, 60, 180)
    assert src_sparse == src_roll
    assert hs_sparse == pytest.approx(min(hs_roll, 100.0), abs=1e-12)


def test_econ01b_and_econ04_pairs_horizon_wiring_and_continuous_wf(tmp_path: Path):
    """v4.5 §1-§2: canonical horizon `pairs` trials wire `adv_vol` + `continuous=True`
    (carrying open positions across `step` boundaries without unpaid block-end resets),
    while legacy non-horizon trials keep backward-compatible defaults."""
    rng = np.random.Generator(np.random.PCG64(6))
    T = 1350
    lx = np.cumsum(rng.normal(0.0, 0.01, T))
    e = rng.normal(0.0, 1.0, T)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = 0.75 * s[t - 1] + 10.0 * e[t]
    px = 100.0 * np.exp(lx)
    py = px * np.exp(s / 100.0)
    prices = np.column_stack([px, py])
    dvs = np.full((T, 2), 120_000_000.0)

    wf_cont = stats.walk_forward_returns(
        prices,
        formation=60,
        step=120,
        open_z=1.5,
        close_z=0.2,
        half_spreads="adv_vol",
        dollar_volumes=dvs,
        continuous=True,
    )
    assert wf_cont["T"] == T
    assert "positions" in wf_cont
    # Verify at least one refit boundary t = 60 + 120*m carries a non-zero position
    refits = list(range(180, T, 120))
    carried = [rb for rb in refits if wf_cont["positions"][rb - 1] != 0.0]
    assert len(carried) >= 1

    # End-to-end GauntletRunner wiring check on horizon_5y_top1k vs legacy free_5y_top1k
    eval_p = prices[-1260:]
    x_e, y_e = eval_p[:, 0], eval_p[:, 1]
    xc, yc = x_e - x_e.mean(), y_e - y_e.mean()
    beta_lv = float(np.dot(xc, yc) / np.dot(xc, xc))
    ex = stats.pairs_strategy_returns(eval_p, formation=60, open_z=2.0, close_z=0.5)["gross"][60:]
    perm = np.diff(np.log(eval_p[:, 1])) - np.diff(np.log(eval_p[:, 0]))

    led = Ledger(tmp_path / "v45_pairs.db")
    try:
        runner = GauntletRunner(led, seed=7)
        runner.set_admission_epoch(
            "horizon_5y_top1k", epoch=1, n_eff=5.0, rho_bar=0.0, m_trials=5, method="a3_avg_corr"
        )
        tr_h = led.register("pairs", "horizon_5y_top1k", {"pair": ["A", "B"]}, cfg.ENGINE_VERSION)
        res_h = runner.run_gauntlet(
            tr_h.trial_id,
            fixture_x=x_e,
            fixture_y=y_e,
            beta_true=beta_lv,
            half_life_true=-math.log(2.0) / math.log(0.75),
            fixture_spread=s[-1260:],
            excess_returns=ex,
            perm_series=perm,
            perm_statistic_fn=stats.mean_reversion_stat,
            prices=prices,
            dollar_volumes=dvs,
            scope_id="horizon_5y_top1k",
            s2_B=50,
            warmup_bars=90,
        )
        s4_h = [st for st in res_h["stages"] if st.stage == "s4"][0]
        assert s4_h.detail["cost_model"] == "adv_vol"
        assert s4_h.detail["continuous_wf"] is True

        tr_leg = led.register("pairs", "free_5y_top1k", {"pair": ["A", "B"]}, cfg.ENGINE_VERSION)
        res_leg = runner.run_gauntlet(
            tr_leg.trial_id,
            fixture_x=x_e,
            fixture_y=y_e,
            beta_true=beta_lv,
            half_life_true=-math.log(2.0) / math.log(0.75),
            fixture_spread=s[-1260:],
            excess_returns=ex,
            perm_series=perm,
            perm_statistic_fn=stats.mean_reversion_stat,
            prices=eval_p,
            scope_id="free_5y_top1k",
            s2_B=50,
        )
        s4_leg = [st for st in res_leg["stages"] if st.stage == "s4"][0]
        assert s4_leg.detail["cost_model"] == "placeholder"
        assert s4_leg.detail["continuous_wf"] is False
    finally:
        led.close()


def test_econ01_lead_lag_adv_vol_and_decision5_t_robust_floor(tmp_path: Path):
    """v4.5 §1.2-§1.3: `lead_lag` uses `adv_vol` when `dollar_volumes` are provided,
    and Decision #5 enforces `t_net_robust >= 1.0` for Bronze minting."""
    fx = ll.f_leadlag(T=1512, gamma_true=0.30, lag_true=1, seed=101)
    dvs = np.full((1512, 2), 150_000_000.0)
    led = Ledger(tmp_path / "v45_ll.db")
    cards = CardRegistry(con=led.con, secret=b"v45-ll-sec")
    try:
        runner = GauntletRunner(led, seed=7, card_minter=CardMinter(led, cards))
        runner.set_admission_epoch(
            "horizon_5y_top1k",
            epoch=1,
            n_eff=5.0,
            rho_bar=0.0,
            m_trials=5,
            family="lead_lag",
            method="a3_avg_corr",
        )
        tr = led.register(
            "lead_lag",
            "horizon_5y_top1k",
            {"leader": "L", "follower": "F", "lag_bars": 1},
            cfg.ENGINE_VERSION,
            discoverer_handle="alice",
        )
        res = runner.run_lead_lag_gauntlet(
            tr.trial_id,
            prices=fx["prices"],
            dollar_volumes=dvs,
            market_returns=fx["market_returns"],
            lag_bars=1,
            formation=120,
            open_z=1.5,
            scope_id="horizon_5y_top1k",
            s2_B=100,
            warmup_bars=252,
        )
        s4_row = [st for st in res["stages"] if st.stage == "s4"][0]
        assert s4_row.detail["cost_model"] == "adv_vol"
        assert res["verdict"] == "survivor"
        assert res["card_id"] is not None

        # Bisect fixed half-spread so the planted pair lands inside (0.15, 0.85)
        # for t_net_robust (with p_perm <= 0.01 and sr_ann > 0) and verify
        # Decision #5 kills it at bronze_floor_not_met.
        lo_hs, hi_hs = 0.0, 2500.0
        hs_mid_val = 0.0
        for _ in range(25):
            hs_mid_val = 0.5 * (lo_hs + hi_hs)
            wf_probe = ll.lead_lag_walk_forward(
                fx["prices"],
                market_returns=fx["market_returns"],
                lag_bars=1,
                formation=120,
                open_z=1.5,
                half_spreads=hs_mid_val,
            )
            net_probe = wf_probe["net"][252:]
            t_rob = float(
                stats.sharpe_t_nonnormal_hac(net_probe, lag=stats.nw_lag(net_probe.size))["t_robust"]
            )
            if t_rob > 0.50:
                lo_hs = hs_mid_val
            else:
                hi_hs = hs_mid_val
        assert 0.15 < t_rob < 0.85
        tr_sub = led.register(
            "lead_lag",
            "horizon_5y_top1k",
            {"leader": "L", "follower": "F", "lag_bars": 1, "probe": round(hs_mid_val, 4)},
            cfg.ENGINE_VERSION,
            discoverer_handle="alice",
        )
        res_sub = runner.run_lead_lag_gauntlet(
            tr_sub.trial_id,
            prices=fx["prices"],
            market_returns=fx["market_returns"],
            lag_bars=1,
            formation=120,
            open_z=1.5,
            scope_id="horizon_5y_top1k",
            s2_B=100,
            warmup_bars=252,
            half_spreads=hs_mid_val,
        )
        assert res_sub["verdict"] == "killed"
        assert res_sub["killed_at"] == "bronze_floor_not_met"
        assert res_sub["card_id"] is None
    finally:
        led.close()


def test_econ07_cscv_odd_n_untied_median_symmetry_and_js_parity():
    """v4.5 §4.1 & §5.3: odd-N (K=5, N=9) exchangeable Gaussian draws have E[PBO]
    centered near 0.50 (no 0.63 upward bias), flat ties still fail closed at 1.0,
    and web/dsr-calculator.js matches Python within 1e-12 + flags negative-SR matrices."""
    rng = np.random.Generator(np.random.PCG64(20261226))
    for n_cols in (5, 9):
        pbos = [
            stats.cscv_pbo(rng.normal(0.0, 0.01, size=(160, n_cols)), S=8)
            for _ in range(250)
        ]
        mean_pbo = float(np.mean([p for p in pbos if p is not None]))
        assert 0.45 <= mean_pbo <= 0.55, f"odd N={n_cols} null mean PBO={mean_pbo:.4f}"
        assert stats.cscv_pbo(np.zeros((64, n_cols)), S=8) == pytest.approx(1.0, abs=1e-12)

    # Browser JS parity on odd-N untied median, flat tie, and all-negative Sharpe matrix
    odd_mat = np.round(rng.normal(0.0, 0.01, size=(32, 5)), 4)
    flat_mat = np.zeros((32, 5))
    neg_mat = rng.normal(-0.01, 0.003, size=(64, 5))

    script = f"""
const calc = require({json.dumps(str(CALC_JS))});
const fs = require("fs");
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify({{
  odd: calc.cscvPboDetails(inp.odd, 8, 0),
  flat: calc.cscvPboDetails(inp.flat, 8, 0),
  neg: calc.cscvPboDetails(inp.neg, 8, 0),
}}));
"""
    proc = subprocess.run(
        [str(NODE_BIN), "-e", script],
        input=json.dumps({
            "odd": odd_mat.tolist(),
            "flat": flat_mat.tolist(),
            "neg": neg_mat.tolist(),
        }),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    js_out = json.loads(proc.stdout)
    assert js_out["odd"]["pbo"] == pytest.approx(stats.cscv_pbo(odd_mat, S=8), abs=1e-12)
    assert js_out["flat"]["pbo"] == pytest.approx(1.0, abs=1e-12)
    assert js_out["neg"]["pbo"] == pytest.approx(stats.cscv_pbo(neg_mat, S=8), abs=1e-12)
    assert js_out["neg"]["hasPositiveCol"] is False


def test_econ02_s6_t_net_robust_and_unpinned_whittle_null():
    """v4.5 §4.2 & §6: canonical-horizon S6 uses signed `t_net_robust` (deflating
    positively autocorrelated baskets and rejecting negative Sharpe), and
    `phase_randomize_returns(..., zero_mean=True, unpin_dc=True)` eliminates
    deterministic PBO == 1.0 bridge pinning."""
    rng = np.random.Generator(np.random.PCG64(77))
    T = 1260
    # Construct positively autocorrelated AR(1) basket where IID t_net >= 3.74
    # while HAC-deflated t_net_robust < 3.74.
    e = rng.normal(0.0, 0.01, size=T)
    ar = np.zeros(T)
    for t in range(1, T):
        ar[t] = 0.55 * ar[t - 1] + e[t]
    ar = ar - ar.mean() + 0.00145
    t_iid = stats.t_stat_sharpe(ar)
    t_rob = stats.sharpe_t_nonnormal_hac(ar)["t_robust"]
    assert t_iid >= cfg.tau_cal("horizon_5y_top1k")
    assert t_rob < cfg.tau_cal("horizon_5y_top1k")

    verdict = s6stats.deck_gauntlet(
        ar,
        scope_id="horizon_5y_top1k",
        effective_scope_id="horizon_5y_top1k",
        n_stratum=1,
        v_stratum=0.0001,
        n_eff=10.0,
        pbo=0.10,
        n_cards=10,
    )
    assert verdict["t_net_robust"] == pytest.approx(t_rob, abs=1e-12)
    assert verdict["checks"]["t_net"] is False
    assert verdict["pass"] is False

    # Negative-return basket with large |t| must also fail checks["t_net"] on horizon scopes
    v_neg = s6stats.deck_gauntlet(
        -np.abs(ar) - 0.005,
        scope_id="horizon_5y_top1k",
        effective_scope_id="horizon_5y_top1k",
        n_stratum=1,
        v_stratum=0.0001,
        n_eff=10.0,
        pbo=0.10,
        n_cards=10,
    )
    assert v_neg["checks"]["t_net"] is False

    # Whittle unpinned vs pinned zero-mean FFT on K=10 CSCV PBO
    base = rng.normal(0.0005, 0.015, size=1260)
    assert abs(phase_randomize_returns(base, rng, zero_mean=True, unpin_dc=False).mean()) < 1e-12

    pinned_mat = np.column_stack([
        phase_randomize_returns(base, rng, zero_mean=True, unpin_dc=False)
        for _ in range(10)
    ])
    assert stats.cscv_pbo(pinned_mat, S=10) == pytest.approx(1.0, abs=1e-12)

    unpinned_pbos = [
        stats.cscv_pbo(
            np.column_stack([
                phase_randomize_returns(base, rng, zero_mean=True, unpin_dc=True)
                for _ in range(10)
            ]),
            S=10,
        )
        for _ in range(60)
    ]
    mean_unpinned = float(np.mean([p for p in unpinned_pbos if p is not None]))
    assert 0.35 <= mean_unpinned <= 0.65


def test_econ03_s4_threshold_units_signed_t_face_pbo_and_ranked_deck_filter(tmp_path: Path):
    """v4.5 §3.2 & §5:
    1. StageResult('s4').threshold equals tau_cal / sqrt(T / 252) (matching sr_ann units)
       while Ledger.update_var_stat keeps per-bar V_stratum unchanged.
    2. tier_from_stats, meets_tier_bar, and deck_rank_from_stats reject negative t-stats.
    3. CardFaceRenderer suppresses s4_pbo when recorded S4 sr_ann <= 0.
    4. Ranked Decks exclude Bronze cards whose recorded S4 sr_ann <= 0."""
    # 1. Signed-t guards across card tiers, live upgrades, and deck ranks
    assert tier_from_stats(
        0.99,
        -5.0,
        0.001,
        s4_pass=True,
        s5_pass=True,
        scope_id="horizon_5y_top1k",
        t_net_robust=-5.0,
        pbo=0.05,
        consistency_silver_ok=True,
        consistency_platinum_ok=True,
    ) == "bronze"
    assert tier_from_stats(0.99, -4.5, 0.001, s4_pass=True, s5_pass=True) == "bronze"
    assert meets_tier_bar(WindowStats(0, 252, 0.99, -3.5, 0.001), "silver", scope_id="horizon_5y_top1k") is False
    assert meets_tier_bar(WindowStats(0, 252, 0.99, -3.5, 0.001), "gold", scope_id="horizon_5y_top1k") is False
    assert meets_tier_bar(WindowStats(0, 252, 0.99, -3.5, 0.001), "platinum", scope_id="horizon_5y_top1k") is False
    assert deck_rank_from_stats(0.99, -5.5, 0.001, 0.05, scope_id="horizon_5y_top1k") == "F"
    assert deck_rank_from_stats(0.99, -4.5, 0.001, 0.05) == "F"

    # 2. S4 StageResult unit alignment & V_stratum per-bar scaling
    layer = CardLayer.open(tmp_path / "v45_layer.db", card_secret=b"v45-layer-secret")
    try:
        runner = GauntletRunner(layer.ledger, seed=11, card_minter=layer.minter)
        rng = np.random.Generator(np.random.PCG64(11))
        r_pos = rng.normal(0.0015, 0.01, size=1260)
        t_pos = layer.ledger.register("pairs", "horizon_5y_top1k", {"pair": ["A", "B"]}, cfg.ENGINE_VERSION)
        s4_pos = runner.run_s4(t_pos.trial_id, r_pos, "horizon_5y_top1k", p_perm=0.005)
        expected_tau_sr = cfg.tau_cal("horizon_5y_top1k") / math.sqrt(1260 / 252.0)
        assert s4_pos.threshold == pytest.approx(expected_tau_sr, abs=1e-12)
        assert s4_pos.detail["tau_cal"] == pytest.approx(cfg.tau_cal("horizon_5y_top1k"), abs=1e-12)
        assert s4_pos.detail["tau_sr_ann"] == pytest.approx(expected_tau_sr, abs=1e-12)

        r_neg = rng.normal(-0.001, 0.01, size=1260)
        t_neg = layer.ledger.register("pairs", "horizon_5y_top1k", {"pair": ["C", "D"]}, cfg.ENGINE_VERSION)
        s4_neg = runner.run_s4(t_neg.trial_id, r_neg, "horizon_5y_top1k", p_perm=0.005)
        runner.record(t_pos.trial_id, s4_pos)
        runner.record(t_neg.trial_id, s4_neg)
        layer.ledger.update_var_stat("horizon_5y_top1k", family="pairs")
        n_st, v_st = layer.ledger.stratum_stats("horizon_5y_top1k", family="pairs")
        assert n_st == 2
        expected_v_bar = float(np.var([s4_pos.statistic / math.sqrt(252.0), s4_neg.statistic / math.sqrt(252.0)], ddof=1))
        assert v_st == pytest.approx(expected_v_bar, rel=1e-9)

        # 3. Card face suppresses misleading s4_pbo = 0.00 when sr_ann <= 0
        t_face_neg = layer.ledger.register(
            "pairs",
            "horizon_5y_top1k",
            {"pair": ["E", "F"]},
            cfg.ENGINE_VERSION,
            discoverer_handle="alice",
        )
        layer.ledger.record_stage(t_face_neg.trial_id, "s0", "pass")
        layer.ledger.record_stage(t_face_neg.trial_id, "s1", "pass")
        layer.ledger.record_stage(t_face_neg.trial_id, "s2", "pass", p_value=0.005)
        layer.ledger.record_stage(
            t_face_neg.trial_id,
            "s4",
            "fail",
            statistic=-0.55,
            threshold=expected_tau_sr,
            detail={"sr_ann": -0.55, "t_net": -1.23, "t_net_robust": -1.20, "pbo": 0.0},
        )
        layer.ledger.record_stage(t_face_neg.trial_id, "s3", "fail", dsr=0.01)
        layer.ledger.decide(t_face_neg.trial_id, "survivor", "on-watch-amber-s4-evidence")
        neg_cid = layer.minter.maybe_mint(
            t_face_neg.trial_id,
            "alice",
            "survivor",
            "on-watch-amber-s4-evidence",
            horizon_provenance={"horizon_years": 5, "available_horizons": [5], "history_status": "listing_limited"},
        )
        assert neg_cid is not None
        face_neg = CardFaceRenderer(layer.ledger, layer.cards).render(
            neg_cid,
            "alice",
            with_image=True,
            diagram={"family": "pairs", "series": [float(math.sin(k * 0.3)) for k in range(24)]},
            now=1700000000.0,
        )
        _guard_face_artifact(face_neg)
        assert face_neg["gauntlet_stats"]["s4_pbo"] is None

        # 4. Ranked Decks filter out the negative-SR Bronze card while keeping 5 positive-SR cards
        pos_cids = []
        for idx in range(5):
            tp = layer.ledger.register(
                "pairs",
                "horizon_5y_top1k",
                {"pair": [f"P{idx}A", f"P{idx}B"]},
                cfg.ENGINE_VERSION,
                discoverer_handle="alice",
            )
            layer.ledger.record_stage(tp.trial_id, "s0", "pass")
            layer.ledger.record_stage(tp.trial_id, "s1", "pass")
            layer.ledger.record_stage(tp.trial_id, "s2", "pass", p_value=0.005)
            layer.ledger.record_stage(
                tp.trial_id,
                "s4",
                "fail",
                statistic=0.35,
                threshold=expected_tau_sr,
                detail={"sr_ann": 0.35, "t_net": 0.80, "t_net_robust": 0.80, "pbo": 0.25},
            )
            layer.ledger.record_stage(tp.trial_id, "s3", "fail", dsr=0.40)
            layer.ledger.decide(tp.trial_id, "survivor", "on-watch-amber-s4-evidence")
            cid = layer.minter.maybe_mint(
                tp.trial_id,
                "alice",
                "survivor",
                "on-watch-amber-s4-evidence",
                horizon_provenance={"horizon_years": 5, "available_horizons": [5], "history_status": "listing_limited"},
            )
            assert cid is not None
            pos_cids.append(cid)

        bucket5 = bucket_config(size=5, sector="all", family_mix=["pairs"], horizon="5y")
        deck = layer.deck_service.register_ranked(
            scope_id="horizon_5y_top1k",
            bucket=bucket5,
            owner_handle="alice",
            data_vintage_hash=cfg.ENGINE_VERSION,
        )
        members = json.loads(deck.member_card_ids)
        assert neg_cid not in members
        assert set(members) == set(pos_cids)

        # With only 4 positive cards + 1 negative card, size=5 fails closed instead of admitting neg_cid
        subset_pool = [layer.cards.get_card(neg_cid)] + [layer.cards.get_card(c) for c in pos_cids[:4]]
        with pytest.raises(DeckError, match="not satisfiable"):
            ranked_membership(
                subset_pool,
                bucket5,
                s4_sr_of=layer.deck_service.s4_sr_map(subset_pool),
            )
    finally:
        layer.close()


def test_ops01b_low_rss_panel_loader_with_dollar_volumes_and_delist(tmp_path: Path):
    """OPS-01b: `_load_delist_preserving_panel(..., return_dollar_volumes=True)`
    deduplicates keeping last, sorts dates ascending, honors `asof` & `date_bounds`,
    preserves trailing post-delist NaNs, and aligns `dollar_volume` column-for-column."""
    wh_root = tmp_path / "wh"
    dates = [f"2026-01-{d:02d}" for d in range(1, 15)]

    # Symbol ONE: active through 2026-01-14, includes unsorted duplicate on 2026-01-03
    df_one = pd.DataFrame({
        "date": ["2026-01-03"] + dates,
        "adjusted_close": [999.0] + [100.0 + i for i in range(len(dates))],
        "dollar_volume": [1.0] + [10_000_000.0 + i * 1e5 for i in range(len(dates))],
        "open": [100.0] * (len(dates) + 1),
    })
    wh.write_parquet_atomic(df_one, wh.eod_parquet_path(str(wh_root), "US", "SYMA"))

    # Symbol TWO: delists after 2026-01-09 (trailing NaNs on 01-10..01-12 under asof=2026-01-12)
    df_two = pd.DataFrame({
        "date": dates[:9],
        "adjusted_close": [50.0 + i for i in range(9)],
        "dollar_volume": [5_000_000.0 + i * 1e5 for i in range(9)],
    })
    wh.write_parquet_atomic(df_two, wh.eod_parquet_path(str(wh_root), "US", "SYMB"))

    prices, cols, delist_idx, dvs = _load_delist_preserving_panel(
        str(wh_root),
        ["SYMA.US", "SYMB.US"],
        exchange="US",
        asof="2026-01-12",
        return_dollar_volumes=True,
    )
    assert cols == ["SYMA.US", "SYMB.US"]
    assert prices.shape == (12, 2)
    assert dvs.shape == (12, 2)
    # Duplicate 2026-01-03 kept last (102.0, not 999.0)
    assert prices[2, 0] == pytest.approx(102.0)
    assert dvs[2, 0] == pytest.approx(10_200_000.0)
    # SYMA active through bar 11 -> delist_idx == 12; SYMB ends at bar 8 -> delist_idx == 9
    assert int(delist_idx[0]) == 12
    assert int(delist_idx[1]) == 9
    assert np.all(np.isnan(prices[9:, 1]))
    assert np.all(np.isnan(dvs[9:, 1]))

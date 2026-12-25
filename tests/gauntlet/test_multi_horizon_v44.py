"""v4.4 Multi-Horizon gauntlet tests (cards-decks-amendment-v4.4.md §2-§3).

Covers:
- Exact Bayesian credibility-scaled |t_net| hurdles across 5Y/10Y/15Y/25Y and
  constant posterior probability P(theta > 0 | data) across all four horizons;
- 5-block sub-window consistency anti-fluke gate (steady signal passes
  Platinum; single-year spike with high total t fails Silver/Gold);
- In-horizon CSCV PBO computation in run_s4 (and fail-closed on None);
- common_valid_window trimming leading pre-listing NaNs while still strictly
  masking post-delist trailing NaNs (F-DELIST);
- stage_result.detail_json persistence in Ledger.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sift.gauntlet import config as cfg
from sift.gauntlet import s5 as s5stats
from sift.gauntlet import stats, v42
from sift.gauntlet.runner import GauntletRunner
from sift.registry import Ledger


def test_exact_bayesian_hurdles_and_equal_posterior_certainty():
    """Verify exact closed-form hurdles t(B,Y) = B * sqrt((1 + 4/Y) / (1 + 4/25))
    and confirm posterior z_post = t / sqrt(1 + 4/Y) is identical across 5Y/10Y/15Y/25Y."""
    expected_sg = {
        "horizon_5y_top1k": 3.0 * math.sqrt(45.0 / 29.0),
        "horizon_10y_top1k": 3.0 * math.sqrt(35.0 / 29.0),
        "horizon_15y_top1k": 3.0 * math.sqrt(95.0 / 87.0),
        "horizon_25y_top1k": 3.0,
    }
    expected_plat = {k: v * (4.0 / 3.0) for k, v in expected_sg.items()}

    z_sg_ref = 3.0 / math.sqrt(1.0 + 4.0 / 25.0)
    z_pl_ref = 4.0 / math.sqrt(1.0 + 4.0 / 25.0)
    assert stats._norm_cdf(z_sg_ref) == pytest.approx(0.997327, abs=1e-4)
    assert stats._norm_cdf(z_pl_ref) == pytest.approx(0.999898, abs=1e-5)

    for sid in cfg.HORIZON_SCOPES:
        y = cfg.horizon_years(sid)
        assert y in (5, 10, 15, 25)
        assert cfg.scope_T(sid) == y * cfg.BARS_PER_YEAR
        t_sg = cfg.horizon_t_hurdle(3.0, sid)
        t_pl = cfg.horizon_t_hurdle(4.0, sid)
        assert t_sg == pytest.approx(expected_sg[sid], rel=1e-12)
        assert t_pl == pytest.approx(expected_plat[sid], rel=1e-12)
        assert cfg.tau_cal(sid) == pytest.approx(t_sg, rel=1e-12)
        # Posterior z-score at the hurdle is identical at every horizon
        assert t_sg / math.sqrt(1.0 + 4.0 / y) == pytest.approx(z_sg_ref, rel=1e-12)
        assert t_pl / math.sqrt(1.0 + 4.0 / y) == pytest.approx(z_pl_ref, rel=1e-12)


def test_subwindow_consistency_steady_vs_single_event_spike():
    rng = np.random.Generator(np.random.PCG64(123))
    # Steady 5-year positive stream -> passes both silver and platinum
    steady = rng.normal(0.0012, 0.005, 1260)
    c_steady = stats.subwindow_consistency(steady, n_blocks=5)
    assert c_steady["n_blocks"] == 5
    assert c_steady["n_positive"] >= 4
    assert c_steady["max_positive_share"] <= 0.50
    assert c_steady["silver_ok"] is True
    assert c_steady["platinum_ok"] is True

    # Single-year explosion (year 3 = +100% of signal, other 4 years ~0 or negative)
    spike = np.full(1260, -0.0001)
    spike[504:756] = 0.01
    c_spike = stats.subwindow_consistency(spike, n_blocks=5)
    assert c_spike["n_positive"] == 1
    assert c_spike["max_positive_share"] == pytest.approx(1.0)
    assert c_spike["silver_ok"] is False
    assert c_spike["platinum_ok"] is False

    # 3 positive blocks (3/5), balanced -> passes silver, fails platinum (needs 4/5)
    three_pos = np.concatenate([
        np.full(252, 0.002),
        np.full(252, -0.0005),
        np.full(252, 0.002),
        np.full(252, -0.0005),
        np.full(252, 0.002),
    ])
    c_three = stats.subwindow_consistency(three_pos, n_blocks=5)
    assert c_three["n_positive"] == 3
    assert c_three["max_positive_share"] == pytest.approx(1.0 / 3.0)
    assert c_three["silver_ok"] is True
    assert c_three["platinum_ok"] is False

    # Too few bars -> fails closed
    c_short = stats.subwindow_consistency(np.array([0.01, 0.01, 0.01]), n_blocks=5)
    assert c_short["silver_ok"] is False
    assert c_short["platinum_ok"] is False


def test_common_valid_window_trims_pre_listing_and_masks_post_delist():
    # Leg 0 listed from bar 0..999; Leg 1 IPO'd at bar 300 and delisted at bar 800
    prices = np.ones((1000, 2), dtype=float) * 100.0
    prices[:300, 1] = np.nan
    prices[800:, 1] = np.nan
    delist_idx = np.array([1000, 800], dtype=int)
    mask = s5stats.delist_mask(prices, delist_idx)

    # Old leading_valid_window stopped at bar 0 because of leading NaN
    assert s5stats.leading_valid_window(mask) == 0
    # New common_valid_window recovers [300, 800) without touching post-delist bars
    start, end = s5stats.common_valid_window(mask)
    assert (start, end) == (300, 800)
    assert mask[start:end].all()
    assert not mask[800:, 1].any()


def test_s4_passed_horizon_requires_pbo_and_consistency():
    good_detail = {
        "sr_ann": 2.0,
        "t_net": 4.2,
        "min_trl": 300.0,
        "T": 1260,
        "pbo": 0.25,
        "consistency_silver_ok": True,
    }
    assert v42.s4_passed(good_detail, "horizon_5y_top1k") is True
    # Missing or high PBO fails closed
    assert v42.s4_passed({**good_detail, "pbo": None}, "horizon_5y_top1k") is False
    assert v42.s4_passed({**good_detail, "pbo": 0.65}, "horizon_5y_top1k") is False
    # Failed sub-window consistency fails closed
    assert v42.s4_passed({**good_detail, "consistency_silver_ok": False}, "horizon_5y_top1k") is False
    # Below exact 5Y hurdle (3.737) fails even though > 3.5
    assert v42.s4_passed({**good_detail, "t_net": 3.60}, "horizon_5y_top1k") is False


def test_runner_persists_s4_detail_json_with_in_horizon_pbo(tmp_path):
    ledger = Ledger(tmp_path / "ledger.db")
    rng = np.random.Generator(np.random.PCG64(7))
    T = cfg.scope_T("horizon_5y_top1k")
    lx = np.cumsum(rng.normal(0.0, 0.01, T))
    e = rng.normal(0.0, 1.0, T)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = 0.7 * s[t - 1] + e[t] * 12.0
    px = 100.0 * np.exp(lx)
    py = px * np.exp(s / 100.0)
    prices = np.column_stack([px, py])
    xc, yc = px - px.mean(), py - py.mean()
    beta_true = float(np.dot(xc, yc) / np.dot(xc, xc))
    hl_true = -math.log(2.0) / math.log(0.7)

    trial = ledger.register(
        "pairs", "horizon_5y_top1k",
        {"pair": ["SYN_A", "SYN_B"], "formation": 60, "scope": "horizon_5y_top1k"},
        "v-test", discoverer_handle="alice",
    )
    runner = GauntletRunner(ledger, seed=7)
    runner.set_admission_epoch("horizon_5y_top1k", epoch=1, n_eff=3.0, rho_bar=0.0, m_trials=3)
    res = runner.run_gauntlet(
        trial.trial_id,
        fixture_x=px,
        fixture_y=py,
        beta_true=beta_true,
        half_life_true=hl_true,
        fixture_spread=s,
        excess_returns=stats.pairs_strategy_returns(prices)["gross"][60:],
        perm_series=np.diff(np.log(py)) - np.diff(np.log(px)),
        perm_statistic_fn=stats.mean_reversion_stat,
        prices=prices,
        scope_id="horizon_5y_top1k",
        s2_B=200,
    )
    assert res["verdict"] == "survivor"
    s4_det = ledger.stage_detail(trial.trial_id, "s4")
    assert s4_det["horizon_years"] == 5
    assert s4_det["pbo_S"] == 10
    assert s4_det["pbo"] is not None
    assert s4_det["subwindow_n_blocks"] == 5
    assert "consistency_silver_ok" in s4_det
    ledger.close()

"""TDD fixtures for soundness #2/#15 (cscv_pbo sign, real multi-config PBO at
S5, fail-closed S5 verdict) — written BEFORE the fix.

Known-answer fixtures (verified by independent enumeration, see probe):
* dominant config (best IS and OOS on every CSCV split): true PBO = 0.
* N=3 mirror-overfit: A has front-loaded block sums [1]*8 + [-0.9]*8,
  B = -A, C = +0.001/bar constant: true PBO = 0.619 over the C(16,8)=12870
  splits. With the CURRENT (<= 0) comparison the function returns 0.381
  (= 1 - PBO); the fixed (>= 0) comparison returns ~0.619.
"""

import math
from itertools import combinations

import numpy as np
import pytest

from sift.gauntlet import config as cfg
from sift.gauntlet import s5 as s5stats
from sift.gauntlet import stats

S_CSCV = 16


def _blocks(R, S=S_CSCV):
    T, N = R.shape
    b = T // S
    return R[: b * S].reshape(S, b, N).sum(axis=1)


def _reference_pbo(R, S=S_CSCV):
    """Independent brute-force PBO using Sharpe ranking, mid-rank tie handling,
    and symmetric logit log((rank + 0.5) / (N - rank - 0.5))."""
    R = np.asarray(R, float)
    T, N = R.shape
    b = T // S
    R_use = R[: b * S]
    blocks_3d = R_use.reshape(S, b, N)
    s1 = blocks_3d.sum(axis=1)
    s2 = (blocks_3d * blocks_3d).sum(axis=1)
    K = S // 2
    M = K * b

    def _sr(indices):
        sum1 = s1[list(indices)].sum(axis=0)
        mean = sum1 / M
        if M < 2:
            return mean
        sum2 = s2[list(indices)].sum(axis=0)
        var = np.maximum((sum2 - (sum1 * sum1) / M) / (M - 1.0), 0.0)
        std = np.sqrt(var)
        return np.divide(mean, std, out=mean.copy(), where=(std > 1e-12))

    idx = list(range(S))
    weights = []
    for train in combinations(idx, K):
        train_set = set(train)
        test = [i for i in idx if i not in train_set]
        winner = int(np.argmax(_sr(train)))
        oos = _sr(test)
        n_better = int(np.sum(oos > oos[winner]))
        n_tied = int(np.sum(oos == oos[winner]))
        two_rank_plus_1 = 2 * n_better + n_tied
        if two_rank_plus_1 > N:
            weights.append(1.0)
        elif two_rank_plus_1 == N:
            weights.append(0.5 if n_tied == 1 else 1.0)
        else:
            weights.append(0.0)
    return float(np.mean(weights))


def _dominant_matrix(T=256, N=3, seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))
    R = rng.normal(0.0, 0.01, (T, N))
    R[:, 0] += 0.005          # config 0 dominates IS and OOS on every split
    return R


def _mirror_overfit_matrix(S=S_CSCV, b=16):
    """A front-loaded block profile [1]*8 + [-0.9]*8, B = -A, C constant
    tiny positive. IS winner is A on half the splits, B on the other half;
    OOS the mirror leg loses -> true PBO = 0.619."""
    T = S * b
    block_sums = np.array([1.0] * 8 + [-0.9] * 8)
    A = np.zeros(T)
    for j, s in enumerate(block_sums):
        A[j * b:(j + 1) * b] = s / b
    B = -A
    C = np.full(T, 0.001)
    return np.column_stack([A, B, C])


# -- cscv_pbo: DIRECTION (known answers), not just bounds --------------------

def test_cscv_pbo_dominant_config_is_zero():
    """A config that wins IS and OOS on every split has true PBO = 0.
    The current <= 0 comparison returns 1.0 here — this test fails on the
    buggy sign and passes after the fix."""
    R = _dominant_matrix()
    pbo = stats.cscv_pbo(R, S=S_CSCV, seed=1)
    assert pbo == pytest.approx(0.0, abs=1e-12)
    assert _reference_pbo(R) == pytest.approx(0.0, abs=1e-12)


def test_cscv_pbo_mirror_overfit_known_answer():
    """N=3 mirror-overfit fixture: true PBO = 0.619 over 12870 splits.
    Current buggy comparison returns 0.381 (= 1 - PBO)."""
    R = _mirror_overfit_matrix()
    ref = _reference_pbo(R)
    assert ref == pytest.approx(0.619, abs=5e-3)     # known answer
    pbo = stats.cscv_pbo(R, S=S_CSCV, seed=1)
    assert pbo == pytest.approx(ref, abs=1e-12)       # matches brute force
    assert pbo > 0.5                                  # direction: overfit


def test_cscv_pbo_bounds_and_direction_random():
    """Upgraded from bounds-only: random configs have PBO near 0.5 (no
    config consistently wins OOS after winning IS), and the value must be
    in [0,1] and match the brute-force reference."""
    rng = np.random.Generator(np.random.PCG64(0))
    R = rng.normal(0, 0.01, (256, 8))
    pbo = stats.cscv_pbo(R, S=S_CSCV, seed=1)
    assert 0.0 <= pbo <= 1.0
    assert pbo == pytest.approx(_reference_pbo(R), abs=1e-12)
    assert pbo == pytest.approx(0.5204, abs=0.05)   # ~0.5 under the null


def test_cscv_pbo_single_config_returns_none_not_zero():
    """CSCV on ONE configuration is meaningless: the production path must
    NOT silently return 0.0 ('no overfit') for N < 2. Return None so the
    caller is forced to fail closed / handle explicitly."""
    rng = np.random.Generator(np.random.PCG64(0))
    R = rng.normal(0, 0.01, (256, 1))
    assert stats.cscv_pbo(R, S=S_CSCV, seed=1) is None
    # too few bars for S blocks is equally undefined
    R2 = rng.normal(0, 0.01, (8, 4))
    assert stats.cscv_pbo(R2, S=S_CSCV, seed=1) is None


def _tie_rich_matrix():
    """N=3 (odd N) matrix with coarse discrete levels across S=16 blocks so
    rank=1 (exact OOS median under symmetric N - rank - 0.5, lambda == 0.0)
    occurs frequently under Sharpe ranking."""
    rng = np.random.Generator(np.random.PCG64(2024))
    return np.round(rng.normal(0.0, 0.01, (S_CSCV, 3)), 4)


def test_cscv_pbo_lambda_zero_boundary_counts_as_overfit():
    """v4.5 §4.1 (ECON-07) boundary convention: untied odd-N exact OOS median
    (lambda == 0 with n_tied == 1, e.g. rank=1 for N=3) receives symmetric 0.5
    weight, while tied degenerate medians (n_tied > 1) fail closed at 1.0."""
    R = _tie_rich_matrix()
    b = 1
    blocks_3d = R[: S_CSCV * b].reshape(S_CSCV, b, 3)
    s1 = blocks_3d.sum(axis=1)
    s2 = (blocks_3d * blocks_3d).sum(axis=1)
    K = S_CSCV // 2
    M = K * b

    def _sr(indices):
        sum1 = s1[list(indices)].sum(axis=0)
        mean = sum1 / M
        sum2 = s2[list(indices)].sum(axis=0)
        var = np.maximum((sum2 - (sum1 * sum1) / M) / (M - 1.0), 0.0)
        std = np.sqrt(var)
        return np.divide(mean, std, out=mean.copy(), where=(std > 1e-12))

    idx = list(range(S_CSCV))
    lams = []
    weights = []
    for train in combinations(idx, K):
        train_set = set(train)
        test = [i for i in idx if i not in train_set]
        winner = int(np.argmax(_sr(train)))
        oos = _sr(test)
        n_better = int(np.sum(oos > oos[winner]))
        n_tied = int(np.sum(oos == oos[winner]))
        rank = n_better + 0.5 * (n_tied - 1)
        lams.append(math.log((rank + 0.5) / (3 - rank - 0.5)))
        if 2 * n_better + n_tied > 3:
            weights.append(1.0)
        elif 2 * n_better + n_tied == 3:
            weights.append(0.5 if n_tied == 1 else 1.0)
        else:
            weights.append(0.0)
    lams = np.array(lams)
    assert int(np.sum(np.isclose(lams, 0.0))) > 0
    pbo = stats.cscv_pbo(R, S=S_CSCV, seed=1)
    assert pbo == pytest.approx(float(np.mean(weights)), abs=1e-12)
    assert pbo == pytest.approx(_reference_pbo(R), abs=1e-12)
    assert float(np.mean(lams > 0.0)) < pbo < float(np.mean(lams >= 0.0))


def test_cscv_pbo_odd_n_symmetry_all_flat_and_non_finite():
    """H4: odd-N symmetric logit gives PBO=0.5 under symmetric random draws,
    all-zero flat configs tie at mid-rank median -> PBO=1.0, and non-finite fails closed."""
    S = 16
    # All-identical flat configs: every config ties at mid-rank (N-1)/2 -> lam == 0.0 -> 1.0
    for N in (3, 9):
        flat = np.zeros((S * 4, N))
        assert stats.cscv_pbo(flat, S=S) == pytest.approx(1.0, abs=1e-12)
    # Odd N=9 non-finite cell fails closed (returns None)
    R_nan = np.random.Generator(np.random.PCG64(9)).normal(0.0, 0.01, (S * 8, 9))
    R_nan[10, 4] = np.nan
    assert stats.cscv_pbo(R_nan, S=S) is None


# -- S5 verdict: fail closed on missing stats ---------------------------------

def test_s5_verdict_none_stats_fail_closed():
    """Soundness #15: a required stat that was NOT computed (None) must
    FAIL the check — 'a stage not run cannot pass'. Current code passes
    None through ((x is None) or ...)."""
    rng = np.random.Generator(np.random.PCG64(5))
    strong = rng.normal(0.002, 0.01, 4032)   # strong edge, would pass on t
    v = s5stats.s5_full_depth_verdict(strong, t_hurdle=3.0,
                                      p_perm=None, dsr=None, pbo=None)
    assert v["pass"] is False
    assert v["checks"]["p_perm"] is False
    assert v["checks"]["dsr"] is False
    assert v["checks"]["pbo"] is False
    # each individually
    v2 = s5stats.s5_full_depth_verdict(strong, t_hurdle=3.0,
                                       p_perm=0.001, dsr=None, pbo=0.1)
    assert v2["checks"]["dsr"] is False and v2["pass"] is False
    v3 = s5stats.s5_full_depth_verdict(strong, t_hurdle=3.0,
                                       p_perm=0.001, dsr=0.99, pbo=None)
    assert v3["checks"]["pbo"] is False and v3["pass"] is False


def test_s5_verdict_min_trl_none_semantics_documented():
    """min_trl_max=None means 'no MinTRL bar' (intentional opt-out at the
    pure-function level); it stays permissive and is documented. The
    required-stats fail-closed rule applies to p_perm/dsr/pbo only."""
    rng = np.random.Generator(np.random.PCG64(5))
    strong = rng.normal(0.002, 0.01, 4032)
    v = s5stats.s5_full_depth_verdict(strong, t_hurdle=3.0, min_trl_max=None,
                                      p_perm=0.001, dsr=0.99, pbo=0.1)
    assert v["checks"]["min_trl"] is True
    assert v["pass"] is True


def test_s5_verdict_genuine_edge_unaffected():
    """The fail-closed change must not affect the genuine path: all stats
    supplied and passing -> pass."""
    rng = np.random.Generator(np.random.PCG64(5))
    strong = rng.normal(0.002, 0.01, 4032)
    v = s5stats.s5_full_depth_verdict(strong, t_hurdle=3.0,
                                      p_perm=0.001, dsr=0.99, pbo=0.1)
    assert v["pass"] is True
    assert all(v["checks"].values())


# -- real multi-config PBO wiring (runner) ------------------------------------

def test_s5_variant_grid_is_preregistered_and_hashed():
    """The S5 variant grid around the registered config is pre-registered
    in config and hashed into a stable grid digest recorded in the s5
    stage detail (so the PBO input is auditable / pre-registered)."""
    grid = cfg.s5_variant_grid()
    assert len(grid) >= 3                       # genuine multi-config
    names = {"formation", "open_z", "close_z", "step"}
    for v in grid:
        assert names.issubset(v.keys())
    # the registered (default) config is the grid's center member
    center = {"formation": 60, "open_z": 2.0, "close_z": 0.5, "step": 120}
    assert center in [{k: v[k] for k in names} for v in grid]
    # deterministic + hashed
    d1 = cfg.s5_variant_grid_digest()
    d2 = cfg.s5_variant_grid_digest()
    assert d1 == d2 and len(d1) == 64


def test_run_s5_computes_real_pbo_over_variant_grid(ledger=None):
    """run_s5 must call cscv_pbo over the variant-grid returns matrix and
    record a computed pbo (not a hardcoded 0.0). Uses the F-DELIST-style
    small panel so the test is fast; the pbo recorded in the stage detail
    equals stats.cscv_pbo on the same matrix (deterministic given seed)."""
    import pathlib
    import tempfile

    from sift.registry import Ledger
    tmp = pathlib.Path(tempfile.mkdtemp())
    led = Ledger(tmp / "l.db")
    try:
        from sift.gauntlet.runner import GauntletRunner
        from tests.fixtures.planted import f_pair
        fx = f_pair(T=1024, seed=3)
        prices = fx["prices"]
        spread = np.diff(np.log(prices[:, 1])) - np.diff(np.log(prices[:, 0]))
        trial = led.register("pairs", "free_5y_top1k", {"fixture": "F-PAIR"}, "v1")
        runner = GauntletRunner(led, seed=11)
        s5 = runner.run_s5(trial.trial_id, full_prices=prices,
                           full_spread_returns=spread,
                           statistic_fn=stats.mean_reversion_stat,
                           s2_B=50, seed=11)
        pbo = s5.detail["pbo"]
        assert pbo is not None
        assert 0.0 <= pbo <= 1.0
        assert s5.detail["pbo_n_configs"] == len(cfg.s5_variant_grid())
        assert s5.detail["pbo_grid_digest"] == cfg.s5_variant_grid_digest()
        # determinism: same seed -> same pbo
        s5b = runner.run_s5(trial.trial_id, full_prices=prices,
                            full_spread_returns=spread,
                            statistic_fn=stats.mean_reversion_stat,
                            s2_B=50, seed=11)
        assert s5b.detail["pbo"] == pbo
        # and the checks dict carries the pbo check result (fail-closed wired)
        assert "pbo" in s5.detail["checks"]
    finally:
        led.close()

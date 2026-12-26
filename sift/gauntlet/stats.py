"""Pure statistical functions for the SIFT gauntlet stages S0-S4.

Design source: FL branch docs/sift-gauntlet-s5-design,
research/design/2026-11-15-sift-gauntlet-s5-design.md §2 (per-stage spec),
§3 (scope-matched calibration), §5 (planted fixtures); SIFT v3 scope doc §8.1.

Conventions
-----------
* All functions are pure: numpy arrays in, plain floats/dicts out. No I/O,
  no ledger access, no randomness except where a seed is passed explicitly
  (PCG64 via ``numpy.random.Generator(np.random.PCG64(seed))``).
* Returns are per-bar unless noted; annualization uses ``bars_per_year``
  (default 252 daily bars).
* Serial correlation (#12): ``t_stat_sharpe`` / ``psr`` / the sqrt(252)
  annualization assume IID returns. Under POSITIVE autocorrelation the iid
  t is ANTICONSERVATIVE (std of t ~ sqrt((1+phi)/(1-phi)) > 1); under
  mean-reversion (negative autocorrelation) it is conservative. The
  mean-reversion pairs path keeps the iid variants (conservative direction);
  positive-autocorrelation exposures (e.g. deck baskets, pull/37) must use
  ``t_stat_sharpe_hac`` / the ``t_eff`` option of ``psr``/``dsr`` — every
  switch is explicit, never silent.
* Pre-registered constants live in ``sift/gauntlet/config.py`` and are hashed
  into each trial's config_hash by the runner.

Hard rules honored here (v3 §12): nothing in this module touches market data
ingestion or the network; the ledger supplies scope-stratified denominators;
public-facing output of stages is survival facts only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sift.gauntlet import config as cfg

EULER_GAMMA = 0.5772156649015328606065120900824024310421  # Euler–Mascheroni


# --------------------------------------------------------------------------
# Normal distribution helpers (no scipy dependency)
# --------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)


# --------------------------------------------------------------------------
# S0 — harness calibration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationResult:
    beta_hat: float
    beta_true: float
    half_life_hat: float
    half_life_true: float
    beta_ok: bool
    half_life_ok: bool
    passed: bool


def estimate_ar1(series: np.ndarray) -> tuple[float, float]:
    """OLS AR(1) on a demeaned series: s_t = c + phi s_{t-1} + e_t.
    Returns (phi, half_life) with half_life = -ln2 / ln(phi) for 0 < phi < 1.
    A degenerate (constant) series returns (0.0, inf) — no mean reversion."""
    s = np.asarray(series, dtype=float)
    s_lag, s_next = s[:-1], s[1:]
    s_lag_c = s_lag - s_lag.mean()
    denom = float(np.dot(s_lag_c, s_lag_c))
    if denom <= 0:
        return 0.0, math.inf
    phi = float(np.dot(s_lag_c, s_next - s_next.mean()) / denom)
    half_life = -math.log(2.0) / math.log(phi) if 0.0 < phi < 1.0 else math.inf
    return phi, half_life


def ols_hedge_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """OLS hedge ratio beta in y = alpha + beta x + e (levels)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom <= 0:
        raise ValueError("degenerate x")
    return float(np.dot(xc, y - y.mean()) / denom)


def calibrate_ar1_fixture(
    x: np.ndarray,
    y: np.ndarray,
    beta_true: float,
    half_life_true: float,
    beta_tol: float = 0.05,
    hl_rel_tol: float = 0.20,
    spread: np.ndarray | None = None,
) -> CalibrationResult:
    """S0 golden fixture: an AR(1) cointegrated pair must reproduce the known
    hedge ratio and half-life within pre-registered tolerances
    (|beta_hat - beta*| <= 0.05, half-life within +/-20%).

    Both are estimated on the *true-beta* hedge convention of the fixture
    check: beta* is the planted cointegrating coefficient, so the spread is
    y - beta* x (levels) and its AR(1) half-life is the assertion; beta_hat
    is the OLS hedge on levels and must recover beta*.

    `spread` (optional) is the planted spread series itself (used by
    log-space fixtures where the level hedge is not exactly beta*); when
    given, the half-life assertion runs on it directly.

    REAL-DATA ROLE (finding #14, doc-only — no behavior change): on real
    data the caller (first_run) sets beta_true = the pair's OLS hedge on
    levels and half_life_true = the measured half-life, so the beta
    assertion is TAUTOLOGICAL (beta_hat - beta_true = 0.0 exactly) and the
    genuine gate is the finite-half-life (mean-reversion) check: an
    explosive spread (phi_hat > 1 -> half-life = inf) FAILS S0. The planted
    AR(1) fixture (F-PAIR) remains the real calibration of both assertions."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    beta_hat = ols_hedge_ratio(x, y)
    sp = np.asarray(spread, float) if spread is not None else y - beta_true * x
    _, hl_hat = estimate_ar1(sp)
    beta_ok = abs(beta_hat - beta_true) <= beta_tol
    hl_ok = math.isfinite(hl_hat) and abs(hl_hat - half_life_true) <= hl_rel_tol * half_life_true
    return CalibrationResult(
        beta_hat=beta_hat, beta_true=beta_true,
        half_life_hat=hl_hat, half_life_true=half_life_true,
        beta_ok=beta_ok, half_life_ok=hl_ok, passed=beta_ok and hl_ok,
    )


def mean_reversion_stat(series: np.ndarray) -> float:
    """The candidate's S2 predictive statistic on a spread-return series:
    -corr(spread level at t, spread return at t+1). Positive under mean
    reversion (high spread predicts a down next bar). This is the statistic
    block-permuted in S2; block permutation preserves within-block dependence
    so the null stays valid under AR(1) serial correlation."""
    s = np.asarray(series, float)
    level = np.cumsum(s)
    if s.size < 3 or s.std(ddof=1) == 0:
        return 0.0
    return -float(np.corrcoef(level[:-1], s[1:])[0, 1])


# --------------------------------------------------------------------------
# S1 — discovery screen: t-stat of mean excess return (cohort - control)
# --------------------------------------------------------------------------

def t_stat_mean(x: np.ndarray) -> float:
    """t-statistic of the mean of x against zero (two-sided)."""
    x = np.asarray(x, float)
    n = x.size
    if n < 2:
        return 0.0
    sd = x.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(x.mean() / (sd / math.sqrt(n)))


def discovery_screen(excess_returns: np.ndarray, threshold: float = 2.0) -> dict:
    """S1: |t| >= threshold proceeds (pre-registered screen, discovery only)."""
    t = t_stat_mean(excess_returns)
    return {"t": t, "threshold": threshold, "pass": abs(t) >= threshold}


# --------------------------------------------------------------------------
# S2 — block-permutation null
# --------------------------------------------------------------------------

def block_length(T: int, min_block: int = 5) -> int:
    """Block day-shuffle length b = ceil(T^(1/3)), floored at min_block.
    T=1260 -> 11; T=4032 -> 16 (design doc §2 S2)."""
    b = math.ceil(T ** (1.0 / 3.0))
    return max(min_block, b)


def _block_permute(series: np.ndarray, b: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle contiguous blocks of length b (last block may be short)."""
    T = series.shape[0]
    n_blocks = math.ceil(T / b)
    starts = np.arange(n_blocks) * b
    perm = rng.permutation(n_blocks)
    out = np.empty_like(series)
    pos = 0
    for p in perm:
        seg = series[starts[p]: starts[p] + b]
        out[pos: pos + len(seg)] = seg
        pos += len(seg)
    return out


def permutation_pvalue(
    observed: float,
    replicates: np.ndarray,
    B: int | None = None,
) -> float:
    """p = (1 + #{T_b >= T_obs}) / (B + 1) — granularity 1/(B+1)."""
    reps = np.asarray(replicates, float)
    n = reps.size if B is None else B
    extreme = int(np.sum(reps >= observed))
    return (1.0 + extreme) / (n + 1.0)


def block_permutation_null(
    series: np.ndarray,
    statistic_fn,
    B: int = 1000,
    seed: int = 0,
    block_len: int | None = None,
) -> dict:
    """S2: B block-permuted replicates of `statistic_fn` (PCG64-seeded).

    The null is exchangeability of time blocks (no event-conditional
    predictability); plain day-shuffle is anticonservative under serial
    correlation, so we shuffle blocks of length b = ceil(T^(1/3)) (min 5).
    Returns observed stat, p_perm = (1+#extreme)/(B+1), seed, B, block length.
    """
    series = np.asarray(series, float)
    T = series.shape[0]
    b = block_len if block_len is not None else block_length(T)
    rng = np.random.Generator(np.random.PCG64(seed))
    obs = float(statistic_fn(series))
    reps = np.empty(B)
    for i in range(B):
        reps[i] = float(statistic_fn(_block_permute(series, b, rng)))
    p = permutation_pvalue(obs, reps, B)
    return {"observed": obs, "p_perm": p, "B": B, "seed": seed,
            "block_len": b, "replicates": reps}


# --------------------------------------------------------------------------
# S3 — DSR (primary) + BH-FDR, scope-stratified denominators
# --------------------------------------------------------------------------

def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """E[max_N] under the null (Bailey & Lopez de Prado 2014):
    SR* = sqrt(V) * [ (1-gamma) Phi^{-1}(1 - 1/N) + gamma Phi^{-1}(1 - 1/(N e)) ].
    Per-bar units. N = number of INDEPENDENT trials in the same scope stratum
    (DSR Appendix A.3; sift #59 — pass the A.3 implied-independent N, e.g.
    stats.implied_independent_n(M, rho_bar), NOT the raw registration count,
    which overstates E[max SR] when trials are correlated); V = empirical
    variance of the stratum's Sharpe estimates (PER-BAR — soundness #1:
    callers must pass V in the same units as sr_hat)."""
    if n_trials < 1:
        raise ValueError("N must be >= 1")
    g = EULER_GAMMA
    n_eff = max(n_trials, 2)  # Phi^{-1}(1-1/N) needs N >= 2 numerically
    return math.sqrt(var_sharpe) * (
        (1 - g) * _norm_ppf(1 - 1.0 / n_eff)
        + g * _norm_ppf(1 - 1.0 / (n_eff * math.e))
    )


def implied_independent_n(n_trials: int, avg_correlation: float) -> float:
    """DSR Appendix A.3 (Bailey & Lopez de Prado 2014): implied number of
    INDEPENDENT trials from M dependent ones with average inter-trial
    correlation rho_bar:

        N_hat = rho_bar + (1 - rho_bar) * M

    (paper Exhibit 4; e.g. M=100 at rho_bar=0.5 -> N_hat = 50.5). N_hat = M
    at rho_bar = 0 (all independent) and -> 1 as rho_bar -> 1 (all identical).
    The DSR reference (references/quant-formulas.md §4) stipulates N = number
    of INDEPENDENT trials; feeding the raw registration count M overstates
    E[max SR] and deflates DSR (sift issue #59).

    `avg_correlation` is clipped to [0, 1): negative average correlation is
    treated as 0 (the A.3 estimator is defined for positively correlated
    trials; a negative rho_bar would inflate N_hat above M, which the DSR
    theory does not support — fail toward the conservative raw count).
    Returns a float in [1, M]; callers floor at 1 (and expected_max_sharpe
    floors at 2 internally for the normal-quantile numerics).
    """
    m = int(n_trials)
    if m < 1:
        raise ValueError("M must be >= 1")
    rho = min(max(float(avg_correlation), 0.0), 1.0 - 1e-12)
    return rho + (1.0 - rho) * m


def mean_inter_trial_correlation(corr: np.ndarray) -> float:
    """Average OFF-DIAGONAL Pearson correlation of a trial x trial (or
    asset x asset) correlation matrix — the rho_bar input to
    ``implied_independent_n`` (A.3). The diagonal (self-correlation = 1) is
    excluded; NaN entries are dropped (incomplete windows).

    For a PAIRS stratum over an N-name panel the trials are pairs (i, j);
    the A.3 correlation between two pair-trials is approximated by the
    correlation of the SHARED ASSET legs, so callers pass either the
    trial-trial correlation matrix directly or (preferred, available
    server-side without trial returns) the panel asset-correlation matrix
    and use ``effective_independent_pairs`` below.
    """
    c = np.asarray(corr, float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] < 2:
        return 0.0
    off = c[~np.eye(c.shape[0], dtype=bool)]
    off = off[np.isfinite(off)]
    if off.size == 0:
        return 0.0
    return float(np.mean(off))


def effective_independent_pairs(corr: np.ndarray) -> dict:
    """Asset-cluster counting of effective independent PAIRS in a stratum
    whose trials are the C(N, 2) pairs of an N-asset panel (the pairs
    family): two pair-trials are (approximately) independent iff they share
    no asset. With k = number of panel assets whose return-correlation
    eigenvalues exceed 1 (the 'effective number of independent assets' —
    eigenvalues > 1 are the Marchenko-Pastur noise-edge survivors), the
    independent pairs are the C(k, 2) pairs within the k surviving factors.

    Returns {"n_assets": N, "n_eff_assets": k, "n_pairs_raw": C(N,2),
    "n_eff_pairs": C(k,2), "top_eigenvalue_share": lambda_1 / trace,
    "n_eigen_gt_1": k}. Falls back to n_eff_pairs = n_pairs_raw when the
    spectrum is full-rank (k = N)."""
    c = np.asarray(corr, float)
    n = c.shape[0]
    raw = n * (n - 1) // 2
    if n < 2 or not np.all(np.isfinite(c)):
        return {"n_assets": n, "n_eff_assets": n, "n_pairs_raw": raw,
                "n_eff_pairs": raw, "top_eigenvalue_share": None,
                "n_eigen_gt_1": n}
    eig = np.linalg.eigvalsh(c)
    k = int(np.sum(eig > 1.0))
    k = max(k, 2)  # at least the market factor + one residual
    share = float(eig[-1] / np.sum(eig)) if np.sum(eig) > 0 else None
    return {"n_assets": n, "n_eff_assets": k, "n_pairs_raw": raw,
            "n_eff_pairs": k * (k - 1) // 2,
            "top_eigenvalue_share": share, "n_eigen_gt_1": int(np.sum(eig > 1.0))}


def assert_sr_units_consistent(sr_star: float, sr_hat: float,
                               bars_per_year: int = 252,
                               max_per_bar_sr_star: float = 1.0) -> None:
    """Mint-time runtime guard (soundness #1): assert sr_star and sr_hat
    share units. sr_hat is per-bar at every call site (runner divides
    sr_ann by sqrt(BARS_PER_YEAR) before dsr), so sr_star must also be
    per-bar: an annualized sr_star (~sqrt(252)x too big, e.g. 2.44 vs 0.15)
    would silently collapse DSR to 0. A per-bar Sharpe benchmark above
    ``max_per_bar_sr_star`` (default 1.0 per bar = annSR ~15.9) is not a
    plausible per-bar value and indicates a units mismatch — raise."""
    if not (math.isfinite(sr_star) and math.isfinite(sr_hat)):
        raise AssertionError(
            f"non-finite sr_star/sr_hat: sr_star={sr_star}, sr_hat={sr_hat}")
    if sr_star < 0:
        raise AssertionError(f"negative sr_star={sr_star}")
    if sr_star > max_per_bar_sr_star:
        raise AssertionError(
            f"unit mismatch: sr_star={sr_star:.4f} exceeds the per-bar sanity "
            f"bound {max_per_bar_sr_star} while sr_hat={sr_hat:.4f} is "
            f"per-bar (annualized sr_star would be ~{sr_star / math.sqrt(bars_per_year):.4f} "
            f"per bar) — stratum V and sr_hat must share units (#1)")



def psr(sr_hat: float, sr_star: float, T: int, skew: float, kurt: float,
        t_eff: float | None = None) -> float:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012):
    PSR = Phi( (sr_hat - sr_star) * sqrt(T-1) / sqrt(1 - skew*sr_hat + (kurt-1)*sr_hat^2/4) ).
    kurt is the (non-excess, RAW) kurtosis; the term (kurt - 1) * sr^2 / 4
    uses the raw 4th standardized moment as in the paper.

    ``t_eff`` (effective sample size, e.g. from ``effective_sample_size``)
    replaces T under the sqrt: sqrt(t_eff - 1). Use it for series with
    POSITIVE serial correlation, where the iid sqrt(T-1) is
    anticonservative (#12). Default None keeps the iid sqrt(T-1)."""
    if T < 2:
        raise ValueError("T must be >= 2")
    n_eff = T if t_eff is None else float(t_eff)
    if n_eff < 2:
        raise ValueError("t_eff must be >= 2")
    denom = math.sqrt(1.0 - skew * sr_hat + (kurt - 1.0) * sr_hat ** 2 / 4.0)
    if denom <= 0:
        return 0.0 if sr_hat < sr_star else 1.0
    return _norm_cdf((sr_hat - sr_star) * math.sqrt(n_eff - 1) / denom)


def dsr(
    sr_hat: float,
    T: int,
    n_stratum: int,
    v_stratum: float,
    skew: float = 0.0,
    kurt: float = 3.0,
    var_floor: float | None = None,
    t_eff: float | None = None,
    n_eff: float | None = None,
) -> dict:
    """Deflated Sharpe Ratio at the candidate's registered scope.

    The deflation benchmark uses the scope-stratified denominator:
    N = n_stratum, V = max(v_stratum, var_floor). UNITS (#1): sr_hat is
    PER-BAR at every call site and V must be per-bar SR^2 as well — the
    ledger's update_var_stat converts the stored ANNUALIZED s4 statistics
    to per-bar before the variance, exactly like the deck path
    (decks/service.py::_deck_stratum_variance). A mint-time guard
    (assert_sr_units_consistent) is applied to sr_star before returning.

    ``n_eff`` (sift #59, DSR Appendix A.3): the number of INDEPENDENT trials
    feeding ``expected_max_sharpe``. The DSR reference stipulates N =
    independent trials, not configurations; when the stratum's trials are
    correlated (pairs over a shared asset panel, overlapping windows) the
    raw count n_stratum OVERSTATES E[max SR] and deflates DSR. Pass the
    A.3 implied-independent N here (stats.implied_independent_n); the RAW
    n_stratum stays in the returned dict for audit. Default None keeps the
    raw count (legacy behavior; run_s3/run_s5 always pass n_eff).

    var_floor (#16): default is the normal-theory variance of a Sharpe
    estimate, (1 + sr_hat^2/2)/T — the PSR denominator convention — NOT
    the plain 1/T (probe: sr_hat=0.1, T=252 -> 0.003988 vs 0.003968).
    Pass var_floor explicitly to override (backwards compat).
    ``t_eff`` is the optional effective sample size forwarded to ``psr``
    (serial-correlation option, #12); None keeps the iid sqrt(T-1).
    Returns the DSR, the benchmark SR*, and the inputs used (all recorded
    in the ledger).
    """
    v = v_stratum
    floor = ((1.0 + sr_hat ** 2 / 2.0) / T) if var_floor is None else var_floor
    if v < floor:
        v = floor
    n_used = max(float(n_eff), 1.0) if n_eff is not None else float(n_stratum)
    sr_star = expected_max_sharpe(n_used, v)
    # mint-time units guard (#1): sr_hat is per-bar, so sr_star must be too
    assert_sr_units_consistent(sr_star, sr_hat)
    d = psr(sr_hat, sr_star, T, skew, kurt, t_eff=t_eff)
    return {"dsr": d, "sr_star": sr_star, "sr_hat": sr_hat, "T": T,
            "n_stratum": n_stratum, "n_eff": n_used, "v_stratum": v,
            "skew": skew, "kurt": kurt, "t_eff": t_eff}


def bh_fdr(p_values: np.ndarray, q: float = 0.10) -> dict:
    """Benjamini-Hochberg within one (family x scope) stratum.
    Reject H0(i) for the largest k with p_(k) <= (k/m) q. Returns per-trial
    q-values and the rejection set (indices)."""
    p = np.asarray(p_values, float)
    m = p.size
    if m == 0:
        return {"q_values": np.array([]), "rejected": np.array([], dtype=int), "m": 0}
    order = np.argsort(p)
    ranked = p[order]
    thresholds = (np.arange(1, m + 1) / m) * q
    below = ranked <= thresholds
    k = int(np.max(np.nonzero(below)[0])) + 1 if below.any() else 0
    rejected_sorted = order[:k]
    # BH q-value per hypothesis: q_i = min_{j >= rank(i)} m/j * p_(j)
    qvals_sorted = np.minimum.accumulate((m / np.arange(m, 0, -1)) * ranked[::-1])[::-1]
    q_values = np.empty(m)
    q_values[order] = np.minimum(qvals_sorted, 1.0)
    return {"q_values": q_values, "rejected": np.sort(rejected_sorted), "m": m}


def min_trl(sr: float, skew: float, kurt: float, alpha: float = 0.05) -> float:
    """Minimum Track Record Length (Bailey & Lopez de Prado 2012):
    MinTRL = 1 + (1 - g3*SR + (g4-1)*SR^2/4) * (Phi^{-1}(1-alpha) / SR)^2."""
    if sr <= 0:
        return math.inf
    z = _norm_ppf(1 - alpha)
    return 1.0 + (1 - skew * sr + (kurt - 1.0) * sr ** 2 / 4.0) * (z / sr) ** 2


def skew_kurt(returns: np.ndarray) -> tuple[float, float]:
    """Bias-corrected sample skewness (G1, adjusted Fisher-Pearson) and RAW
    (non-excess) kurtosis (G2 = excess + 3) of a return series.

    Convention (#13): the plain standardized-moment estimators
    mean(z^3)/mean(z^4) are downward-biased (MC on N(0,1): mean raw kurt
    2.80 at n=60, 2.95 at n=252 vs true 3.0), which feeds PSR/DSR/MinTRL
    slightly anticonservative for positive SR at short windows. We return
    the standard bias-corrected forms:
        G1 = sqrt(n(n-1))/(n-2) * g1,   g1 = m3 / m2^1.5
        G2 = (n-1)/((n-2)(n-3)) * ((n+1) g2 - 3(n-1)) + 3,  g2 = m4 / m2^2
    G2 is RAW kurtosis (excess + 3): PSR expects the raw 4th standardized
    moment in its (kurt - 1) * sr^2 / 4 term — do NOT pass excess kurtosis.
    Degenerate guards unchanged: n < 4 or zero variance -> (0.0, 3.0)."""
    r = np.asarray(returns, float)
    n = r.size
    if n < 4:
        return 0.0, 3.0
    m = r.mean()
    d = r - m
    m2 = float(np.dot(d, d)) / n
    if m2 <= 0:
        return 0.0, 3.0
    m3 = float(np.mean(d ** 3))
    m4 = float(np.mean(d ** 4))
    g1 = m3 / m2 ** 1.5
    g2 = m4 / m2 ** 2
    skew = math.sqrt(n * (n - 1.0)) / (n - 2.0) * g1
    kurt = ((n - 1.0) / ((n - 2.0) * (n - 3.0))
            * ((n + 1.0) * g2 - 3.0 * (n - 1.0)) + 3.0)
    return float(skew), float(kurt)


def sharpe_ratio(returns: np.ndarray, bars_per_year: int = 252) -> float:
    """Annualized Sharpe from per-bar returns (rf = 0, per the design doc's
    per-bar SR convention; risk-free is folded into the cost model)."""
    r = np.asarray(returns, float)
    sd = float(r.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(r.mean() / sd * math.sqrt(bars_per_year))


def t_stat_sharpe(returns: np.ndarray) -> float:
    """t-stat of the mean return: t = SR_per_bar * sqrt(T). ASSUMES IID
    returns (#12): under positive autocorrelation this is anticonservative
    (std of t ~ sqrt((1+phi)/(1-phi))); under mean reversion it is
    conservative. The pairs gauntlet path keeps this iid variant (the pairs
    family is mean-reversion, the conservative direction); positive-
    autocorrelation exposures must use ``t_stat_sharpe_hac`` explicitly."""
    r = np.asarray(returns, float)
    n = r.size
    if n < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(r.mean() / (sd / math.sqrt(n)))


# --------------------------------------------------------------------------
# Serial-correlation-aware (HAC) variants — soundness finding #12.
# Lag rule: Andrews (1991) automatic lag L = floor(4 * (T/100)^(2/9)),
# floored at 1 and capped at T-1. Bartlett kernel weights 1 - k/(L+1).
# --------------------------------------------------------------------------

def nw_lag(T: int) -> int:
    """Newey-West automatic lag floor(4*(T/100)^(2/9)) (Andrews 1991),
    floored at 1 (T=252 -> 4, T=1260 -> 6)."""
    if T < 2:
        return 1
    return max(1, min(int(math.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))), T - 1))


def _hac_long_run_var(r: np.ndarray, lag: int) -> tuple[float, float]:
    """Bartlett-kernel long-run variance S and gamma_0 of a demeaned series.
    S = g0 + 2 * sum_{k=1..L} (1 - k/(L+1)) g_k, with g_k = mean(d_t d_{t-k})."""
    T = r.size
    d = r - r.mean()
    g0 = float(np.dot(d, d)) / T
    S = g0
    for k in range(1, lag + 1):
        gk = float(np.dot(d[:-k], d[k:])) / T
        S += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    return g0, S


def t_stat_sharpe_hac(returns: np.ndarray, lag: int | None = None) -> dict:
    """Newey-West/HAC t-stat of the mean return (Bartlett kernel):
    t = mean(r) / sqrt(S / T), S = long-run variance with automatic lag
    ``nw_lag(T)`` unless `lag` is given. Valid under AR(1) serial
    correlation; under positive autocorrelation it removes the iid t's
    anticonservatism (MC, T=252, phi=+0.5: iid t dispersion ~1.73 vs HAC
    ~1). Returns the t, the lag used, gamma_0, the long-run variance, and
    the effective sample size T_eff = T * g0 / S."""
    r = np.asarray(returns, float)
    T = r.size
    if T < 2:
        return {"t": 0.0, "lag": 0, "gamma0": 0.0, "long_run_var": 0.0,
                "t_eff": 0.0}
    L = nw_lag(T) if lag is None else max(1, min(int(lag), T - 1))
    g0, S = _hac_long_run_var(r, L)
    if S <= 0:
        return {"t": 0.0, "lag": L, "gamma0": g0, "long_run_var": S,
                "t_eff": 0.0}
    t = float(r.mean() / math.sqrt(S / T))
    t_eff = float(T * g0 / S)
    return {"t": t, "lag": L, "gamma0": g0, "long_run_var": S, "t_eff": t_eff}


def effective_sample_size(returns: np.ndarray, lag: int | None = None) -> float:
    """Effective sample size T_eff = T * gamma_0 / S (HAC). T_eff < T under
    positive autocorrelation, T_eff > T under mean reversion. Feed T_eff to
    ``psr``/``dsr`` via their ``t_eff`` argument for positive-autocorrelation
    series (#12). Degenerate series (T < 2 or S <= 0) -> 0.0."""
    out = t_stat_sharpe_hac(returns, lag=lag)
    return out["t_eff"]


def sharpe_t_nonnormal_hac(returns: np.ndarray, lag: int | None = None) -> dict:
    """Non-normal (Lo 2002 / Mertens) + one-sided HAC Sharpe t-statistic.

    Guards against fat-tailed / positively-autocorrelated flukes while
    never inflating |t| above IID under negative autocorrelation:
      nn_var_factor  = max(1.0, 1 - skew*sr_bar + (kurt - 1)*sr_bar^2/4)
      hac_var_factor = max(1.0, S / gamma0)
      t_robust       = t_iid / sqrt(nn_var_factor * hac_var_factor)
    """
    r = np.asarray(returns, float)
    T = r.size
    if r.ndim != 1 or T < 2 or not np.all(np.isfinite(r)):
        return {
            "t_robust": 0.0, "t_iid": 0.0, "t_hac": 0.0, "lag": 0,
            "nn_var_factor": 1.0, "hac_var_factor": 1.0,
            "total_var_factor": 1.0, "t_eff_hac": 0.0, "t_eff": 0.0,
        }
    sd = float(r.std(ddof=1))
    if sd <= 0.0:
        return {
            "t_robust": 0.0, "t_iid": 0.0, "t_hac": 0.0, "lag": 0,
            "nn_var_factor": 1.0, "hac_var_factor": 1.0,
            "total_var_factor": 1.0, "t_eff_hac": 0.0, "t_eff": 0.0,
        }
    sr_bar = float(r.mean()) / sd
    t_iid = sr_bar * math.sqrt(T)
    L = nw_lag(T) if lag is None else max(1, min(int(lag), T - 1))
    g0, S = _hac_long_run_var(r, L)
    if g0 <= 0.0 or S <= 0.0:
        return {
            "t_robust": 0.0, "t_iid": float(t_iid), "t_hac": 0.0, "lag": L,
            "nn_var_factor": 1.0, "hac_var_factor": math.inf,
            "total_var_factor": math.inf, "t_eff_hac": 0.0, "t_eff": 0.0,
        }
    t_hac = float(r.mean() / math.sqrt(S / T))
    hac_var_factor = max(1.0, float(S / g0))
    t_eff_hac = min(float(T * g0 / S), float(T))
    skew, kurt = skew_kurt(r)
    nn_var_factor = max(
        1.0,
        1.0 - skew * sr_bar + (kurt - 1.0) * (sr_bar ** 2) / 4.0,
    )
    total_var_factor = float(nn_var_factor * hac_var_factor)
    t_robust = float(t_iid / math.sqrt(total_var_factor))
    t_eff = float(T) / total_var_factor
    return {
        "t_robust": t_robust,
        "t_iid": float(t_iid),
        "t_hac": t_hac,
        "lag": L,
        "nn_var_factor": float(nn_var_factor),
        "hac_var_factor": float(hac_var_factor),
        "total_var_factor": total_var_factor,
        "t_eff_hac": float(t_eff_hac),
        "t_eff": float(t_eff),
    }


# --------------------------------------------------------------------------
# S4 — cost-aware walk-forward backtest
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    """S4 cost model (soundness #9 — two legs, live slippage, fill-bar timing).

    A pairs trade trades BOTH legs: y (the position leg) and beta*x (the hedge
    leg). Per-leg half-spreads: ``half_spread_bps_y`` / ``half_spread_bps_x``;
    when None they fall back to the single ``half_spread_bps`` (the flagged
    100 bps placeholder, kept as the conservative FALLBACK when a name has no
    usable data-driven estimate — see ``estimate_half_spread_bps_roll``).

    Slippage fields are LIVE (they were dead on main 8c1a1b0 — probe: setting
    them changed net by exactly 0): the participation proxy is
    ``p_t = |dpos_t| * risk_capital_per_trade * (1 + |hedge_t|) / adv_proxy``
    — server-side there is NO ADV feed, so ``adv_proxy`` is a pre-registered
    documented proxy (default 1.0: one unit of position = risk_capital_per_trade
    of capital against a unit-ADV reference), NOT measured volume. Above
    ``slippage_participation_threshold`` the fill pays
    ``slippage_bps_per_pct`` bps per pct of participation, with participation
    capped at ``max_participation``. The per-leg half-spread is a FLOOR:
    total per-unit rate = (hs_y + |h|*hs_x) + slippage, never the sum of
    spread and impact being skipped.
    """
    half_spread_bps: float = 100.0            # conservative fallback placeholder (FL open item #6)
    half_spread_bps_x: float | None = None    # per-leg (hedge leg) half-spread, bps
    half_spread_bps_y: float | None = None    # per-leg (position leg) half-spread, bps
    slippage_participation_threshold: float = 0.05
    slippage_bps_per_pct: float = 5.0
    max_participation: float = 0.10
    risk_capital_per_trade: float = 0.01
    max_open_positions: int = 20
    adv_proxy: float = 1.0                    # documented proxy, see docstring

    @classmethod
    def from_config(cls) -> "CostModel":
        c = cfg.COSTS
        return cls(
            half_spread_bps=float(c["half_spread_bps"]),
            slippage_participation_threshold=float(c["slippage_participation_threshold"]),
            slippage_bps_per_pct=float(c["slippage_bps_per_pct"]),
            max_participation=float(c["max_participation"]),
            risk_capital_per_trade=float(c["risk_capital_per_trade"]),
            max_open_positions=int(c["max_open_positions"]),
            adv_proxy=float(c.get("adv_proxy", 1.0)),
        )


def _as_rate_array(v, T: int, fallback: float) -> np.ndarray:
    """Broadcast a scalar-or-array per-leg half-spread (bps) to a per-bar array,
    falling back elementwise where entries are None/NaN."""
    if v is None:
        return np.full(T, float(fallback))
    a = np.asarray(v, float)
    if a.ndim == 0:
        return np.full(T, float(a))
    a = a.copy()
    bad = ~np.isfinite(a)
    if bad.any():
        a[bad] = float(fallback)
    return a


def apply_costs(strat_returns: np.ndarray, positions: np.ndarray,
                cost_model: CostModel, hedge: np.ndarray | None = None,
                half_spread_bps_x: float | np.ndarray | None = None,
                half_spread_bps_y: float | np.ndarray | None = None) -> np.ndarray:
    """Net-of-cost strategy returns (soundness #9).

    FILL-BAR TIMING: a position change decided at close t first earns on bar
    t+1 (``strat[1:] = pos[:-1] * rs[1:]`` — next-bar entry, no same-bar fill),
    so its cost is charged at the FILL bar t+1, not at the decision bar t.
    A change at the last bar (fill beyond the sample) is charged on the last
    bar so costs are never dropped.

    TWO LEGS (hedge given): the pairs trade trades y AND hedge*x, so per unit
    of position change the cost rate is
    ``(hs_y[t] + |hedge[t]| * hs_x[t]) / 1e4`` with the LAGGED hedge in force
    at the decision bar (no look-ahead) and per-leg half-spreads (scalar or
    per-bar array; default the model's, falling back to the ``half_spread_bps``
    placeholder). Without ``hedge`` the legacy single-leg rate
    ``half_spread_bps / 1e4`` applies (kept for non-pairs callers).

    SLIPPAGE (live): participation proxy
    ``p = |dpos| * risk_capital_per_trade * (1 + |h|) / adv_proxy`` (documented
    proxy — no ADV feed server-side); when p exceeds
    ``slippage_participation_threshold`` an extra ``slippage_bps_per_pct`` bps
    per pct of (capped) participation is added to the rate. Costs only ever
    increase vs the old one-leg decision-bar model.
    """
    strat = np.asarray(strat_returns, float).copy()
    pos = np.asarray(positions, float)
    T = strat.size
    dpos = np.abs(np.diff(np.concatenate([[0.0], pos])))
    if hedge is None:
        h = np.zeros(T)
        two_leg = False
    else:
        h = np.nan_to_num(np.asarray(hedge, float))
        two_leg = True
    hs_x = _as_rate_array(half_spread_bps_x, T,
                          cost_model.half_spread_bps_x
                          if cost_model.half_spread_bps_x is not None
                          else cost_model.half_spread_bps)
    hs_y = _as_rate_array(half_spread_bps_y, T,
                          cost_model.half_spread_bps_y
                          if cost_model.half_spread_bps_y is not None
                          else cost_model.half_spread_bps)
    cost = np.zeros(T)
    for t in range(T):
        if dpos[t] <= 0:
            continue
        fill = min(t + 1, T - 1)               # fill bar (next-bar entry)
        if two_leg:
            rate = hs_y[t] + abs(h[t]) * hs_x[t]
        else:
            rate = cost_model.half_spread_bps
        # participation-based slippage (live fields)
        p = dpos[t] * cost_model.risk_capital_per_trade * (1.0 + abs(h[t])) \
            / max(cost_model.adv_proxy, 1e-12)
        if p > cost_model.slippage_participation_threshold:
            p_capped = min(p, cost_model.max_participation)
            rate += cost_model.slippage_bps_per_pct * 100.0 * p_capped
        cost[fill] += dpos[t] * rate / 1e4
    strat -= cost
    return strat


def estimate_half_spread_bps_roll(prices: np.ndarray,
                                  floor_bps: float = None,
                                  conservative_bps: float = None) -> dict:
    """Data-driven per-name one-way half-spread in bps — Roll (1984):
    ``sqrt(-cov(dp_t, dp_{t-1}))`` on log-price changes, expressed in bps
    (note: 2 * sqrt(-cov) is the full round-trip spread; v4.5 §1.1 ECON-01).

    Self-contained estimator for the S4 path when price-only data is supplied
    (soundness #9 fix spec item 4); deliberately independent of the S6/deck
    estimator. Floored at ``floor_bps`` (default ``cfg.S4_HALF_SPREAD_BPS_FLOOR``)
    so costs are never assumed away; a name with no usable evidence (too few
    points / zero dispersion / non-finite) falls back to the ``conservative_bps``
    placeholder (default the 100 bps ``cfg.COSTS`` placeholder) — never zero.
    Returns {"half_spread_bps", "source": "data_estimate"|"floor"|"conservative_bound"}.
    """
    p = np.asarray(prices, float)
    bps, source = roll_half_spread_bps_window(p, 0, p.size,
                                              floor_bps=floor_bps,
                                              conservative_bps=conservative_bps)
    return {"half_spread_bps": bps, "source": source}


def roll_half_spread_bps_window(prices_1d: np.ndarray, lo: int, hi: int,
                                floor_bps: float = None,
                                conservative_bps: float = None) -> tuple[float, str]:
    """True Roll (1984) one-way half-spread (bps) over ``prices_1d[lo:hi]`` only —
    used per formation window so estimates never read bars >= decision bar (no
    look-ahead). Under p_t = m_t + c_half * q_t, cov(dp_t, dp_{t-1}) = -c_half^2,
    so c_half = sqrt(-cov) (v4.5 §1.1 ECON-01). Returns (bps, source)."""
    if floor_bps is None:
        floor_bps = cfg.S4_HALF_SPREAD_BPS_FLOOR
    if conservative_bps is None:
        conservative_bps = cfg.COSTS["half_spread_bps"]
    p = np.asarray(prices_1d, float)[lo:hi]
    p = p[np.isfinite(p)]
    if p.size < 3:
        return float(conservative_bps), "conservative_bound"
    dp = np.diff(np.log(p))
    dp = dp[np.isfinite(dp)]
    if dp.size < 2 or float(np.std(dp, ddof=1)) == 0.0:
        return float(conservative_bps), "conservative_bound"
    c = float(np.cov(dp[1:], dp[:-1])[0, 1])
    if not np.isfinite(c):
        return float(conservative_bps), "conservative_bound"
    if c >= 0:
        return float(floor_bps), "floor"
    est = math.sqrt(-c) * 1e4
    return float(max(est, floor_bps)), "data_estimate"


def adv_vol_half_spread_bps_window(
    prices_1d: np.ndarray,
    dollar_volumes_1d: np.ndarray | None,
    lo: int,
    hi: int,
    *,
    floor_bps: float | None = None,
    cap_bps: float | None = None,
    conservative_bps: float | None = None,
) -> tuple[float, str]:
    """Causal PIT dollar-volume + return-volatility half-spread (bps) over
    ``[lo, hi)`` (v4.5 §1.2 ``adv_vol_v1``):

        clip(1.0 + 0.012 * sigma_bps * (50e6 / max(median_dv, 0.25e6))^0.40, 1.5, 100.0)

    Strictly uses bars in ``[lo, hi)`` (zero look-ahead). Falls back
    automatically to corrected 1x ``roll_half_spread_bps_window`` when
    ``dollar_volumes_1d`` is None or has fewer than 5 positive finite points.
    """
    if floor_bps is None:
        floor_bps = cfg.S4_ADV_VOL_FLOOR_BPS
    if cap_bps is None:
        cap_bps = cfg.S4_ADV_VOL_CAP_BPS
    if conservative_bps is None:
        conservative_bps = cfg.COSTS["half_spread_bps"]
    if dollar_volumes_1d is None:
        bps, src = roll_half_spread_bps_window(
            prices_1d,
            lo,
            hi,
            floor_bps=cfg.S4_HALF_SPREAD_BPS_FLOOR,
            conservative_bps=conservative_bps,
        )
        return float(min(bps, cap_bps)), src
    dv = np.asarray(dollar_volumes_1d, float)[lo:hi]
    dv_pos = dv[np.isfinite(dv) & (dv > 0.0)]
    if dv_pos.size < cfg.S4_ADV_VOL_MIN_OBS:
        bps, src = roll_half_spread_bps_window(
            prices_1d,
            lo,
            hi,
            floor_bps=cfg.S4_HALF_SPREAD_BPS_FLOOR,
            conservative_bps=conservative_bps,
        )
        return float(min(bps, cap_bps)), src
    p = np.asarray(prices_1d, float)[lo:hi]
    p_fin = p[np.isfinite(p) & (p > 0.0)]
    if p_fin.size < cfg.S4_ADV_VOL_MIN_OBS:
        return float(conservative_bps), "conservative_bound"
    dp = np.diff(np.log(p_fin))
    dp = dp[np.isfinite(dp)]
    if dp.size < cfg.S4_ADV_VOL_MIN_OBS - 1:
        return float(conservative_bps), "conservative_bound"
    sigma_bps = float(np.std(dp, ddof=1)) * 1e4
    if not math.isfinite(sigma_bps) or sigma_bps <= 0.0:
        return float(conservative_bps), "conservative_bound"
    med_dv = float(np.median(dv_pos))
    adv_ratio = cfg.S4_ADV_VOL_REF_USD / max(med_dv, cfg.S4_ADV_VOL_MIN_ADV_USD)
    est = cfg.S4_ADV_VOL_BASE_BPS + (
        cfg.S4_ADV_VOL_COEFF * sigma_bps * (adv_ratio ** cfg.S4_ADV_VOL_EXPONENT)
    )
    if not math.isfinite(est):
        return float(conservative_bps), "conservative_bound"
    return float(min(max(est, floor_bps), cap_bps)), "adv_vol_v1"


def estimate_half_spread_bps_adv_vol(
    prices: np.ndarray,
    dollar_volumes: np.ndarray | None = None,
    *,
    floor_bps: float | None = None,
    cap_bps: float | None = None,
    conservative_bps: float | None = None,
) -> dict:
    """Full-series convenience wrapper around ``adv_vol_half_spread_bps_window``."""
    p = np.asarray(prices, float)
    bps, source = adv_vol_half_spread_bps_window(
        p,
        dollar_volumes,
        0,
        p.size,
        floor_bps=floor_bps,
        cap_bps=cap_bps,
        conservative_bps=conservative_bps,
    )
    return {"half_spread_bps": bps, "source": source}


def _resolve_pair_window_half_spreads(
    prices: np.ndarray,
    dollar_volumes: np.ndarray | None,
    lo: int,
    hi: int,
    half_spreads: str,
) -> tuple[float, float]:
    if half_spreads == "adv_vol":
        dv_arr = None if dollar_volumes is None else np.asarray(dollar_volumes, float)
        dv_x = None if dv_arr is None else dv_arr[:, 0]
        dv_y = None if dv_arr is None else dv_arr[:, 1]
        ex, _ = adv_vol_half_spread_bps_window(prices[:, 0], dv_x, lo, hi)
        ey, _ = adv_vol_half_spread_bps_window(prices[:, 1], dv_y, lo, hi)
        return ex, ey
    ex, _ = roll_half_spread_bps_window(prices[:, 0], lo, hi)
    ey, _ = roll_half_spread_bps_window(prices[:, 1], lo, hi)
    return ex, ey


def pairs_strategy_returns(
    prices: np.ndarray,
    formation: int = 60,
    open_z: float = 2.0,
    close_z: float = 0.5,
    cost_model: CostModel | None = None,
    half_spreads: str | tuple = "placeholder",
    dollar_volumes: np.ndarray | None = None,
) -> dict:
    """Pairs strategy on a two-column price matrix [x, y] (log-return hedge,
    z-scored spread, entry at next bar — no same-day fill, no look-ahead).

    Returns per-bar strategy returns (gross), positions, hedge ratios, and
    the z-score series. Mean-reversion convention: short the spread when z is
    high (pos = -1), long when z is low (pos = +1).

    `half_spreads`: "placeholder" (default) charges the cost model's per-leg
    placeholder half-spreads (100 bps); "adv_vol" (v4.5 §1.2) estimates causal
    PIT dollar-volume + volatility half-spreads per formation window (falling
    back to 1x Roll when dollar_volumes is None); "roll" estimates 1x Roll
    per formation window; a (hs_x, hs_y) pair overrides explicitly.
    """
    if cost_model is None:
        cost_model = CostModel()
    prices = np.asarray(prices, float)
    T = prices.shape[0]
    x, y = prices[:, 0], prices[:, 1]
    rx = np.zeros(T)
    rx[1:] = np.diff(np.log(x))
    ry = np.zeros(T)
    ry[1:] = np.diff(np.log(y))
    hedge = np.full(T, np.nan)
    for t in range(formation, T):
        w = slice(t - formation, t)
        vx = rx[w].var(ddof=1)
        if vx > 0:
            hedge[t] = np.cov(rx[w], ry[w], ddof=1)[0, 1] / vx
    h = np.nan_to_num(hedge)
    rs = ry - h * rx                      # spread return of bar t
    spread = np.cumsum(rs)                # spread level at close of bar t
    z = np.full(T, np.nan)
    for t in range(formation, T):
        w = spread[t - formation:t]
        sd = w.std(ddof=1)
        if sd > 0:
            z[t] = (spread[t] - w.mean()) / sd
    pos = np.zeros(T)                     # pos[t] decided at close of bar t
    for t in range(formation, T - 1):
        if pos[t - 1] == 0:
            if z[t] > open_z:
                pos[t] = -1.0
            elif z[t] < -open_z:
                pos[t] = 1.0
        else:
            pos[t] = 0.0 if abs(z[t]) < close_z else pos[t - 1]
    strat = np.zeros(T)
    strat[1:] = pos[:-1] * rs[1:]         # bar t earns pos[t-1] * rs[t]
    if isinstance(half_spreads, str) and half_spreads in ("roll", "adv_vol"):
        hs_x = np.full(T, cost_model.half_spread_bps)
        hs_y = np.full(T, cost_model.half_spread_bps)
        for t in range(formation, T):
            w = slice(max(0, t - formation), t)
            ex, ey = _resolve_pair_window_half_spreads(
                prices, dollar_volumes, w.start, w.stop, half_spreads
            )
            hs_x[t] = ex
            hs_y[t] = ey
    elif isinstance(half_spreads, str):     # "placeholder"
        hs_x = None
        hs_y = None
    else:
        hs_x, hs_y = half_spreads
    net = apply_costs(strat, pos, cost_model, hedge=h,
                      half_spread_bps_x=hs_x, half_spread_bps_y=hs_y)
    hs_x_arr = _as_rate_array(hs_x, T, cost_model.half_spread_bps)
    hs_y_arr = _as_rate_array(hs_y, T, cost_model.half_spread_bps)
    return {"gross": strat, "net": net, "positions": pos, "hedge": h, "z": z,
            "spread_returns": rs,
            "half_spread_x_bps": hs_x_arr, "half_spread_y_bps": hs_y_arr}


def walk_forward_returns(
    prices: np.ndarray,
    formation: int = 60,
    step: int = 120,
    open_z: float = 2.0,
    close_z: float = 0.5,
    cost_model: CostModel | None = None,
    half_spreads: str | tuple = "placeholder",
    dollar_volumes: np.ndarray | None = None,
    continuous: bool = False,
) -> dict:
    """S4 walk-forward: re-estimate the hedge on each rolling formation window
    and trade the following step block with parameters estimated at its start
    (no look-ahead).

    `half_spreads`: "placeholder" (default, 100 bps per leg), "adv_vol"
    (v4.5 §1.2 causal PIT dollar-volume + volatility half-spread with 1x Roll
    fallback), "roll" (1x Roll 1984), or an explicit (hs_x, hs_y) tuple.

    `continuous` (v4.5 §2 ECON-04): when True, position state carries
    continuously across `step` refit boundaries (preserving the `t-1 -> t`
    boundary return and charging exit/hedge-drift turnover honestly instead
    of resetting `pos[0] = 0` at every block start). Legacy callers default
    to `continuous=False` for exact historical regression parity."""
    if cost_model is None:
        cost_model = CostModel()
    prices = np.asarray(prices, float)
    T = prices.shape[0]
    if not continuous:
        net = np.zeros(T)
        t = formation
        while t < T:
            end = min(t + step, T)
            w = slice(max(0, t - formation), t)
            x, y = prices[w, 0], prices[w, 1]
            rx = np.zeros(len(x))
            rx[1:] = np.diff(np.log(x))
            ry = np.zeros(len(y))
            ry[1:] = np.diff(np.log(y))
            vx = rx.var(ddof=1)
            h = float(np.cov(rx, ry, ddof=1)[0, 1] / vx) if vx > 0 else 0.0
            block = prices[t:end]
            bx = np.zeros(len(block))
            bx[1:] = np.diff(np.log(block[:, 0]))
            by = np.zeros(len(block))
            by[1:] = np.diff(np.log(block[:, 1]))
            rs = by - h * bx
            train_spread = np.cumsum(ry - h * rx)
            mu = float(train_spread.mean()) if len(train_spread) else 0.0
            sd = float(train_spread.std(ddof=1))
            if not np.isfinite(sd) or sd <= 0:
                sd = 1.0
            spread = float(train_spread[-1]) + np.cumsum(rs)
            pos = np.zeros(len(block))
            for k in range(1, len(block)):
                z = (spread[k] - mu) / sd
                if pos[k - 1] == 0:
                    if z > open_z:
                        pos[k] = -1.0
                    elif z < -open_z:
                        pos[k] = 1.0
                else:
                    pos[k] = 0.0 if abs(z) < close_z else pos[k - 1]
            gross = np.zeros(len(block))
            gross[1:] = pos[:-1] * rs[1:]
            if isinstance(half_spreads, str) and half_spreads in ("roll", "adv_vol"):
                hs_x, hs_y = _resolve_pair_window_half_spreads(
                    prices, dollar_volumes, w.start, w.stop, half_spreads
                )
            elif isinstance(half_spreads, str):
                hs_x = hs_y = None
            else:
                hs_x, hs_y = half_spreads
            hedge_block = np.full(len(block), h)
            net_block = apply_costs(gross, pos, cost_model, hedge=hedge_block,
                                    half_spread_bps_x=hs_x, half_spread_bps_y=hs_y)
            net[t:end] = net_block
            t = end
        return {"net": net, "T": T}

    # v4.5 §2 continuous cross-block walk-forward (zero look-ahead)
    if T < 2 or formation >= T:
        return {"net": np.zeros(T), "gross": np.zeros(T), "positions": np.zeros(T), "T": T}
    rx_all = np.zeros(T, dtype=float)
    ry_all = np.zeros(T, dtype=float)
    rx_all[1:] = np.nan_to_num(np.diff(np.log(prices[:, 0])), nan=0.0)
    ry_all[1:] = np.nan_to_num(np.diff(np.log(prices[:, 1])), nan=0.0)

    pos_all = np.zeros(T, dtype=float)
    hedge_all = np.zeros(T, dtype=float)
    if isinstance(half_spreads, str) and half_spreads in ("roll", "adv_vol"):
        hs_x_all: np.ndarray | float | None = np.full(T, cost_model.half_spread_bps, dtype=float)
        hs_y_all: np.ndarray | float | None = np.full(T, cost_model.half_spread_bps, dtype=float)
    elif isinstance(half_spreads, str):
        hs_x_all = None
        hs_y_all = None
    else:
        hs_x_all, hs_y_all = half_spreads

    refit_bars: list[int] = []
    t = int(formation)
    while t < T:
        refit_bars.append(t)
        end = min(t + int(step), T)
        w = slice(max(0, t - int(formation)), t)
        x_w, y_w = prices[w, 0], prices[w, 1]
        rx_w = np.zeros(len(x_w), dtype=float)
        ry_w = np.zeros(len(y_w), dtype=float)
        if len(x_w) >= 2:
            rx_w[1:] = np.nan_to_num(np.diff(np.log(x_w)), nan=0.0)
            ry_w[1:] = np.nan_to_num(np.diff(np.log(y_w)), nan=0.0)
        vx = float(rx_w.var(ddof=1)) if len(rx_w) >= 2 else 0.0
        h = float(np.cov(rx_w, ry_w, ddof=1)[0, 1] / vx) if vx > 0.0 else 0.0
        train_spread = np.cumsum(ry_w - h * rx_w)
        mu = float(train_spread.mean()) if len(train_spread) else 0.0
        sd = float(train_spread.std(ddof=1)) if len(train_spread) >= 2 else 1.0
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
        rs_block = ry_all[t:end] - h * rx_all[t:end]
        anchor = float(train_spread[-1]) if len(train_spread) else 0.0
        spread_block = anchor + np.cumsum(rs_block)

        if isinstance(half_spreads, str) and half_spreads in ("roll", "adv_vol"):
            ex, ey = _resolve_pair_window_half_spreads(
                prices, dollar_volumes, w.start, w.stop, half_spreads
            )
            assert isinstance(hs_x_all, np.ndarray) and isinstance(hs_y_all, np.ndarray)
            hs_x_all[t:end] = ex
            hs_y_all[t:end] = ey

        hedge_all[t:end] = h
        for idx_b, k in enumerate(range(t, end)):
            z_k = (spread_block[idx_b] - mu) / sd
            prev_p = pos_all[k - 1] if k > 0 else 0.0
            if prev_p == 0.0:
                if z_k > open_z:
                    pos_all[k] = -1.0
                elif z_k < -open_z:
                    pos_all[k] = 1.0
            else:
                pos_all[k] = 0.0 if abs(z_k) < close_z else prev_p
        t = end

    # Bar k earns pos_all[k-1] on the two-leg spread (ry[k] - hedge_all[k-1]*rx[k])
    gross_all = np.zeros(T, dtype=float)
    gross_all[1:] = pos_all[:-1] * (ry_all[1:] - hedge_all[:-1] * rx_all[1:])
    net_all = apply_costs(
        gross_all,
        pos_all,
        cost_model,
        hedge=hedge_all,
        half_spread_bps_x=hs_x_all,
        half_spread_bps_y=hs_y_all,
    )
    # Charge pure hedge-ratio drift on the x-leg when an open position is held
    # unchanged across a refit boundary (t > formation, pos_all[t] == pos_all[t-1] != 0).
    hs_x_rate = _as_rate_array(
        hs_x_all,
        T,
        cost_model.half_spread_bps_x
        if cost_model.half_spread_bps_x is not None
        else cost_model.half_spread_bps,
    )
    for rb in refit_bars[1:]:
        if pos_all[rb] != 0.0 and pos_all[rb] == pos_all[rb - 1]:
            dh = abs(hedge_all[rb] - hedge_all[rb - 1]) * abs(pos_all[rb])
            if dh > 0.0:
                fill = min(rb + 1, T - 1)
                net_all[fill] -= dh * hs_x_rate[rb] / 1e4
    return {"net": net_all, "gross": gross_all, "positions": pos_all, "hedge": hedge_all, "T": T}


_CSCV_COMBO_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _cscv_combo_indices(S: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _CSCV_COMBO_CACHE.get(S)
    if cached is not None:
        return cached
    from itertools import combinations
    K = S // 2
    idx = list(range(S))
    trains_list = list(combinations(idx, K))
    if not trains_list or K < 1:
        empty = np.empty((0, 0), dtype=np.intp)
        return empty, empty
    trains = np.asarray(trains_list, dtype=np.intp)
    C = trains.shape[0]
    mask = np.ones((C, S), dtype=bool)
    mask[np.arange(C)[:, None], trains] = False
    tests = np.broadcast_to(np.arange(S, dtype=np.intp), (C, S))[mask].reshape(C, S - K)
    _CSCV_COMBO_CACHE[S] = (trains, tests)
    return trains, tests


def cscv_pbo(
    returns_matrix: np.ndarray,
    S: int = 16,
    seed: int = 0,
) -> float | None:
    """Probability of Backtest Overfitting via CSCV (Bailey et al. 2016/17,
    amended for odd-N untied median symmetry in v4.5 §4.1 ECON-07).

    `returns_matrix` is (T, N) strategy return series (one column per
    configuration). Split the T bars into S=2*K contiguous blocks; for each
    of the C(S, K) combinations, rank configurations on the K training blocks
    and OOS on the complementary K blocks using realized Sharpe ratio (mean /
    std, with flat-return fallback); use mid-rank tie handling and symmetric
    Bailey et al. (2016/17) logit ``log((rank + 0.5) / (N - rank - 0.5))``
    for 0-based ``rank``.

    Overfit split weights (v4.5 §4.1):
    * ``lambda > 0`` (strictly below OOS median): ``1.0``
    * ``lambda == 0`` with ``n_tied == 1`` (untied odd-N exact OOS median): ``0.5``
    * ``lambda == 0`` with ``n_tied > 1`` (tied degenerate median, e.g. flat 0s): ``1.0`` (fail-closed)
    * ``lambda < 0`` (strictly above OOS median): ``0.0``

    Returns None when the CSCV design is undefined (N < 2, T < S, S < 2, or
    non-finite cells inside the S*b blocks): callers fail closed.
    """
    R = np.asarray(returns_matrix, float)
    if R.ndim != 2 or S < 2:
        return None
    T, N = R.shape
    if T < S or N < 2:
        return None
    b = T // S
    R_use = R[: b * S]
    if not np.all(np.isfinite(R_use)):
        return None
    trains, tests = _cscv_combo_indices(int(S))
    C = trains.shape[0]
    if C == 0:
        return None
    blocks_3d = R_use.reshape(S, b, N)
    s1 = blocks_3d.sum(axis=1)                # (S, N) block sums
    s2 = (blocks_3d * blocks_3d).sum(axis=1)  # (S, N) block sum-of-squares
    K = S // 2
    M = K * b

    def _subset_sharpe_batch(idx_2d: np.ndarray) -> np.ndarray:
        sum1 = s1[idx_2d].sum(axis=1)        # (C, N)
        mean = sum1 / M
        if M < 2:
            return mean
        sum2 = s2[idx_2d].sum(axis=1)        # (C, N)
        var = np.maximum((sum2 - (sum1 * sum1) / M) / (M - 1.0), 0.0)
        std = np.sqrt(var)
        return np.divide(mean, std, out=mean.copy(), where=(std > 1e-12))

    is_sr = _subset_sharpe_batch(trains)
    oos_sr = _subset_sharpe_batch(tests)
    winners = np.argmax(is_sr, axis=1)
    oos_w = oos_sr[np.arange(C), winners][:, None]
    n_better = np.sum(oos_sr > oos_w, axis=1)
    n_tied = np.sum(oos_sr == oos_w, axis=1)
    # 2*rank + 1 == 2*n_better + n_tied compares mid-rank identically to N
    # without floating-point log rounding around lambda == 0.
    two_rank_plus_1 = 2 * n_better + n_tied
    weights = np.where(
        two_rank_plus_1 > N,
        1.0,
        np.where(
            two_rank_plus_1 < N,
            0.0,
            np.where(n_tied == 1, 0.5, 1.0),
        ),
    )
    return float(np.mean(weights))


def subwindow_consistency(
    net_returns: np.ndarray,
    *,
    n_blocks: int = cfg.SUBWINDOW_BLOCKS,
    min_pos_silver: int = cfg.SUBWINDOW_MIN_POS_SILVER,
    max_share_silver: float = cfg.SUBWINDOW_MAX_SHARE_SILVER,
    min_pos_platinum: int = cfg.SUBWINDOW_MIN_POS_PLATINUM,
    max_share_platinum: float = cfg.SUBWINDOW_MAX_SHARE_PLATINUM,
) -> dict:
    """v4.4 §3.2 anti-fluke sub-window consistency gate.

    Partitions finite `net_returns` into `n_blocks` (default 5) contiguous
    equal blocks (`5x1y`, `5x2y`, `5x3y`, `5x5y` across the four canonical
    horizons). Computes:
      - `n_positive`: number of blocks with strictly positive cumulative net return
      - `max_positive_share`: max_k max(R_k, 0) / sum_k max(R_k, 0) (1.0 if <= 0)
      - `silver_ok`:   n_positive >= 3 AND max_positive_share <= 0.60
      - `platinum_ok`: n_positive >= 4 AND max_positive_share <= 0.50

    Fails closed when fewer than `n_blocks * 2` finite bars are supplied.
    """
    raw = np.asarray(net_returns, float)
    k = int(n_blocks)
    if raw.ndim != 1 or k < 1 or raw.size < k * 2 or not np.all(np.isfinite(raw)):
        return {
            "n_blocks": k,
            "n_positive": 0,
            "max_positive_share": 1.0,
            "block_returns": [],
            "silver_ok": False,
            "platinum_ok": False,
        }
    r = raw
    b = r.size // k
    trimmed = r[r.size - b * k:]
    block_rets = trimmed.reshape(k, b).sum(axis=1)
    n_pos = int(np.sum(block_rets > 0.0))
    pos_only = np.maximum(block_rets, 0.0)
    pos_sum = float(pos_only.sum())
    max_share = float(pos_only.max() / pos_sum) if pos_sum > 0.0 else 1.0
    total_positive = float(block_rets.sum()) > 0.0
    silver_ok = bool(
        total_positive and n_pos >= min_pos_silver and max_share <= max_share_silver
    )
    platinum_ok = bool(
        total_positive and n_pos >= min_pos_platinum and max_share <= max_share_platinum
    )
    return {
        "n_blocks": k,
        "n_positive": n_pos,
        "max_positive_share": max_share,
        "block_returns": [float(x) for x in block_rets],
        "silver_ok": silver_ok,
        "platinum_ok": platinum_ok,
    }

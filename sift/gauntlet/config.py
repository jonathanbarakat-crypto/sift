"""Pre-registered gauntlet thresholds (hashed into each trial's config_hash).

Source: FL research/design/2026-11-15-sift-gauntlet-s5-design.md §2-§3 and
SIFT v3 scope doc §8.1. The free 5-yr scope hurdle is the scope-matched
tau_cal = 3.5 (= 3.0 / (f_min * sqrt(T_F/T_scope)) with f_min = 0.5,
sqrt(4032/1260) ~ 1.79); S5's own thresholds stay at full strength and are
never weakened (S5 wired in sift/gauntlet/runner.py::run_s5, task 3/8).
"""

from __future__ import annotations

import hashlib
import json
import math

ENGINE_VERSION = "v4.5"
BARS_PER_YEAR = 252

# Scope table (design doc §1 + v4.4 multi-horizon amendment §2):
# (scope_id -> window length in bars)
SCOPE_T = {
    # v4.4 canonical EODHD PIT multi-horizon scopes (5Y / 10Y / 15Y / 25Y).
    # 25Y (6300 bars) + 1Y frozen holdout (252 bars) = 6552 bars (~26.0y),
    # fitting cleanly inside the 2000-01-01..present EODHD warehouse.
    "horizon_5y_top1k": 5 * BARS_PER_YEAR,     # 1260 bars (5y)
    "horizon_10y_top1k": 10 * BARS_PER_YEAR,   # 2520 bars (10y)
    "horizon_15y_top1k": 15 * BARS_PER_YEAR,   # 3780 bars (15y)
    "horizon_25y_top1k": 25 * BARS_PER_YEAR,   # 6300 bars (25y)
    # Historical / test-suite scope entries retained for internal harness tests:
    "free_1y_top1k": BARS_PER_YEAR,  # 252 — trailing 1 year, ~252 daily bars
    "free_5y_top1k": 1260,     # trailing 5 years, ~1260 daily bars
    "pro_full": 4032,          # full history 2010-01-01..2025-12-31
    "registry_depth": 4032,    # legacy S5 validation scope
    "research_5y_top1k": 1260,
    # SYNTHETIC-only scopes for guided onboarding examples: completely isolated
    # from production stratum_stats / stratum_epoch / BH-FDR pools.
    "synthetic_1y": BARS_PER_YEAR,
    "synthetic_5y": 1260,
    "synthetic_horizon_5y": 5 * BARS_PER_YEAR,
    "synthetic_horizon_10y": 10 * BARS_PER_YEAR,
    "synthetic_horizon_15y": 15 * BARS_PER_YEAR,
    "synthetic_horizon_25y": 25 * BARS_PER_YEAR,
    "synthetic_registry_depth": 4032,
}

# ---------------------------------------------------------------------------
# v4.4 Multi-Horizon constants (cards-decks-amendment-v4.4.md §2-§3)
# ---------------------------------------------------------------------------
HORIZON_SCOPES = (
    "horizon_5y_top1k",
    "horizon_10y_top1k",
    "horizon_15y_top1k",
    "horizon_25y_top1k",
)
HORIZON_YEARS = {
    "horizon_5y_top1k": 5,
    "horizon_10y_top1k": 10,
    "horizon_15y_top1k": 15,
    "horizon_25y_top1k": 25,
}
SYNTHETIC_HORIZON_YEARS = {
    "synthetic_horizon_5y": 5,
    "synthetic_horizon_10y": 10,
    "synthetic_horizon_15y": 15,
    "synthetic_horizon_25y": 25,
}
_ALL_HORIZON_YEARS = {**HORIZON_YEARS, **SYNTHETIC_HORIZON_YEARS}
HORIZON_SCOPE_FOR_YEARS = {y: sid for sid, y in HORIZON_YEARS.items()}

# Horizon-matched CSCV block counts S (even, <= T/formation):
HORIZON_CSCV_S = {
    5: 10,    # 6-month blocks on 5Y
    10: 12,   # 10-month blocks on 10Y
    15: 16,   # ~11-month blocks on 15Y
    25: 16,   # ~1.5-year blocks on 25Y
}

# Exact Bayesian credibility-scaled hurdle constants (v4.4 §3.1):
# Prior theta ~ N(0, sigma_0^2) with sigma_0 = 0.50 -> Y0 = 1/sigma_0^2 = 4.0y.
# Likelihood SR_hat | theta ~ N(theta, 1/Y), t_Y = SR_hat * sqrt(Y).
# Posterior z-score z_post = t_Y / sqrt(1 + Y0 / Y).
# Equating z_post(t_Y, Y) = z_post(B, Y_anchor) at Y_anchor = 25.0y gives:
#   t_hurdle(B, Y) = B * sqrt((1 + Y0 / Y) / (1 + Y0 / Y_anchor)).
# Pre-registered, constant, N-independent (never a function of stratum N).
HORIZON_ANCHOR_YEARS = 25.0
HORIZON_PRIOR_SIGMA = 0.50
HORIZON_PRIOR_YEARS = 1.0 / (HORIZON_PRIOR_SIGMA ** 2)   # 4.0

# 5-block sub-window consistency thresholds (v4.4 §3.2 anti-fluke gate):
SUBWINDOW_BLOCKS = 5
SUBWINDOW_MIN_POS_SILVER = 3
SUBWINDOW_MAX_SHARE_SILVER = 0.60
SUBWINDOW_MIN_POS_PLATINUM = 4
SUBWINDOW_MAX_SHARE_PLATINUM = 0.50

# Multi-horizon deck bucket axis (v4.4 §5.2):
DECK_HORIZON_MIXED = "mixed"
DECK_HORIZONS = ("mixed", "5y", "10y", "15y", "25y")
DECK_HORIZON_YEARS = {"5y": 5, "10y": 10, "15y": 15, "25y": 25}

# S5 registry-depth validation (v3 §8.1-§8.4, design doc §2 S5 / §3.2):
# automatic on every S0-S4 survivor, NEVER opt-in, thresholds at full strength.
# Full-depth t hurdle is 3.0 (Harvey-Liu-Zhu) vs the free scope's tau_cal=3.5;
# survivors that fail full-depth become on-watch-amber, not validated-green.
S5_SCOPE = "registry_depth"
S5_T_FULL = 3.0             # = S4_T_NET_FULL, full-depth hurdle — S5's own bar, never weakened (design doc §3.2 rule 2)
S5_PBO_MAX = 0.5            # = S4_PBO_MAX, PBO <= 0.5 at registry depth (CSCV, S=16, over S5_VARIANT_GRID — computed, never hardcoded; None fails closed)

# S5 CSCV variant grid (soundness #2): CSCV over a SINGLE configuration is
# meaningless, so S5 computes PBO over a pre-registered grid of walk-forward
# variants around the registered config (formation / open_z / close_z /
# step). The registered config (60 / 2.0 / 0.5 / 120) is the grid center.
# The grid is fixed here (pre-registered) and hashed by
# `s5_variant_grid_digest()` into the s5 stage detail, so the PBO input is
# auditable and cannot be tuned after seeing the outcome.
S5_CSCV_S = 16              # CSCV blocks (ceil(4032^(1/3)) = 16, matches S2 block convention)
S5_VARIANT_GRID = (
    {"formation": 60,  "open_z": 2.0, "close_z": 0.5, "step": 120},   # registered (center)
    {"formation": 40,  "open_z": 2.0, "close_z": 0.5, "step": 120},
    {"formation": 80,  "open_z": 2.0, "close_z": 0.5, "step": 120},
    {"formation": 60,  "open_z": 1.5, "close_z": 0.5, "step": 120},
    {"formation": 60,  "open_z": 2.5, "close_z": 0.5, "step": 120},
    {"formation": 60,  "open_z": 2.0, "close_z": 0.3, "step": 120},
    {"formation": 60,  "open_z": 2.0, "close_z": 0.8, "step": 120},
    {"formation": 60,  "open_z": 2.0, "close_z": 0.5, "step": 60},
    {"formation": 60,  "open_z": 2.0, "close_z": 0.5, "step": 252},
)

# S1 discovery screen
S1_THRESHOLD = 2.0            # |t| >= 2.0 to proceed

# S2 block-permutation null
S2_B = 1000                   # replicates
S2_P_MAX = 0.05               # p_perm <= 0.05
S2_MIN_BLOCK = 5

# S3 multiplicity
S3_DSR_MIN = 0.95             # DSR >= 0.95 at the registered scope
S3_BH_Q = 0.10                # BH-FDR q at family level

# S4 cost-aware walk-forward
S4_T_NET_5Y = 3.5             # scope-matched tau_cal for the 5-yr free scope
S4_T_NET_FULL = 3.0           # full-depth hurdle (Harvey-Liu-Zhu), used at pro_full
S4_NET_SR_MIN = 0.0           # net SR > 0 after costs
S4_PBO_MAX = 0.5              # PBO <= 0.5 at registry depth (S5, CSCV S=16 over the pre-registered S5_VARIANT_GRID)

# S0 calibration tolerances
S0_BETA_TOL = 0.05
S0_HL_REL_TOL = 0.20

# Cost model (FL configs/backtest.yaml; half_spread 100bps is a flagged placeholder)
COSTS = {
    "half_spread_bps": 100.0,
    "slippage_participation_threshold": 0.05,
    "slippage_bps_per_pct": 5.0,
    "max_participation": 0.10,
    "risk_capital_per_trade": 0.01,
    "max_open_positions": 20,
    # documented participation proxy denominator (no ADV feed server-side):
    # one unit of position = risk_capital_per_trade of capital against a
    # unit-ADV reference (soundness #9)
    "adv_proxy": 1.0,
}

# S4 per-name data-driven half-spread floor (Roll estimator, soundness #9):
# costs are never assumed below this; the 100 bps COSTS placeholder stays as
# the conservative FALLBACK when a name has no usable data evidence.
S4_HALF_SPREAD_BPS_FLOOR = 1.0

# v4.5 §1.2 causal PIT dollar-volume + return-volatility half-spread (`adv_vol_v1`):
#   hs_bps = clip(1.0 + 0.012 * sigma_bps * (50e6 / max(median_dv, 0.25e6))^0.40, 1.5, 100.0)
# with automatic fallback to corrected 1x Roll half-spread when dollar_volume is absent.
S4_ADV_VOL_BASE_BPS = 1.0
S4_ADV_VOL_COEFF = 0.012
S4_ADV_VOL_REF_USD = 50_000_000.0
S4_ADV_VOL_MIN_ADV_USD = 250_000.0
S4_ADV_VOL_EXPONENT = 0.40
S4_ADV_VOL_FLOOR_BPS = 1.5
S4_ADV_VOL_CAP_BPS = 100.0
S4_ADV_VOL_MIN_OBS = 5

# ---------------------------------------------------------------------------
# S6 deck (portfolio) gauntlet — spec v4.2 §4 (hermes-tasks #166)
# ---------------------------------------------------------------------------
# Fixed, enumerable bucket grid (no free-form sizes):
#   card-count {5,10,20,50,100} x optional GICS sector split ("all" +
#   each GICS sector) x family mix (pairs, lead-lag; mixing allowed).
DECK_BUCKET_SIZES = (5, 10, 20, 50, 100)
DECK_SECTOR_ALL = "all"
DECK_FAMILIES = ("pairs", "lead_lag")

# S6 pass bar (pre-registered; same shape as S4/S5, never weakened):
#   net SR > 0, |t_net| >= tau_cal(scope), MinTRL <= T, PBO <= 0.5 at depth —
#   multiplicity-corrected over the deck stratum (N = all registered deck
#   trials in scope across ALL users, kills included).
S6_NET_SR_MIN = 0.0          # net SR > 0 after costs
S6_PBO_MAX = 0.5             # PBO <= 0.5 at depth (CSCV, S=16, over the deck's own
                             # component-returns matrix — COMPUTED via _deck_pbo;
                             # None (undefined design) fails the check closed)
S6_REBALANCE_CADENCE = 21    # fixed rebalance cadence in bars (monthly), pre-registered
S6_FORMATION = 60            # formation window for the per-name hedge/z stats
S6_STEP = 120                # walk-forward step (same convention as S4)

# Cost model for S6: realistic per-name half-spreads computed FROM THE DATA.
# Two pre-registered price-only proxies are run and the CHARGED half-spread
# is max(liquidity_concentration, dispersion, floor) — costs are never
# understated (soundness #8 remainder, hermes-tasks #181 finding #8):
#   - dispersion proxy (legacy): k * std(|diff(log p)|) * 1e4 — a
#     VOLATILITY-scaled cost bound (large moves cost more to trade), NOT a
#     liquidity measure;
#   - liquidity-concentration proxy: K_STALE * (1 - n_eff/T) where
#     n_eff = (sum |r|)^2 / sum |r|^2 is the participation ratio of absolute
#     log-returns — liquid names re-quote every bar (n_eff/T ~ 0.6), illiquid
#     names print in rare jumps (n_eff/T ~ 0.03-0.08), so this term is
#     ~invariant to volatility at fixed liquidity and DRIVEN by liquidity.
# The 100 bps placeholder stays as the conservative BOUND (fallback when a
# name has no usable evidence), never assumed zero.
S6_HALF_SPREAD_BPS_FLOOR = 1.0     # never assume below 1 bps half-spread
S6_HALF_SPREAD_BPS_CONSERVATIVE = 100.0   # the old placeholder, kept as bound
S6_HALF_SPREAD_K = 0.25            # dispersion-proxy coefficient (legacy)
S6_LIQUIDITY_K_STALE = 60.0        # bps charged at full return concentration (1 - n_eff/T = 1)
S6_HALF_SPREAD_PROXY = "max(liquidity_concentration, dispersion)"  # recorded in stage detail

# Effective N (independent bets): components sharing names correlate, so
# N_eff is computed from the name-overlap graph of the deck's components
# (see sift.decks.effective_n), NOT from the card count. 50 mixed cards are
# NOT 50 independent bets (spec v4.2 §4).
S6_EFF_N_MIN = 1.0


# ---------------------------------------------------------------------------
# Cross-stock lead-lag family (`lead_lag`) — docs/lead-lag-family-spec.md
# ---------------------------------------------------------------------------
LEAD_LAG_LAGS = (1, 2, 5)           # pre-registered horizons W; hold_bars H = W in v1
LEAD_LAG_FORMATIONS = (60, 120, 252)
LEAD_LAG_OPEN_Z = (1.0, 1.5, 2.0)
LEAD_LAG_STEP = 120                 # fixed in v1; varied only inside S5 CSCV grid
LEAD_LAG_DEFAULT_LAG = 1
LEAD_LAG_DEFAULT_FORMATION = 120
LEAD_LAG_DEFAULT_OPEN_Z = 1.5
LEAD_LAG_STALE_QUOTE_MAX = 0.25     # S0 cap on zero-return bar fraction per leg
LEAD_LAG_MIN_SIGMA = 1e-8           # S0 non-degenerate variance floor
LEAD_LAG_INDEX_HEDGE_BPS = 1.0      # S4 market-hedge leg half-spread floor (Decision 2A)
LEAD_LAG_S0_GAMMA_TOL = 0.05        # S0 planted fixture tolerance |gamma_hat - gamma*|
LEAD_LAG_BRONZE_P_MAX = 0.01        # Decision #5 Bronze anti-flood S2 p-value floor
LEAD_LAG_BRONZE_SR_MIN = 0.0        # Decision #5 Bronze anti-flood S4 net SR floor
LEAD_LAG_BRONZE_T_ROBUST_MIN = 1.0  # v4.5 §1.3 Decision #5 Bronze S4 t_net_robust floor

# Pre-registered 9-point S5 CSCV variant grid for lead_lag (center L=1).
# For registered lag_bars in {2, 5}, s5_variant_grid_lead_lag(lag_bars) centers
# rows 0..6 on lag_bars and puts the other two horizons in rows 7..8.
S5_VARIANT_GRID_LEAD_LAG = (
    {"lag_bars": 1, "hold_bars": 1, "formation": 120, "open_z": 1.5, "step": 120},
    {"lag_bars": 1, "hold_bars": 1, "formation": 60,  "open_z": 1.5, "step": 120},
    {"lag_bars": 1, "hold_bars": 1, "formation": 252, "open_z": 1.5, "step": 120},
    {"lag_bars": 1, "hold_bars": 1, "formation": 120, "open_z": 1.0, "step": 120},
    {"lag_bars": 1, "hold_bars": 1, "formation": 120, "open_z": 2.0, "step": 120},
    {"lag_bars": 1, "hold_bars": 1, "formation": 120, "open_z": 1.5, "step": 60},
    {"lag_bars": 1, "hold_bars": 1, "formation": 120, "open_z": 1.5, "step": 252},
    {"lag_bars": 2, "hold_bars": 2, "formation": 120, "open_z": 1.5, "step": 120},
    {"lag_bars": 5, "hold_bars": 5, "formation": 120, "open_z": 1.5, "step": 120},
)


def is_horizon_scope(scope_id: str) -> bool:
    """True when `scope_id` is a v4.4 multi-horizon scope (production or
    isolated synthetic_horizon_*)."""
    return scope_id in _ALL_HORIZON_YEARS


def horizon_years(scope_id: str) -> int | None:
    """Return the integer horizon in years (5, 10, 15, 25) for a v4.4
    horizon scope, or None for non-horizon scopes."""
    return _ALL_HORIZON_YEARS.get(scope_id)


def horizon_scope_for_years(years: int) -> str:
    """Map an integer horizon (5, 10, 15, 25) to its canonical v4.4 scope_id."""
    y = int(years)
    if y not in HORIZON_SCOPE_FOR_YEARS:
        raise ValueError(
            f"unsupported horizon years {years!r}; expected one of "
            f"{sorted(HORIZON_SCOPE_FOR_YEARS)}"
        )
    return HORIZON_SCOPE_FOR_YEARS[y]


def horizon_cscv_s(scope_id: str) -> int:
    """Pre-registered CSCV block count S for `scope_id`."""
    y = horizon_years(scope_id)
    if y is not None:
        return HORIZON_CSCV_S[y]
    return S5_CSCV_S


def horizon_t_hurdle(base_t: float, scope_id: str) -> float:
    """Exact Bayesian credibility-scaled |t_net| hurdle for `scope_id` (v4.4 §3.1).

    Under prior theta ~ N(0, sigma_0^2) (sigma_0 = 0.50 -> Y0 = 4.0y) and
    sampling likelihood SR_hat | theta ~ N(theta, 1/Y), equating posterior
    certainty P(theta > 0 | data) to the 25Y anchor bar `base_t` gives:

        t_hurdle(B, Y) = B * sqrt((1 + Y0 / Y) / (1 + Y0 / Y_anchor))

    For base_t = 3.0 (Silver/Gold): 5Y -> 3.737, 10Y -> 3.296, 15Y -> 3.135, 25Y -> 3.000.
    For base_t = 4.0 (Platinum):    5Y -> 4.983, 10Y -> 4.394, 15Y -> 4.180, 25Y -> 4.000.
    Constant and strictly N-independent (never depends on stratum N).
    """
    y = horizon_years(scope_id)
    if y is None:
        return float(base_t)
    num = 1.0 + HORIZON_PRIOR_YEARS / float(y)
    den = 1.0 + HORIZON_PRIOR_YEARS / HORIZON_ANCHOR_YEARS
    return float(base_t) * math.sqrt(num / den)


def tau_cal(scope_id: str) -> float:
    """Scope-matched t hurdle for S4/S6: exact Bayesian credibility-scaled
    hurdle for v4.4 canonical horizon scopes (5Y=3.737, 10Y=3.296, 15Y=3.135,
    25Y=3.000); legacy 3.5 for free_5y_top1k/synthetic_5y/research_*; 3.0 at full depth."""
    if is_horizon_scope(scope_id):
        return horizon_t_hurdle(S4_T_NET_FULL, scope_id)
    if (
        scope_id in ("free_5y_top1k", "synthetic_5y")
        or scope_id.startswith("research_")
    ):
        return S4_T_NET_5Y
    return S4_T_NET_FULL


def _horizon_adjusted_grid(
    base_grid: tuple[dict, ...],
    scope_id: str | None,
) -> tuple[dict, ...]:
    """Keep walk-forward rebalance `step <= CSCV block size b` on 5Y scopes by
    replacing `step=252` with `step=90` (safe even with 252-bar warmup trim)."""
    y = horizon_years(scope_id) if scope_id is not None else None
    out = []
    for v in base_grid:
        d = dict(v)
        if y == 5 and int(d["step"]) == 252:
            d["step"] = 90
        out.append(d)
    return tuple(out)


def s4_variant_grid(scope_id: str | None = None) -> tuple[dict, ...]:
    """Horizon-aware CSCV variant grid for S4 (`pairs`)."""
    return _horizon_adjusted_grid(S5_VARIANT_GRID, scope_id)


def s4_variant_grid_digest(scope_id: str | None = None) -> str:
    canon = json.dumps(
        [dict(v) for v in s4_variant_grid(scope_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def s4_variant_grid_lead_lag(
    lag_bars: int = LEAD_LAG_DEFAULT_LAG,
    scope_id: str | None = None,
) -> tuple[dict, ...]:
    """Horizon-aware CSCV variant grid for S4 (`lead_lag`)."""
    return _horizon_adjusted_grid(s5_variant_grid_lead_lag(lag_bars), scope_id)


def s4_variant_grid_lead_lag_digest(
    lag_bars: int = LEAD_LAG_DEFAULT_LAG,
    scope_id: str | None = None,
) -> str:
    canon = json.dumps(
        [dict(v) for v in s4_variant_grid_lead_lag(lag_bars, scope_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def s5_scope_for(scope_id: str) -> str:
    """Return the S5 validation scope for `scope_id`.

    Synthetic scopes route onto ``synthetic_registry_depth`` so onboarding
    examples never read or mutate production ``registry_depth`` strata.
    """
    if str(scope_id).startswith("synthetic_"):
        return "synthetic_registry_depth"
    return S5_SCOPE


def s5_variant_grid() -> tuple[dict, ...]:
    """The pre-registered S5 CSCV variant grid (see S5_VARIANT_GRID above).
    Returned as a tuple of plain dicts, stable order — the PBO input for
    S5's CSCV (soundness #2)."""
    return tuple(dict(v) for v in S5_VARIANT_GRID)


def s5_variant_grid_digest() -> str:
    """SHA-256 over the canonical JSON of the variant grid — recorded in
    the s5 stage detail so the exact PBO input is auditable / pre-registered
    (hashed alongside the trial's config_hash)."""
    import hashlib
    import json
    canon = json.dumps([dict(v) for v in S5_VARIANT_GRID],
                       sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def s5_variant_grid_lead_lag(lag_bars: int = LEAD_LAG_DEFAULT_LAG) -> tuple[dict, ...]:
    """Pre-registered 9-point S5 CSCV variant grid for `lead_lag`.

    Center and formation/open_z/step perturbations use `lag_bars` (with
    `hold_bars = lag_bars`), and the final two rows carry the other two
    allowed horizons in LEAD_LAG_LAGS = (1, 2, 5).
    """
    lag = int(lag_bars)
    if lag not in LEAD_LAG_LAGS:
        raise ValueError(
            f"lag_bars must be in {LEAD_LAG_LAGS}, got {lag_bars!r}"
        )
    others = [h for h in LEAD_LAG_LAGS if h != lag]
    return (
        {"lag_bars": lag, "hold_bars": lag, "formation": 120, "open_z": 1.5, "step": 120},
        {"lag_bars": lag, "hold_bars": lag, "formation": 60,  "open_z": 1.5, "step": 120},
        {"lag_bars": lag, "hold_bars": lag, "formation": 252, "open_z": 1.5, "step": 120},
        {"lag_bars": lag, "hold_bars": lag, "formation": 120, "open_z": 1.0, "step": 120},
        {"lag_bars": lag, "hold_bars": lag, "formation": 120, "open_z": 2.0, "step": 120},
        {"lag_bars": lag, "hold_bars": lag, "formation": 120, "open_z": 1.5, "step": 60},
        {"lag_bars": lag, "hold_bars": lag, "formation": 120, "open_z": 1.5, "step": 252},
        {"lag_bars": others[0], "hold_bars": others[0], "formation": 120, "open_z": 1.5, "step": 120},
        {"lag_bars": others[1], "hold_bars": others[1], "formation": 120, "open_z": 1.5, "step": 120},
    )


def s5_variant_grid_lead_lag_digest(lag_bars: int = LEAD_LAG_DEFAULT_LAG) -> str:
    """SHA-256 over the canonical JSON of the lead_lag S5 variant grid."""
    import hashlib
    import json
    grid = s5_variant_grid_lead_lag(lag_bars)
    canon = json.dumps([dict(v) for v in grid],
                       sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def scope_T(scope_id: str) -> int:
    """Window length in bars for a scope id.

    Fails CLOSED: an unknown non-research id raises a ValueError naming
    the missing id and listing the known ids — never a bare KeyError
    (issue #58: ``scope_T("free_1y_top1k")`` used to KeyError because the
    engine's default production scope id was missing from SCOPE_T).
    """
    if scope_id in SCOPE_T:
        return SCOPE_T[scope_id]
    # research_* scopes carry their window in the id (research_5y_top500 -> 5y);
    # fall back to the 5y bar count so S5/scope_T never crash on a research id,
    # while the research_ prefix keeps it clearly non-production.
    if scope_id.startswith("research_"):
        return SCOPE_T["research_5y_top1k"]
    raise ValueError(
        f"unknown scope id {scope_id!r}: not in SCOPE_T and not a research_* id; "
        f"known scope ids: {sorted(SCOPE_T)}. Register the scope in "
        f"gauntlet.config.SCOPE_T (or use a research_-prefixed id) before running."
    )

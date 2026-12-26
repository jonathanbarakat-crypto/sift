# SIFT — Build-Reference Spec: Cross-Stock Lead–Lag (`lead_lag`)

Canonical pre-registration spec: `sift-research/main:docs/lead-lag-family-spec.md`
(owner decisions locked 2026-11-25). Cross-family mining modes policy:
`sift-research/main:docs/mining-modes-policy.md`. Base cards/decks & legal rules:
`docs/cards-decks-spec-v4.2.md` (§5, §5.1).

## 1. Locked Parameters & Scope Isolation

- **Family ID:** `lead_lag` (directed ordered pair `leader -> follower`, distinct from reverse).
- **Pre-registered parameter grid:**
  - `lag_bars` (`W`) ∈ `{1, 2, 5}`; `hold_bars` (`H`) = `lag_bars` in v1.
  - `formation` ∈ `{60, 120, 252}` (default `120`).
  - `open_z` ∈ `{1.0, 1.5, 2.0}` (default `1.5`, symmetric two-sided `|z| >= open_z`).
  - `step = 120` (varied only inside the 9-point pre-registered `S5_VARIANT_GRID_LEAD_LAG`).
- **Mining modes (zero hidden release pre-screening):** Direct (`A -> B`), Anchored
  (`A -> ?` or `? -> B`, seeded `PCG64` uniform draw, `anchor_id_hmac` recorded),
  Uniform Random (`? -> ?`, seeded `PCG64` uniform draw).
- **Multiplicity stratum isolation:** `stratum_stats`, `stratum_epoch`, DSR, and BH-FDR
  are strictly keyed by `(family, scope_id)` (`sift/registry/__init__.py`,
  `sift/gauntlet/runner.py`). `lead_lag` never pools into `pairs` strata.

## 2. Statistical Controls & Gauntlet Gates

- **Confounder controls (strictly inside each window, zero look-ahead):**
  1. Point-in-time leave-two-out cross-sectional demeaning against equal-weight active PIT mean return `r_M,t` on the aligned calendar grid (`NaN` whenever active breadth `N_t < 10`).
  2. Leader daily AR(1) pre-whitening aggregated over horizon `W` (`u_{A,t} = r_{A,t} - phi_hat_A r_{A,t-1}`, `x_t = sum_{k=0}^{W-1} u_{A,t-k}`).
  3. Follower own-lag control `b_t = R_B,t^(W)` (and `r_{B,t}` for `W > 1`).
  4. In-window Berger (1982) Intersection-Union Test combining causal Granger prediction (`Z_pred`) and one-step FWL contemporaneous-controlled structural transmission (`Z_struct = [Z_pred, r_{A,t+1}, ..., r_{A,t+H}]`) strictly inside estimation/formation windows (OOS remains 100% causal), eliminating both `F-LEADLAG-CONTEMP` across all `W` and two-step generated-regressor SE bias without multiplicity inflation.
- **S0:** 5 pre-registered synthetic fixtures (`F-LEADLAG`, `F-LEADLAG-CONTEMP`,
  `F-LEADLAG-REGIME`, `F-LEADLAG-DELIST`, `F-LEADLAG-NULL`) + real-data finite-bar,
  non-degenerate variance (`sigma > 1e-8`), and stale-quote (`< 0.25`) sanity gate;
  `s0.detail` records only non-directional allowlisted sanity fields.
- **S1:** Newey–West HAC `|t_HAC(gamma_hat)| >= 2.0` (`lag = max(H - 1, nw_lag(T))`).
- **S2 & Bronze anti-flood floor (Owner Decision #5, amended in `docs/cards-decks-amendment-v4.5.md` §1.3):** Exact Berger IUT block-permutation null (`B = 1000`, `PCG64`, block `b = max(5, ceil(T^(1/3)))`) permuting pre-whitened leader innovation `x_t` while holding follower `y` and `Z_pred`/`Z_struct` fixed, computing separate marginal p-values `max(p_perm_pred, p_perm_struct)` (and `1.0` when slopes disagree); stage pass requires `p_perm <= 0.05`. Because `lead_lag` uses the same `|t_HAC(gamma_hat)|` at S1 and S2, minting a Bronze card additionally requires `p_perm <= 0.01`, OOS `net SR_ann > 0`, AND (under `v4.5`) `t_net_robust >= 1.0` at S4; otherwise the trial is killed at `bronze_floor_not_met` (counted in the multiplicity ledger with zero card minted).
- **S4 (scored, market-neutralized follower return gating, amended in `docs/cards-decks-amendment-v4.5.md` §1.2):** Continuous-position walk-forward OOS slice `net[formation:]` (no warmup zeros or block-boundary drops);
  primary return `p_k * r_tilde_{B,k+1}` with causal PIT follower `adv_vol_v1` half-spread (`[1.5, 100.0]` bps from trailing-window median USD `dollar_volume` and return volatility, falling back automatically to corrected `1×` Roll half-spread `[1.0, 100.0]` bps when `dollar_volume` is absent) + `1.0` bps market-hedge leg floor; non-normal/HAC `sharpe_t_nonnormal_hac` (`t_net_robust`)
  at `lag = max(H - 1, nw_lag(T))` and `T_eff = min(effective_sample_size, T)` (`net SR > 0`, `t_net_robust >= tau_cal(scope)`,
  `MinTRL <= T_eff`).
- **S3:** Mint-time admission gate `DSR >= 0.95` (excluding trial's own S2 p-value from BH-FDR double-counting) + `BH-FDR q = 0.10` strictly within `("lead_lag", scope_id)` using frozen A.3 `n_eff`.
- **S5 (automatic, full strength):** Re-runs S2, S4 (HAC), CSCV PBO (`S=16` over 9-point
  `S5_VARIANT_GRID_LEAD_LAG`, trimming `max(formation)` warmup bars and strictly excluding any 252-bar frozen holdout), and S3 at `registry_depth` (`T = 4032`, delist-masked,
  `|t_net| >= 3.0`, `PBO <= 0.5`).

## 3. Compliance & Kill-Switch

- Public/general APIs, card faces, PNGs, SSE streams, telemetry, and off-platform alerts
  carry **zero tickers, zero slopes (`gamma_hat`), zero signs (`sgn(gamma_hat)`,
  `sgn(z_k)`), and zero P&L** — magnitude-only `current_abs_z` (`|z_k|`).
- Owner-only Private Spec (`v4.2 §5.1`) exposes only `[{"role": "leader", "symbol": ...},
  {"role": "follower", "symbol": ...}]`, non-price parameters, survival facts, and
  magnitude-only `|z_k|` — never `gamma_hat`, never sign/direction, never raw prices.
- Feature flag: `family_lead_lag`, kill-switch env `SIFT_FAMILY_LEAD_LAG=0` (fail-closed).

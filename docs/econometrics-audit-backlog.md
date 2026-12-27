# Econometrics, Data Hygiene & Ops Audit Backlog

> [!IMPORTANT]
> **Prepared for Carbon's adversarial econometrics pass.** Every item below was uncovered during Blocks 1–2 real-data execution against the `2026-11-25` PIT Top-1,000 US common-stock warehouse (`d56a637048c5c9476fa1aaf12c8321b5aac5c81a32a4d3621b0eb7852d514ce0`). Per `docs/GOVERNANCE.md` §4, **no pre-registered gauntlet threshold or cost bound has been altered retroactively**; all econometric fixes must go through a versioned spec update and apply strictly to future runs. Strictly aggregate — zero ticker symbols, zero directional calls, zero raw market bars.

## Summary Index

| ID | Priority | Area | Primary Files | Status |
| --- | --- | --- | --- | --- |
| `ECON-01` | **P1** | S4 Roll half-spread 2× formula error + daily-window sampling bias | `sift/gauntlet/stats.py`, `sift/gauntlet/lead_lag.py`, `sift/gauntlet/config.py` | **Resolved in `v4.5`** (`adv_vol_v1` + `1×` Roll fallback + Decision #5 `t_net_robust >= 1.0`) |
| `ECON-01b` | **P1** | `pairs` S4, CSCV PBO & S5 unwired `100 bps` placeholder asymmetry | `sift/gauntlet/runner.py`, `sift/web/decks_api.py` | **Resolved in `v4.5`** (symmetric `adv_vol_v1` wiring) |
| `ECON-02` | **P2** | Null calibration scale (`B = 2,000`), Whittle DC bridge-pinning & S6 `t_net_robust` | `scripts/run_null_calibration.py`, `sift/gauntlet/s6.py` | **Resolved in `v4.5`** (`0 / 2,000` across `62,000` draws; `unpin_dc=True`; S6 `t_net_robust`) |
| `ECON-03` | **P2** | S4 `StageResult` unit mismatch, `pairs` Bronze / S6 intake, negative-SR PBO, `25Y` warmup | `sift/gauntlet/runner.py`, `sift/cards/*`, `sift/decks/*`, `web/dsr-calculator.js` | **Resolved in `v4.5`** (`threshold = tau_sr_ann`, signed-$t$, PBO guards, Ranked Deck `sr_ann > 0`, `25Y` warmup verified leak-free) |
| `ECON-04` | **P2** | `pairs` S4 block-boundary position reset & unpaid block-end liquidation | `sift/gauntlet/stats.py`, `sift/gauntlet/runner.py` | **Resolved in `v4.5`** (`continuous=True` on canonical horizon scopes) |
| `ECON-06` | **P1** | `pairs` S1 discovery-screen split-brain (passive `diff(spread)` vs active gross returns) | `sift/web/mining.py`, `sift/engine/first_run.py`, `scripts/run_*.py` | **Resolved in `v4.5`** (unified onto active `pairs_strategy_returns["gross"][formation:]`) |
| `ECON-07` | **P2** | CSCV PBO odd-$N$ (`K = 5`, `N = 9`) exact-median upward bias + vectorization | `sift/gauntlet/stats.py`, `web/dsr-calculator.js` | **Resolved in `v4.5`** (`0.5` untied odd-$N$ median weight; `1.0` tied fail-closed; ~300× speedup) |
| `DATA-01` | **P1** | Ingestion-time calendar-breadth validator + internal `< 90d` halt gap audit | `sift/web/mining.py`, `scripts/validate_warehouse.py`, `sift/engine/nightly.py` | **Verified** (load + nightly guards active; `< 90d` internal gaps affect `19 / 1,000` stocks, `0.5–0.8%` horizon delta) |
| `OPS-01` | **P2** | Panel-load peak RSS jump (`0.96 GB → 2.22 GB`) | `sift/web/mining.py`, `data/warehouse.py` | **Resolved in `v4.5`** (column-pruned NumPy `searchsorted` scatter: true `VmHWM = 0.724 GB`, steady `VmRSS = 0.507 GB` for both price + DV panels) |
| `CODE-01` | **P3** | Sector constant naming drift (`GICS_SECTORS` vs `SECTOR_BUCKETS`) | `sift/decks/__init__.py`, `data/sectors.py`, `sift/web/compliance.py` | Open (cleanup) |

---

## `ECON-01` [P1] — S4 Roll Half-Spread 2× Formula Error + Daily-Window Sampling Bias

- **Locations:** `sift/gauntlet/stats.py:799-849` (`estimate_half_spread_bps_roll`, `roll_half_spread_bps_window`), consumed by `sift/gauntlet/stats.py:755-796` (`apply_costs`) and `sift/gauntlet/lead_lag.py:784-837`.
- **Two compounding defects:**
  1. **2× formula error:** Under Roll (1984), $S = 2\sqrt{-\operatorname{cov}(\Delta p_t, \Delta p_{t-1})}$ is the **full** bid-ask spread, so the **half-spread** is $\sqrt{-\operatorname{cov}}$. Line 848 computes `est = 2.0 * math.sqrt(-c) * 1e4` and returns it as `half_spread_bps`. `apply_costs` then charges `half_spread_bps` on entry **and** again on exit (`dpos = 1` each way), charging **2× the full Roll spread** (4× half-spread).
  2. **Daily-window sampling bias (`formation = 120`):** On liquid Top-1,000 US common stocks (~2% daily return volatility), the sampling standard error of lag-1 sample autocorrelation over 120 daily bars is $\text{SE} \approx 1/\sqrt{120} \approx 0.091$. Pure sampling noise produces negative sample covariance in roughly half of formation windows; plugging that noise into `2.0 * sqrt(-c)` yields `40–120 bps` per side even when the true NBBO half-spread is `~1–5 bps`.

### Empirical impact on Block 2's `41` real `lead_lag` S2-pass trials (`v44_baseline.db`)

All `41` `lead_lag` trials that passed S2 (`p_perm <= 0.05` out of `800` uniform-random directed trials — `5.13%`, matching pure chance `5.0%`; `7/800 = 0.88%` passed `p_perm <= 0.01`, matching `1.0%`) were killed at `bronze_floor_not_met`. Re-evaluating the exact same walk-forward signals across cost assumptions gives:

| Cost assumption (OOS walk-forward, `n = 41`) | Trials `> 0` | Min SR | P25 SR | Median SR | P75 SR | Max SR | Median `t_HAC` | Max `t_HAC` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gross (`0 bps`) | `28 / 41` | `-0.451` | `-0.047` | `+0.212` | `+0.319` | `+1.192` | `+0.563` | `+2.623` |
| `2 bps` follower + `1 bp` hedge | `21 / 41` | `-0.575` | `-0.196` | `+0.068` | `+0.185` | `+0.965` | `+0.282` | `+2.149` |
| `5 bps` follower + `1 bp` hedge | `13 / 41` | `-0.697` | `-0.357` | `-0.090` | `+0.083` | `+0.736` | — | — |
| Current S4 (`Roll + 1 bp` hedge) | **`0 / 41`** | `-3.867` | `-2.716` | **`-2.135`** | `-1.777` | `-0.571` | **`-7.538`** | `-1.702` |
| Frozen `252`-bar holdout (gross, `0 bps`) | `21 / 41` | `-2.619` | `-0.769` | `+0.068` | `+0.758` | `+2.434` | — | — |

- **Charged `Roll hs_B` across the 41 trials:** min `1.0 bps` (floor), p25 `1.0 bps`, **median `42.5 bps`**, p75 `62.2 bps`, **max `90.5 bps` per side** (`85–181 bps` round-trip). Active position fraction: median `0.110` (`p25 = 0.095`, `p75 = 0.121`, `max = 0.148`).
- **Frozen holdout check (Roll net):** only `3/41 > 0`, median `-3.100`, max `+1.026`.
- **Top 7 with `p_perm <= 0.01`:** `0/7` cleared `tau_cal` even at `0 bps` gross (`max gross t_HAC = +1.93`, `max 2 bp t_HAC = +1.49`, `5/7` had `2 bp SR > 0` — i.e., `5/800 = 0.63%` Bronze candidates under `2 bp`, with `0` Silver/Gold/Platinum or `validated-green`). Strongest `p_perm = 0.0010` (`25Y`) had `gross SR = +0.361 (t=+1.89)`, `2 bp SR = +0.159 (t=+0.83)`, `5 bp SR = -0.044`, and `Roll SR = -3.867 (hs = 70.6 bps)`.
- **Interpretation:** None of these 41 random trials were missed `validated-green` edges — Decision #5 (`p_perm <= 0.01` and `net SR > 0`) did its job. However, a **`~2.2–4.2` annualized Sharpe over-charge** makes it nearly impossible for even a genuine `lag_bars = 1` lead-lag edge (e.g., `gross SR = +1.5` to `+2.0`) to clear S4 or Decision #5's `net SR > 0` floor.
- **Note on failure split:** `34/41` failed *both* `p_perm <= 0.01` and `net SR > 0`; `7/41` failed `net SR > 0` only; `0/41` failed `p_perm <= 0.01` only. On the phase-randomized `5Y` null (`11/200` S2 passes): `9/11` failed both, `2/11` failed `net SR > 0` only, `0/11` failed `p_perm <= 0.01` only.

### Adversarial questions for Carbon
1. Confirm the `2.0 *` full-spread vs half-spread bug in `sift/gauntlet/stats.py:848` and check whether any other caller expects the full spread.
2. Evaluate replacing daily 120-bar Roll with a daily-OHLC/volume-appropriate estimator using fields already present in the PIT warehouse (`open`, `high`, `low`, `close`, `dollar_volume`) — e.g., Corwin–Schultz (2012), Abdi–Ranaldo (2017), or an ADV-tiered half-spread table with a conservative floor — and quantify sampling bias at `formation ∈ {60, 120, 252}`.
3. Quantify `pairs` sensitivity to the 2× Roll bug (lower turnover than `lag_bars = 1`, but still hit on every leg entry/exit).
4. Re-measure Decision #5's pure-noise Bronze mint rate (`p_perm <= 0.01` AND `net SR > 0`) at `B >= 2,000` under the corrected cost model across `lag_bars ∈ {1, 2, 5}` (spec target: `~0.1–0.4%`).
5. Specify the versioned rollout under `docs/GOVERNANCE.md` §4 (new engine/cost-model version identifier, no retroactive re-scoring of prior ledgers).

### Carbon Audit & `v4.5` Resolution (`2026-12-26`, `docs/cards-decks-amendment-v4.5.md` §1)
- **Confirmed `2×` Roll bug + `ECON-01b` `pairs` placeholder asymmetry:** `roll_half_spread_bps_window` returned full round-trip spread $2\sqrt{-\hat{c}}\cdot 10^4$ (`median = 44.98 bps` at $F = 120$, temporal IQR `107.79 bps`, `47.50 bps` on `\$329M/day` mega-caps), while `GauntletRunner.run_gauntlet` omitted `half_spreads` on `pairs` (`100.0 bps` per leg placeholder). Removing `2×` alone (`1×` Roll) still charged median `22.49 bps` (`0 / 41` random `lead_lag` trials with `SR > 0`) due to daily autocovariance sampling root-noise.
- **Approved `v4.5` fix (`ENGINE_VERSION = "v4.5"`, forward-only):**
  1. Added causal PIT dollar-volume + return-volatility half-spread `adv_vol_half_spread_bps_window` ($\operatorname{clip}(1.0 + 0.012\,\sigma_{\text{bps},F}(\$50\text{M}/\max(\text{ADV}_F,\$0.25\text{M}))^{0.40},\; 1.5,\; 100.0)$, `F = 120` median `2.65 bps`, temporal IQR `1.03 bps`, strictly monotone `2.08 → 2.53 → 2.98 → 3.69 bps` across ADV quartiles), wired symmetrically across `pairs` and `lead_lag` S4, CSCV PBO, S5, and S6 component reconstruction.
  2. Repaired `roll_half_spread_bps_window` to `1×` $\sqrt{-\hat{c}}\cdot 10^4$ as the automatic price-only fallback when `dollar_volume` is absent.
  3. Added `t_net_robust >= 1.0` (`LEAD_LAG_BRONZE_T_ROBUST_MIN = 1.0`) to `lead_lag` Decision #5 so pure-noise Bronze minting under realistic spreads stays inside the pre-registered `0.1%–0.4%` band (`0.15%–0.35%` across `B = 2,000`, `0 / 10,000` Silver+).

---

## `ECON-02` [P2] — Null Calibration Scale (`B >= 2,000`) & S6 Cost-Proxy Calibration

- **Locations:** `scripts/run_null_calibration.py`, `sift/gauntlet/config.py:205-209`, `sift/gauntlet/s6.py`.
- **Findings from Block 2 (`B = 200`, `s2_B = 1000`, `K_deck = 10`, `n_pool_stocks = 385`):**
  1. **CI width / FDR upper bound:** All 4 Experiment A card null configs and all 3 Experiment B zero-mean S6 deck null configs achieved `0/200` joint false passes. However, `0/200` yields a 95% Wilson CI upper bound of **`0.018846`**, which implies worst-case FDR bounds of `0.9592–0.9741` at prior `pi = 0.001`, `0.8242–0.8824` at `pi = 0.005`, `0.6999–0.7887` at `pi = 0.010`, and `0.3092–0.4173` at `pi = 0.050` (power `0.50–0.80`). Tightening `p_null_hi < 0.002` requires `B >= 2,000` draws per config.
  2. **DC-bin drift confound (fixed in calibration script):** Leaving `spec_rand[0]` intact in FFT phase randomization produced `net_sr > 0 = 200/200`, `|t_net| >= tau = 164/200`, and `41/200` joint S6 passes at `25Y` purely from historical US equity drift. Setting `spec_rand[0] = 0.0` (`zero_mean = true`) eliminated the confound (`0/200` passes, `0/200` `|t_net| >= tau`).
  3. **S6 cost-proxy drag on single-stock nulls:** Even with `zero_mean = true`, `net_sr > 0` sat at only `15/200` (`5Y` pre-reg), `17/200` (`25Y` pre-reg), and `21/200` (`5Y` exploratory `tau = 3.0`) rather than `~100/200`, because `S6_HALF_SPREAD_PROXY = max(liquidity_concentration, dispersion)` (`S6_LIQUIDITY_K_STALE = 60.0 bps`, `S6_HALF_SPREAD_K = 0.25`) is applied to raw single-stock volatility profiles on monthly rebalancing.

### Adversarial questions for Carbon
1. Run `B >= 2,000` null draws per config (observation-only) for both Experiment A (cards, including `lead_lag` at `25Y` and `lag_bars ∈ {2, 5}`) and Experiment B (S6 decks) once `ECON-01` is characterized.
2. Evaluate S6 null calibration under (a) zero costs, (b) strategy-level (lower-dispersion) return proxies matching real minted card returns, and (c) correlated survivor baskets (since real decks are built from surviving cards sharing factor exposure and overlapping names, not independent random stocks).
3. Audit `sift/decks/service.py::_deck_pbo` (`CSCV S = 10` at `5Y`, `S = 16` at `25Y`) for selection bias or degeneracy when `K = 5` vs `K = 10..100` and when `net_sr <= 0`.

### Carbon Audit & `v4.5` Resolution (`2026-12-26`, `docs/cards-decks-amendment-v4.5.md` §4 & §6)
- **`B = 2,000` empirical calibration (`62,000` total trials):** Recorded **`0 / 2,000`** false passes across all `9` Experiment A card configs (`18,000` trials across `pairs` and `lead_lag` `5Y`/`25Y`, `lag_bars ∈ {1, 2, 5}`) and all `22` Experiment B S6 configs (`44,000` trials across pre-registered costs, zero-cost stress, strategy-level dispersion proxies, moving-block bootstrap, and $\rho = 0.50$ correlated baskets with $N_{\text{eff}} = 4.5$), tightening the 95% Wilson CI upper bound $10\times$ from `0.018846` to **`0.001917`** (`< 0.002`).
- **DC-bin bridge-pinning root cause & fix (`unpin_dc=True`):** Setting `spec_rand[0] = 0.0` directly on the $T$-bar window pinned finite-sample $\sum_{t=0}^{T-1} R_{t,j} \equiv 0$, forcing deterministic `-1.0` IS/OOS sum correlation (`PBO = 1.0000`) and negative buy-and-hold bridge covariance even at `0 bps`. Drawing Whittle low-frequency DC power (`phase_randomize_returns(..., zero_mean=True, unpin_dc=True)`) restores `net_sr > 0 ≈ 50%` and `pbo <= 0.50 ≈ 51–55%` with `0 / 2,000` joint false passes.
- **CSCV odd-$N$ untied median fix (`ECON-07`) & S6 `t_net_robust`:** Vectorized `stats.cscv_pbo` (~300× speedup) and weighted untied odd-$N$ exact OOS medians (`n_tied == 1` and `2 * n_better + 1 == N`) by `0.5` in both Python and `web/dsr-calculator.js` (keeping tied degenerate medians `n_tied > 1` fail-closed at `1.0`), reducing exchangeable-null $\mathbb{E}[\text{PBO}]$ from `0.6266 → 0.5284` at `K = 5` and `0.5774 → 0.5231` at `N = 9`. Upgraded canonical-horizon S6 `deck_gauntlet` to `sharpe_t_nonnormal_hac` (`t_net_robust >= tau_cal`).

---

## `ECON-03` [P2] — Gauntlet Accounting, Bronze Asymmetry & Edge Semantics

Four concrete structural issues found while auditing Block 2's SQLite ledgers:

1. **`run_s4` unit mismatch (`sift/gauntlet/runner.py:547-550`):**
   `StageResult("s4", ..., statistic=sr_ann, threshold=tau, ...)` stores **annualized Sharpe** (`sr_ann`) in `statistic` and **`tau_cal`** (a `t_net` hurdle) in `threshold`. On Block 2's sole survivor (`trial-000800`, `pairs`, `horizon_25y_top1k`), `statistic = -0.538068` and `threshold = 3.0`, whereas the actual `t_net` inside `detail_json` was **`-2.690338`** (with `t_net_robust = -2.690338`, `pbo = 0.781896`, `subwindow_n_positive = 1/5`). This unit mismatch already caused `sr_ann` to be mislabeled as `t_net` in Block 2's first report draft. Audit every downstream consumer of `stage_result.statistic` for `stage = 's4'`, including `ledger.update_var_stat` (`sr_ann` vs per-bar `sr_bar` scaling in `V_stratum` and DSR).
2. **Bronze minting asymmetry between `pairs` and `lead_lag` (`sift/gauntlet/runner.py:1308-1324`, `sift/cards/__init__.py:72-80`):**
   `lead_lag` enforces Decision #5 (`p_perm <= 0.01` AND `sr_ann > 0`), killing cost-negative trials at `bronze_floor_not_met`. By contrast, `pairs` mints a Bronze `on-watch-amber-s4-evidence` card on S0–S2 pass even when S3 and S4 fail badly — e.g., `trial-000800` minted Bronze with `sr_ann = -0.5381`, `t_net = -2.6903`, `DSR = 2.50e-8`, and `pbo = 0.7819`. Carbon should assess whether `pairs` Bronze should stay S0–S2 (honest raw discovery log) or symmetrically require `sr_ann > 0` (and document the rationale).
3. **Negative-Sharpe CSCV PBO artifact:**
   On the strongest `lead_lag` killed trial (`p_perm = 0.0010`, `sr_ann = -3.8800`, `t_net = -13.9118`, `subwindow = 0/5`), `detail_json["pbo"]` reported **`0.0`**, because CSCV ranks the *least-negative* configs consistently across splits. Carbon should verify that `pbo <= 0.50` is **never** presented or evaluated as a pass signal unless `net_sr > 0` (check `v42.s4_passed`, `sift/cards/face.py`, `sift/decks/`, and UI badges/tooltips).
4. **`25Y` `lead_lag` warmup asymmetry (`scripts/run_v44_baseline_sweep.py:1209`, `sift/gauntlet/runner.py`):**
   In the `2026-11-25` vintage (`6,514` discovery bars after dropping `2001-09-11` and locking a `252`-bar holdout), `horizon_25y_top1k` (`T = 6,300`) has only `214` trailing warmup bars available — less than the `252`-bar maximum `formation` inside `S5_VARIANT_GRID_LEAD_LAG`. The sweep caps warmup via `wb = min(valid_disc.shape[0] - req_bars, max_form)`. Verify whether clipping the `formation = 252` variant on `25Y` introduces any subtle lookback or alignment asymmetry vs `5Y`/`10Y`/`15Y`.

### Carbon Audit & `v4.5` Resolution (`2026-12-26`, `docs/cards-decks-amendment-v4.5.md` §§2–5)
1. **S4 `StageResult` units & `V_stratum`:** Verified `Ledger.update_var_stat` already divides `sr_ann` by $\sqrt{252}$ (sound per-bar `V_stratum` / DSR units). Aligned `StageResult("s4").threshold` to annualized Sharpe units $\tau_{\text{SR,ann}} = \tau_{\text{cal}} / \sqrt{T / 252}$ while preserving `detail["tau_cal"] = tau_cal` and `detail["tau_sr_ann"] = tau_sr_ann`.
2. **`pairs` S1 unification (`ECON-06`), continuous WF (`ECON-04`), & Ranked Deck filter:** Unified `first_run.py`, `run_v44_baseline_sweep.py`, `run_null_calibration.py`, and `run_validation_suite.py` onto active causal strategy S1 returns (`pairs_strategy_returns(..., formation=formation)["gross"][formation:]`), enabled `continuous=True` cross-block walk-forward on canonical horizon `pairs` trials, preserved `pairs` S0–S2 Bronze as a raw cointegration record, and added `s4_sr_of` filtering in `ranked_membership` / `DeckService.register_ranked` so Bronze cards with recorded `sr_ann <= 0` cannot enter S6 Ranked Decks.
3. **Signed-$t$ & negative-SR PBO guards:** Enforced signed positive $t \ge \text{hurdle}$ (replacing `abs(t)`) in `tier_from_stats`, `meets_tier_bar`, and `deck_rank_from_stats`; suppressed `s4_pbo` on public card faces/PNGs whenever S4 net Sharpe is non-positive; added an amber `NON-POSITIVE SHARPE` warning badge in `web/dsr-calculator.js` when all CSV columns have mean $\le 0$.
4. **`25Y` `lead_lag` `214`-bar warmup:** Verified **100% leak-free** (`trim = max(wb=214, max_form=252) = 252` aligns all 9 CSCV grid columns onto the identical pure-OOS `6,262`-bar slice `[252:6514]` with zero warmup-zero contamination).

---

## `DATA-01` [P1] — Ingestion-Time Calendar-Breadth Guard & Warehouse Asset Scope

- **Locations:** `sift/web/mining.py:660-683` (`_drop_rogue_calendar_dates`), `scripts/run_validation_suite.py:397-400`, `scripts/validate_warehouse.py`, `data/universe.py`, upcoming Block 3 `sift/engine/nightly.py`.
- **What happened:** In the `2026-11-25` PIT Top-1,000 warehouse, a single constituent printed a stray vendor bar on `2001-09-11` (US markets closed; `active_count = 1` vs min `480` and median `622` across the remaining `6,766` trading dates). Because `_load_delist_preserving_panel` builds a union calendar and `common_valid_window` stops at any internal `NaN`, **392 of 393** full-depth constituents truncated from `6,514` discovery bars to `6,088` (`< 6,300`), collapsing `horizon_25y_top1k` to `1` constituent and forcing `validation_suite`'s `25Y` admission epoch to `raw_fallback`.
- **Current mitigation:** Load-time `_drop_rogue_calendar_dates(panel)` drops dates with finite count `< max(2, ceil(0.05 * median_breadth))` when `n_symbols >= 10`. Restored `372` active discovery constituents (`384` disc.-end valid, `18` delisted) and recovered delisted counts on `5Y` (`167→172`), `10Y` (`111→114`), and `15Y` (`74→81`).
- **Remaining gap:** Add an **ingestion-time** low-breadth calendar check + anomaly report/quarantine to `scripts/validate_warehouse.py` and Block 3 `sift/engine/nightly.py` so stray closure bars are caught and logged before serving. Also check whether single-stock internal gaps (e.g., trading halts) trigger silent truncation in `common_valid_window`.
- **Warehouse scope note:** `data/warehouse/eod/US/` holds **US common stocks only** (`50,960` symbols, `2000-01-03` to `2026-11-25`). ETFs, commodity spot, indices, and intraday futures are absent (`C1`–`C4`, `D1`, `D3` honestly marked `unavailable_in_common_stock_vintage`; common-stock ticker collision with crude oil spot guarded in `scripts/run_validation_suite.py`).
- **Carbon audit verification (`2026-12-26`):** After `_drop_rogue_calendar_dates` (and the ingestion/nightly calendar-breadth checks in `scripts/validate_warehouse.py` and `sift/engine/nightly.py`), only `19 / 1,000` PIT constituents (`12` active, `7` delisted) carry internal `< 90d` `NaN` gaps (`median = 2` bars, `max = 17` bars), shifting active horizon eligibility by only `3–4` constituents (`0.5–0.8%`). `common_valid_window` fail-closed truncation is retained unchanged.

---

## `OPS-01` [P2] — Panel-Load Peak RSS (`0.96 GB → 2.22 GB`)

- **Locations:** `sift/web/mining.py:660-735`.
- **Root cause:** `_drop_rogue_calendar_dates` calls `panel.to_numpy(dtype=float)` to count finite rows, then slices `panel.loc[keep]` (copying the DataFrame), and `_load_delist_preserving_panel` calls `panel.to_numpy(dtype=float)` again immediately afterward. On `1,000 × 6,766`, peak RSS jumped from `~0.96 GB` to **`2.2236 GB`** on both `run_v44_baseline_sweep.py` and `run_null_calibration.py`.
- **Block 3 fix:** Convert `panel` to a single `float64` NumPy array once, compute `keep` row mask directly on `arr`, filter `arr = arr[keep]`, and drop `panel` / `frames` before running downstream analytics. Keep Hetzner host RAM sized at `>= 4–8 GB` for concurrent web + nightly headroom.
- **Carbon `OPS-01b` resolution (`v4.5`, `2026-12-26`):** Updated `data/warehouse.py::read_parquet` with optional `columns` pruning and refactored `sift/web/mining.py::_load_delist_preserving_panel` (including `return_dollar_volumes=True`) to read only `["date", "adjusted_close"]` (`+ "dollar_volume"`) into compact NumPy arrays and scatter via `np.searchsorted` into preallocated `(T, N)` `float64` matrices without materializing a 1,000-Series `pd.DataFrame`. Direct `/proc/self/status` measurement on the full `6,766 × 1,000` PIT warehouse (`prices` + `dollar_volumes`) records **`VmHWM = 0.7241 GB`** and steady-state **`VmRSS = 0.5070 GB`** (note: Linux `getrusage(RUSAGE_SELF).ru_maxrss` inherits a parent daemon's high-water mark across `fork`/`exec`, explaining why child scripts previously echoed `> 2.0 GB` via `ru_maxrss`).

---

## `CODE-01` [P3] — Sector Naming Drift (`GICS_SECTORS` vs `SECTOR_BUCKETS`)

- **Locations:** `sift/decks/__init__.py`, `data/sectors.py`, `sift/web/compliance.py`, `sift/web/decks_api.py`.
- **Detail:** `sift/decks/__init__.py` uses `GICS_SECTORS` while `data/sectors.py` and `sift/web/compliance.py` use `SECTOR_BUCKETS`; `sift/web/decks_api.py` currently translates cleanly between them. Unify under a single canonical export when touching decks next.

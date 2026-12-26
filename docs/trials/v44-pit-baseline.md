# v4.4 Point-in-Time Empirical Baseline & Null Calibration

> [!IMPORTANT]
> **Observation only (`docs/GOVERNANCE.md` §4).** Pre-registered v4.4 gauntlet thresholds (`tau`, horizons, permutation counts, DSR bar, PBO bar, cost bounds, and Decision #5 Bronze anti-flood floor) were **not** loosened, retuned, or adjusted based on these runs. **SIFT does not trade.** All results below are strictly aggregate across the point-in-time (PIT) Top-1,000 US common-stock universe; zero ticker symbols, zero directional calls, and zero raw market bars are published here.

## 1. Provenance & Reproduction

| Field | Detail |
| --- | --- |
| Base commit | `836d68e` (`836d68e6a7be`, PR `#76`) + uncommitted Block 2 fixes on `feat/block2-empirical-validation` (see §2) |
| Warehouse vintage | `d56a637048c5c9476fa1aaf12c8321b5aac5c81a32a4d3621b0eb7852d514ce0` |
| PIT snapshot (`asof`) | `2026-11-25` (`top1000_pit_2026-11-25.parquet`, `6,766` trading dates, `6,514` discovery + `252` frozen holdout) |
| Vendor / API usage | Validated local EODHD PIT US common-stock warehouse — zero external API calls |
| Host | 2 vCPU, `3.7 GB` RAM + `4 GB` swap, Python `3.14.4` |
| Validation suite run | `val-20261225T160727Z` (`95.76 s`, finished `2026-12-25T16:09:03Z`) |
| Baseline sweep run | `248.89 s`, peak RSS `2.2236 GB` (finished `2026-12-25T16:13:21Z`) |
| Null calibration run | `482.31 s`, peak RSS `2.2236 GB` (finished `2026-12-25T16:21:31Z`) |
| RNG policy | `PCG64` with deterministic per-trial seed masking (`& 0x7FFFFFFFFFFFFFFF`) |

Note on peak RSS: after adding `_drop_rogue_calendar_dates` (which copies the panel slice once during loading), peak RSS rose from `~0.96 GB` to `2.22 GB` on the 1,000-symbol × 6,766-date panel and stayed flat thereafter. Provision at least `4 GB` RAM (or optimize to in-place row masking) for nightly production runs.

### Exact reproduction commands

```bash
# 1. Validation suite (S0 golden fixtures, D2 decay honesty, 12-pair control panel, 200-seed shuffled controls, reproducibility)
.venv/bin/python scripts/run_validation_suite.py \
  --warehouse data/warehouse \
  --universe data/warehouse/universe/top1000_pit_2026-11-25.parquet \
  --out-dir trials/validation --s2-B 1000 --n-shuffled 200

# 2. v4.4 multi-horizon PIT baseline sweep (4 horizons x 2 families x 200 trials = 1,600 trials)
.venv/bin/python scripts/run_v44_baseline_sweep.py \
  --warehouse data/warehouse \
  --universe data/warehouse/universe/top1000_pit_2026-11-25.parquet \
  --out-dir trials/v44_baseline --max-pairs 200 --s2-B 1000 --holdout-bars 252 --seed 42 --fresh

# 3. Empirical null calibration (Experiment A: 4 x 200 card nulls; Experiment B: 3 x 200 zero-mean S6 deck nulls)
.venv/bin/python scripts/run_null_calibration.py \
  --warehouse data/warehouse \
  --universe data/warehouse/universe/top1000_pit_2026-11-25.parquet \
  --out-dir trials/calibration --B-card 200 --B-deck 200 --s2-B 1000 --K-deck 10 --seed 2026
```

Raw JSON/CSV reports and isolated SQLite ledgers live in gitignored `trials/`.

## 2. Data Integrity & Methodology Findings Fixed Before Final Run

Running real PIT data end-to-end surfaced two defects that synthetic unit tests did not trigger. Both were fixed cleanly without touching any pre-registered statistical threshold:

1. **P0 panel-loader defect — single stray bar on market-closure date (`2001-09-11`).**
   `sift/web/mining.py::_load_delist_preserving_panel` builds a union calendar across all 1,000 constituents. In the `2026-11-25` vintage, exactly **one** constituent carried a stray vendor bar on `2001-09-11` (US equity markets were closed). That single row (`active_count = 1`, vs minimum `480` and median `622` across the remaining `6,766` trading dates) inserted an internal `NaN` into all other `999` constituents. Because `common_valid_window` halts at any internal `NaN`, **392 of 393** full-depth constituents truncated from `6,514` discovery bars to `6,088` (`< 6,300`), collapsing `horizon_25y_top1k` to `1` eligible constituent and forcing `validation_suite`'s 25Y admission epoch into `raw_fallback`.
   **Fix:** Added `_drop_rogue_calendar_dates(panel)` in `sift/web/mining.py` (shared by `scripts/run_validation_suite.py`). For panels with `>= 10` constituents, any date whose finite count falls below `max(2, ceil(0.05 * median_breadth))` is dropped; smaller test fixtures (`< 10` constituents) are untouched. Dropping that single row restored `372` active discovery constituents (`384` valid at discovery end, `18` delisted) and upgraded `pairs:horizon_25y_top1k` admission epoch estimation from `raw_fallback` to `a3_avg_corr` (`384` spanning panel assets, `rho_bar = 0.324353`). It also restored previously truncated delisted constituents on `5Y` (`167 → 172`), `10Y` (`111 → 114`), and `15Y` (`74 → 81`).
2. **Methodological drift confound in S6 null calibration (Experiment B).**
   The initial FFT phase-randomization helper preserved the DC Fourier bin `spec_rand[0]`, retaining each US equity's positive 25-year historical drift. Testing an equal-weight basket of `10` drift-preserving equity series produced `net_sr_pos = 200/200` and `41/200` joint S6 passes on `horizon_25y_top1k` (`t_bar_only = 164/200`), measuring historical US equity market drift rather than a zero-mean strategy-null.
   **Fix:** Added `zero_mean: bool = False` to `phase_randomize_returns` (setting `spec_rand[0] = 0.0` while preserving all non-DC spectral power) and enabled `zero_mean=True` for Experiment B. Experiment A keeps uncentered components because spreads and cross-sectionally demeaned lead-lag subtract drift structurally.
3. **US common-stock vintage scope & symbol-collision guard.**
   `data/warehouse/eod/US/` holds US common stocks only (`50,960` symbols, `2000-01-03` to `2026-11-25`). Literature catalog entries requiring ETFs, commodity spot series, indices, or intraday futures (`C1`, `C2`, `C3`, `C4`, `D1`, `D3`) are honestly recorded as `unavailable_in_common_stock_vintage`. A common-stock ticker collision with crude oil spot is explicitly guarded in `scripts/run_validation_suite.py` so the common-stock file is never substituted for commodity spot.

## 3. Validation Suite Results

### 3.1 S0 synthetic golden calibration — `9/9` passed

| Fixture | Family | Result | Key observed check |
| --- | --- | --- | --- |
| `F-PAIR` | `pairs` | pass | `survivor` (`on-watch-amber`), `s0..s4` + `s3` pass |
| `F-REGIME` | `pairs` | pass | `survivor` (`on-watch-amber`), `s5` fail (`t_net = 0.8596`) |
| `F-DELIST` | `pairs` | pass | `n_delisted = 10`, `mask_ok = true`, `T_window_used = cut = 2016` |
| `F-NULL` | `pairs` | pass | `killed` at `s0`, `dsr_noise_n200 = 0.007985` |
| `F-LEADLAG` | `lead_lag` | pass | Forward `validated-green`; reversed direction `killed` at `s1` |
| `F-LEADLAG-CONTEMP` | `lead_lag` | pass | `abs_gamma_hat = 0.007474`, `killed` at `s1` |
| `F-LEADLAG-REGIME` | `lead_lag` | pass | `survivor` (`on-watch-amber`) |
| `F-LEADLAG-DELIST` | `lead_lag` | pass | Both leader and follower truncated at `T_window_used = 1500`, `survivor` |
| `F-LEADLAG-NULL` | `lead_lag` | pass | `killed` at `bronze_floor_not_met` |

### 3.2 Acceptance criteria A–E

| Criterion | Status | Evidence |
| --- | --- | --- |
| **A** — confirmed-in-window literature case | `na_etf_absent_in_common_stock_vintage` | `C1`, `C2`, `C3` require absent ETFs/indices; recorded honestly |
| **B** — decay honesty (`D2`) | **pass** | `D2` killed across every horizon and sub-window (table below); `0` `validated-green` |
| **C** — 200-seed block-shuffled real controls (`block_len = 12`, `s2_B = 1000`, `horizon_5y_top1k`) | **pass** | `pairs`: `s0=167, s1=22, s2=0, s3=0, green=0` (`0/200`, bound `0.1636`). `lead_lag`: `s0=200, s1=11, s2=9, s3=0, green=0` (`0/200`, bound `0.1636`). Wilson 95% CI `[0.0, 0.018846]` for both |
| **D** — regime/frequency mismatch (`C1`, `C4`) | honest unavailable | Both tagged `unavailable_in_common_stock_vintage` (absent commodity/sector ETFs and intraday futures bars) |
| **E** — reproducibility | **pass** | `ok = true`, `0` mismatches on 2 checked cases |

### 3.3 Catalog entry `D2` multi-horizon decay honesty

| Entry | Scope | Verdict | Killed at | Estimated half-life (bars) | S1 statistic (bar `2.0`) |
| --- | --- | --- | --- | --- | --- |
| `D2` | `horizon_5y_top1k` | `killed` | `s1` | `205.12` | `-0.2082` |
| `D2` | `horizon_10y_top1k` | `killed` | `s1` | `277.72` | `-0.4408` |
| `D2` | `horizon_15y_top1k` | `killed` | `s1` | `1077.32` | `1.6486` |
| `D2` | `horizon_25y_top1k` | `killed` | `s1` | `3914.65` | `1.8120` |
| `D2-2013-2018` | `horizon_5y_top1k` | `killed` | `s1` | `131.13` | `1.0288` |
| `D2-2016-2026` | `horizon_10y_top1k` | `killed` | `s0` | `null` (non-reverting) | pending |
| `D2-2023-2026` | `subwindow_diagnostic` | `killed` | `s1` | `1304.42` | `-1.4908` |

### 3.4 Economic-linkage common-stock control panel (aggregate, 12 candidates × 4 horizons = 48 rows)

| Family | Horizon | Executed | Insufficient history | Killed at `s1` | Killed at `s2` | Survivors |
| --- | --- | --- | --- | --- | --- | --- |
| `pairs` | `5Y` | `9` | `0` | `9` | `0` | `0` |
| `pairs` | `10Y` | `9` | `0` | `8` | `1` | `0` |
| `pairs` | `15Y` | `9` | `0` | `8` | `1` | `0` |
| `pairs` | `25Y` | `8` | `1` | `8` | `0` | `0` |
| `lead_lag` | `5Y`–`25Y` (`3` each) | `12` | `0` | `12` | `0` | `0` |

Totals: `47` executed (`45` killed at `s1`, `2` killed at `s2`, `0` survivors), `1` `insufficient_history` at `25Y`. Admission epochs all used `a3_avg_corr`: `panel_assets` = `654` (`5Y`), `551` (`10Y`), `475` (`15Y`), `384` (`25Y`).

## 4. v4.4 Multi-Horizon PIT Baseline Sweep (`1,600` Trials)

### 4.1 Universe eligibility (Top-1,000 PIT vintage, `252`-bar frozen holdout, `14` duplicate-cluster pairs excluded)

| Horizon | Disc. bars | Active (disc.) | Delisted (disc.) | Disc.-end valid | Active % of 1,000 | Total % of 1,000 | Active×Active pairs | Disc.-end pairs | Total contig. pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `5Y` | `1,260` | `638` | `172` | `655` | `63.8%` | `81.0%` | `203,203` | `214,184` | `327,635` |
| `10Y` | `2,520` | `537` | `114` | `552` | `53.7%` | `65.1%` | `143,916` | `152,075` | `211,572` |
| `15Y` | `3,780` | `462` | `81` | `475` | `46.2%` | `54.3%` | `106,491` | `112,575` | `147,153` |
| `25Y` | `6,300` | `372` | `18` | `384` | `37.2%` | `39.0%` | `69,006` | `73,536` | `75,855` |

### 4.2 Eight-stratum kill funnel & performance (`200` trials/stratum, `s2_B = 1000`, `seed = 42`)

Selection policy: `pairs` evaluates the top `200` non-duplicate pairs by `|corr|`; `lead_lag` draws `200` uniform-random directed pairs (`PCG64`).

| Family | Horizon | Eligible univ. pairs | Trials | S0 fail | S1 fail | S2 fail | Bronze floor kill | Survivors | Kill rate [Wilson 95% CI] | `n_eff` (`M=200`) | `rho_bar` | Mean unique wall (s) | Cache speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pairs` | `5Y` | `214,184` | `200` | `7` | `191` | `2` | `0` | `0` | `1.000 [0.981, 1.000]` | `148.88` | `0.2569` | `0.0239` | `243.5×` |
| `pairs` | `10Y` | `152,075` | `200` | `4` | `190` | `6` | `0` | `0` | `1.000 [0.981, 1.000]` | `136.80` | `0.3176` | `0.0540` | `551.6×` |
| `pairs` | `15Y` | `112,575` | `200` | `8` | `174` | `18` | `0` | `0` | `1.000 [0.981, 1.000]` | `133.79` | `0.3327` | `0.1116` | `1,386.8×` |
| `pairs` | `25Y` | `73,536` | `200` | `4` | `188` | `7` | `0` | **`1`** | `0.995 [0.972, 0.999]` | `135.45` | `0.3244` | `0.1152` | `918.6×` |
| `lead_lag` | `5Y` | `428,368` | `200` | `0` | `193` | `1` | **`6`** | `0` | `1.000 [0.981, 1.000]` | `194.68` | `0.0267` | `0.0434` | `474.1×` |
| `lead_lag` | `10Y` | `304,150` | `200` | `0` | `192` | `0` | **`8`** | `0` | `1.000 [0.981, 1.000]` | `193.93` | `0.0305` | `0.0714` | `511.8×` |
| `lead_lag` | `15Y` | `225,150` | `200` | `0` | `189` | `0` | **`11`** | `0` | `1.000 [0.981, 1.000]` | `192.85` | `0.0359` | `0.2005` | `2,476.4×` |
| `lead_lag` | `25Y` | `147,072` | `200` | `0` | `184` | `0` | **`16`** | `0` | `1.000 [0.981, 1.000]` | `195.16` | `0.0243` | `0.3908` | `3,622.4×` |

**Aggregate totals:** `1,600` trials → **`1,599` killed (`99.94%`)**, **`1` Bronze survivor** (`0` Silver, `0` Gold, `0` Platinum, `0` `validated-green`).

- **Sole survivor (`pairs`, `horizon_25y_top1k`, `trial-000800`, Bronze `on-watch-amber-s4-evidence`):**
  Passed S0 (estimated half-life `10.32` bars), S1 (`2.0128` vs bar `2.0`), and S2 (`p = 0.03996` vs `0.05` across `1,000` block perms). It **failed** S3 (`DSR = 2.50e-8` vs `0.95`, `n_eff = 135.45`, `rho_bar = 0.3244`) and **failed** S4 (`sr_ann = -0.5381`, `t_net = -2.6903` vs `3.0`, `pbo = 0.7819` vs `0.50`); S5 remained `pending`. On the frozen `252`-bar holdout it recorded `t_net = +0.3764` (`1/1` positive, inconclusive magnitude).
- **Decision #5 Bronze anti-flood floor validated on real data:**
  Across all four horizons, **`41/41`** `lead_lag` trials that passed S2 (`6` at `5Y`, `8` at `10Y`, `11` at `15Y`, `16` at `25Y`) were stopped by `bronze_floor_not_met` before minting a Bronze card.
- **S6 ranked decks (`s6_decks: []`):**
  Zero ranked S6 decks ran because the smallest fixed bucket (`k = 5`) requires at least `5` minted survivor cards in a matching bucket, and the `1,600`-trial sweep produced `1` survivor card total.
- **Skip-list cache latency:**
  Cached re-registration averaged `80–139 µs` per trial, delivering **`243.5×`–`3,622.4×`** speedups relative to fresh gauntlet runs.

## 5. Empirical Null Calibration (`B = 200`, `s2_B = 1000`, `K_deck = 10`)

Pool: `385` active full-depth US common-stock log-diff series (`pool_min_bars = 6,300`, `synthetic_tiled_fallback = false`, `seed = 2026`).

### 5.1 Experiment A — Card-level nulls (uncentered components)

| Config | Family | Scope | Method | `tau` | S0 pass | S1 pass | S2 pass | Bronze floor kill | S4 ok | S3 pass | Green | FPR [Wilson 95% CI] | iid `t` ref | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pairs_5y_phase_randomized` | `pairs` | `5Y` | phase-rand | `3.7370` | `193` | `7` | `0` | `0` | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.000186` | `7.74` |
| `pairs_25y_phase_randomized` | `pairs` | `25Y` | phase-rand | `3.0000` | `177` | `36` | `0` | `0` | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.002700` | `56.34` |
| `lead_lag_5y_phase_randomized` | `lead_lag` | `5Y` | phase-rand | `3.7370` | `200` | `11` | `11` | **`11`** | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.000186` | `14.55` |
| `pairs_5y_block_shuffle` | `pairs` | `5Y` | block-shuf | `3.7370` | `191` | `8` | `0` | `0` | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.000186` | `8.50` |

Note that Decision #5 (`bronze_floor_not_met`) also blocked **`11/11`** phase-randomized null `lead_lag` S2 passes.

### 5.2 Experiment B — S6 deck nulls (`zero_mean_components = true`, DC bin zeroed)

| Config | Scope | `T` | `S` | `tau` | Obs. only | `net_sr > 0` | PBO ok | DSR ok | MinTRL ok | `|t_net|>=tau` | Joint pass | FPR [Wilson 95% CI] | Sel. prem. vs iid | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `s6_horizon_5y_preregistered` | `5Y` | `1,260` | `10` | `3.7370` | no | `15` | `0` | `0` | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.0` | `10.43` |
| `s6_horizon_25y_preregistered` | `25Y` | `6,300` | `16` | `3.0000` | no | `17` | `0` | `0` | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.0` | `335.58` |
| `s6_5y_exploratory_tau_3_0` | `5Y` | `1,260` | `10` | `3.0000` | yes | `21` | `0` | `0` | `0` | `0` | `0` | `0.000 [0.000, 0.0188]` | `0.0` | `10.92` |

Why `net_sr > 0` sits at `15–21/200` (rather than `~100/200`): after clearing component drift, S6 still applies its data-driven liquidity/dispersion half-spread charge on monthly rebalancing across `10` single-stock volatility profiles, pulling the null mean below zero. For comparison, before DC-bin centering (positive-drift equity series retained), `s6_horizon_25y_preregistered` showed `net_sr > 0 = 200/200`, `|t_net| >= tau = 164/200`, and `41/200` joint passes (`FPR = 0.205`, selection premium `75.9×`), confirming that the earlier elevation came from US equity market drift rather than an S6 statistical defect.

### 5.3 FDR upper-bound sensitivity (at Wilson 95% CI upper bound `p_null = 0.018846`)

Because `0/200` observed false passes still admits a 95% Wilson CI upper bound of `0.018846`, we **do not** interpret `0/200` as zero false-discovery risk. All seven configs share the identical point estimate (`FDR = 0.0000`) and identical upper-bound FDR table below:

| Rare-effect prior `pi` | Power `0.50` FDR (Wilson hi) | Power `0.80` FDR (Wilson hi) |
| --- | --- | --- |
| `0.001` | `0.9741` | `0.9592` |
| `0.005` | `0.8824` | `0.8242` |
| `0.010` | `0.7887` | `0.6999` |
| `0.050` | `0.4173` | `0.3092` |

To tighten that upper bound below `0.002` requires `B >= 2,000` null draws per config in a follow-up calibration pass — strictly observation-only under `docs/GOVERNANCE.md` §4.

## 6. Key Takeaways for Block 3 & Launch Readiness

1. **Zero `validated-green` hype:** `1,600` real PIT trials produced `1,599` kills and `1` Bronze `on-watch-amber-s4-evidence` card (failed S3 DSR and S4 net `t-stat`). The kill-ratio discipline works empirically.
2. **Real data catches bugs synthetic tests miss:** The `2001-09-11` stray bar silently collapsed `25Y` eligibility from `384` constituents to `1`. Keep `_drop_rogue_calendar_dates` plus a warehouse-breadth alert in Block 3 nightly operations.
3. **Memory sizing:** Peak RSS reached `2.22 GB` during the 1,000-symbol × 6,766-date panel load. Size the Block 3 Hetzner host with comfortable headroom (`>= 4 GB` RAM) or replace the DataFrame row filter with an in-place numpy slice.
4. **S6 threshold governance:** Under zero-mean component nulls, both `horizon_5y_top1k` and `horizon_25y_top1k` showed `0/200` joint false passes (`[0.0, 0.0188]`). No pre-registered threshold changes are warranted or permitted.

## 7. Track 4B Carbon Follow-Up (`B = 2,000` Null Calibration & Forward-Only `v4.5` Amendment)

Per §5.3 and `docs/GOVERNANCE.md` §4, a follow-up observation-only `B = 2,000` null-calibration pass (`62,000` total trials on the identical `2026-11-25` PIT Top-1,000 US common-stock vintage `d56a637048c5c9476fa1aaf12c8321b5aac5c81a32a4d3621b0eb7852d514ce0`, zero external API calls) was executed on `2026-12-26` prior to authoring the forward-only `v4.5` amendment (`docs/cards-decks-amendment-v4.5.md`; full audit resolutions in `docs/econometrics-audit-backlog.md`):

1. **Experiment A at `B = 2,000` (`9` card configurations, `18,000` trials across `pairs` and `lead_lag` `5Y`/`25Y`, `lag_bars ∈ {1, 2, 5}`, `s2_B = 1,000`):**
   - **`0 / 2,000` false `validated-green` passes** in every configuration (`Wilson 95% CI = [0.0000, 0.001917] < 0.002`, tightening the `B = 200` upper bound `0.018846` by **`9.83×`**).
2. **Experiment B at `B = 2,000` (`22` S6 portfolio configurations, `44,000` trials, `K = 10`):**
   - Uncovered that setting `spec_rand[0] = 0.0` directly on the $T$-bar evaluation window (§5.2) pins the finite-sample full-window sum $\sum_{t=0}^{T-1} R_{t,j} \equiv 0$, inducing deterministic `-1.0` IS/OOS CSCV sum correlation (`PBO = 1.0000`) and negative buy-and-hold bridge-reversal drift even at `0.0 bps` transaction cost.
   - Re-running `B = 2,000` with unpinned population-zero-mean Whittle DC draws (`phase_randomize_returns(..., zero_mean=True, unpin_dc=True)`) and moving-block bootstrap across pre-registered costs, `0.0 bps` zero-cost stress, strategy-level dispersion proxies, exploratory `5Y tau = 3.0`, and correlated baskets ($\rho = 0.50, N_{\text{eff}} = 4.5$) restored well-calibrated marginals (`net_sr > 0 ≈ 49.9%–50.5%`, `pbo <= 0.50 ≈ 51.2%–55.0%`) while still recording **`0 / 2,000` joint S6 false passes** in all `22` configurations (`Wilson 95% CI = [0.0000, 0.001917]`).
3. **Tightened worst-case FDR upper bounds at `B = 2,000` (`p_null_hi = 0.001917` vs `0.018846` at `B = 200`):**

| Rare-effect prior `pi` | `B = 200` Power `0.50` | **`B = 2,000` Power `0.50`** | `B = 200` Power `0.80` | **`B = 2,000` Power `0.80`** |
| --- | --- | --- | --- | --- |
| `0.001` | `0.9741` | **`0.7930`** | `0.9592` | **`0.7054`** |
| `0.005` | `0.8824` | **`0.4328`** | `0.8242` | **`0.3229`** |
| `0.010` | `0.7887` | **`0.2751`** | `0.6999` | **`0.1918`** |
| `0.050` | `0.4173` | **`0.0679`** | `0.3092` | **`0.0435`** |

4. **Historical preservation & forward-only `v4.5` governance:** All `v4.4` sweep ledgers and numbers in §§1–6 remain frozen as historical provenance. Approved `v4.5` improvements (causal PIT `adv_vol_v1` half-spreads + `1×` Roll fallback across both families, Decision #5 `t_net_robust >= 1.0` Bronze floor, continuous `pairs` walk-forward, unified active-strategy `pairs` S1 screen, untied odd-$N$ CSCV `0.5` median weighting, S6 `t_net_robust`, Ranked Deck `sr_ann > 0` intake filter, and low-RSS NumPy panel loading) apply strictly to future runs under `engine_version = "v4.5"`.

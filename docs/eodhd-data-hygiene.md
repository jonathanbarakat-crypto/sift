# EODHD Warehouse Data Hygiene — Audit & Fixes Applied

Recorded: **2026-11-27**. Covers the clean paid-plan EODHD rebuild at
`data/warehouse` (`2000-01-01` .. `2026-11-26`, `asof = 2026-11-25`) and the
pipeline/screen fixes applied after inspecting the full 50,960-symbol US
active + delisted archive (`91,756,754` bars).

---

## 1. Background: Why the Prior (`2026-11-20`) Warehouse Was Deleted & Rebuilt

An earlier evaluation warehouse built on `2026-11-20` (commit `9efd197`, before
v4.3 and PRs #66, #69, #70) failed current spec compliance on five grounds:
- **0 / 33,453 delisted US common stocks ingested** (active-only, survivorship-biased
  despite claiming `delist_idx_available: true`).
- **0 `/api/splits/` files cached**; stored `dollar_volume` used raw `close * volume`.
- **Ad-hoc `manifest.json`** missing `top_path` and `data_quality_screen`, causing
  `sift.web.mining._resolve_warehouse_universe()` to fail closed (`None`) in both
  `production` and `development`.
- **Non-compliant universe parquets** missing 5 of 11 `RANKED_COLUMNS` and lacking
  `quarantined_<asof>.parquet` (ranking corrupt `PROSY.US` #1 at \$102.6B/day).
- **Stale `VINTAGE` hash** mismatched against `warehouse_vintage_hash()`.

The old warehouse was removed and rebuilt cleanly from scratch under `--plan paid`
across all `17,505` active + `33,455` delisted = **50,960** unique US common stocks
(`49,890` non-empty EOD parquets + `49,890` `/api/splits/` files, `1,070` empty
delisted series, zero API errors).

---

## 2. Vendor Data Corruptions & Pipeline Bugs Identified and Fixed

Forensic inspection of the rebuilt Top-1,000 uncovered **6 systemic failure classes**
(majority upstream EODHD vendor defects; two bugs in our own handling). All fixes
were implemented with general, zero-hardcoding rules:

| # | Class | Root Cause (Vendor vs Ours) | Concrete Examples Observed | Fix Applied |
|---|---|---|---|---|
| 1 | **Foreign-exchange feeds leaked into US delisted list** | **Vendor:** Non-US stocks quoted in GBX pence / RUB / BRL / EUR / SEK leaked into `US-delisted.json` labeled `Country: USA`, `Currency: USD`, `Exchange: NYSE/NASDAQ/US`. Also multi-year ticker-reuse gaps stitched across 15–19 years. | `HSBA.US` (LSE in GBX pence, \$27.1B/day, missed 11/11 UK Boxing Days), `ISF-CL` (LSE, missed 13/13 Dec 26), `PLZL`/`NLMK`/`FEES` (MOEX in RUB, missed 100% May 1), `ASMI`, `CMIG3`, `EOAN`, `UCG`, `LUNE`, `BDO`, `VPK`, `VPS`; ticker-reuse holes `WORK`, `SLW`, `BFT`. | Added `foreign_calendar_mismatch` in `data/dollar_volume.py` (`_check_us_foreign_calendar`): checks both positive active trading on US-only holidays (MLK, Presidents', Memorial, July 4, Labor, Thanksgiving) and conditioned Dec-26 / May-1 misses against local non-holiday weekday baseline (`±3d` active, `±5d` interior, `>= 50%` excess miss). |
| 2 | **Unexecuted future announced splits applied retroactively** | **Ours:** EODHD `/api/splits/` returns announced upcoming splits (`split_date > last_bar_date`) whose bars/volume are not yet restated; `cumulative_split_factors()` applied them anyway. | `LAB.US` (`2026-11-29` `1:35` -> inflated 35x to \$53.7B peak), `CAN.US` (`2026-12-04` `1:25` -> inflated 25x to \$32.8B peak). | Hardened `_filter_executed_splits()` in `data/dollar_volume.py` (with `vintage_end` propagated from `universe.py`): drops splits strictly after `vintage_end` and checks `last_adj_close / last_close` (`1.0` vs `1/r`) before dropping post-last-bar splits on delisted names. |
| 3 | **Duplicate/inverted/phantom splits & zero/1-day spacing** | **Vendor + Ours:** EODHD recorded duplicate splits with 0–1 bars between them, inverted splits, or phantom 2:1 splits where raw `close` never moved by `1/r`. | `JDSU.US` (two `1:8` splits on `2006-10-17` & `2006-11-14` -> fake `-88%` crash and \$67.1B DV), `RHT.US` (`2000-01-10` 2:1 inverted -> `+327%`), `AMCC.US`, `RNAI.US`. | Added `_group_split_events()` (on valid bars), `>=` consecutive-split boundaries in `check_split_price_continuity()` & `check_split_volume_consistency()`, and directional phantom-split guard (`|aligned_move| >= 0.35 * |log(r)|` within `<= 14d` gaps). |
| 4 | **Unadjusted & partially-restated reverse-split volumes** | **Vendor + Ours:** EODHD left pre-split volume unadjusted or only adjusted the final ~20 bars before a large reverse split; prior screen lacked a ratio-scaled upper score bound for small reverse splits and mixed `S_post` bases across multiple splits. | `HPR.US` (`1:50`), `AMCC.US` (`1:4`), `CXRXF.US` (`1:300`, volume adjusted only on final ~20 bars), `USU`, `BTUUQ`, `SPN`, `ASNA`, `VVUS`, `TTPH`. | Hardened `check_split_volume_consistency()` in `data/dollar_volume.py`: common `S_post` (`dv_adj`) basis across all comparisons, ratio-scaled reverse upper bound (`1 + min(0.85, 0.45 * |log r|)`), and internal pre-split 10-bar rolling step-break check (`dv_early_unadj = dv_early_med * ratio`, `>= 5x` step) sparing organic distress. |
| 5 | **Pre-2018 unrecorded delisted reverse-split & print spikes** | **Vendor:** Dot-com and pre-2018 delisted tickers with `splits = []`, reverse-split-multiplied `close == adjusted_close`, and unadjusted volume printing \$30B–\$94B single days (flat \$250B cap was too loose for 2000–2017). | `FCOM1` (\$52.6B), `EXAP` (\$77.9B), `FIBR1` (\$68.7B), `FIRE1` (\$94.2B), `GMGC` (\$39.6B), `DVINA` (\$36.3B), `NAVI1` (\$31.7B), `AMSI` (\$49.7B), `BLUE1` (\$41.4B), `SOBI` (\$75.5B), `CMPC` (\$52.2B), `BBRY` (\$48.8B), `IAC`/`PPLI`/`MTCH` (`2003-06-09` 4.35B-share glitch). | Replaced flat cap with era-aware `_era_dollar_volume_caps()` in `data/dollar_volume.py`: **\$25B** (`< 2010`), **\$45B** (`2010–2017`), **\$250B** (`2018+`). Zero false positives on real US mega-caps (`AAPL`, `MSFT`, `TSLA`, `NVDA`, `BRK-A`, `AMC`, `SPCX`, `SNDK`). |
| 6 | **Non-equities tagged `Common Stock` + operational OOM/midnight bugs** | **Vendor + Ours:** EODHD tagged Eurex/CBOT futures, warrants, preferred series, ETFs, and when-issued lines as `Common Stock` (often under `Exchange == "US"`), while naive `"future"`/`"preferred"`/`split(".")[0]` matching risked dropping `FF`/`FTFT`/`PFBC`/`APTS` or keeping `BAC.WS.A.US`. `data/universe.py` concatenated 91.8M rows in RAM; `EodhdClient` lacked monotonic/locked UTC rollover. | `BAC-WS-A`, `BAC.WS.A.US`, `AESPW.US`, `ORCL-PD`, `VYLR-WI`, `FGBLZ26`, `TYM1`, `KLS`; spared common stocks `FF`, `FTFT`, `PFBC`, `APTS`, `BRK.B.US`. | Hardened `data/security_type.py` (`strip_exchange_suffix`, regex-scoped futures/preferred/ETF name filters), `load_symbol_metadata()` priority (`Common Stock` > non-common on `Code` collision), streaming `build_ranked_table_from_warehouse()` duplicate `(symbol, exchange)` + tie-break guards, non-volatile `vintage.json` preservation, retired `yfinance` builder branch, and thread-safe monotonic `EodhdClient` rollover + `calls_this_session`. |

---

## 3. Files Modified & Test Verification

- `data/security_type.py` — multi-segment suffix checks, preferred series `-P[A-Z]`, `-WI`, futures code regex, `is_common_stock_metadata()`.
- `data/dollar_volume.py` — `_filter_executed_splits()`, `_group_split_events()`, `check_split_price_continuity()`, hardened `check_split_volume_consistency()`, `_era_dollar_volume_caps()`, `_check_us_foreign_calendar()`.
- `data/universe.py` — `load_symbol_metadata()`, streaming `build_ranked_table_from_warehouse()`, updated manifest thresholds, `vintage.json` preservation of `plan`/`vendor`/`window`.
- `data/eodhd_client.py` — `_rollover_if_new_utc_day()` daily call-counter reset.
- `tests/test_dollar_volume_basis.py` — 6 new regression tests covering all fixes above.
- **Test result:** Full repository suite `557 passed, 0 failed`.

---

## 4. Rebuilt Warehouse Metrics (`asof = 2026-11-25`)

- **Vintage hash:** `6ab8e75215966af1...` (`VINTAGE` matches `vintage.json`)
- **Bars scanned:** `91,756,754` across `49,890` non-empty symbols (`45,247` common stocks, `0` missing splits)
- **Non-common excluded:** `4,643` (up from `3,944`)
- **Quarantined:** `23,110` common stocks (`3,914` post-floors) written to `universe/quarantined_2026-11-25.parquet`:
  - `foreign_calendar_mismatch`: `11,749` | `unsplit_price_scale_break`: `11,712` | `sub_dime_raw_price`: `7,973` | `split_volume_mismatch`: `5,432` | `adj_split_divergence`: `5,132` | `split_price_mismatch`: `4,957` | `non_finite_or_non_positive_price`: `3,630` | `eodhd_sentinel_price`: `827` | `implausible_bar_dollar_volume`: `592`
- **Clean rankable universe:** `9,240` symbols (`4,958` delisted retained)
- **Top-1,000 PIT listing:** `751` active + `249` delisted (`TWX`, `SQ`, `TWTR`, `ROKU`, `YHOO`, `AABA`, `KVUE`, `VRTS1`, `ESV`, `VRX`, `FOXA1`, `BRCM`, ...); `BRK-A` preserved (`#133`), `WMT` (`#49`)
- **`PairCatalog` (`_resolve_warehouse_universe`):** passes in both `production` (`require_pit_universe=True`) and `development` (`mode=pit_manifest`, `selected=1000`, `forbidden=50960`, `quarantined_excl=23110`).

---

## 5. Production Hardening Pass (PR #2 — Implemented)

All P0–P2 hardening items and remediation blockers have been implemented:

1. **Active-only noisy US OTC tier filter (`data/security_type.py`, `data/universe.py` — Decision `A3`):**
   Excludes `PINK`, `OTCGREY`, `OTCCE`, `OTCBB` on **active** symbols by default
   while retaining `delisted=1` issues passing ADV/hygiene screens (preserving
   bankrupt NYSE/NASDAQ majors) and `OTCMKTS`/`OTCQX`/`OTCQB`; `--include-otc`
   opt-in admits active noisy OTC names.
2. **Internal dormancy / ticker-reuse gap segmentation (`data/dollar_volume.py`, `data/universe.py`, `sift/web/mining.py`, `sift/engine/first_run.py`):**
   Splits stitched ticker histories at internal gaps `> 90` calendar days into
   independent virtual segments (`SYM__seg1` pre-gap + `SYM` trailing, only
   when `>= 2` segments exist on or before `asof`) with per-segment `(first_date, last_date)` bounds honored downstream.
3. **Duplicate / copied pre-spinoff history guard (`data/universe.py`, `sift/web/mining.py`, `sift/engine/first_run.py`):**
   Scans the full `ranked` universe per exchange strictly inside the discovery
   window (excluding the 252-bar holdout) with `bin ± 1` inverted-index probing
   and noise-tolerant `prefix_dup` matching, deduplicates clones out of `panel_corr`
   before DSR `N_eff`, and blocks intra-cluster pairing in `PairCatalog.resolve_slots()`
   (across `direct`, `anchored`, and `uniform_random` for both `pairs` and
   `lead_lag`) and fail-closed `asof`-keyed `first_run.py`.
4. **Expanded US non-US holiday calendar & single-bar print-glitch guard (`data/dollar_volume.py`):**
   Conditioned calendar check includes UK substitute Boxing Days (Dec 27/28) and
   1995/2020 VE Day May 8 anniversary alongside Easter Monday and Early-May/Summer
   Bank Holidays; causal `single_bar_volume_spike` (`> 500x` trailing 60-bar
   baseline AND `> $1B` USD with `>= 20`-bar IPO grace and zero-median fallback).
5. **Global multi-exchange currency, FX, Bulk API & audit gates (`data/warehouse.py`, `data/ingest_eodhd.py`, `scripts/` — Decision `A4`):**
   Per-symbol `price_subunit_scale` derived from `symbol_metadata[sym]["Currency"]`
   (`GBX`/`GBp`/`ZAC`/`ZAc`/`ILA`/`ILa` → `0.01`, major currencies → `1.0`) +
   USD FX conversion before all `*_USD` screens and rankings, `--exchange`
   filtering, calendar-bounded `--adv-window-bars`, fail-closed `--bulk-update`
   (`type=splits` + `type=dividends` full refetch on corporate actions), and
   hardened `scripts/audit_warehouse_crosscheck.py` / `scripts/validate_warehouse.py`.

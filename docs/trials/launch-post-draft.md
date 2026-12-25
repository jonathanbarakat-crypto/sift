# We Ran 1,600 Real Equity Tests Through Our Statistical Gauntlet. 1,599 Died.

Most quantitative tools celebrate what survived a screen. We think the honest metric is how much dies when you stop peeking, charge real friction, count every trial you ran, and include companies that disappeared.

Before opening SIFT to beta testers, we ran our full validation suite, a 1,600-trial multi-horizon baseline sweep, and 1,400 null-calibration draws on a local point-in-time Top-1,000 US common-stock warehouse ending `2026-11-25` (`6,766` trading dates, `6,514` discovery bars plus a frozen `252`-bar holdout). Zero external API calls. Zero ticker names published. **SIFT does not trade.**

Here is what actually happened.

## The Funnel: 1,600 Trials, 1,599 Kills, 0 Validated-Green

Across four pre-registered horizons (`5Y`, `10Y`, `15Y`, `25Y`) and two statistical families (`pairs` mean reversion and cross-stock `lead_lag`), we ran `200` trials per cell — `1,600` total — inside an isolated append-only ledger with `1,000` block permutations per surviving S2 test and a frozen correlation-adjusted admission bar (`a3_avg_corr`, excluding duplicate-share clusters).

- **`pairs` (`800` trials, top `200` by `|corr|` per horizon):** `23` failed S0 sanity/stationarity, `743` failed S1 core effect, `33` failed S2 block permutation, and **`1`** passed into Bronze (`horizon_25y_top1k`, estimated half-life `10.32` bars, `p = 0.03996` on `1,000` perms). Even that lone survivor failed S3 (`DSR = 2.50e-8` vs `0.95`, `n_eff = 135.45`) and failed S4 (`sr_ann = -0.5381`, `t_net = -2.6903` vs `3.0`, `pbo = 0.7819`). It earned an `on-watch-amber-s4-evidence` Bronze card — not `validated-green`. On the frozen `252`-bar holdout, its `t_net` was `+0.3764`.
- **`lead_lag` (`800` trials, uniform-random directed pairs):** `0` failed S0, `758` failed S1, `1` failed S2, and **`41` passed S2** — every single one of those `41` (`6` at `5Y`, `8` at `10Y`, `11` at `15Y`, `16` at `25Y`) was stopped cold by our pre-registered Bronze anti-flood floor (`bronze_floor_not_met`) before minting a card.

Result across `1,600` real US equity trials: **`1,599` killed (`99.94%`), `1` Bronze `on-watch-amber`, `0` `validated-green`.**

And because the smallest fixed S6 deck bucket requires `5` minted cards in a matching scope, zero ranked decks qualified. We report that empty shelf instead of lowering a bar to fill it.

## Checking Our Own Honesty: Synthetic Checks, Decay, and Shuffled Real Data

Before trusting the sweep, we ran the validation harness:

- **S0 synthetic golden fixtures:** `9/9` passed across both families, covering planted effects, regime breaks, delisted-leg truncation, pure noise, contemporaneous correlation decoys, and direction-reversal tests.
- **Historical decay control (`D2`):** A classic textbook pair known for post-era decay was killed across all four horizons (`5Y` through `25Y`) and all three sub-window diagnostics (`2013-2018`, `2016-2026`, `2023-2026`), including a non-reverting S0 kill on `2016-2026`.
- **200-seed block-shuffled real-data controls (`block_len = 12`, `horizon_5y_top1k`):** `0/200` `validated-green` for `pairs` (`22` passed S1, `0` passed S2) and `0/200` for `lead_lag` (`11` passed S1, `9` passed S2, `0` passed S3/S4).
- **Reproducibility:** `0` mismatches across byte-identical reruns.
- **Missing asset classes reported plainly:** Our warehouse holds US common stocks only. Literature examples requiring ETFs, commodity spot series, indices, or intraday futures are tagged `unavailable_in_common_stock_vintage` rather than silently proxied.

## Two Things Real Data Caught That Synthetic Tests Missed

This is why running real historical warehouses matters before beta:

1. **One stray bar on `2001-09-11` erased `99.7%` of our 25-year universe.**
   US equity markets were closed on September 11, 2001. In our Top-1,000 warehouse, exactly **one** constituent carried a stray vendor print on that date. Our union-calendar panel loader propagated that single bar as an internal `NaN` across the other `999` constituents, truncating `392` of `393` full-history companies below the `6,300`-bar `25Y` discovery threshold and collapsing `25Y` eligibility to `1` constituent. Fixing the loader to drop isolated closure-date rows (`< max(2, ceil(5% * median_breadth))`) restored `372` active discovery constituents (`384` valid at discovery end, `18` delisted) — and surfaced the lone `25Y` Bronze survivor above.
2. **Uncentered equity drift masquerades as false discovery in portfolio nulls.**
   Our first FFT phase-randomized S6 deck null left the DC frequency bin intact, keeping each stock's historical 25-year equity drift. Equal-weight baskets of `10` drifting series passed `41/200` times at `25Y` simply because stocks trended up over 25 years. Setting the DC bin to zero (`zero_mean = true`) turned it into a true zero-mean null: **`0/200`** joint passes across all three S6 configs (`5Y` pre-registered, `25Y` pre-registered, and `5Y` exploratory `tau = 3.0`), and **`0/200`** across all four card-level null configs (where our Bronze anti-flood floor also blocked `11/11` phase-randomized `lead_lag` S2 passes).

## The Statistical Caveat We Won't Hide

Zero false passes out of `200` draws does **not** prove zero false-discovery risk. The 95% Wilson upper bound on `0/200` is **`1.88%`**. If genuine statistical edges are rare — say `1` in `1,000` tested hypotheses (`pi = 0.001`) — a `1.88%` null pass rate still implies a worst-case false-discovery proportion above `95%` at `50%`–`80%` power.

That is why SIFT publishes trial counts, effective independent trials (`n_eff`), Wilson intervals, and killed cards right beside survivors — and why we did **not** loosen a single pre-registered threshold after seeing `1,599` kills.

## What Ships Next

Next up: UI polish around our kill-counter and card-face surfaces, server hardening and nightly automation on a single Hetzner box, and a three-way adversarial red-team before tagging `v0.1.0-beta-rc1`. Our skip-list cache already serves repeat trial lookups in `80–139 µs` (`243.5×`–`3,622.4×` faster than recomputing the gauntlet).

If you want a research ledger that kills `99.94%` of noise instead of showing you a curated highlight reel — **SIFT does not trade**, and it will not flatter your hypothesis.

*Full aggregate numbers, reproduction commands, and FDR sensitivity tables are documented in `docs/trials/v44-pit-baseline.md`. Observation only per `docs/GOVERNANCE.md` §4.*

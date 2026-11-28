# SIFT v4.4 — Multi-Horizon Cards & Decks Amendment

> **Owner decision: 2026-11-27.**
> Canonical home: `sift` / `main` / `docs/cards-decks-amendment-v4.4.md`
> (indexed in `sift-research` / `main` / `docs/SPEC-INDEX.md`).

## 0. Scope & Supersession Map

This amendment extends the v4.2 cards & decks build spec to establish **four discrete, pre-registered history horizons (`5Y`, `10Y`, `15Y`, `25Y`)** on the single EODHD point-in-time (PIT) warehouse established by v4.3, making a clean break from legacy pre-v4.4 trial scopes and data.

Predecessors (repo / branch / path):
- **v4.3** data vendor & scope amendment — `sift-research` / `main` / `docs/SIFT-Data-Vendor-Amendment-v4.3.md`
- **v4.2** cards & decks build spec — `sift` / `main` / `docs/cards-decks-spec-v4.2.md`
- **v4** consolidated product scope — `sift-research` / `main` / `docs/SIFT-Product-Scope-v4-Cards-Vault-Folded.md`
- **Mining modes policy** — `sift-research` / `main` / `docs/mining-modes-policy.md`

Supersedes / amends:
- **v4.2 §2 (Card gauntlet)** — extends S4 to compute in-horizon CSCV PBO and 5-block sub-window consistency across all four horizons; reframes S5 from a tier-blocking full-depth gate to cross-horizon provenance context.
- **v4.2 §3.1 (Card tiers)** — replaces the single `registry_depth` tier anchor with exact, formula-derived, N-independent credibility-scaled horizon hurdles so all four tiers (`bronze`–`platinum`) are achievable and statistically comparable at every horizon; formalizes up to 4 cards per underlying connection (one per horizon).
- **v4.2 §4 (Deck layer — S6)** — forbids duplicate underlying connections across horizons within any deck; adds `horizon ∈ {"mixed", "5y", "10y", "15y", "25y"}` to the fixed ranked-deck bucket grid; defines effective common-horizon S6 evaluation for mixed decks.
- **Clean break from legacy production scopes:** retires `free_1y_top1k`, `free_5y_top1k`, `pro_full`, and `research_*` from production mining and card/deck minting in favor of the four canonical `horizon_{5,10,15,25}y_top1k` scopes. No legacy production databases are migrated.

Inherits **unchanged**:
- **v3 §12 hard rules** (server-side raw data only; zero tickers/prices/direction in client artifacts; honest scope labeling; "SIFT does not trade").
- **v4.1 §6 / v4.2 §5 legal & copy posture** (non-transferable cards & decks; rarity/evidence/survival copy only; banned-phrase fail-closed guards).
- **v4.2 §3.1 N-independence of tiers** (DSR/PSR stays the mint-time admission gate only; tiers never drift with stratum $N$).
- **v4.2 §3.2 N-sensitive live Health** and **bidirectional live-window decay/upgrades** (universal trailing-12m out-of-sample clock).
- **v4.3 single-vendor EODHD PIT discipline** (survivorship-bias-free warehouse; delisted names retained and masked post-delist).

---

## 1. Motivation & Empirical Grounding

Requiring history back to 2000 (`~26y`) or `registry_depth` (`16y` / `4,032` bars) yields high cross-regime durability, but imposes two structural costs measured on the EODHD PIT top-1,000 US common-stock warehouse (`2000-01-01`–`2026-11-25`, 751 active + 249 delisted):

1. **Universe & pair truncation (quadratic in pair families):**
   - At `25Y` (`6,300` bars): only **50.3%** of active top-1,000 stocks and **25.4%** of active–active pairs qualify (**23.7%** after reserving a `252`-bar frozen holdout). Over half of the top-100 most liquid US equities started trading after 2001, and 44 of 100 started after 2010.
   - At `15Y` (`3,780` bars): **61.9%** of active stocks / **39.0%** of active pairs.
   - At `10Y` (`2,520` bars): **72.6%** of active stocks / **52.8%** of active pairs.
   - At `5Y` (`1,260` bars): **89.6%** of active stocks / **80.5%** of active pairs.
2. **Dilution of emergent modern relationships (and stale-edge inflation):**
   - A genuine structural relationship active over the last 10 years ($\text{SR}_{\text{ann}} = 1.10$, $t_{10\text{y}} \approx 3.48$) with zero edge prior to 2016 dilutes by $\sqrt{f} = \sqrt{10/25}$ to $t_{25\text{y}} \approx 2.20$, failing a full-depth bar.
   - Conversely, a 25-year average can mask an edge that worked in 2001–2010 and has been flat since 2016.

Supporting four discrete horizons lets users discover durable full-cycle relationships **and** emergent/post-listing relationships honestly, while preserving strict pre-registration (no user-draggable start dates).

---

## 2. Four Pre-Registered Horizons

Production mining uses four canonical horizon scope IDs on the EODHD PIT top-1,000 universe (delisted names retained and masked post-delist):

| Horizon label | Canonical `scope_id` | Discovery bars $T$ | Years $Y$ | S2 block $\lceil T^{1/3} \rceil$ | CSCV blocks $S$ | Sub-window partition (5 equal blocks) |
|---|---|---:|---:|---:|---:|---|
| **5Y** | `horizon_5y_top1k` | 1,260 | 5 | 11 | 10 | 5 × 1y (252 bars) |
| **10Y** | `horizon_10y_top1k` | 2,520 | 10 | 14 | 12 | 5 × 2y (504 bars) |
| **15Y** | `horizon_15y_top1k` | 3,780 | 15 | 16 | 16 | 5 × 3y (756 bars) |
| **25Y** | `horizon_25y_top1k` | 6,300 | 25 | 19 | 16 | 5 × 5y (1,260 bars) |

**Notes:**
- `25Y` (`6,300` bars) + the `252`-bar frozen holdout (`soundness #10`) = `6,552` bars (`26.0` trading years), fitting cleanly inside the `2000-01-01..present` warehouse.
- **No free-form start dates:** users choose only from the four pre-registered horizons. Free-form date sliders remain prohibited.
- **Isolated multiplicity strata:** every `(family, scope_id)` maintains its own `stratum_stats`, frozen `stratum_epoch` (A.3 `n_eff`), DSR benchmark, and BH-FDR family. Horizons are never pooled in S3.
- **Fail-closed history requirement:** a trial on `horizon_<H>_top1k` requires at least $T$ valid common pre-delist discovery bars (trimming leading pre-listing `NaN`s to the pair's common inception date while strictly masking post-delist trailing `NaN`s per F-DELIST). Insufficient overlap fails closed — windows are never silently shrunk.

---

## 3. Horizon-Equivalent Tier Hurdles (Exact Mathematical Derivation)

All four card tiers (`bronze`, `silver`, `gold`, `platinum`) are achievable at every canonical horizon (`5Y`, `10Y`, `15Y`, `25Y`), calibrated so that a tier at a shorter horizon carries **identical Bayesian posterior certainty** to the same tier at `25Y`.

### 3.1 Derivation of the Exact Credibility-Scaled $t$-Hurdle

Why isn't a constant raw $|t|$ hurdle sufficient across horizons? Although raw $t = \widehat{\text{SR}}\sqrt{Y}$ already demands higher annualized Sharpe on shorter windows, raw $t$ ignores **prior skepticism** (the overwhelming majority of candidate pairs have true net Sharpe near zero). Shrinkage toward zero impacts shorter samples more strongly than longer samples.

**Model:**
1. **Sampling likelihood** (daily returns over $Y = T / 252$ years; non-normality and positive serial correlation are guarded jointly in S4 via `sharpe_t_nonnormal_hac` (`t_net_robust`), `MinTRL <= min(T_eff, T)`, and PSR/DSR):
   $$\widehat{\text{SR}} \mid \theta \;\sim\; \mathcal{N}\!\left(\theta,\; \frac{1}{Y}\right), \qquad t_Y = \widehat{\text{SR}}\sqrt{Y}$$
2. **Pre-registered Normal prior** over candidate true annualized Sharpe $\theta$:
   $$\theta \;\sim\; \mathcal{N}\!\left(0,\; \sigma_0^2\right), \qquad \sigma_0 = 0.50 \implies Y_0 = \frac{1}{\sigma_0^2} = 4.0\text{ years}$$
   *Economic grounding for $\sigma_0 = 0.50$:* in liquid US equity statistical arbitrage after transaction costs, a $1\sigma$ true net edge is $\text{SR} = 0.50$, a $2\sigma$ true edge is $\text{SR} = 1.00$, and a $3\sigma$ outlier is $\text{SR} = 1.50$. Equivalently, the prior contributes $Y_0 = 4$ years of zero-Sharpe pseudo-observations.
3. **Conjugate Normal–Normal posterior:**
   $$\theta \mid \widehat{\text{SR}} \;\sim\; \mathcal{N}\!\left(\mu_{\text{post}},\; v_{\text{post}}\right), \qquad \mu_{\text{post}} = \frac{Y}{Y + Y_0}\widehat{\text{SR}}, \qquad v_{\text{post}} = \frac{1}{Y + Y_0}$$
4. **Posterior $z$-score** (monotone 1:1 with posterior probability $P(\theta > 0 \mid \text{data}) = \Phi(z_{\text{post}})$):
   $$z_{\text{post}}(t_Y, Y) = \frac{\mu_{\text{post}}}{\sqrt{v_{\text{post}}}} = \widehat{\text{SR}}\frac{Y}{\sqrt{Y + Y_0}} = t_Y \sqrt{\frac{Y}{Y + Y_0}} = \frac{t_Y}{\sqrt{1 + Y_0 / Y}}$$
5. **Equal-certainty hurdle anchored at $Y_{\text{anchor}} = 25\text{y}$** (with base Harvey–Liu–Zhu Silver/Gold bar $B = 3.0$ and Platinum bar $B = 4.0$):
   Setting $z_{\text{post}}(t_Y, Y) = z_{\text{post}}(B, Y_{\text{anchor}})$ and solving for $t_Y$ yields the exact closed-form hurdle:
   $$t_{\text{hurdle}}(B, Y) \;=\; B \sqrt{\frac{1 + Y_0 / Y}{1 + Y_0 / Y_{\text{anchor}}}} \;=\; B \sqrt{\frac{1 + 4/Y}{1 + 4/25}} \;=\; B \sqrt{\frac{25(Y + 4)}{29Y}}$$

**Exact evaluated hurdles (computed directly from the formula at runtime — never hand-tuned, N-independent, hashed into `config_hash`):**

| Horizon $Y$ | Exact factor $\sqrt{\frac{25(Y+4)}{29Y}}$ | Silver/Gold $\|t\|$ ($B=3.0$) | Min $\text{SR}_{\text{ann}}$ (S/G) | Shrunk $\mathbb{E}[\theta \mid d]$ (S/G) | Platinum $\|t\|$ ($B=4.0$) | Min $\text{SR}_{\text{ann}}$ (Plat) | Shrunk $\mathbb{E}[\theta \mid d]$ (Plat) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **5Y** | $\sqrt{45/29} \approx 1.2457$ | **3.737** | 1.671 | 0.928 | **4.983** | 2.228 | 1.238 |
| **10Y** | $\sqrt{35/29} \approx 1.0986$ | **3.296** | 1.042 | 0.744 | **4.394** | 1.390 | 0.993 |
| **15Y** | $\sqrt{95/87} \approx 1.0450$ | **3.135** | 0.809 | 0.639 | **4.180** | 1.079 | 0.852 |
| **25Y** | $1.0000$ | **3.000** | 0.600 | 0.517 | **4.000** | 0.800 | 0.690 |

Every horizon achieves the **exact same posterior certainty**:
- **Silver / Gold bar:** $z_{\text{post}} = 3.0\sqrt{25/29} \approx 2.785 \implies P(\theta > 0 \mid \text{data}) = \mathbf{99.73\%}$.
- **Platinum bar:** $z_{\text{post}} = 4.0\sqrt{25/29} \approx 3.714 \implies P(\theta > 0 \mid \text{data}) = \mathbf{99.990\%}$.

Notice that shorter horizons also demand a **higher posterior shrunk Sharpe** (e.g., `0.93` vs `0.52` at Silver/Gold; `1.24` vs `0.69` at Platinum), providing an extra margin of safety for finite-horizon regime uncertainty.

### 3.2 In-Horizon Gauntlet Upgrades (S4 + S3 + Reframed S5)

Pipeline execution order remains `S0 → S1 → S2 → S4 → S3` identically across both `pairs` and `lead_lag`.

1. **S0–S2 (Kill gates — unchanged):** S0 calibration, S1 discovery screen (`|t| >= 2.0`), S2 block-permutation null (`p_perm <= 0.05`, $B = 1000$, PCG64, block $\lceil T^{1/3} \rceil$). Evaluated strictly on the trailing post-warmup discovery window (up to `max_formation` extra warmup bars are pre-fetched strictly for S4 formation/CSCV). S0–S2 failures are killed and mint nothing.
2. **S4 (Scored walk-forward + Non-Normal/HAC $t_{\text{robust}}$ + In-Horizon CSCV PBO + Sub-Window Consistency):**
   S4 remains a **scored stage** (not a binary kill), computing three evidence checks on the trial's own post-warmup horizon window $T$:
   - **Walk-forward bar:** `net SR > 0`, `|t_net_robust| >= t_hurdle(3.0, Y)` where $t_{\text{net,robust}} = t_{\text{IID}} / \sqrt{\max(1, 1 - g_3 \widehat{\text{SR}} + \frac{g_4 - 1}{4}\widehat{\text{SR}}^2) \cdot \max(1, S/\gamma_0)}$ (non-normal Mertens variance + one-sided Andrews Newey–West HAC deflation; never inflates under negative autocorrelation), and `MinTRL <= min(T_eff, T)`.
   - **In-horizon CSCV PBO:** computed over the family's horizon-aware pre-registered variant grid (`s4_variant_grid` / `s4_variant_grid_lead_lag`, replacing `step=252` with `step=90` on `5Y` so rebalance `step <= b` even after warmup trimming) using horizon-matched $S \in \{10, 12, 16, 16\}$ and leading `max(warmup_bars, max_formation)` warmup rows trimmed before Block 0. Requirement: `pbo <= 0.5` (fails closed if `None`).
   - **Sub-window consistency (anti-fluke check):** partition the horizon's post-warmup finite walk-forward net returns into **5 equal contiguous blocks** (`5×1y`, `5×2y`, `5×3y`, `5×5y`; failing closed on any non-finite element). Let $n_{\text{pos}}$ be the count of blocks with strictly positive cumulative net return, require total cumulative return $\sum_{k=1}^{5} R_k > 0$, and let
     $$s_{\max} = \frac{\max_k \max(R_k, 0)}{\sum_{k=1}^{5} \max(R_k, 0)}$$
     be the largest single-block share of positive cumulative net return ($1.0$ if denominator is $0$).
     - **Silver / Gold consistency bar (`consistency_silver_ok`):** $\sum R_k > 0$, $n_{\text{pos}} \ge 3$, AND $s_{\max} \le 0.60$.
     - **Platinum consistency bar (`consistency_platinum_ok`):** $\sum R_k > 0$, $n_{\text{pos}} \ge 4$, AND $s_{\max} \le 0.50$.
3. **S3 (Mint-Time Admission Gate — unchanged):** `DSR >= 0.95` (using the frozen `stratum_epoch` A.3 `n_eff`) AND `BH-FDR q <= 0.10` within the horizon's own `(family, scope_id)` stratum. Failure caps the minted card at `bronze` (never re-applied after mint).
4. **S5 (Reframed as Cross-Horizon Provenance):**
   - For the four canonical `horizon_*` scopes, **S5 no longer blocks or downgrades a shorter-horizon card's tier** solely because deeper history wasn't tested or didn't hold. Each horizon stands on its own full gauntlet (`S0–S2 + S4 + PBO + consistency + S3`).
   - Instead, the engine records **horizon provenance** on the card:
     - `horizon_years`: `5 | 10 | 15 | 25`
     - `available_horizons`: list of canonical horizons in `{5, 10, 15, 25}` supported by the pair's common pre-delist warehouse overlap
     - `history_status`:
       - `full_depth` — minted at `25Y`
       - `listing_limited` — minted at the deepest canonical horizon the assets' listing history supports (no deeper horizon exists in the warehouse)
       - `deeper_available` — deeper canonical horizon(s) exist in the warehouse and may be tested separately

### 3.3 Card Tier Rules (`tier_from_stats` — Raw, N-Independent)

After passing the S3 mint-time admission gate (`DSR >= 0.95` and `BH-FDR q <= 0.10`; fail ⇒ cap at `bronze`), tier is computed solely from raw, N-independent, ledger-recorded stats on the card's own horizon $Y$ using `t_net_robust`:

- **Bronze:** S0–S2 pass (minimum card tier; any S0–S2 passer mints).
- **Silver:** S4 walk-forward bar (`net SR > 0`, `|t_net_robust| >= t_hurdle(3.0, Y)`, `MinTRL <= min(T_eff, T)`) AND `p_perm <= 0.05` AND `pbo <= 0.5` AND `consistency_silver_ok` ($\sum R_k > 0$, $n_{\text{pos}} \ge 3$, $s_{\max} \le 0.60$).
- **Gold:** Silver bar AND `p_perm <= 0.01`.
- **Platinum:** Gold bar AND `|t_net_robust| >= t_hurdle(4.0, Y)` AND `consistency_platinum_ok` ($\sum R_k > 0$, $n_{\text{pos}} \ge 4$, $s_{\max} \le 0.50$).

Missing (`None`) components always fail closed and drop to a lower tier.

### 3.4 Survivor Classes on Canonical Horizon Scopes

- `validated-green`: S0–S2 pass + S4 bar + PBO ≤ 0.5 + `consistency_silver_ok` + S3 admission pass (mints Silver, Gold, or Platinum).
- `on-watch-amber-s4-evidence`: S0–S2 pass, missed S4 walk-forward / PBO / consistency bar (mints Bronze).
- `on-watch-amber-s3-evidence`: S0–S2 + S4/PBO/consistency pass, missed S3 DSR/BH admission gate (mints Bronze).

---

## 4. Up to 4 Cards per Connection & Cross-Horizon Identity

### 4.1 Multi-Horizon Minting & Inventory Mechanics

- Because `scope_id` is part of the card's `canonical_spec`, **one underlying statistical connection can mint up to 4 distinct regular cards** — one for each of `5Y`, `10Y`, `15Y`, and `25Y`.
- Testing additional horizons of the same connection is explicitly permitted: each card is independently pre-registered in its horizon's stratum, carries its horizon badge prominently, and consumes its own vault slot (`bronze: 2, silver: 4, gold: 6, platinum: 8` base capacity).
- Duplicate re-minting of the **same connection at the same horizon** (same `spec_hash`) continues to produce FIFO **ghost cards** (`kind='ghost'`) unchanged.

### 4.2 Opaque Cross-Horizon `connection_key`

To link cards that represent the same underlying connection across different horizons **without ever storing or exposing tickers** (v3 §12):

- Compute `connection_key = "conn-v1-" + HMAC_SHA256(card_secret, b"conn:v1:" + canonical_json(connection_identity))`, where `connection_identity` contains `(family, normalized_entity_stems, core_strategy_params)` **excluding** `scope`, `scope_id`, `holdout_bars`, and `s2_B`. Entity stems strip trailing exchange suffixes (preserving class shares such as `BRK.B`) while strategy hyperparameters (`formation`, `open_z`, `close_z`, `lag_bars`, `hold_bars`, `step`) remain inside `connection_identity` so distinct statistical connections between the same two stocks stay distinct.
- Persist `connection_key` strictly DB-internal on the `card` table (never emitted on shareable card faces or HTTP API responses; authenticated owner endpoints `/api/vault` and `/api/cards` emit an owner-scoped `connection_group_key = "cgrp-v1-" + HMAC_SHA256(card_secret, b"cgrp:v1:" + owner_handle + b"\x00" + connection_key)`).
- Uses of `connection_key` / `connection_group_key`:
  1. Enforcing the **no-duplicate-connection rule** inside Ranked and Custom Decks (§5.1).
  2. Grouping an owner's multi-horizon cards for the same connection in Vault / UI views (`connection_group_key`) without exposing cross-user correlation or shareable face leaks.

### 4.3 Live Decay, Upgrades & Health (Horizon-Matched Symmetric Live Bar — Decision `3b`)

- Post-mint **Health** (`health_ratio`) and **bidirectional live-window decay/upgrades** ([decay.py](file:///root/sift/sift/cards/decay.py)) run on the trailing 12-month (`252`-bar) out-of-sample live window (`WINDOW_BARS = 252`, `card age > 252`, two consecutive annual windows, 90d rate limit).
- **Horizon-matched symmetric live bar (`window_t_hurdle`):** each card's live window is evaluated against its **own** horizon's mint Sharpe threshold:
  $$\tau_{\text{live}}(B, T_{\text{win}}, \text{scope}) = t_{\text{hurdle}}(B, Y_{\text{scope}}) \sqrt{\frac{T_{\text{win}}}{T_{\text{scope}}}}$$
  yielding exact 252-bar live `|t|` hurdles (`Silver/Gold` / `Platinum`): **0.60 / 0.80** (`25Y`), **0.81 / 1.08** (`15Y`), **1.04 / 1.39** (`10Y`), **1.67 / 2.23** (`5Y`). Legacy non-horizon cards keep `0.75 / 1.00`.
- **Gold floor & family dispatch:** `meets_tier_bar(..., "gold")` requires Silver's horizon-matched Sharpe floor (`|t_win| >= window_t_hurdle(3.0, T_win, scope_id)`) in addition to `p_perm <= 0.01`; `_window_stats` dispatches by `card.family` (block sign-flip `|t_HAC|` for `lead_lag`, `mean_reversion_stat` for `pairs`); `default_re_evaluator` enforces S3 mint-time admission (`s3.status == "pass"` and `DSR >= 0.95`, else `"bronze"`) so `run_pass()` never crashes on S3-capped Bronze cards.

---

## 5. Multi-Horizon Decks (S6 Portfolio Layer)

### 5.1 No-Duplicate-Connection Rule (Always Enforced)

A deck (Ranked or Custom) may contain **at most one card per underlying `connection_key`**:
- **Ranked decks (`ranked_membership`):** before taking top-$K$, collapse any cards sharing a `connection_key` to a single winner using deterministic precedence:
  1. Highest card tier (`platinum > gold > silver > bronze`)
  2. Deepest horizon (`25y > 15y > 10y > 5y`)
  3. Lexicographically smallest `card_id`
- **Custom decks (`register_custom`):** fail closed with `DeckError` if two submitted `member_card_ids` share the same non-null `connection_key`.

### 5.2 Horizon Added to the Fixed Enumerable Bucket Grid

Extend v4.2 §4's fixed ranked-deck bucket grid with a fourth enumerable axis, matching `sector`'s `"all"` pattern:

- `size ∈ {5, 10, 20, 50, 100}`
- `sector ∈ {"all"} ∪ GICS_SECTORS`
- `family_mix ⊆ {"pairs", "lead_lag"}` (non-empty)
- **`horizon ∈ {"mixed", "5y", "10y", "15y", "25y"}`** (default `"mixed"`)

All buckets remain free-tier (never pay-gated).

### 5.3 Effective Common Horizon in S6 (`deck_gauntlet`)

- **Pure-horizon buckets (`5y`, `10y`, `15y`, `25y`):** admit only regular cards whose `horizon_years` matches the bucket. S6 runs on that exact horizon (`T_eff = 1260 / 2520 / 3780 / 6300`), using `t_hurdle(3.0, Y_eff)`, `MinTRL <= T_eff`, and CSCV $S(Y_{\text{eff}})$.
- **Mixed buckets (`mixed`) and mixed Custom decks:** admit cards from any horizon (subject to §5.1 deduplication). S6 computes the deck's **effective common horizon**:
  $$Y_{\text{eff}} = \min_{c \in \text{members}} \text{horizon\_years}(c)$$
  - The `(T, K)` component-returns matrix is aligned to the trailing $T_{\text{eff}}$ bars where all $K$ cards overlap (zero look-ahead; no dynamic mid-window entry of shorter-horizon cards).
  - S6 evaluates `|t_net| >= t_hurdle(3.0, Y_eff)`, `MinTRL <= T_eff`, `pbo <= 0.5` with CSCV $S(Y_{\text{eff}})$, and `effective_n` diversification hardening unchanged.
  - S6 persists `horizon_bucket` (`"mixed"` or `"5y"`..`"25y"`) and `effective_horizon_years` (`5 | 10 | 15 | 25`) in the deck detail and face so a mixed deck containing a 5Y card is transparently labeled `Mixed · Tested over 5Y`.

---

## 6. Card Face, Deck Face & Copy Compliance

- **Card face** ([face.py](file:///root/sift/sift/cards/face.py), [render.py](file:///root/sift/sift/cards/render.py)):
  - Displays a prominent **Horizon badge** (`5Y`, `10Y`, `15Y`, `25Y`), **history status** (`full depth` / `limited by listing history` / `deeper horizons available`), and in-horizon `pbo` + sub-window consistency fraction (e.g., `4/5 periods`).
  - **Ticker-guard safety:** all copy avoids ALL-CAPS 2–5 letter acronyms not in `_FACE_WHITELIST` (specifically, use *"limited by listing history"* — never `"IPO"` — so `_guard_no_tickers` never false-positives or weakens).
  - Never includes P&L, returns, profit expectations, direction/sign, or urgency/FOMO language — every new string is built in [sift/cards/copy.py](file:///root/sift/sift/cards/copy.py) / [sift/decks/copy.py](file:///root/sift/sift/decks/copy.py) and passes fail-closed `assert_copy_clean`.
- **Deck face** ([sift/decks/copy.py](file:///root/sift/sift/decks/copy.py)):
  - Displays `horizon_bucket` and `effective_horizon_years` (e.g., `Pure 25Y Deck` vs. `Mixed Deck — tested over 5Y`).
- **Glossary additions:** add plain-language tooltips for `horizon`, `sub-window consistency`, and `effective deck horizon`.

---

## 7. Kill-Switch & Clean Rollout

- All v4.4 changes stay behind existing `cards_v4_1` and `decks_v4_2` feature flags (fail-closed when off).
- Production mining, card minting, and deck ranking run cleanly on the four `horizon_{5,10,15,25}y_top1k` scopes — no legacy pre-v4.4 production data is carried forward.

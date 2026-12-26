# SIFT v4.5 — Causal S4 Microstructure Costs, Continuous Walk-Forward & CSCV Calibration Amendment

> **Owner decision: 2026-12-26 (Track 4B Carbon Econometrics Pass).**
> Canonical home: `sift` / `main` / `docs/cards-decks-amendment-v4.5.md`
> (indexed in `sift-research` / `main` / `docs/SPEC-INDEX.md`).

## 0. Scope, Governance & Forward-Only Rule

This amendment codifies the econometric and statistical remediations approved after the Block 4 Track 4B Carbon adversarial audit (`ECON-01`, `ECON-01b`, `ECON-02`, `ECON-03`, `ECON-04`, `ECON-06`, `ECON-07`) and `B = 2,000` (`62,000`-trial) null-calibration sweep on the EODHD point-in-time (PIT) Top-1,000 US common-stock warehouse.

Per `docs/GOVERNANCE.md` §4:
- **Forward-only application (`ENGINE_VERSION = "v4.5"`):** All changes in this amendment apply strictly to future runs under `engine_version = "v4.5"`. Historical `v4.4` trials and ledgers are never retroactively rescored.
- **Pre-registered horizon hurdles unchanged:** All four canonical horizons (`5Y`, `10Y`, `15Y`, `25Y`), exact Bayesian credibility-scaled tier hurdles $t_{\text{hurdle}}(B, Y)$ (`v4.4 §3.1`), `S1_THRESHOLD = 2.0`, `S2_P_MAX = 0.05`, `S2_B = 1000`, `S3_DSR_MIN = 0.95`, `S3_BH_Q = 0.10`, `S4_PBO_MAX = 0.50`, and 5-block sub-window consistency thresholds remain **unchanged**.

Predecessors (repo / branch / path):
- **v4.4** multi-horizon cards & decks amendment — `sift` / `main` / `docs/cards-decks-amendment-v4.4.md`
- **Lead–lag family spec** — `sift` / `main` / `docs/lead-lag-family-spec.md` (`sift-research` / `main` / `docs/lead-lag-family-spec.md`)
- **v4.3** data vendor & scope amendment — `sift-research` / `main` / `docs/SIFT-Data-Vendor-Amendment-v4.3.md`
- **v4.2** cards & decks build spec — `sift` / `main` / `docs/cards-decks-spec-v4.2.md`
- **v4** consolidated product scope — `sift-research` / `main` / `docs/SIFT-Product-Scope-v4-Cards-Vault-Folded.md`

Supersedes / amends:
- **v4.2 §2 / v4.4 §3.2 / `lead-lag-family-spec.md` §2 (S4 transaction-cost estimator & family symmetry)** — replaces daily price-bounce Roll half-spread estimation and `pairs` S4 placeholder spreads on canonical horizon scopes with the causal PIT dollar-volume and return-volatility estimator (`adv_vol_v1`), repairs the `2×` factor in `roll_half_spread_bps_window` (`1×` true Roll half-spread fallback when dollar volume is absent), and updates `lead_lag` Owner Decision #5's Bronze floor to include `t_net_robust >= 1.0`.
- **v4.2 §2 / v4.4 §3.2 (`pairs` S4 walk-forward continuity & S1 screen alignment)** — runs continuous-position walk-forward across `step` rebalance boundaries on canonical horizon scopes (`continuous = True`, eliminating block-boundary position drops and unpaid exit liquidations) and unifies offline harness scripts onto the active gross-strategy S1 discovery screen used in live server-side mining.
- **v4.2 §2 & §4 / v4.4 §3.2 & §5.3 (CSCV odd-$N$ untied median weighting & S6 `t_net_robust` / Ranked Deck intake)** — weights untied exact-median OOS ranks (`0.5`) in `cscv_pbo` (keeping tied degenerate medians fail-closed at `1.0`), upgrades S6 `deck_gauntlet` on canonical horizon scopes from IID `t_stat_sharpe` to `sharpe_t_nonnormal_hac` (`t_net_robust`), and excludes cards with known non-positive S4 net Sharpe (`sr_ann <= 0`) from S6 `ranked_membership`.
- **v4.2 §2–§5 / v4.4 §3.3 & §6 (S4 `StageResult` units, signed-$t$ guards & negative-Sharpe PBO display)** — aligns `StageResult("s4")` `threshold` to `sr_ann` units ($\tau_{\text{cal}} / \sqrt{T / 252}$), enforces signed positive $t$-statistics across all tier/rank/upgrade helpers, and suppresses misleading `pbo` display whenever net Sharpe is non-positive.

Inherits **unchanged**:
- **v3 §12 hard rules** (server-side mining only; zero tickers, prices, or directional calls in client artifacts; "SIFT does not trade").
- **v4.1 §6 / v4.2 §5 legal & copy posture** (non-transferable cards & decks; rarity/evidence/survival copy only; fail-closed compliance guards).
- **v4.3 single-vendor EODHD PIT discipline** (survivorship-bias-free warehouse; delisted equities retained and `NaN`-masked post-delist).

---

## 1. Causal S4 Microstructure Half-Spread Model (`adv_vol_v1`, `ECON-01` & `ECON-01b`)

### 1.1 Empirical Diagnosis on PIT Top-1,000 Equities
1. **True Roll (1984) half-spread (`1×` vs `2×`):** Under Roll (1984), $p_t = m_t + c_{\text{half}} q_t$ with $q_t \in \{-1, +1\}$ i.i.d. yields $\operatorname{cov}(\Delta p_t, \Delta p_{t-1}) = -c_{\text{half}}^2$, so the **one-way half-spread** is $c_{\text{half}} = \sqrt{-\operatorname{cov}}$ (whereas $2\sqrt{-\operatorname{cov}}$ is the full round-trip spread). Charging $2\sqrt{-\operatorname{cov}}$ per side via `apply_costs` charged `4×` half-spread per round-trip (`median = 44.98 bps` per side at $F = 120$, temporal IQR `107.79 bps`).
2. **Daily autocovariance root-noise floor:** On daily bars ($\sigma \approx 200\text{ bps/day}$), sample lag-1 autocovariance noise over $F = 120$ bars has standard deviation $\sigma^2 / \sqrt{F} \approx 3.65 \times 10^{-5}$ — roughly $9{,}000\times$ larger than true NBBO bounce covariance ($-4 \times 10^{-8}$ at $c_{\text{half}} = 2\text{ bps}$). Even `1×` Roll charges median `22.49 bps` per side (`23.75 bps` on top-quartile mega-caps) with zero monotonicity across liquidity quartiles.
3. **Symmetric `pairs` wiring (`ECON-01b`):** `GauntletRunner.run_gauntlet` previously left `pairs` S4 and CSCV PBO on `walk_forward_returns`'s `"placeholder"` default (`100.0 bps` per leg $\approx 200\text{ bps}$ per side), while holdout and S6 component extraction used `"roll"`.

### 1.2 Pre-Registered `adv_vol_v1` Causal Half-Spread Estimator
For any formation window $[t - F, t)$ (using strictly bars $< t$, zero look-ahead) on asset $i$:
1. Let $\sigma_{\text{bps}, i}(t - F : t) = 10^4 \cdot \operatorname{SD}(\Delta \log P_{i, u} : t - F < u < t)$ (sample standard deviation with `ddof = 1` over finite log-returns in the window; requires $\ge 5$ finite prices, else conservative fallback `100.0 bps`).
2. Let $\text{ADV}_i(t - F : t) = \operatorname{median}(DV_{i, u} : t - F \le u < t, \; DV_{i,u} > 0)$ be the trailing-window median split-adjusted USD daily `dollar_volume` (requiring $\ge 5$ strictly positive finite observations).
3. When both $\sigma_{\text{bps}, i}$ and $\text{ADV}_i$ are valid, the one-way half-spread in basis points is:
   $$\text{hs}_{i}^{\text{adv\_vol}}(t - F : t) \;=\; \operatorname{clip}\!\left(1.0 + 0.012\,\sigma_{\text{bps}, i} \left(\frac{\$50\text{M}}{\max(\text{ADV}_i,\; \$0.25\text{M})}\right)^{0.40},\; 1.5,\; 100.0\right)$$
4. **Automatic price-only fallback (`1×` Roll):** When `dollar_volume` is unavailable (`None` or $< 5$ positive finite points in $[t - F, t)$), `adv_vol_half_spread_bps_window` falls back automatically to the corrected `1×` Roll estimator:
   $$\text{hs}_{i}^{\text{roll}}(t - F : t) \;=\; \begin{cases} 100.0 & \text{if } < 5 \text{ finite log-returns in } [t - F, t), \\ \operatorname{clip}\!\left(\sqrt{-\hat{c}_1}\cdot 10^4,\; 1.0,\; 100.0\right) & \text{if } \hat{c}_1 = \operatorname{cov}(\Delta \log P_u, \Delta \log P_{u-1}) < 0, \\ 1.0 & \text{if } \hat{c}_1 \ge 0. \end{cases}$$

**Empirical PIT Top-1,000 properties ($F = 120$):** median `2.65 bps` (P75 `3.76 bps`, P95 `9.94 bps`, distress/pre-delist tail up to `100.0 bps`), within-stock temporal IQR `1.03 bps` ($105\times$ more stable than daily Roll), and strictly monotone across ADV quartiles (`2.08 → 2.53 → 2.98 → 3.69 bps`). Both `pairs` and `lead_lag` wire `adv_vol` identically across S4, in-horizon CSCV variant-grid PBO, S6 deck component reconstruction, and S5 on canonical `horizon_*` scopes (retaining linear participation slippage and `lead_lag`'s `1.0 bp` market-hedge leg floor unchanged).

### 1.3 `lead_lag` Decision #5 Bronze Anti-Flood Floor under Realistic Costs
Because `lead_lag` S2 (`|t_HAC(gamma_hat)|`) and S4 (`lead_lag_walk_forward`) evaluate the same $T$-bar discovery window, top-1% full-window noise draws ($p_{\text{perm}} \le 0.01$) retain positive walk-forward net Sharpe on `~60–82%` of draws once realistic `adv_vol_v1` spreads replace `45 bps` `2×` Roll (`0.35%–1.15%` pure-noise Bronze rate at `B = 2,000`, `0 / 10,000` Silver+). To keep pure-noise Bronze minting strictly inside the pre-registered `0.1%–0.4%` band across all `(horizon, lag_bars)` cells (`0.15%–0.35%` empirically at `B = 2,000`), `lead_lag` Bronze minting requires:
$$p_{\text{perm}} \le 0.01 \;\land\; \widehat{\text{SR}}_{\text{ann}}^{\text{net}} > 0 \;\land\; t_{\text{net,robust}} \ge 1.0$$
(`LEAD_LAG_BRONZE_T_ROBUST_MIN = 1.0`; Silver/Gold/Platinum hurdles $t_{\text{hurdle}}(3.0, Y) \in [3.000, 3.737]$ and $t_{\text{hurdle}}(4.0, Y) \in [4.000, 4.983]$ are untouched).

---

## 2. Continuous `pairs` Walk-Forward Across Rebalance Boundaries (`ECON-04`)

In `v4.4`, `stats.walk_forward_returns` re-initialized `pos[0] = 0.0` and `bx[0] = by[0] = 0.0` at every `step` (`120`-bar) refit boundary, discarding the boundary transition return $t - 1 \to t$ and liquidating open positions at block end without charging exit half-spread.

Under `v4.5` (`continuous = True` on all canonical `horizon_*` scopes and S6 deck component reconstructions):
1. At each refit bar $t = F + m \cdot \text{step}$, OLS hedge parameters $(\hat{\alpha}_m, \hat{\beta}_m)$, spread mean/SD $(\hat{\mu}_m, \hat{\sigma}_m)$, and causal half-spreads $(\text{hs}_{x,m}, \text{hs}_{y,m})$ are estimated strictly on $[t - F, t)$.
2. Position state $p_{k-1} \in \{-1, 0, +1\}$ carries continuously across refit boundaries ($k \ge F$). At bar $k$, $z_k$ is evaluated from the active block's causal formation parameters; the position target $p_k$ determined at close of bar $k$ earns the active two-leg spread return on bar $k + 1$, and any turnover $|p_k - p_{k-1}|$ (plus hedge-leg rebalance drift $|\hat{\beta}_m - \hat{\beta}_{m-1}| \cdot |p_k|$ when an open position is held across a refit boundary) pays causal entry/exit half-spread + participation slippage on the fill bar $k + 1$.
3. Pre-warmup bars $[0, F)$ carry zero position (`net[:F]` trimmed prior to S4 scoring and CSCV PBO, matching `lead_lag_walk_forward`). Legacy non-horizon callers retaining `continuous = False` preserve anchored per-block compatibility for historical regression fixtures.

---

## 3. `pairs` Active-Strategy S1 Unification & S6 Ranked-Deck Intake (`ECON-06` & `ECON-03`)

1. **Unified active-strategy S1 input (`ECON-06`):** Offline sweep, first-run, validation, and null-calibration harnesses align with live server-side mining (`sift/web/mining.py`) by passing active causal strategy gross returns `pairs_strategy_returns(eval_pair, formation=formation, open_z=open_z, close_z=close_z)["gross"][formation:]` into S1 (`excess_returns`) and stationary first-differenced `spread_returns[1:]` into S2 (`mean_reversion_stat`). Passing untraded passive `diff(spread)` into S1 is retired because a stationary cointegrated spread has passive drift $O(1/\sqrt{T}) \to 0$ (falsely rejecting stationary spreads while passing diverging random walks into S2).
2. **`pairs` Bronze discovery log preserved; S6 `ranked_membership` positive-SR filter (`ECON-03`):**
   - `pairs` S1 (active gross strategy $t$-stat) and S2 (spread mean-reversion permutation test) evaluate distinct statistics (`0.10%–0.70%` null S0–S2 pass rate at `B = 2,000`), so `pairs` continues to mint `bronze` (`on-watch-amber-s4-evidence`) as an honest cointegration discovery record when S0–S2 pass even if S4 OOS net Sharpe is non-positive.
   - To prevent cost-negative `bronze` cards from contaminating S6 Ranked Decks when higher tiers do not fill bucket size $K$, `ranked_membership` excludes any card whose recorded S4 walk-forward `sr_ann` is known and $\le 0.0$.

---

## 4. CSCV Odd-$N$ Untied Median Weighting (`ECON-07`) & S6 `t_net_robust` (`ECON-02`)

### 4.1 Symmetric Untied Odd-$N$ Median Rule in `cscv_pbo`
In Combinatorially Symmetric Cross-Validation (`stats.cscv_pbo` and `web/dsr-calculator.js`), for $N$ candidate columns and in-sample winner $j^*$, let $n_{\text{better}} = \#\{j : \widehat{\text{SR}}_{\text{OOS}}(j) > \widehat{\text{SR}}_{\text{OOS}}(j^*)\}$ and $n_{\text{tied}} = \#\{j : \widehat{\text{SR}}_{\text{OOS}}(j) = \widehat{\text{SR}}_{\text{OOS}}(j^*)\}$ (including $j^*$ itself, so $n_{\text{tied}} \ge 1$), with mid-rank $r = n_{\text{better}} + (n_{\text{tied}} - 1)/2$ and logit $\lambda = \ln\!\left(\frac{r + 0.5}{N - r - 0.5}\right)$.

When $N$ is odd (`K = 5` smallest deck bucket; `N = 9` pre-registered card variant grids), an **untied** exact median OOS finish ($n_{\text{tied}} = 1$ and $2 n_{\text{better}} + 1 = N$) yields $\lambda = 0.0$. Classifying $\lambda \ge 0.0$ as $1.0$ inflated exchangeable-null $\mathbb{E}[\text{PBO}]$ to `0.6266` at $K = 5$ and `0.5774` at $N = 9$.

Under `v4.5`, each CSCV split contributes overfit weight:
$$w_c \;=\; \begin{cases} 1.0 & \text{if } \lambda_c > 0, \\ 0.5 & \text{if } n_{\text{tied}} = 1 \;\land\; 2 n_{\text{better}} + 1 = N \quad (\text{untied odd-}N\text{ exact median}), \\ 1.0 & \text{if } \lambda_c = 0 \;\land\; n_{\text{tied}} > 1 \quad (\text{tied degenerate median — fail-closed}), \\ 0.0 & \text{if } \lambda_c < 0, \end{cases}$$
and $\text{PBO} = \frac{1}{|\mathcal{C}|}\sum_{c \in \mathcal{C}} w_c$. All even-$K$ values ($K \in \{10, 20, 50, 100\}$) and all flat/constant degenerate matrices ($\text{PBO} = 1.0$) are invariant, while exchangeable-null $\mathbb{E}[\text{PBO}]$ at $K = 5$ (`0.5284`) and $N = 9$ (`0.5231`) aligns with even $K$.

### 4.2 Non-Normal & HAC-Deflated `t_net_robust` in S6 `deck_gauntlet`
On canonical horizon evaluations (`horizon` bucket or `horizon_*` scope), S6 `deck_gauntlet` evaluates its $t$-statistic hurdle using `stats.sharpe_t_nonnormal_hac(net)` (`t_net_robust >= t_hurdle(3.0, Y_eff)`, signed positive) rather than IID `t_stat_sharpe`, matching card-level S4 (`v4.4 §3.2`) and recording both `t_net` (IID diagnostic) and `t_net_robust` in the S6 detail payload.

---

## 5. S4 `StageResult` Unit Alignment, Signed-$t$ Guards & Negative-Sharpe PBO Display (`ECON-03`)

1. **S4 `StageResult` unit alignment:** `StageResult("s4")` retains `statistic = sr_ann` (preserving per-bar `V_stratum` scaling $V = \operatorname{Var}(\text{sr\_ann} / \sqrt{252})$ in `Ledger.update_var_stat`) and sets `threshold` to the matching annualized-Sharpe hurdle:
   $$\tau_{\text{SR,ann}} \;=\; \frac{\tau_{\text{cal}}(\text{scope})}{\sqrt{T / 252}}$$
   while retaining `detail["tau_cal"] = tau_cal` and recording `detail["tau_sr_ann"] = tau_sr_ann`.
2. **Signed positive $t$-statistic enforcement:** `tier_from_stats` (`sift/cards/__init__.py`), live-window `meets_tier_bar` (`sift/cards/decay.py`), and `deck_rank_from_stats` (`sift/decks/__init__.py`) require signed positive $t \ge \text{hurdle}$ (never `abs(t) >= hurdle`), ensuring negative-Sharpe series can never qualify for `silver`+, live tier upgrades, or deck ranks `S`/`A`/`B`.
3. **Negative-Sharpe PBO display suppression:**
   - **Public card faces & PNG renders (`sift/cards/face.py`, `sift/cards/render.py`):** populate `s4_pbo` on public card faces only when `s4_detail["sr_ann"] > 0.0` (emitting `None` when `sr_ann <= 0`), so rank-stable losing parameter grids on Bronze cards never display `pbo = 0.00`.
   - **Browser DSR/PBO calculator (`web/dsr-calculator.js`):** when every column of a user-supplied return matrix has non-positive mean/Sharpe, display an amber `NON-POSITIVE SHARPE` warning badge instead of a green `PASS <= 50.0%` pill.

---

## 6. Null-Calibration Protocol Note (`ECON-02`, `B = 2,000` Verified)

In synthetic FFT phase-randomization benchmarks (`scripts/run_null_calibration.py`), forcing the discrete DC Fourier bin $F_0 \equiv 0$ pins the finite-sample full-window sum $\sum_{t=0}^{T-1} R_{t,j} \equiv 0$, inducing deterministic $-1.0$ IS/OOS sum correlation ($\text{PBO} \equiv 1.0$) and bridge-reversal drift drag. For multi-asset S6 portfolio null calibration (`unpin_dc = True`), population-zero-mean stationary returns draw the Whittle DC component $F_0 \sim \mathcal{N}(0, \hat{P}_{\text{low}})$ where $\hat{P}_{\text{low}} = \frac{1}{m}\sum_{k=1}^{m} |F_k|^2$ ($m = \min(5, N_{\text{interior}})$). Across `B = 2,000` replicates per configuration (`18,000` Experiment A card trials across 9 configs + `44,000` Experiment B S6 trials across 22 pinned, unpinned Whittle, and moving-block-bootstrap configs), false-pass counts were **`0 / 2,000`** in every configuration (`Wilson 95% CI = [0.0000, 0.001917] < 0.002`).

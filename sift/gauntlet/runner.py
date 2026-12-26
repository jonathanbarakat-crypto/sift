"""Gauntlet stage runner: executes S0-S5 for a registered trial and records
every stage result into the ledger (append-only, schema of task 1/8).

A stage that is not run cannot pass: the verdict is computed only from
recorded stage rows. S5 registry-depth validation runs automatically on every
S0-S4 survivor — never opt-in, never skippable (v3 §8.3): survivors that fail
full-depth become on-watch-amber, not validated-green (v3 §8.4).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np

from sift.gauntlet import config as cfg
from sift.gauntlet import families, stats, v42
from sift.gauntlet import lead_lag as ll
from sift.gauntlet import s5 as s5stats
from sift.registry import Ledger


@dataclass
class StageResult:
    stage: str
    status: str                 # pass | fail
    statistic: float | None
    threshold: float | None
    p_value: float | None = None
    n_stratum: int | None = None
    v_stratum: float | None = None
    dsr: float | None = None
    q_bh: float | None = None
    seed: int | None = None
    n_eff: float | None = None      # sift #59: A.3 independent N used for DSR
    rho_bar: float | None = None    # average inter-trial correlation behind n_eff
    epoch: int | None = None        # frozen evaluation epoch of the admission N
    detail: dict = field(default_factory=dict)


class GauntletRunner:
    """Runs stages S0-S5 against a Ledger. Pure orchestration; family-specific
    statistics live in `sift.gauntlet.stats`, `sift.gauntlet.lead_lag`, and
    `sift.gauntlet.families`."""

    def __init__(self, ledger: Ledger, seed: int = 0, card_minter=None,
                 admission_epoch: int | None = None,
                 panel_corr: np.ndarray | None = None):
        self.ledger = ledger
        self.seed = seed
        # v4.1: optional CardMinter (sift.cards.minting). When set, a
        # survivor mints exactly one card (flag-gated) — v4.2: EVERY S0-S2
        # passer mints at bronze+; killed trials (S0-S2 failures) mint
        # nothing. None keeps v3 behavior.
        self.card_minter = card_minter
        # sift #59: the pre-registered evaluation epoch whose FROZEN stratum
        # denominator (stratum_epoch) the S3/S5 admission bar uses. None =
        # latest frozen epoch if any, else live raw N (raw_fallback).
        self.admission_epoch = admission_epoch
        # sift #59: panel asset return-correlation matrix (N x N) used to
        # derive the A.3 average inter-trial correlation rho_bar for a stratum
        # (shared-asset legs correlate). None -> rho_bar from the frozen epoch
        # row if present, else 0.0 (raw fallback).
        self.panel_corr = None if panel_corr is None else np.asarray(panel_corr, float)

    # -- sift #59: correlation-adjusted independent N (DSR Appendix A.3) -----

    def _admission_n_eff(
        self, scope_id: str, n_stratum: int, *, family: str = "pairs"
    ) -> tuple[float, float, int | None, str, dict]:
        """Resolve the DSR admission denominator for `(family, scope_id)` (sift #59).

        Order of preference:
        1. the FROZEN stratum_epoch row for the runner's admission epoch
           (latest frozen epoch when admission_epoch is None) — identical
           trials face an identical bar within the epoch;
        2. recompute from the runner's panel_corr (A.3 average inter-trial
           correlation; for a pairs/lead_lag stratum the shared-asset legs make
           two trials correlated, approximated by the mean off-diagonal of
           the panel correlation matrix) WITHOUT freezing — the live count
           is only a fallback when no epoch was pre-registered;
        3. raw fallback: n_eff = n_stratum, rho_bar = 0.0, method
           'raw_fallback' (recorded, never silent).

        Production engines pre-register the epoch explicitly with
        set_admission_epoch BEFORE running trials (path 1); paths 2-3 are
        recorded fallbacks so the admission denominator is always auditable.

        Returns (n_eff, rho_bar, epoch, method, detail). The RAW
        n_stratum is returned separately by callers for audit.
        """
        frozen = self.ledger.stratum_epoch_stats(
            scope_id, self.admission_epoch, family=family)
        if frozen is not None:
            return (frozen["n_eff"], frozen["rho_bar"], frozen["epoch"],
                    frozen["method"], frozen["detail"])
        if self.panel_corr is not None and self.panel_corr.shape[0] >= 2:
            rho = stats.mean_inter_trial_correlation(self.panel_corr)
            n_eff = stats.implied_independent_n(max(n_stratum, 1), rho)
            detail = {"panel_assets": int(self.panel_corr.shape[0]),
                      "source": "panel_corr_a3", "frozen": False,
                      "family": family}
            return (n_eff, rho, self.admission_epoch, "a3_avg_corr", detail)
        return (float(max(n_stratum, 1)), 0.0, self.admission_epoch,
                "raw_fallback", {"reason": "no frozen epoch and no panel_corr",
                                 "family": family})

    def set_admission_epoch(self, scope_id: str, epoch: int, *,
                            panel_corr: np.ndarray | None = None,
                            n_eff: float | None = None,
                            rho_bar: float | None = None,
                            m_trials: int | None = None,
                            method: str | None = None,
                            detail: dict | None = None,
                            family: str = "pairs") -> dict:
        """Pre-register (freeze) the evaluation epoch's admission denominator
        for `(family, scope_id)` (sift #59): compute n_eff from the A.3 average
        inter-trial correlation (panel_corr, or an explicitly supplied
        rho_bar/n_eff) and freeze it in stratum_epoch. Returns the frozen
        row. Re-freezing the same epoch with different values raises —
        the epoch bar is immutable once pre-registered.

        `m_trials` is the pre-registered total M of dependent trials the
        epoch will contain (e.g. the candidate-pair count known before the
        run loop starts); default is the stratum's CURRENT registration
        count. Freezing with the epoch's final M is what makes identical
        trials face an identical bar: the counter is not read per-trial at
        evaluation time."""
        n_stratum, _ = self.ledger.stratum_stats(scope_id, family=family)
        m = int(m_trials) if m_trials is not None else max(n_stratum, 1)
        if n_eff is not None and rho_bar is not None:
            neff, rho = float(n_eff), float(rho_bar)
            meth = method or "a3_avg_corr"
            det = dict(detail or {})
        else:
            corr = panel_corr if panel_corr is not None else self.panel_corr
            if corr is None:
                raise ValueError(
                    "set_admission_epoch needs panel_corr (or explicit "
                    "n_eff/rho_bar) to compute the A.3 denominator")
            rho = stats.mean_inter_trial_correlation(corr)
            neff = stats.implied_independent_n(m, rho)
            meth = method or "a3_avg_corr"
            det = dict(detail or {})
            det.setdefault("panel_assets", int(np.asarray(corr).shape[0]))
        det.setdefault("m_trials_preregistered", m)
        det.setdefault("family", family)
        self.ledger.freeze_stratum_epoch(
            scope_id, epoch, n_eff=neff, rho_bar=rho, method=meth, detail=det,
            n_eff_raw=m, family=family)
        self.admission_epoch = epoch
        return self.ledger.stratum_epoch_stats(scope_id, epoch, family=family)

    # -- individual stages -------------------------------------------------
    def run_s0(self, trial_id: str, x: np.ndarray, y: np.ndarray,
               beta_true: float, half_life_true: float,
               spread: np.ndarray | None = None) -> StageResult:
        """S0 calibration: AR(1) cointegrated fixture must reproduce the
        analytic hedge ratio and half-life within pre-registered tolerances.

        `spread` (optional) is the PLANTED spread series; when given, the
        half-life assertion runs on it directly (log-space fixtures plant the
        spread there), otherwise on y - beta_true*x as before.

        REAL-DATA ROLE (finding #14, doc-only — no behavior change): on real
        data (first_run) beta_true is the pair's own levels-OLS hedge and
        half_life_true the measured half-life, so the beta assertion is
        tautological (beta_hat - beta_true = 0.0 exactly) and S0's genuine
        real-data gate is the finite-half-life (mean-reversion) check — an
        explosive spread (phi_hat > 1, half-life = inf) fails half_life_ok
        and therefore S0. The planted AR(1) fixture (F-PAIR) remains the
        real calibration of both assertions."""
        r = stats.calibrate_ar1_fixture(
            x, y, beta_true, half_life_true,
            beta_tol=cfg.S0_BETA_TOL, hl_rel_tol=cfg.S0_HL_REL_TOL,
            spread=spread,
        )
        passed = r.passed
        return StageResult(
            "s0", "pass" if passed else "fail",
            statistic=r.beta_hat, threshold=beta_true,
            detail={"beta_hat": r.beta_hat, "beta_true": r.beta_true,
                    "half_life_hat": r.half_life_hat,
                    "half_life_true": r.half_life_true,
                    "beta_ok": r.beta_ok, "half_life_ok": r.half_life_ok},
        )

    def run_s1(self, trial_id: str, excess_returns: np.ndarray) -> StageResult:
        """S1 discovery screen: |t| >= 2.0 (screen only, not admission)."""
        r = stats.discovery_screen(excess_returns, threshold=cfg.S1_THRESHOLD)
        return StageResult("s1", "pass" if r["pass"] else "fail",
                           statistic=r["t"], threshold=cfg.S1_THRESHOLD)

    def run_s2(self, trial_id: str, series: np.ndarray, statistic_fn,
               B: int = cfg.S2_B, seed: int | None = None) -> StageResult:
        """S2 block-permutation null: p_perm <= 0.05, PCG64-seeded, block
        length ceil(T^(1/3)) (min 5), p = (1+#extreme)/(B+1).

        `statistic_fn(series)` must compute the candidate's predictive
        statistic on a (possibly block-permuted) spread-return series — e.g.
        -corr(cumsum(s)[:-1], s[1:]), the mean-reversion content. Block
        permutation preserves within-block dependence, so the null is valid
        under serial correlation (plain day-shuffle would be anticonservative).
        """
        seed = self.seed if seed is None else seed
        r = stats.block_permutation_null(series, statistic_fn, B=B, seed=seed)
        passed = r["p_perm"] <= cfg.S2_P_MAX
        return StageResult("s2", "pass" if passed else "fail",
                           statistic=r["observed"], threshold=cfg.S2_P_MAX,
                           p_value=r["p_perm"], seed=seed,
                           detail={"B": B, "block_len": r["block_len"]})

    def run_s3(
        self,
        trial_id: str,
        sr_hat_per_bar: float,
        T: int,
        p_value: float,
        scope_id: str,
        *,
        family: str | None = None,
        t_eff: float | None = None,
    ) -> StageResult:
        """S3 family+scope stratified DSR >= 0.95 AND BH-FDR enforced at family level:
        the candidate must be in the BH rejection set at q = S3_BH_Q over the
        (family, scope_id) stratum's S2 p-values (soundness #6, path A ENFORCE —
        the README advertises 'DSR>=0.95 + BH-FDR', so both gate).

        UNITS (#1/#16): `sr_hat_per_bar` is PER-BAR (callers pass
        sr_ann/sqrt(BARS_PER_YEAR)) and the ledger's stratum V is per-bar
        SR^2 (update_var_stat converts the stored ANNUALIZED s4 statistics
        before the variance), so sr_star inside stats.dsr shares units with
        sr_hat; stats.dsr runs the mint-time guard assert_sr_units_consistent
        before returning.

        What BH adds beyond S2's per-trial p<=0.05: S2 is a per-trial screen;
        BH-FDR controls the family-wise false discovery rate across the whole
        stratum (all trials sharing this family and scope), so a candidate that
        is only marginally significant in a large family (q_bh > q) is NOT
        admitted.

        Dependence caveat (documented, not silently assumed): BH assumes
        independence/PRDS on the p-values. Within-stratum trials share the
        universe and overlapping windows, so their p-values are positively
        correlated. Under PRDS BH still controls FDR; the conservative
        alternative under arbitrary dependence is Benjamini-Yekutieli
        (q/m -> q/(m * sum 1/i)). We state the PRDS assumption here rather
        than pretending independence; if the stratum is ever found to
        violate PRDS, switch to BY — do not weaken the gate.

        v4.2 §2-§3 (#170): S3's DSR is the MINT-TIME ADMISSION GATE only. The
        stage row records dsr, sr_star, n_stratum, n_eff, rho_bar, epoch,
        v_stratum, q_bh as "admission evidence at mint-time N" context —
        the card tier never re-deflates by a later N.

        sift #59: the DSR benchmark N is the correlation-adjusted
        INDEPENDENT trial count (DSR Appendix A.3), NOT the raw stratum
        registration count — raw N overstates E[max SR] when trials share
        assets/overlap windows. The denominator is read from the FROZEN
        stratum_epoch row for the pre-registered admission epoch (see
        _admission_n_eff), so identical trials face an identical bar within
        an epoch; the raw n_stratum stays recorded for audit."""
        if family is None:
            row = self.ledger.con.execute(
                "SELECT family FROM trial WHERE trial_id=?", (trial_id,)
            ).fetchone()
            fam = str(row["family"]) if row is not None else "pairs"
        else:
            fam = family
        n_stratum, v_stratum = self.ledger.stratum_stats(scope_id, family=fam)
        n_eff, rho_bar, epoch, neff_method, neff_detail = self._admission_n_eff(
            scope_id, n_stratum, family=fam)
        t_eff_cap = (
            min(float(t_eff), float(T))
            if (t_eff is not None and math.isfinite(float(t_eff)) and float(t_eff) > 1.0)
            else None
        )
        # the candidate's own S4 statistic enters the stratum variance
        returns = getattr(self, "_last_s4_returns", None)
        skew, kurt = stats.skew_kurt(returns) if returns is not None else (0.0, 3.0)
        d = stats.dsr(sr_hat_per_bar, T, max(n_stratum, 1), v_stratum,
                      skew=skew, kurt=kurt, n_eff=n_eff, t_eff=t_eff_cap)
        # BH-FDR strictly over the (family, scope_id) stratum's S2 p-values
        # (exclude this trial's own S2 row before appending `p_value` once).
        rows = self.ledger.con.execute(
            "SELECT sr.p_value FROM stage_result sr JOIN trial t"
            " ON sr.trial_id = t.trial_id WHERE t.family=? AND t.scope_id=?"
            " AND sr.stage='s2' AND sr.p_value IS NOT NULL AND sr.trial_id != ?",
            (fam, scope_id, trial_id),
        ).fetchall()
        pvals = [r[0] for r in rows] + [p_value]
        bh = stats.bh_fdr(np.array(pvals), q=cfg.S3_BH_Q)
        cand_idx = len(pvals) - 1                 # the candidate is appended last
        q_bh = float(bh["q_values"][cand_idx])
        in_rejection_set = cand_idx in set(int(i) for i in bh["rejected"])
        # path A: BOTH gates — DSR threshold AND BH membership at q=S3_BH_Q
        dsr_ok = d["dsr"] >= cfg.S3_DSR_MIN
        bh_ok = in_rejection_set and q_bh <= cfg.S3_BH_Q
        passed = bool(dsr_ok and bh_ok)
        return StageResult("s3", "pass" if passed else "fail",
                           statistic=d["dsr"], threshold=cfg.S3_DSR_MIN,
                           p_value=p_value, n_stratum=n_stratum,
                           v_stratum=d["v_stratum"], dsr=d["dsr"], q_bh=q_bh,
                           n_eff=d["n_eff"], rho_bar=rho_bar, epoch=epoch,
                           detail={"family": fam,
                                   "sr_star": d["sr_star"], "sr_hat": d["sr_hat"],
                                   "n_eff": d["n_eff"], "rho_bar": rho_bar,
                                   "neff_method": neff_method,
                                   "neff_detail": neff_detail,
                                   "admission_epoch": epoch,
                                   "skew": skew, "kurt": kurt,
                                   "t_eff": t_eff_cap,
                                   "admission_label": (
                                       "admission evidence at mint-time N "
                                       "(DSR gate only — never a tier input, "
                                       "never re-deflated by a later N)"),
                                   "dsr_ok": bool(dsr_ok), "bh_ok": bool(bh_ok),
                                   "bh_rejected": bool(in_rejection_set),
                                   "bh_m": int(bh["m"]),
                                   "bh_q": cfg.S3_BH_Q,
                                   "bh_prds_assumption": (
                                       "BH assumes independence/PRDS; "
                                       "stratum p-values are correlated "
                                       "(shared universe, overlapping "
                                       "windows) — PRDS stated, BY is the "
                                       "conservative fallback under "
                                       "arbitrary dependence")})

    @staticmethod
    def _run_variant_grid_pbo(
        grid: tuple[dict, ...],
        digest: str,
        eval_fn,
        T_use: int,
        *,
        S: int,
        seed: int,
        warmup_bars: int = 0,
    ) -> tuple[float | None, int, str]:
        if T_use < 2:
            return None, len(grid), digest
        max_form = max(int(v["formation"]) for v in grid)
        trim = max(int(warmup_bars), max_form)
        cols = []
        for v in grid:
            nv = eval_fn(v)
            cols.append(
                nv[np.isfinite(nv)] if nv.size == T_use else np.full(T_use, np.nan)
            )
        R = np.full((T_use, len(cols)), np.nan)
        for j, c in enumerate(cols):
            k = min(T_use, c.size)
            R[:k, j] = c[:k]
        R_cscv = R[trim:] if T_use > trim else R[:0]
        pbo = stats.cscv_pbo(R_cscv, S=int(S), seed=seed)
        return pbo, len(grid), digest

    def _compute_variant_pbo(
        self,
        window: np.ndarray,
        *,
        S: int,
        seed: int,
        scope_id: str | None = None,
        half_spreads: str | tuple = "placeholder",
        dollar_volumes: np.ndarray | None = None,
        continuous: bool = False,
        warmup_bars: int = 0,
    ) -> tuple[float | None, int, str]:
        """Compute CSCV PBO over the pre-registered pairs grid on a delist-safe
        price window (in-horizon for v4.4/v4.5 S4 and full-depth for S5). Trims
        leading `max(warmup_bars, max_formation)` rows before CSCV so Block 0
        has zero artificial warmup zeros. Returns `(pbo, n_configs, digest)`."""
        w = np.asarray(window, float)
        grid = cfg.s4_variant_grid(scope_id)
        digest = cfg.s4_variant_grid_digest(scope_id)
        T_use = int(w.shape[0]) if w.ndim >= 1 else 0
        if T_use < 2 or w.ndim != 2 or w.shape[1] < 2:
            return None, len(grid), digest
        return self._run_variant_grid_pbo(
            grid,
            digest,
            lambda v: stats.walk_forward_returns(
                w,
                formation=int(v["formation"]),
                step=int(v["step"]),
                open_z=float(v["open_z"]),
                close_z=float(v["close_z"]),
                half_spreads=half_spreads,
                dollar_volumes=dollar_volumes,
                continuous=continuous,
            )["net"],
            T_use,
            S=S,
            seed=seed,
            warmup_bars=warmup_bars,
        )

    def _compute_lead_lag_variant_pbo(
        self,
        window: np.ndarray,
        rm_window: np.ndarray | None,
        *,
        lag_bars: int,
        S: int,
        seed: int,
        scope_id: str | None = None,
        half_spreads: str | float | np.ndarray = "roll",
        dollar_volumes: np.ndarray | None = None,
        warmup_bars: int = 0,
    ) -> tuple[float | None, int, str]:
        """Compute CSCV PBO over the pre-registered lead-lag grid."""
        w = np.asarray(window, float)
        grid = cfg.s4_variant_grid_lead_lag(lag_bars, scope_id)
        digest = cfg.s4_variant_grid_lead_lag_digest(lag_bars, scope_id)
        T_use = int(w.shape[0]) if w.ndim >= 1 else 0
        if T_use < 2 or w.ndim != 2 or w.shape[1] < 2:
            return None, len(grid), digest
        return self._run_variant_grid_pbo(
            grid,
            digest,
            lambda v: ll.lead_lag_walk_forward(
                w,
                market_returns=rm_window,
                lag_bars=int(v["lag_bars"]),
                hold_bars=int(v["hold_bars"]),
                formation=int(v["formation"]),
                open_z=float(v["open_z"]),
                step=int(v["step"]),
                half_spreads=half_spreads,
                dollar_volumes=dollar_volumes,
            )["net"],
            T_use,
            S=S,
            seed=seed,
            warmup_bars=warmup_bars,
        )

    def run_s4(
        self,
        trial_id: str,
        net_returns: np.ndarray,
        scope_id: str,
        p_perm: float | None = None,
        *,
        prices: np.ndarray | None = None,
        dollar_volumes: np.ndarray | None = None,
        seed: int | None = None,
        use_hac: bool = False,
        hac_lag: int | None = None,
        family: str = "pairs",
        market_returns: np.ndarray | None = None,
        lag_bars: int = cfg.LEAD_LAG_DEFAULT_LAG,
        half_spreads: str | tuple | float | np.ndarray = "roll",
        continuous: bool = False,
        warmup_bars: int = 0,
    ) -> StageResult:
        """S4 cost-aware walk-forward — v4.2/v4.4: a SCORED stage, not a kill.
        Records net SR, t_net, t_net_robust (non-normal + one-sided HAC),
        MinTRL, T (and on v4.4 canonical horizon scopes: in-horizon CSCV PBO
        over the family's variant grid + 5-block sub-window consistency)."""
        r = np.asarray(net_returns, float)
        r = r[np.isfinite(r)]
        T = r.size
        sr_ann = stats.sharpe_ratio(r) if T >= 2 else 0.0
        robust = stats.sharpe_t_nonnormal_hac(r, lag=hac_lag)
        if use_hac:
            hac = stats.t_stat_sharpe_hac(r, lag=hac_lag)
            t_net = float(hac["t"])
            t_eff_raw = float(hac["t_eff"])
            t_eff = (
                min(t_eff_raw, float(T))
                if math.isfinite(t_eff_raw) and t_eff_raw > 0.0
                else 0.0
            )
            hac_lag_used = int(hac["lag"])
        else:
            t_net = stats.t_stat_sharpe(r)
            t_eff_raw = float(robust["t_eff_hac"])
            t_eff = (
                min(t_eff_raw, float(T))
                if math.isfinite(t_eff_raw) and t_eff_raw > 0.0
                else 0.0
            )
            hac_lag_used = int(robust["lag"])
        skew, kurt = stats.skew_kurt(r)
        sr_bar = sr_ann / np.sqrt(cfg.BARS_PER_YEAR)
        min_trl = stats.min_trl(sr_bar, skew, kurt, alpha=0.05)
        tau = cfg.tau_cal(scope_id)
        years_s4 = max(T, 1) / float(cfg.BARS_PER_YEAR)
        tau_sr_ann = float(tau / math.sqrt(years_s4))
        is_h = cfg.is_horizon_scope(scope_id)
        detail: dict = {
            "t_net": t_net,
            "t_net_robust": float(robust["t_robust"]),
            "nn_var_factor": float(robust["nn_var_factor"]),
            "hac_var_factor": float(robust["hac_var_factor"]),
            "sr_ann": sr_ann,
            "min_trl": min_trl,
            "T": T,
            "skew": skew,
            "kurt": kurt,
            "tau_cal": tau,
            "tau_sr_ann": tau_sr_ann,
        }
        if use_hac or is_h:
            detail["t_eff"] = t_eff
            detail["t_eff_raw"] = t_eff_raw
            detail["hac_lag"] = hac_lag_used
        if use_hac:
            detail["use_hac"] = True
        if is_h:
            seed_use = self.seed if seed is None else seed
            cscv_s = cfg.horizon_cscv_s(scope_id)
            if prices is None:
                if family == "lead_lag":
                    grid_n = len(cfg.s4_variant_grid_lead_lag(lag_bars, scope_id))
                    digest = cfg.s4_variant_grid_lead_lag_digest(lag_bars, scope_id)
                else:
                    grid_n = len(cfg.s4_variant_grid(scope_id))
                    digest = cfg.s4_variant_grid_digest(scope_id)
                pbo, n_cfg = None, grid_n
            elif family == "lead_lag":
                pbo, n_cfg, digest = self._compute_lead_lag_variant_pbo(
                    prices,
                    market_returns,
                    lag_bars=lag_bars,
                    S=cscv_s,
                    seed=seed_use,
                    scope_id=scope_id,
                    half_spreads=half_spreads,  # type: ignore[arg-type]
                    dollar_volumes=dollar_volumes,
                    warmup_bars=warmup_bars,
                )
            else:
                hs_pairs = (
                    half_spreads
                    if isinstance(half_spreads, (str, tuple))
                    else "roll"
                )
                pbo, n_cfg, digest = self._compute_variant_pbo(
                    prices,
                    S=cscv_s,
                    seed=seed_use,
                    scope_id=scope_id,
                    half_spreads=hs_pairs,
                    dollar_volumes=dollar_volumes,
                    continuous=continuous,
                    warmup_bars=warmup_bars,
                )
            cons = stats.subwindow_consistency(r, n_blocks=cfg.SUBWINDOW_BLOCKS)
            detail.update({
                "horizon_years": cfg.horizon_years(scope_id),
                "pbo": pbo,
                "pbo_S": cscv_s,
                "pbo_n_configs": n_cfg,
                "pbo_grid_digest": digest,
                "subwindow_n_blocks": cons["n_blocks"],
                "subwindow_n_positive": cons["n_positive"],
                "subwindow_max_share": cons["max_positive_share"],
                "consistency_silver_ok": bool(cons["silver_ok"]),
                "consistency_platinum_ok": bool(cons["platinum_ok"]),
            })
        passed = v42.s4_passed(detail, scope_id)
        detail["s4_bar_met"] = bool(passed)
        self._last_s4_returns = r
        return StageResult("s4", "pass" if passed else "fail",
                           statistic=sr_ann, threshold=tau_sr_ann,
                           p_value=p_perm,
                           detail=detail)

    # -- S5: registry-depth validation (automatic, never opt-in) ------------
    def run_s5(
        self,
        trial_id: str,
        *,
        full_prices: np.ndarray,
        full_spread_returns: np.ndarray,
        statistic_fn,
        full_dollar_volumes: np.ndarray | None = None,
        half_spreads: str | tuple | None = None,
        continuous: bool = False,
        delist_idx: np.ndarray | None = None,
        s2_B: int = cfg.S2_B,
        seed: int | None = None,
        scope_id: str = "registry_depth",
        family: str | None = None,
    ) -> StageResult:
        """S5 registry-depth validation: re-runs S2-S4 statistics at the
        `registry_depth` scope (full window) on every S0-S4 survivor.

        Thresholds are at FULL STRENGTH and never weakened (design doc §3.2
        rule 2): p_perm <= 0.05 (block b=ceil(T_F^(1/3))), DSR >= 0.95 with the
        registry_depth stratum denominator, net SR > 0, |t_net| >= 3.0
        (full-depth hurdle — vs tau_cal=3.5 at the 5-yr free scope), MinTRL
        <= T_F, PBO <= 0.5. Post-delist prices are excluded via the delist
        mask (F-DELIST): no statistic reads a post-delist cell.

        PBO is COMPUTED, never hardcoded (soundness #2): CSCV (S=16) over
        the pre-registered variant grid (config.S5_VARIANT_GRID) of
        walk-forward configs around the registered one, run on the same
        delist-safe leading window; the grid digest is recorded in the
        stage detail. If the window cannot support the CSCV design,
        cscv_pbo returns None and the pbo check FAILS CLOSED (soundness
        #15) — an uncomputed PBO can never pass as 0.0.

        Pass -> validated-green; fail -> on-watch-amber (v3 §8.4). Both are
        recorded as the trial's s5 stage row with scope registry_depth.
        """
        if family is None:
            row = self.ledger.con.execute(
                "SELECT family FROM trial WHERE trial_id=?", (trial_id,)
            ).fetchone()
            fam = str(row["family"]) if row is not None else "pairs"
        else:
            fam = family
        seed = self.seed if seed is None else seed
        prices = np.asarray(full_prices, float)
        mask = s5stats.delist_mask(prices, delist_idx)
        # S2 at full depth on the delist-safe spread returns: a return from
        # bar k to k+1 is used ONLY if both endpoint bars are valid in both
        # legs (post-delist returns are NaN, never kept — F-DELIST).
        spread_ret = np.asarray(full_spread_returns, float)
        sr = s5stats.valid_spread_returns(spread_ret, mask)
        sr = sr[np.isfinite(sr)]
        s2 = stats.block_permutation_null(sr, statistic_fn, B=s2_B, seed=seed)
        p_perm = s2["p_perm"]
        # S4 walk-forward at full depth runs ONLY on the contiguous pre-delist
        # window from valid_window_slice (trims leading pre-listing NaNs while
        # still strictly excluding post-delist rows).
        v_start, v_end = s5stats.valid_window_slice(mask)
        T_use = max(v_end - v_start, 0)
        window = prices[v_start:v_end] if T_use >= 2 else prices[:0]
        dv_win = (
            None
            if full_dollar_volumes is None
            else (
                np.asarray(full_dollar_volumes, float)[v_start:v_end]
                if T_use >= 2
                else np.asarray(full_dollar_volumes, float)[:0]
            )
        )
        hs_s5: str | tuple
        if half_spreads is not None:
            hs_s5 = half_spreads
        elif dv_win is not None:
            hs_s5 = "adv_vol"
        else:
            hs_s5 = "placeholder"
        wf = stats.walk_forward_returns(
            window,
            half_spreads=hs_s5,
            dollar_volumes=dv_win,
            continuous=continuous,
        )
        net = wf["net"]
        net = net[np.isfinite(net)]
        pbo, pbo_n_configs, pbo_grid_digest = self._compute_variant_pbo(
            window,
            S=cfg.S5_CSCV_S,
            seed=seed,
            half_spreads=hs_s5,
            dollar_volumes=dv_win,
            continuous=continuous,
        )
        # S3 at registry_depth with the stratum denominator from the ledger
        # (UNITS #1: sr_bar is per-bar; the ledger V is per-bar SR^2 —
        # stats.dsr guards the units at mint time). sift #59: the DSR
        # benchmark N is the FROZEN epoch's A.3 independent count, not the
        # live raw registration count.
        sr_ann = stats.sharpe_ratio(net) if net.size >= 2 else 0.0
        t_net = stats.t_stat_sharpe(net) if net.size >= 2 else 0.0
        T = int(net.size)
        sr_bar = sr_ann / math.sqrt(cfg.BARS_PER_YEAR) if net.size >= 2 else 0.0
        n_stratum, v_stratum = self.ledger.stratum_stats(scope_id, family=fam)
        n_eff, rho_bar, epoch, neff_method, neff_detail = self._admission_n_eff(
            scope_id, n_stratum, family=fam)
        skew, kurt = stats.skew_kurt(net) if net.size >= 4 else (0.0, 3.0)
        d = stats.dsr(sr_bar, max(T, 2), max(n_stratum, 1), v_stratum,
                      skew=skew, kurt=kurt, n_eff=n_eff)
        verdict = s5stats.s5_full_depth_verdict(
            net,
            t_hurdle=cfg.S4_T_NET_FULL,          # 3.0 full-depth (never 3.5-hurdle-waived)
            net_sr_min=cfg.S4_NET_SR_MIN,
            min_trl_max=cfg.scope_T(scope_id),
            p_perm=p_perm,
            p_perm_max=cfg.S2_P_MAX,
            dsr=d["dsr"],
            dsr_min=cfg.S3_DSR_MIN,
            pbo=pbo,
            pbo_max=cfg.S4_PBO_MAX,
        )
        passed = bool(verdict["pass"])
        return StageResult(
            "s5", "pass" if passed else "fail",
            statistic=t_net, threshold=cfg.S4_T_NET_FULL,
            p_value=p_perm, n_stratum=n_stratum,
            v_stratum=d["v_stratum"], dsr=d["dsr"], seed=seed,
            n_eff=d["n_eff"], rho_bar=rho_bar, epoch=epoch,
            detail={"family": fam,
                    "t_net": t_net, "sr_ann": sr_ann, "T": T,
                    "n_eff": d["n_eff"], "rho_bar": rho_bar,
                    "neff_method": neff_method, "neff_detail": neff_detail,
                    "admission_epoch": epoch,
                    "min_trl": verdict["min_trl"], "pbo": pbo,
                    "pbo_n_configs": pbo_n_configs,
                    "pbo_grid_digest": pbo_grid_digest,
                    "pbo_S": cfg.S5_CSCV_S,
                    "p_perm": p_perm, "block_len": s2["block_len"],
                    "T_window_used": T_use,
                    "n_s2_returns": int(sr.size),
                    "checks": verdict["checks"],
                    "scope": scope_id, "survivor_class": (
                        "validated-green" if passed else "on-watch-amber")},
        )

    def run_s5_lead_lag(
        self,
        trial_id: str,
        *,
        full_prices: np.ndarray,
        full_market_returns: np.ndarray | None = None,
        lag_bars: int = cfg.LEAD_LAG_DEFAULT_LAG,
        hold_bars: int | None = None,
        formation: int = cfg.LEAD_LAG_DEFAULT_FORMATION,
        open_z: float = cfg.LEAD_LAG_DEFAULT_OPEN_Z,
        step: int = cfg.LEAD_LAG_STEP,
        delist_idx: np.ndarray | None = None,
        s2_B: int = cfg.S2_B,
        seed: int | None = None,
        scope_id: str = "registry_depth",
        half_spreads: str | float | np.ndarray | None = None,
        full_dollar_volumes: np.ndarray | None = None,
    ) -> StageResult:
        """S5 full-depth validation for `lead_lag` (docs/lead-lag-family-spec.md §3 S5):

        Delist-masked, HAC mandatory (`t_stat_sharpe_hac` + `T_eff`), CSCV (S=16)
        over the pre-registered 9-point `s5_variant_grid_lead_lag(lag_bars)`, and
        DSR stratified strictly within `("lead_lag", scope_id)`.
        """
        fam = "lead_lag"
        W = int(lag_bars)
        H = W if hold_bars is None else int(hold_bars)
        seed = self.seed if seed is None else seed
        prices = np.asarray(full_prices, float)
        mask = s5stats.delist_mask(prices, delist_idx)
        v_start, v_end = s5stats.valid_window_slice(mask)
        T_use = max(v_end - v_start, 0)
        window = prices[v_start:v_end] if T_use >= 2 else prices[:0]
        rm_win = (
            None
            if full_market_returns is None
            else (
                np.asarray(full_market_returns, float)[v_start:v_end]
                if T_use >= 2
                else np.asarray(full_market_returns, float)[:0]
            )
        )
        dv_win = (
            None
            if full_dollar_volumes is None
            else (
                np.asarray(full_dollar_volumes, float)[v_start:v_end]
                if T_use >= 2
                else np.asarray(full_dollar_volumes, float)[:0]
            )
        )
        hs_ll_s5 = (
            half_spreads
            if half_spreads is not None
            else ("adv_vol" if dv_win is not None else "roll")
        )
        # S2 at full depth on delist-safe contiguous valid window
        if T_use >= 2:
            r_valid = s5stats.valid_returns(window, None, mask[v_start:v_end])
            ra_tilde = ll.demean_returns(r_valid[:, 0], rm_win)
            rb_tilde = ll.demean_returns(r_valid[:, 1], rm_win)
            s2 = ll.s2_lead_lag_permutation(
                ra_tilde, rb_tilde, lag_bars=W, hold_bars=H, B=s2_B, seed=seed
            )
        else:
            s2 = {
                "p_perm": 1.0,
                "block_len": cfg.S2_MIN_BLOCK,
                "n": 0,
            }
        p_perm = float(s2["p_perm"])

        # S4 walk-forward at full depth on delist-safe contiguous window (OOS slice)
        wf = ll.lead_lag_walk_forward(
            window,
            market_returns=rm_win,
            lag_bars=W,
            hold_bars=H,
            formation=formation,
            open_z=open_z,
            step=step,
            half_spreads=hs_ll_s5,
            dollar_volumes=dv_win,
        )
        net = wf["net_oos"]
        net = net[np.isfinite(net)]

        # CSCV (S=16) over the pre-registered 9-point S5_VARIANT_GRID_LEAD_LAG
        # Trims the leading max(formation) warmup rows before CSCV so Block 0
        # is pure OOS with zero leading warmup zeros.
        pbo, pbo_n_cfg, pbo_grid_digest = self._compute_lead_lag_variant_pbo(
            window,
            rm_win,
            lag_bars=W,
            S=cfg.S5_CSCV_S,
            seed=seed,
            half_spreads=hs_ll_s5,
            dollar_volumes=dv_win,
        )

        sr_ann = stats.sharpe_ratio(net) if net.size >= 2 else 0.0
        hac_lag = max(H - 1, stats.nw_lag(net.size)) if net.size >= 2 else 0
        hac = (
            stats.t_stat_sharpe_hac(net, lag=hac_lag)
            if net.size >= 2
            else {"t": 0.0, "t_eff": 0.0}
        )
        t_net = float(hac["t"])
        T = int(net.size)
        t_eff_raw = float(hac["t_eff"])
        t_eff = (
            min(t_eff_raw, float(T))
            if math.isfinite(t_eff_raw) and t_eff_raw > 0.0
            else 0.0
        )
        sr_bar = sr_ann / math.sqrt(cfg.BARS_PER_YEAR) if net.size >= 2 else 0.0
        n_stratum, v_stratum = self.ledger.stratum_stats(scope_id, family=fam)
        n_eff, rho_bar, epoch, neff_method, neff_detail = self._admission_n_eff(
            scope_id, n_stratum, family=fam
        )
        skew, kurt = stats.skew_kurt(net) if net.size >= 4 else (0.0, 3.0)
        d = stats.dsr(
            sr_bar,
            max(T, 2),
            max(n_stratum, 1),
            v_stratum,
            skew=skew,
            kurt=kurt,
            n_eff=n_eff,
            t_eff=t_eff if t_eff > 1.0 else None,
        )
        verdict = s5stats.s5_full_depth_verdict(
            net,
            t_hurdle=cfg.S4_T_NET_FULL,
            net_sr_min=cfg.S4_NET_SR_MIN,
            min_trl_max=cfg.scope_T(scope_id),
            p_perm=p_perm,
            p_perm_max=cfg.S2_P_MAX,
            dsr=d["dsr"],
            dsr_min=cfg.S3_DSR_MIN,
            pbo=pbo,
            pbo_max=cfg.S4_PBO_MAX,
            use_hac=True,
            hac_lag=hac_lag if net.size >= 2 else None,
        )
        passed = bool(verdict["pass"])
        return StageResult(
            "s5",
            "pass" if passed else "fail",
            statistic=t_net,
            threshold=cfg.S4_T_NET_FULL,
            p_value=p_perm,
            n_stratum=n_stratum,
            v_stratum=d["v_stratum"],
            dsr=d["dsr"],
            seed=seed,
            n_eff=d["n_eff"],
            rho_bar=rho_bar,
            epoch=epoch,
            detail={
                "family": fam,
                "lag_bars": W,
                "hold_bars": H,
                "t_net": t_net,
                "t_eff": t_eff,
                "use_hac": True,
                "sr_ann": sr_ann,
                "T": T,
                "n_eff": d["n_eff"],
                "rho_bar": rho_bar,
                "neff_method": neff_method,
                "neff_detail": neff_detail,
                "admission_epoch": epoch,
                "min_trl": verdict["min_trl"],
                "pbo": pbo,
                "pbo_n_configs": pbo_n_cfg,
                "pbo_grid_digest": pbo_grid_digest,
                "pbo_S": cfg.S5_CSCV_S,
                "p_perm": p_perm,
                "block_len": s2["block_len"],
                "T_window_used": T_use,
                "n_s2_obs": int(s2["n"]),
                "checks": verdict["checks"],
                "scope": scope_id,
                "survivor_class": (
                    "validated-green" if passed else "on-watch-amber"
                ),
            },
        )


    # -- wiring --------------------------------------------------------------
    def record(self, trial_id: str, res: StageResult) -> None:
        self.ledger.record_stage(
            trial_id, res.stage, res.status,
            statistic=res.statistic, threshold=res.threshold,
            p_value=res.p_value, n_stratum=res.n_stratum,
            v_stratum=res.v_stratum, dsr=res.dsr, q_bh=res.q_bh,
            seed=res.seed, n_eff=res.n_eff, rho_bar=res.rho_bar,
            epoch=res.epoch, detail=res.detail or None,
        )

    def run_gauntlet(
        self,
        trial_id: str,
        *,
        fixture_x: np.ndarray | None = None,
        fixture_y: np.ndarray | None = None,
        beta_true: float = 1.0,
        half_life_true: float = math.inf,
        fixture_spread: np.ndarray | None = None,
        excess_returns: np.ndarray | None = None,
        perm_series: np.ndarray | None = None,
        perm_statistic_fn=None,
        prices: np.ndarray | None = None,
        dollar_volumes: np.ndarray | None = None,
        half_spreads: str | tuple | None = None,
        continuous: bool | None = None,
        scope_id: str = "horizon_5y_top1k",
        s2_B: int = cfg.S2_B,
        formation: int = 60,
        open_z: float = 2.0,
        close_z: float = 0.5,
        step: int = 120,
        warmup_bars: int = 0,
        full_prices: np.ndarray | None = None,
        full_dollar_volumes: np.ndarray | None = None,
        full_spread_returns: np.ndarray | None = None,
        delist_idx: np.ndarray | None = None,
        holdout_baseline: dict | None = None,
        horizon_provenance: dict | None = None,
        on_stage=None,
    ) -> dict:
        """Run S0-S4 in order, recording each stage row. Short-circuits on the
        first failing stage (later stages stay pending — a stage not run
        cannot pass). If `full_prices` + `full_spread_returns` (the
        registry_depth full window) are supplied, S5 runs automatically after
        an S0-S4 pass and decides the survivor class (validated-green vs
        on-watch-amber). `delist_idx` masks post-delist bars everywhere.
        Returns the verdict dict.

        `on_stage` (optional observational callback) is invoked with each
        recorded StageResult as it finishes (used for SSE progress streaming;
        zero effect on gauntlet decisions or thresholds).

        soundness #10: `holdout_baseline` (the frozen-holdout live-baseline:
        t_net / sr_ann / holdout_bars / holdout_start_bar, computed ONCE by
        the engine on the locked holdout) is passed to the card minter so it
        is persisted on the minted card; it is also surfaced on the verdict
        dict as `holdout_baseline`. None when the run had no holdout."""
        trial = self.ledger.get(trial_id)
        fam = trial.family
        if fixture_x is None or fixture_y is None:
            raise ValueError("S0 requires fixture_x/fixture_y")
        if excess_returns is None:
            raise ValueError("S1 requires excess_returns")
        if perm_series is None or perm_statistic_fn is None:
            raise ValueError("S2 requires perm_series and perm_statistic_fn")
        if prices is None:
            raise ValueError("S4 requires prices")
        results: list[StageResult] = []

        def _record_and_emit(sr: StageResult) -> None:
            self.record(trial_id, sr)
            results.append(sr)
            if on_stage is not None:
                with contextlib.suppress(Exception):
                    on_stage(sr)

        s0 = self.run_s0(trial_id, fixture_x, fixture_y, beta_true,
                         half_life_true, spread=fixture_spread)
        _record_and_emit(s0)
        if s0.status == "fail":
            return self._verdict(trial_id, results, killed_at="s0")

        s1 = self.run_s1(trial_id, excess_returns)
        _record_and_emit(s1)
        if s1.status == "fail":
            return self._verdict(trial_id, results, killed_at="s1")

        s2 = self.run_s2(trial_id, perm_series, perm_statistic_fn, B=s2_B)
        _record_and_emit(s2)
        if s2.status == "fail":
            return self._verdict(trial_id, results, killed_at="s2")

        # S4 first (its net returns feed S3's skew/kurt and stratum variance).
        # v4.2/v4.4/v4.5 §2: S4 is SCORED, not a kill — a fail here does NOT short-circuit.
        wb = max(0, int(warmup_bars))
        is_h_pairs = cfg.is_horizon_scope(scope_id)
        hs_pairs_use: str | tuple
        if half_spreads is not None:
            hs_pairs_use = half_spreads
        elif dollar_volumes is not None:
            hs_pairs_use = "adv_vol"
        elif is_h_pairs:
            hs_pairs_use = "roll"
        else:
            hs_pairs_use = "placeholder"
        cont_pairs_use = bool(is_h_pairs) if continuous is None else bool(continuous)
        wf = stats.walk_forward_returns(
            prices,
            formation=int(formation),
            step=int(step),
            open_z=float(open_z),
            close_z=float(close_z),
            half_spreads=hs_pairs_use,
            dollar_volumes=dollar_volumes,
            continuous=cont_pairs_use,
        )
        raw_net = wf["net"]
        if is_h_pairs or wb > 0:
            trim = max(int(formation), wb)
            net = raw_net[trim:] if raw_net.size > trim else raw_net[:0]
        else:
            net = raw_net
        s4 = self.run_s4(
            trial_id, net, scope_id, p_perm=s2.p_value,
            prices=prices, dollar_volumes=dollar_volumes,
            seed=self.seed, half_spreads=hs_pairs_use,
            continuous=cont_pairs_use, warmup_bars=wb,
        )
        s4.detail["cost_model"] = (
            hs_pairs_use if isinstance(hs_pairs_use, str) else "custom"
        )
        s4.detail["continuous_wf"] = cont_pairs_use
        _record_and_emit(s4)
        self.ledger.update_var_stat(scope_id, family=fam)  # refresh N and V from ledger
        s4_bar_met = v42.s4_passed(s4.detail, scope_id)

        sr_bar = (s4.detail["sr_ann"] / np.sqrt(cfg.BARS_PER_YEAR))
        s3_teff = s4.detail.get("t_eff")
        s3 = self.run_s3(
            trial_id, sr_bar, s4.detail["T"], s2.p_value, scope_id, family=fam,
            t_eff=(
                s3_teff
                if (cfg.is_horizon_scope(scope_id) and s3_teff is not None and s3_teff > 1.0)
                else None
            ),
        )
        _record_and_emit(s3)
        s3_pass = s3.status == "pass"
        s4_score_keys = ("sr_ann", "t_net", "t_net_robust", "t_eff",
                         "nn_var_factor", "hac_var_factor",
                         "min_trl", "T", "tau_cal",
                         "s4_bar_met", "pbo", "subwindow_n_positive",
                         "subwindow_n_blocks", "subwindow_max_share",
                         "consistency_silver_ok", "consistency_platinum_ok")
        s4_score_out = {k: s4.detail.get(k) for k in s4_score_keys
                        if k in s4.detail}
        # v4.2/v4.4 §2-§3: an S0-S2 passer that misses the S4 or S3 bar is NOT
        # killed — it is a survivor at the bronze evidence tier.
        if not s4_bar_met or not s3_pass:
            cls = v42.survivor_class_for(
                s4_pass=s4_bar_met, s3_pass=s3_pass, s5_pass=None)
            self.ledger.decide(trial_id, "survivor", cls)
            card_id = self._maybe_mint_card(
                trial_id, "survivor", cls,
                holdout_baseline=holdout_baseline,
                horizon_provenance=horizon_provenance,
            )
            return {"trial_id": trial_id, "verdict": "survivor",
                    "survivor_class": cls, "stages": results,
                    "killed_at": None, "card_id": card_id,
                    "holdout_baseline": holdout_baseline,
                    "s4_score": s4_score_out}

        # v4.4 §3.2/§3.4: on canonical multi-horizon scopes (`horizon_*`),
        # S0-S2 + S4 (incl. in-horizon CSCV PBO + 5-block consistency) + S3
        # IS the full horizon-calibrated gauntlet — clearing all of them yields
        # validated-green without S5 blocking shorter horizons.
        if cfg.is_horizon_scope(scope_id):
            cls = "validated-green"
            self.ledger.decide(trial_id, "survivor", cls)
            card_id = self._maybe_mint_card(
                trial_id, "survivor", cls,
                holdout_baseline=holdout_baseline,
                horizon_provenance=horizon_provenance,
            )
            return {"trial_id": trial_id, "verdict": "survivor",
                    "survivor_class": cls, "stages": results,
                    "killed_at": None, "card_id": card_id,
                    "holdout_baseline": holdout_baseline,
                    "horizon_provenance": horizon_provenance,
                    "s4_score": s4_score_out}

        # Legacy S5 path for historical/harness scopes (`free_5y_top1k`, etc.):
        # when full-window data is supplied, S5 decides validated-green vs amber.
        if full_prices is not None and full_spread_returns is not None:
            s5_scope = cfg.s5_scope_for(scope_id)
            self.ledger.update_var_stat(s5_scope, family=fam)
            s5 = self.run_s5(
                trial_id,
                full_prices=full_prices,
                full_spread_returns=full_spread_returns,
                statistic_fn=perm_statistic_fn,
                full_dollar_volumes=full_dollar_volumes,
                half_spreads=half_spreads,
                continuous=bool(continuous) if continuous is not None else False,
                delist_idx=delist_idx,
                s2_B=s2_B,
                seed=self.seed,
                scope_id=s5_scope,
                family=fam,
            )
            _record_and_emit(s5)
            self.ledger.update_var_stat(s5_scope, family=fam)
            cls = s5.detail["survivor_class"]
            self.ledger.decide(trial_id, "survivor", cls)
            card_id = self._maybe_mint_card(
                trial_id, "survivor", cls,
                holdout_baseline=holdout_baseline,
                horizon_provenance=horizon_provenance,
            )
            return {"trial_id": trial_id, "verdict": "survivor",
                    "survivor_class": cls, "stages": results,
                    "killed_at": None, "s5": s5.detail, "card_id": card_id,
                    "holdout_baseline": holdout_baseline,
                    "s4_score": s4_score_out}

        self.ledger.decide(trial_id, "survivor", "on-watch-amber")
        card_id = self._maybe_mint_card(
            trial_id, "survivor", "on-watch-amber",
            holdout_baseline=holdout_baseline,
            horizon_provenance=horizon_provenance,
        )
        return {"trial_id": trial_id, "verdict": "survivor",
                "survivor_class": "on-watch-amber", "stages": results,
                "killed_at": None, "card_id": card_id,
                "holdout_baseline": holdout_baseline,
                "s4_score": s4_score_out}

    def run_lead_lag_gauntlet(
        self,
        trial_id: str,
        *,
        prices: np.ndarray,
        market_returns: np.ndarray | None = None,
        lag_bars: int = cfg.LEAD_LAG_DEFAULT_LAG,
        hold_bars: int | None = None,
        formation: int = cfg.LEAD_LAG_DEFAULT_FORMATION,
        open_z: float = cfg.LEAD_LAG_DEFAULT_OPEN_Z,
        step: int = cfg.LEAD_LAG_STEP,
        scope_id: str = "horizon_5y_top1k",
        s2_B: int = cfg.S2_B,
        warmup_bars: int = 0,
        full_prices: np.ndarray | None = None,
        full_dollar_volumes: np.ndarray | None = None,
        full_market_returns: np.ndarray | None = None,
        delist_idx: np.ndarray | None = None,
        gamma_true: float | None = None,
        holdout_baseline: dict | None = None,
        horizon_provenance: dict | None = None,
        dollar_volumes: np.ndarray | None = None,
        half_spreads: str | float | np.ndarray | None = None,
        on_stage=None,
    ) -> dict:
        """Execute S0 -> S1 -> S2 -> S4 -> S3 (and legacy S5 on non-horizon
        scopes with full_prices) for a registered `lead_lag` trial.

        * Strict `(family="lead_lag", scope_id)` stratum isolation (never pools
          into `pairs` strata).
        * Mandatory HAC standard errors on S1/S2 (`gamma_hat`) and S4/S5
          (`t_stat_sharpe_hac` + `t_net_robust` + `T_eff`).
        * On v4.4 multi-horizon scopes (`horizon_*`): computes in-horizon CSCV
          PBO over `s4_variant_grid_lead_lag` + 5-block subwindow consistency,
          evaluating S0/S1/S2 strictly on the post-warmup discovery window while
          giving S4 `warmup_bars` of trailing formation warmup.
        """
        trial = self.ledger.get(trial_id)
        if trial.family != "lead_lag":
            raise ValueError(
                f"run_lead_lag_gauntlet requires a 'lead_lag' trial, got {trial.family!r}"
            )
        adapter = families.get_family("lead_lag")
        W = int(lag_bars)
        H = W if hold_bars is None else int(hold_bars)
        wb = max(0, int(warmup_bars))
        is_h = cfg.is_horizon_scope(scope_id)
        P = np.asarray(prices, float)
        mask = s5stats.delist_mask(P, delist_idx)
        v_start, v_end = (
            s5stats.common_valid_window(mask, require_active_end=True)
            if is_h
            else s5stats.valid_window_slice(mask)
        )
        T_valid = max(v_end - v_start, 0)
        P_clean = P[v_start:v_end] if T_valid >= 2 else P[:0]
        mask_clean = mask[v_start:v_end] if T_valid >= 2 else mask[:0]
        rm_clean = (
            None
            if market_returns is None
            else (
                np.asarray(market_returns, float)[v_start:v_end]
                if T_valid >= 2
                else np.asarray(market_returns, float)[:0]
            )
        )
        dv_clean = (
            None
            if dollar_volumes is None
            else (
                np.asarray(dollar_volumes, float)[v_start:v_end]
                if T_valid >= 2
                else np.asarray(dollar_volumes, float)[:0]
            )
        )
        hs_ll_use = (
            half_spreads
            if half_spreads is not None
            else ("adv_vol" if dv_clean is not None else "roll")
        )
        if wb > 0:
            P_eval = P_clean[wb:] if P_clean.shape[0] > wb else P_clean[:0]
            mask_eval = mask_clean[wb:] if mask_clean.shape[0] > wb else mask_clean[:0]
            rm_eval = (
                None
                if rm_clean is None
                else (rm_clean[wb:] if rm_clean.shape[0] > wb else rm_clean[:0])
            )
        else:
            P_eval, mask_eval, rm_eval = P_clean, mask_clean, rm_clean

        results: list[StageResult] = []

        def _record_and_emit(sr: StageResult) -> None:
            self.record(trial_id, sr)
            results.append(sr)
            if on_stage is not None:
                with contextlib.suppress(Exception):
                    on_stage(sr)

        # S0: real-data sanity + optional planted fixture calibration (post-warmup only)
        # Strictly allowlist non-directional metadata on persisted/emitted detail.
        s0_raw = adapter.s0_calibrate(
            prices=P_eval,
            market_returns=rm_eval,
            lag_bars=W,
            hold_bars=H,
            formation=formation,
            step=step,
            delist_idx=None,
            gamma_true=gamma_true,
        )
        _s0_public_keys = (
            "passed",
            "bars_ok",
            "var_ok",
            "stale_ok",
            "gamma_ok",
            "valid_bars",
            "min_bars",
            "sigma_leader",
            "sigma_follower",
            "stale_ratio_leader",
            "stale_ratio_follower",
            "lag_bars",
            "hold_bars",
            "n_obs",
        )
        s0_detail = {
            k: s0_raw["detail"][k]
            for k in _s0_public_keys
            if k in s0_raw["detail"]
        }
        s0 = StageResult(
            "s0",
            "pass" if s0_raw["passed"] else "fail",
            statistic=s0_raw["statistic"],
            threshold=s0_raw["threshold"],
            detail=s0_detail,
        )
        _record_and_emit(s0)
        if s0.status == "fail":
            return self._verdict(trial_id, results, killed_at="s0")

        # Demeaned pre-delist discovery returns for S1 and S2
        r_valid = s5stats.valid_returns(P_eval, None, mask_eval)
        ra_tilde = ll.demean_returns(r_valid[:, 0], rm_eval)
        rb_tilde = ll.demean_returns(r_valid[:, 1], rm_eval)

        # S1: HAC |t_HAC(gamma_hat)| >= 2.0
        s1_raw = adapter.s1_screen(
            r_a_tilde=ra_tilde, r_b_tilde=rb_tilde, lag_bars=W, hold_bars=H
        )
        s1 = StageResult(
            "s1",
            "pass" if s1_raw["pass"] else "fail",
            statistic=s1_raw["abs_t"],
            threshold=cfg.S1_THRESHOLD,
            detail={
                "abs_t": s1_raw["abs_t"],
                "n": s1_raw["n"],
                "hac_lag": s1_raw["lag"],
                "lag_bars": W,
                "hold_bars": H,
            },
        )
        _record_and_emit(s1)
        if s1.status == "fail":
            return self._verdict(trial_id, results, killed_at="s1")

        # S2: block-permutation null permuting pre-whitened leader x_t
        s2_raw = adapter.s2_null(
            r_a_tilde=ra_tilde,
            r_b_tilde=rb_tilde,
            lag_bars=W,
            hold_bars=H,
            B=s2_B,
            seed=self.seed,
        )
        s2_pass = float(s2_raw["p_perm"]) <= cfg.S2_P_MAX
        s2 = StageResult(
            "s2",
            "pass" if s2_pass else "fail",
            statistic=s2_raw["observed"],
            threshold=cfg.S2_P_MAX,
            p_value=s2_raw["p_perm"],
            seed=self.seed,
            detail={
                "B": int(s2_B),
                "block_len": s2_raw["block_len"],
                "n": s2_raw["n"],
                "hac_lag": s2_raw["lag"],
            },
        )
        _record_and_emit(s2)
        if s2.status == "fail":
            return self._verdict(trial_id, results, killed_at="s2")

        # S4 (scored, HAC mandatory, market-neutralized gating on OOS slice)
        wf = adapter.s4_walk_forward(
            P_clean,
            market_returns=rm_clean,
            lag_bars=W,
            hold_bars=H,
            formation=formation,
            open_z=open_z,
            step=step,
            half_spreads=hs_ll_use,
            dollar_volumes=dv_clean,
        )
        trim_ll = max(int(wf["oos_start"]), wb)
        full_net = wf["net"]
        net = full_net[trim_ll:] if full_net.size > trim_ll else full_net[:0]
        net_fin = net[np.isfinite(net)]
        hac_lag_s4 = max(H - 1, stats.nw_lag(net_fin.size)) if net_fin.size >= 2 else None
        s4 = self.run_s4(
            trial_id,
            net_fin,
            scope_id,
            p_perm=s2.p_value,
            prices=P_clean,
            dollar_volumes=dv_clean,
            seed=self.seed,
            use_hac=True,
            hac_lag=hac_lag_s4,
            family="lead_lag",
            market_returns=rm_clean,
            lag_bars=W,
            half_spreads=hs_ll_use,
            warmup_bars=wb,
        )
        s4.detail["cost_model"] = (
            hs_ll_use if isinstance(hs_ll_use, str) else "custom"
        )
        # Record unhedged diagnostic alongside market-neutralized primary score
        full_raw = wf["raw_net"]
        raw_net = full_raw[trim_ll:] if full_raw.size > trim_ll else full_raw[:0]
        raw_fin = raw_net[np.isfinite(raw_net)]
        raw_hac_lag = max(H - 1, stats.nw_lag(raw_fin.size)) if raw_fin.size >= 2 else None
        s4.detail["unhedged_sr_ann"] = (
            stats.sharpe_ratio(raw_fin) if raw_fin.size >= 2 else 0.0
        )
        s4.detail["unhedged_t_net"] = (
            float(stats.t_stat_sharpe_hac(raw_fin, lag=raw_hac_lag)["t"])
            if raw_fin.size >= 2
            else 0.0
        )
        s4.detail["current_abs_z"] = wf["current_abs_z"]
        s4.detail["lag_bars"] = W
        s4.detail["hold_bars"] = H
        _record_and_emit(s4)
        self.ledger.update_var_stat(scope_id, family="lead_lag")
        s4_bar_met = v42.s4_passed(s4.detail, scope_id)
        s4_score_keys = (
            "sr_ann",
            "t_net",
            "t_net_robust",
            "t_eff",
            "nn_var_factor",
            "hac_var_factor",
            "min_trl",
            "T",
            "tau_cal",
            "s4_bar_met",
            "use_hac",
            "pbo",
            "subwindow_n_positive",
            "subwindow_n_blocks",
            "subwindow_max_share",
            "consistency_silver_ok",
            "consistency_platinum_ok",
        )
        s4_score = {k: s4.detail.get(k) for k in s4_score_keys if k in s4.detail}

        # Owner Decision #5 (2026-11-26, amended in v4.5 §1.3): Bronze anti-flood
        # guard for lead_lag. Because S1 and S2 both test |t_HAC(gamma_hat)|,
        # minting Bronze requires p_perm <= 0.01 at S2, net SR > 0, AND
        # t_net_robust >= 1.0 at S4; otherwise kill honestly (recorded in
        # multiplicity ledger, zero cards minted).
        bronze_ok = (
            s2.p_value is not None
            and math.isfinite(float(s2.p_value))
            and float(s2.p_value) <= cfg.LEAD_LAG_BRONZE_P_MAX
            and math.isfinite(float(s4.detail["sr_ann"]))
            and float(s4.detail["sr_ann"]) > cfg.LEAD_LAG_BRONZE_SR_MIN
            and math.isfinite(float(s4.detail["t_net_robust"]))
            and float(s4.detail["t_net_robust"]) >= cfg.LEAD_LAG_BRONZE_T_ROBUST_MIN
        )
        if not bronze_ok:
            v_kill = self._verdict(trial_id, results, killed_at="bronze_floor_not_met")
            v_kill["current_abs_z"] = wf["current_abs_z"]
            v_kill["s4_score"] = s4_score
            return v_kill

        # S3: strictly isolated ("lead_lag", scope_id) stratum
        sr_bar = s4.detail["sr_ann"] / np.sqrt(cfg.BARS_PER_YEAR)
        t_eff = s4.detail.get("t_eff")
        s3 = self.run_s3(
            trial_id,
            sr_bar,
            s4.detail["T"],
            s2.p_value,
            scope_id,
            family="lead_lag",
            t_eff=t_eff if (t_eff is not None and t_eff > 1.0) else None,
        )
        _record_and_emit(s3)
        s3_pass = s3.status == "pass"

        if not s4_bar_met or not s3_pass:
            cls = v42.survivor_class_for(
                s4_pass=s4_bar_met, s3_pass=s3_pass, s5_pass=None
            )
            self.ledger.decide(trial_id, "survivor", cls)
            card_id = self._maybe_mint_card(
                trial_id, "survivor", cls,
                holdout_baseline=holdout_baseline,
                horizon_provenance=horizon_provenance,
            )
            return {
                "trial_id": trial_id,
                "verdict": "survivor",
                "survivor_class": cls,
                "stages": results,
                "killed_at": None,
                "card_id": card_id,
                "holdout_baseline": holdout_baseline,
                "horizon_provenance": horizon_provenance,
                "current_abs_z": wf["current_abs_z"],
                "s4_score": s4_score,
            }

        # v4.4 §3.2/§3.4: on canonical multi-horizon scopes (`horizon_*`),
        # S0-S2 + S4 (incl. in-horizon CSCV PBO + 5-block consistency + HAC) + S3
        # IS the full horizon-calibrated gauntlet -> validated-green directly.
        if is_h:
            cls = "validated-green"
            self.ledger.decide(trial_id, "survivor", cls)
            card_id = self._maybe_mint_card(
                trial_id, "survivor", cls,
                holdout_baseline=holdout_baseline,
                horizon_provenance=horizon_provenance,
            )
            return {
                "trial_id": trial_id,
                "verdict": "survivor",
                "survivor_class": cls,
                "stages": results,
                "killed_at": None,
                "card_id": card_id,
                "holdout_baseline": holdout_baseline,
                "horizon_provenance": horizon_provenance,
                "current_abs_z": wf["current_abs_z"],
                "s4_score": s4_score,
            }

        # Automatic S5 at registry_depth when full_prices is provided
        if full_prices is not None:
            s5_scope = cfg.s5_scope_for(scope_id)
            self.ledger.update_var_stat(s5_scope, family="lead_lag")
            s5 = self.run_s5_lead_lag(
                trial_id,
                full_prices=full_prices,
                full_market_returns=full_market_returns,
                lag_bars=W,
                hold_bars=H,
                formation=formation,
                open_z=open_z,
                step=step,
                delist_idx=delist_idx,
                s2_B=s2_B,
                seed=self.seed,
                scope_id=s5_scope,
                half_spreads=half_spreads,
                full_dollar_volumes=full_dollar_volumes,
            )
            _record_and_emit(s5)
            self.ledger.update_var_stat(s5_scope, family="lead_lag")
            cls = s5.detail["survivor_class"]
            self.ledger.decide(trial_id, "survivor", cls)
            card_id = self._maybe_mint_card(
                trial_id, "survivor", cls,
                holdout_baseline=holdout_baseline,
                horizon_provenance=horizon_provenance,
            )
            return {
                "trial_id": trial_id,
                "verdict": "survivor",
                "survivor_class": cls,
                "stages": results,
                "killed_at": None,
                "s5": s5.detail,
                "card_id": card_id,
                "holdout_baseline": holdout_baseline,
                "horizon_provenance": horizon_provenance,
                "current_abs_z": wf["current_abs_z"],
                "s4_score": s4_score,
            }

        self.ledger.decide(trial_id, "survivor", "on-watch-amber")
        card_id = self._maybe_mint_card(
            trial_id, "survivor", "on-watch-amber",
            holdout_baseline=holdout_baseline,
            horizon_provenance=horizon_provenance,
        )
        return {
            "trial_id": trial_id,
            "verdict": "survivor",
            "survivor_class": "on-watch-amber",
            "stages": results,
            "killed_at": None,
            "card_id": card_id,
            "holdout_baseline": holdout_baseline,
            "horizon_provenance": horizon_provenance,
            "current_abs_z": wf["current_abs_z"],
            "s4_score": s4_score,
        }

    def _maybe_mint_card(self, trial_id: str, verdict: str, survivor_class: str,
                         holdout_baseline: dict | None = None,
                         horizon_provenance: dict | None = None) -> str | None:
        """v4.2/v4.4 mechanics: mint a card on EVERY S0-S2 passer (bronze+),
        behind the cards_v4_1 flag. Killed trials (S0-S2 failures,
        survivor_class='none') mint nothing. Owner handle: the trial's
        discoverer; operator sweeps use 'operator'. Returns the
        read-back-verified card id or None."""
        if self.card_minter is None:
            return None
        handle = self.ledger.con.execute(
            "SELECT discoverer_handle FROM trial WHERE trial_id=?", (trial_id,)
        ).fetchone()["discoverer_handle"] or "operator"
        return self.card_minter.maybe_mint(
            trial_id, handle, verdict, survivor_class,
            holdout_baseline=holdout_baseline,
            horizon_provenance=horizon_provenance,
        )

    def _verdict(self, trial_id: str, results: list[StageResult], killed_at: str) -> dict:
        self.ledger.decide(trial_id, "killed", "none")
        card_id = self._maybe_mint_card(trial_id, "killed", "none")
        return {"trial_id": trial_id, "verdict": "killed",
                "survivor_class": "none", "stages": results, "killed_at": killed_at,
                "card_id": card_id}

"""Card minting wiring (v4.1 mechanics 1, extended by v4.2 §2-§3, behind `cards_v4_1`).

Hook into the gauntlet runner: after a trial's verdict is decided, if the
flag is ON and the trial is a survivor (ANY S0-S2 passer — v4.2), the runner
asks the CardMinter to mint exactly one card (duplicate spec -> ghost). Killed
trials (S0-S2 failures, survivor_class='none') mint nothing.

The minter pulls the pre-registered stats from the ledger stage rows and the
v4.2 evidence flags:
  - s2.p_value  (S2 block-permutation p)
  - s5.statistic (full-depth t_net) + s5 status (the S5 pass)
  - s4 detail   (net SR, t_net, MinTRL, T) -> the S4 bar via v42.s4_passed
  - s3.dsr / n_stratum (mint-time DSR admission gate + stratum N) — recorded
    as "admission evidence at mint-time N" CONTEXT only (#170)
Tier is computed from the RAW, N-INDEPENDENT evidence vector by
tier_from_stats (v4.2 §3: bronze = S0-S2 pass; silver/gold/platinum per the
pre-registered raw bars). DSR is NOT a tier input; it gates minting above
bronze only (sift.gauntlet.v42.mint_admission_gate).

Read-back discipline (hard rule): mint() returns a Card re-read from the
registry; the verdict dict carries `card_id` only when the read-back
succeeded. With the flag OFF, `card_id` is None and nothing is written.
"""

from __future__ import annotations

from data.security_type import strip_exchange_suffix
from sift import flags
from sift.cards import CardRegistry
from sift.gauntlet import config as gcfg
from sift.gauntlet import stats as gstats
from sift.registry import Ledger

_HORIZON_STRIP_KEYS = frozenset({"scope", "scope_id", "holdout_bars", "s2_B"})


def _norm_stem(symbol: str) -> str:
    s = strip_exchange_suffix(symbol)
    if s.endswith(".EX"):
        s = s[:-3]
    return s


def _connection_identity(family: str, trial_params: dict) -> dict:
    """Build the canonical cross-horizon identity dict for a trial (v4.4 §4.2):
    family + normalized stems + strategy params minus horizon/sampling keys
    (`scope`, `scope_id`, `holdout_bars`, `s2_B`). Undirected pair lists are
    sorted so `[A, B]` and `[B, A]` (and `.US`/`.EX`/case variants) produce the
    identical opaque `connection_key`, while distinct strategy configs stay
    distinct."""
    core = {
        k: v for k, v in trial_params.items()
        if k not in _HORIZON_STRIP_KEYS
    }
    if family == "pairs" and isinstance(core.get("pair"), list):
        core["pair"] = sorted(_norm_stem(str(x)) for x in core["pair"])
    elif family == "lead_lag":
        if core.get("leader") is not None:
            core["leader"] = _norm_stem(str(core["leader"]))
        if core.get("follower") is not None:
            core["follower"] = _norm_stem(str(core["follower"]))
    core["family"] = family
    return core


class CardMinter:
    """Mints cards on gauntlet survivors. Server-side only."""

    def __init__(self, ledger: Ledger, cards: CardRegistry):
        self.ledger = ledger
        self.cards = cards

    def maybe_mint(self, trial_id: str, owner_handle: str,
                   verdict: str, survivor_class: str,
                   holdout_baseline: dict | None = None,
                   horizon_provenance: dict | None = None) -> str | None:
        """Mint on ANY survivor (v4.2/v4.4: every S0-S2 passer mints at bronze+)
        if the flag is on. Returns the public card id (read-back verified)
        or None. Killed trials (verdict='killed' / survivor_class='none')
        mint nothing."""
        if not flags.cards_v4_1_enabled(owner_handle):
            return None
        if verdict != "survivor" or survivor_class == "none":
            return None
        trial = self.ledger.get(trial_id)
        s2 = self.ledger.stage(trial_id, "s2")
        s3 = self.ledger.stage(trial_id, "s3")
        s4 = self.ledger.stage(trial_id, "s4")
        s5 = self.ledger.stage(trial_id, "s5")
        s4_detail = self.ledger.stage_detail(trial_id, "s4")
        s4_pass = s4["status"] == "pass"
        s5_pass = s5["status"] == "pass"
        t_net_full = s5["statistic"] if s5["status"] in ("pass", "fail") else None
        n_stratum = s3["n_stratum"]
        n_eff = s3["n_eff"] if "n_eff" in s3.keys() else None
        rho_bar = s3["rho_bar"] if "rho_bar" in s3.keys() else None
        epoch = s3["epoch"] if "epoch" in s3.keys() else None
        sr_star = None
        n_for_star = int(n_eff) if n_eff else (n_stratum or 0)
        if n_for_star:
            _, v_stratum = self.ledger.stratum_stats(
                trial.scope_id, family=trial.family
            )
            if v_stratum and v_stratum > 0:
                sr_star = gstats.expected_max_sharpe(max(int(n_for_star), 1),
                                                     float(v_stratum))
        # v4.4 §4.2: opaque HMAC connection_key linking cards of the same
        # underlying connection across 5Y/10Y/15Y/25Y (zero tickers persisted).
        trial_params = self.ledger._trial_params_internal(trial_id)
        conn_key = self.cards.connection_key_for(
            _connection_identity(trial.family, trial_params)
        )
        prov = horizon_provenance or {}
        h_years = prov.get("horizon_years", gcfg.horizon_years(trial.scope_id))
        avail = prov.get("available_horizons")
        h_status = prov.get("history_status")
        if h_status is None and h_years is not None:
            if h_years == 25:
                h_status = "full_depth"
            elif avail is not None:
                h_status = (
                    "deeper_available"
                    if any(int(h) > int(h_years) for h in avail)
                    else "listing_limited"
                )
        card = self.cards.mint(
            trial_id=trial_id,
            family=trial.family,
            scope_id=trial.scope_id,
            config_hash=trial.config_hash,
            data_vintage_hash=trial.data_vintage_hash,
            survivor_class=survivor_class,
            owner_handle=owner_handle,
            dsr=s3["dsr"],
            t_net_full=t_net_full,
            p_perm=s2["p_value"],
            s4_pass=s4_pass,
            s5_pass=s5_pass,
            s3_pass=(s3["status"] == "pass"),
            sr_star=sr_star,
            n_stratum=n_stratum,
            n_eff=(float(n_eff) if n_eff is not None else None),
            rho_bar=rho_bar,
            epoch=(int(epoch) if epoch is not None else None),
            baseline_t_net=(holdout_baseline or {}).get("t_net"),
            baseline_sr_ann=(holdout_baseline or {}).get("sr_ann"),
            baseline_holdout_bars=(holdout_baseline or {}).get("holdout_bars"),
            connection_key=conn_key,
            horizon_years=h_years,
            history_status=h_status,
            available_horizons=avail,
            t_net=s4_detail.get("t_net"),
            t_net_robust=s4_detail.get("t_net_robust"),
            pbo=s4_detail.get("pbo"),
            consistency_silver_ok=s4_detail.get("consistency_silver_ok"),
            consistency_platinum_ok=s4_detail.get("consistency_platinum_ok"),
        )
        # read-back: confirm the card is retrievable before claiming success
        rb = self.cards.get_card(card.card_id)
        # soundness #10: persist the mint-time holdout baseline as an
        # append-only ledger event (events.py health_facts reads it). Only
        # when a baseline genuinely exists — never fabricate one.
        if holdout_baseline:
            self._record_baseline_event(
                rb.card_id, trial_id, holdout_baseline,
                now=rb.minted_at,
            )
        return rb.card_id

    def _record_baseline_event(self, card_id: str, trial_id: str,
                               baseline: dict, now: float | None = None) -> int:
        """Append the `card_mint_baseline` event (append-only; the baseline is
        recorded once at mint, never updated). Returns the event id."""
        return self.ledger.record_event(
            "card_mint_baseline",
            {
                "card_id": card_id,
                "trial_id": trial_id,
                "baseline_t_net": baseline.get("t_net"),
                "baseline_sr_ann": baseline.get("sr_ann"),
                "holdout_bars": baseline.get("holdout_bars"),
                "holdout_start_bar": baseline.get("holdout_start_bar"),
                "note": "mint-time frozen-holdout live-baseline; the holdout was "
                        "never used for tuning",
            },
            trial_id=trial_id,
            now=now,
        )


__all__ = ["CardMinter"]

"""Tests for Gate-1 append-only telemetry store, Wilson 95% CI, and beta_cli."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sift.web import beta_cli
from sift.web.telemetry import (
    DAY_S,
    TelemetryError,
    TelemetryStore,
    gate1_report,
    qualitative_band,
    wilson_ci,
)


def test_wilson_ci_matches_beta_plan_benchmarks():
    # docs/beta-plan.md §0 benchmarks (z=1.96):
    # n=30, k=15 -> [33%, 67%], width ~34pp
    lo30, hi30 = wilson_ci(15, 30)
    assert round(lo30 * 100) == 33 and round(hi30 * 100) == 67
    # n=20, k=10 -> [30%, 70%], width ~40pp
    lo20, hi20 = wilson_ci(10, 20)
    assert round(lo20 * 100) == 30 and round(hi20 * 100) == 70
    # n=10, k=5 -> [24%, 76%], width ~53pp
    lo10, hi10 = wilson_ci(5, 10)
    assert round(lo10 * 100) == 24 and round(hi10 * 100) == 76
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_qualitative_band_thresholds():
    assert qualitative_band(0, 0) == "no_cohort"
    assert qualitative_band(10, 20) == "majority_retained"
    assert qualitative_band(6, 20) == "minority_retained"
    assert qualitative_band(8, 20) == "inconclusive_in_between"


def test_telemetry_append_only_triggers_and_pii_guard(tmp_path: Path):
    db = tmp_path / "beta.db"
    with TelemetryStore(db) as store:
        ev_id = store.record("account_created", {"beta": True}, user_id="u-abc123")
        assert ev_id == 1

        # Append-only SQLite triggers refuse UPDATE and DELETE
        with pytest.raises(sqlite3.IntegrityError):
            store.con.execute(
                "UPDATE telemetry_event SET event_type='tampered' WHERE event_id=?",
                (ev_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            store.con.execute("DELETE FROM telemetry_event WHERE event_id=?", (ev_id,))

        # Fail-closed PII guards refuse email keys or email strings
        with pytest.raises(TelemetryError):
            store.record("beta_signup", {"email": "leak@quant.io"})
        with pytest.raises(TelemetryError):
            store.record("feedback_note", {"note": "reach me at leak@quant.io"})
        with pytest.raises(TelemetryError):
            store.record("session_login", {}, user_id="leak@quant.io")
        with pytest.raises(TelemetryError):
            store.record("unknown_event", {})


def test_d30_d60_d90_report_and_dedupe(tmp_path: Path):
    db = tmp_path / "beta.db"
    t0 = 1_800_000_000.0
    with TelemetryStore(db) as store:
        # 10 beta users created at t0
        users = [f"u-{i:08x}" for i in range(10)]
        for u in users:
            store.record("account_created", {"beta": True}, user_id=u, now=t0)

        # D30 (0 < t <= 30d): 7 active (users 0..6); user 0 also logs duplicate trial_id
        for u in users[:7]:
            store.record(
                "trial_registered",
                {"trial_id": f"trial-d30-{u}", "scope_id": "free_5y_top1k"},
                user_id=u,
                now=t0 + 10 * DAY_S,
            )
        store.record(
            "trial_registered",
            {"trial_id": f"trial-d30-{users[0]}", "scope_id": "free_5y_top1k"},
            user_id=users[0],
            now=t0 + 12 * DAY_S,
        )

        # D60 (30d < t <= 60d): 5 active (users 0..4)
        for u in users[:5]:
            store.record(
                "trial_registered",
                {"trial_id": f"trial-d60-{u}", "scope_id": "free_5y_top1k"},
                user_id=u,
                now=t0 + 45 * DAY_S,
            )

        # D90 (60d < t <= 90d): 3 active (users 0..2); users 0..3 hold cards
        for u in users[:4]:
            store.record("card_minted", {"card_id": f"card-{u}"}, user_id=u, now=t0 + 15 * DAY_S)
            store.record(
                "trial_verdict",
                {"trial_id": f"trial-d30-{u}", "verdict": "survivor", "survivor_class": "validated-green"},
                user_id=u,
                now=t0 + 15 * DAY_S,
            )
        for u in users[:3]:
            store.record(
                "trial_registered",
                {"trial_id": f"trial-d90-{u}", "scope_id": "free_5y_top1k"},
                user_id=u,
                now=t0 + 80 * DAY_S,
            )
        store.record("connection_saved", {"connection_id": "conn-1"}, user_id=users[0], now=t0 + 20 * DAY_S)

        rep = gate1_report(store, now=t0 + 91 * DAY_S)
        assert rep["cohort_n"] == 10
        assert rep["horizons"]["D30"]["k"] == 7
        assert rep["horizons"]["D30"]["n"] == 10
        assert rep["horizons"]["D30"]["qualitative_band"] == "majority_retained"
        assert rep["d30_early_stop_loss_triggered"] is False

        assert rep["horizons"]["D60"]["k"] == 5
        assert rep["horizons"]["D60"]["qualitative_band"] == "majority_retained"

        assert rep["horizons"]["D90"]["k"] == 3
        assert rep["horizons"]["D90"]["qualitative_band"] == "minority_retained"

        # Deduplication: 7 + 5 + 3 = 15 unique trials (duplicate trial-d30-u0 not double-counted)
        assert rep["secondary"]["unique_trials_registered"] == 15
        assert rep["secondary"]["connections_saved"] == 1
        assert rep["secondary"]["cards_minted"] == 4
        # G1-a counts-only split
        g1a = rep["secondary"]["g1_a_d90_split_counts_only"]
        assert g1a["card_holders"]["matured_n"] == 4
        assert g1a["card_holders"]["active_k"] == 3
        assert g1a["non_card_holders"]["matured_n"] == 6
        assert g1a["non_card_holders"]["active_k"] == 0


def test_beta_cli_invite_report_and_export(tmp_path: Path, capsys):
    data_dir = str(tmp_path / "data")
    assert beta_cli.main(["invite-create", "--data-dir", data_dir, "--wave", "wave-1", "--count", "2", "--json"]) == 0
    inv_out = json.loads(capsys.readouterr().out)
    assert len(inv_out["invites"]) == 2

    assert beta_cli.main(["report", "--data-dir", data_dir, "--json"]) == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["funnel_counts"]["beta_invited"] == 2
    assert "D30" in rep_out["horizons"]

    assert beta_cli.main(["report", "--data-dir", data_dir]) == 0
    text_out = capsys.readouterr().out
    assert "Wilson 95% CI" in text_out

    assert beta_cli.main(["export-events", "--data-dir", data_dir]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2
    assert all(ev["event_type"] == "beta_invited" for ev in lines)


def test_g1_b_through_e_metrics_cli_and_bridge(tmp_path: Path, capsys):
    from sift.cards.metrics import (
        AnchoredHitRate,
        GhostRatio,
        Metrics,
        RetentionSplit,
        ShareGrantRetention,
        VaultTurnover,
        from_telemetry_report,
    )

    data_dir = tmp_path / "data"
    tel_db = data_dir / "telemetry.db"
    t0 = 1_800_000_000.0
    with TelemetryStore(tel_db) as store:
        u1, u2, u3 = "u-00000001", "u-00000002", "u-00000003"
        for u in (u1, u2, u3):
            store.record("account_created", {"beta": True}, user_id=u, now=t0)

        # D30 activity: u1 (sharer) active, u2 (non-sharer) active, u3 (non-sharer) inactive
        store.record("share_grant", {"card_id": "card-reg1", "slots": 1}, user_id=u1, now=t0 + 5 * DAY_S)
        store.record(
            "trial_registered",
            {"trial_id": "trial-a1", "family": "pairs", "scope_id": "horizon_5y_top1k", "mining_mode": "anchored"},
            user_id=u1,
            now=t0 + 10 * DAY_S,
        )
        store.record("trial_verdict", {"trial_id": "trial-a1", "verdict": "survivor"}, user_id=u1, now=t0 + 10 * DAY_S)
        store.record(
            "trial_registered",
            {"trial_id": "trial-u1", "family": "pairs", "scope_id": "horizon_5y_top1k", "mining_mode": "uniform_random"},
            user_id=u2,
            now=t0 + 11 * DAY_S,
        )
        store.record("trial_verdict", {"trial_id": "trial-u1", "verdict": "killed"}, user_id=u2, now=t0 + 11 * DAY_S)
        store.record(
            "trial_registered",
            {"trial_id": "trial-u2", "family": "pairs", "scope_id": "horizon_5y_top1k", "mining_mode": "direct"},
            user_id=u2,
            now=t0 + 12 * DAY_S,
        )
        store.record("trial_verdict", {"trial_id": "trial-u2", "verdict": "killed"}, user_id=u2, now=t0 + 12 * DAY_S)
        # Lead-lag anchored only -> insufficient_data
        store.record(
            "trial_registered",
            {"trial_id": "trial-ll1", "family": "lead_lag", "scope_id": "horizon_5y_top1k", "mining_mode": "anchored"},
            user_id=u1,
            now=t0 + 13 * DAY_S,
        )
        store.record("trial_verdict", {"trial_id": "trial-ll1", "verdict": "killed"}, user_id=u1, now=t0 + 13 * DAY_S)

        # Cards: 3 regular + 1 ghost = 4 total (with duplicate card_id ignored in G1-b)
        store.record("card_minted", {"card_id": "card-reg1", "kind": "regular"}, user_id=u1, now=t0 + 14 * DAY_S)
        store.record("card_minted", {"card_id": "card-reg2", "kind": "regular"}, user_id=u1, now=t0 + 14 * DAY_S)
        store.record("card_minted", {"card_id": "card-reg3", "kind": "regular"}, user_id=u2, now=t0 + 14 * DAY_S)
        store.record("card_minted", {"card_id": "card-gh1", "kind": "ghost"}, user_id=u2, now=t0 + 15 * DAY_S)
        store.record("card_discarded", {"card_id": "card-reg2", "pooled": True, "ghosts_shifted": 1}, user_id=u1, now=t0 + 16 * DAY_S)
        store.record("card_discarded", {"card_id": "card-reg3", "pooled": False, "ghosts_shifted": 0}, user_id=u2, now=t0 + 17 * DAY_S)
        store.record("ghost_promoted", {"card_id": "card-reg2", "ghosts_shifted": 1}, user_id=u1, now=t0 + 16 * DAY_S)

        rep = gate1_report(store, now=t0 + 35 * DAY_S)

    sec = rep["secondary"]
    # G1-b ghost ratio
    assert sec["g1_b_ghost_ratio"] == {
        "regular_cards": 3,
        "ghost_cards": 1,
        "total_cards": 4,
        "ghost_ratio": 0.25,
        "ghosts_promoted": 1,
    }
    # G1-c anchored vs unanchored (no p-values)
    g1c = {(r["family"], r["scope_id"]): r for r in sec["g1_c_anchored_vs_unanchored"]}
    assert g1c[("pairs", "horizon_5y_top1k")] == {
        "family": "pairs",
        "scope_id": "horizon_5y_top1k",
        "anchored_trials": 1,
        "anchored_survivors": 1,
        "unanchored_trials": 2,
        "unanchored_survivors": 0,
        "directional_read": "anchored_ge_unanchored",
    }
    assert g1c[("lead_lag", "horizon_5y_top1k")]["directional_read"] == "insufficient_data"
    assert "p_value" not in json.dumps(sec["g1_c_anchored_vs_unanchored"])

    # G1-d share-grant D30 counts-only split
    g1d = sec["g1_d_share_grant_d30_counts_only"]
    assert g1d["sharers"] == {"matured_n": 1, "active_k": 1, "band": "majority_retained"}
    assert g1d["non_sharers"] == {"matured_n": 2, "active_k": 1, "band": "majority_retained"}
    assert "no p-values" in g1d["note"]

    # G1-e vault turnover: u1 has 2-1=1 net card, u2 has 2-1=1 net card
    assert sec["g1_e_vault_turnover"] == {
        "cards_minted": 4,
        "cards_discarded": 2,
        "discards_to_pool": 1,
        "discards_to_archive": 1,
        "discard_per_mint_ratio": 0.5,
        "cards_per_user_min": 1,
        "cards_per_user_median": 1.0,
        "cards_per_user_max": 1,
    }

    # beta_cli report formatting includes G1-b..G1-e
    assert beta_cli.main(["report", "--data-dir", str(data_dir)]) == 0
    txt = capsys.readouterr().out
    assert "G1-b ghost ratio:" in txt
    assert "G1-c anchored vs unanchored" in txt
    assert "G1-d D30 share-grant split" in txt
    assert "G1-e vault turnover:" in txt

    # Metrics.from_telemetry_report bridge
    bridged = Metrics.from_telemetry_report(rep)
    assert bridged == from_telemetry_report(rep)
    assert all(isinstance(x, RetentionSplit) for x in bridged["d90_retention_split"])
    assert bridged["ghost_ratio"] == GhostRatio(total_cards=4, active_ghosts=1, ghost_ratio=0.25)
    assert isinstance(bridged["anchored_vs_unanchored"][0]["metrics"], AnchoredHitRate)
    assert bridged["share_grant_d30_retention"] == ShareGrantRetention(
        granted_users=1,
        granted_active_d30=1,
        granted_rate_d30=1.0,
        non_granted_users=2,
        non_granted_active_d30=1,
        non_granted_rate_d30=0.5,
    )
    assert bridged["vault_turnover"] == VaultTurnover(
        window_days=0, active_vault_cards=4, discards=2, discards_per_card=0.5
    )

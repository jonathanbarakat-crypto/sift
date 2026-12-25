"""Tests for the nightly operational engine (sift.engine.nightly)."""

from __future__ import annotations

import fcntl
import json
import os
import socket
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from sift import flags
from sift.cards.events import WEBHOOK_SIG_HEADER, verify_webhook_signature
from sift.cards.notify import MODE_LIVE
from sift.cards.service import CardLayer
from sift.engine.nightly import main as nightly_main
from sift.engine.nightly import run_nightly
from sift.registry import Ledger
from sift.web.auth import AuthStore
from sift.web.compliance import guard_api_payload
from sift.web.telemetry import TelemetryStore

TEST_SECRET = b"nightly-engine-test-secret"


@pytest.fixture(autouse=True)
def _reset_flags(monkeypatch):
    monkeypatch.setenv("SIFT_ENV", "test")
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    monkeypatch.setenv("SIFT_DECKS_V4_2", "1")
    flags.reset()
    yield
    flags.reset()


def _seed_card_and_trial(
    data_dir: Path,
    *,
    owner: str = "u-0123456789abcdef0123456789abcdef",
    s5_t: float = 4.2,
    mint_t: float = 4.2,
):
    ledger = Ledger(data_dir / "ledger.db")
    layer = CardLayer(ledger, data_dir / "cards", card_secret=TEST_SECRET)
    trial = ledger.register(
        "pairs",
        "registry_depth",
        {"preset": "test-nightly", "formation": 60, "open_z": 2.0, "close_z": 0.5},
        "a1b2c3d4e5f6" * 5 + "abcd",
        discoverer_handle=owner,
    )
    ledger.record_stage(trial.trial_id, "s0", "pass", statistic=10.0)
    ledger.record_stage(trial.trial_id, "s1", "pass", statistic=2.0)
    ledger.record_stage(trial.trial_id, "s2", "pass", p_value=0.004)
    ledger.record_stage(trial.trial_id, "s3", "pass", dsr=0.98)
    ledger.record_stage(
        trial.trial_id,
        "s4",
        "pass",
        statistic=3.5,
        detail={"t_net": 3.5, "t_net_robust": 3.1, "pbo": 0.1},
    )
    ledger.record_stage(trial.trial_id, "s5", "pass", statistic=s5_t)
    card = layer.cards.mint(
        trial_id=trial.trial_id,
        family="pairs",
        scope_id="registry_depth",
        config_hash=trial.config_hash,
        data_vintage_hash=trial.data_vintage_hash,
        survivor_class="validated-green",
        owner_handle=owner,
        dsr=0.98,
        t_net_full=mint_t,
        p_perm=0.004,
        s4_pass=True,
        s5_pass=True,
        s3_pass=True,
    )
    return ledger, layer, card


def test_nightly_lock_contention_skips_cleanly(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    lock_path = data_dir / ".nightly.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        res = run_nightly(data_dir=data_dir, card_secret=TEST_SECRET)
        assert res == {"ok": True, "skipped": "lock_held"}
        assert not (data_dir / "nightly_summary.json").exists()
        assert nightly_main(["--data-dir", str(data_dir)]) == 0
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_nightly_backup_integrity_sha256_and_retention_prune(tmp_path: Path):
    data_dir = tmp_path / "data"
    backup_dir = tmp_path / "backups"
    data_dir.mkdir(parents=True)
    cards_dir = data_dir / "cards"
    cards_dir.mkdir()

    # Seed auth.db, telemetry.db, app.db, ledger.db, and legacy cards/legacy.db
    with AuthStore(data_dir / "auth.db") as auth:
        auth.create_invite(wave="wave-1")
    with TelemetryStore(data_dir / "telemetry.db") as tel:
        tel.record("beta_signup", {"source": "landing"})
    app_con = sqlite3.connect(str(data_dir / "app.db"))
    app_con.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
    app_con.execute("INSERT INTO kv VALUES ('a', '1')")
    app_con.commit()
    app_con.close()
    leg_con = sqlite3.connect(str(cards_dir / "legacy.db"))
    leg_con.execute("CREATE TABLE note (id INTEGER PRIMARY KEY)")
    leg_con.commit()
    leg_con.close()
    with Ledger(data_dir / "ledger.db"):
        pass

    # Create one stale timestamped backup (>14d) and one recent backup (<14d) + unrelated dir
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC).timestamp()
    stale = backup_dir / "20261201T000000Z"
    recent = backup_dir / "20261220T000000Z"
    unrelated = backup_dir / "manual_keep"
    for d in (stale, recent, unrelated):
        d.mkdir(parents=True)

    res = run_nightly(
        data_dir=data_dir,
        backup_dir=backup_dir,
        retain_days=14,
        card_secret=TEST_SECRET,
        now=now,
    )
    assert res["ok"] is True
    b = res["backup"]
    assert b["status"] == "ok"
    assert b["integrity_verified"] is True
    assert b["db_count"] == 5
    assert b["verified_count"] == 5
    assert b["pruned_count"] == 1
    assert not stale.exists()
    assert recent.exists()
    assert unrelated.exists()

    snap_dir = backup_dir / b["backup_name"]
    sums = json.loads((snap_dir / "sha256sums.json").read_text(encoding="utf-8"))
    assert set(sums.keys()) == {
        "auth.db",
        "telemetry.db",
        "app.db",
        "ledger.db",
        "cards/legacy.db",
    }
    for rel in sums:
        con = sqlite3.connect(str(snap_dir / rel))
        assert con.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        con.close()


def test_nightly_decay_pass_flag_off_and_on(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    owner = "u-0123456789abcdef0123456789abcdef"
    ledger, layer, card = _seed_card_and_trial(data_dir, owner=owner, s5_t=2.5, mint_t=4.2)
    layer.notify.set_pref(card.card_id, owner, True, mode=MODE_LIVE, entitlement="live")
    layer.close()
    ledger.close()

    # Flag off -> skipped gracefully
    monkeypatch.setenv("SIFT_CARDS_V4_1", "0")
    flags.reset()
    res_off = run_nightly(data_dir=data_dir, card_secret=TEST_SECRET)
    assert res_off["ok"] is True
    assert res_off["decay"]["status"] == "skipped"
    assert res_off["decay"]["skip_detail"] == "skipped_flag_off"
    assert res_off["notifications"]["status"] == "skipped"
    guard_api_payload(res_off)

    # Flag on -> evaluates and downgrades card whose S5 raw stat is below mint tier
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    flags.reset()
    now_day = datetime(2026, 12, 25, 14, 0, 0, tzinfo=UTC).timestamp()
    res_on = run_nightly(data_dir=data_dir, card_secret=TEST_SECRET, now=now_day)
    assert res_on["ok"] is True
    assert res_on["decay"]["status"] == "ok"
    assert res_on["decay"]["cards_evaluated"] == 1
    assert res_on["decay"]["downgraded"] == 1
    assert res_on["decay"]["notified"] == 1
    assert res_on["notifications"]["due_count"] == 1
    guard_api_payload(res_on)


def test_nightly_webhook_dispatch_quiet_hours_hmac_and_ssrf_block(tmp_path: Path):
    data_dir = tmp_path / "data"
    owner = "u-abcdef0123456789abcdef0123456789"
    hook_secret = "whsec_super_secret_do_not_leak_999"
    ledger, layer, card = _seed_card_and_trial(data_dir, owner=owner)
    layer.notify.set_pref(card.card_id, owner, True, mode=MODE_LIVE, entitlement="live")
    layer.events.set_channel(
        card.card_id,
        owner,
        "api",
        quiet_start=22 * 3600,
        quiet_end=7 * 3600,
    )
    # Public hostname hook (will be resolved to public IP first, then private IP)
    layer.events.register_webhook(owner, "https://hooks.public-client.example/sift", secret=hook_secret)
    # Quiet hours test: enqueue at 23:00 UTC
    ts_quiet = datetime(2026, 12, 25, 23, 0, 0, tzinfo=UTC).timestamp()
    layer.events.emit_hit(
        card.card_id, owner, statistic=2.35, threshold=2.0, entitlement="live", now=ts_quiet
    )
    layer.close()
    ledger.close()

    posted: list[dict] = []

    def _fake_post(url, data=None, headers=None, timeout=None, allow_redirects=None):
        posted.append({
            "url": url,
            "data": data,
            "headers": headers,
            "timeout": timeout,
            "allow_redirects": allow_redirects,
        })
        return SimpleNamespace(status_code=200)

    def _public_dns(_host, _port, type=socket.SOCK_STREAM):
        return [(socket.AF_INET, type, 6, "", ("93.184.216.34", 443))]

    def _rebinding_private_dns(_host, _port, type=socket.SOCK_STREAM):
        return [(socket.AF_INET, type, 6, "", ("127.0.0.1", 443))]

    # During quiet hours: row stays queued, nothing dispatched
    res_quiet = run_nightly(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        dispatch_webhooks=True,
        now=ts_quiet,
        http_post=_fake_post,
        addrinfo_fn=_public_dns,
    )
    assert res_quiet["notifications"]["due_count"] == 0
    assert res_quiet["notifications"]["still_queued"] == 1
    assert posted == []

    # Outside quiet hours, DNS rebinding to 127.0.0.1 blocks dispatch (never calls http_post)
    ts_open = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC).timestamp()
    res_block = run_nightly(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        dispatch_webhooks=True,
        now=ts_open,
        http_post=_fake_post,
        addrinfo_fn=_rebinding_private_dns,
    )
    assert res_block["notifications"]["due_count"] == 1
    assert res_block["notifications"]["webhooks_blocked"] == 1
    assert res_block["notifications"]["webhooks_sent"] == 0
    assert posted == []

    # Re-enqueue and dispatch against public DNS -> HMAC verified, allow_redirects=False
    ledger = Ledger(data_dir / "ledger.db")
    layer = CardLayer(ledger, data_dir / "cards", card_secret=TEST_SECRET)
    layer.events.emit_hit(
        card.card_id, owner, statistic=2.45, threshold=2.0, entitlement="live", now=ts_open + 60
    )
    layer.close()
    ledger.close()

    res_sent = run_nightly(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        dispatch_webhooks=True,
        now=ts_open + 60,
        http_post=_fake_post,
        addrinfo_fn=_public_dns,
    )
    assert res_sent["notifications"]["webhooks_sent"] == 1
    assert res_sent["notifications"]["webhooks_blocked"] == 0
    assert len(posted) == 1
    call = posted[0]
    assert call["allow_redirects"] is False
    assert call["timeout"] == 5.0
    sig = call["headers"][WEBHOOK_SIG_HEADER]
    assert verify_webhook_signature(hook_secret, call["data"].decode("utf-8"), sig) is True

    summary_text = (data_dir / "nightly_summary.json").read_text(encoding="utf-8")
    assert hook_secret not in summary_text
    assert "hooks.public-client.example" not in summary_text
    assert owner not in summary_text
    guard_api_payload(json.loads(summary_text))


def test_nightly_gate1_snapshot_never_opens_auth_db(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    with TelemetryStore(data_dir / "telemetry.db") as tel:
        uid = "u-11112222333344445555666677778888"
        tel.record("account_created", {"beta": True}, user_id=uid, now=1_700_000_000.0)
        tel.record(
            "trial_registered",
            {"trial_id": "trial-000001"},
            user_id=uid,
            now=1_700_000_000.0 + 10 * 86400.0,
        )
    # Create an unreadable/corrupt auth.db — Gate-1 snapshot must never open it
    # (backup step copies via SQLite; skip testing sqlite failure by checking spy on connect)
    real_connect = sqlite3.connect
    opened_non_backup: list[str] = []

    def _spy_connect(target, *args, **kwargs):
        s = str(target)
        if "auth.db" in s and "mode=ro" not in s and "backups" not in s:
            opened_non_backup.append(s)
        return real_connect(target, *args, **kwargs)

    with AuthStore(data_dir / "auth.db") as auth:
        auth.create_invite(wave="wave-1")
    monkeypatch.setattr(sqlite3, "connect", _spy_connect)

    res = run_nightly(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        now=1_700_000_000.0 + 35 * 86400.0,
    )
    assert res["ok"] is True
    assert opened_non_backup == []
    assert res["gate1"]["status"] == "ok"
    assert res["gate1"]["cohort_n"] == 1
    assert res["gate1"]["horizons"]["D30"]["k"] == 1
    summary_text = (data_dir / "nightly_summary.json").read_text(encoding="utf-8")
    assert "@" not in summary_text
    guard_api_payload(json.loads(summary_text))

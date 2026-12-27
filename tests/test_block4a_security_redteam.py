"""Block 4A adversarial security, auth, compliance, SSRF, and ops regression tests."""

from __future__ import annotations

import http.server
import os
import re
import socketserver
import stat
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from sift import flags
from sift.cards import _default_secret
from sift.cards.notify import MODE_LIVE
from sift.engine.nightly import _post_webhook_pinned, run_nightly
from sift.web.app import MAX_API_BODY_BYTES, create_app
from sift.web.auth import MAX_PASSWORD_LEN, AuthError, AuthStore, RateLimiter
from sift.web.beta_cli import main as beta_cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_SECRET = b"block4a-security-redteam-secret-0123456789"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("SIFT_ENV", "test")
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    monkeypatch.setenv("SIFT_DECKS_V4_2", "1")
    monkeypatch.setenv("SIFT_FAMILY_LEAD_LAG", "1")
    monkeypatch.delenv("SIFT_TRUSTED_PROXIES", raising=False)
    monkeypatch.delenv("SIFT_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("SIFT_COOKIE_SECURE", raising=False)
    monkeypatch.delenv("SIFT_CARD_SECRET", raising=False)
    monkeypatch.delenv("SIFT_CARD_HMAC_SECRET", raising=False)
    monkeypatch.delenv("SIFT_CARD_HMAC_SECRET_FILE", raising=False)
    monkeypatch.delenv("SIFT_EODHD_BETA_LICENSE_CONFIRMED", raising=False)
    flags.reset()
    yield
    flags.reset()


def _signup(tc: TestClient, email: str) -> tuple[str, dict[str, str]]:
    rt = tc.app.state.runtime
    inv = rt.fast_call(rt.auth.create_invite, wave="wave-4a", max_uses=1)
    r = tc.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": "strong-password-block4a",
            "invite_code": inv["code"],
            "tos_accepted": True,
        },
    )
    assert r.status_code == 201, r.text
    body = r.json()
    return body["user"]["user_id"], {"Authorization": f"Bearer {body['session_token']}"}


def _mint_card(rt, owner: str, tag: str) -> str:
    def _do() -> str:
        trial_id = f"trial-4a-{tag}"
        now = time.time()
        rt.ledger.con.execute(
            "INSERT OR IGNORE INTO trial ("
            "  trial_id, family, scope_id, params_json, config_hash,"
            "  data_vintage_hash, provenance, registered_at, verdict,"
            "  survivor_class, discoverer_handle, engine_version, budget_consumed, beta"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                trial_id,
                "pairs",
                "horizon_5y_top1k",
                f'{{"tag":"{tag}"}}',
                f"{tag:0<64}"[:64],
                "a1b2c3d4e5f67890",
                "user_initiated",
                now,
                "survivor",
                "validated-green",
                owner,
                "test-v1",
                1,
                1,
            ),
        )
        for st, stat_v, pv, dsr_v, det in (
            ("s0", 1.0, 0.01, None, "{}"),
            ("s2", 3.5, 0.005, None, "{}"),
            ("s3", 3.1, 0.01, 0.96, "{}"),
            ("s4", 3.2, 0.01, None, '{"t_net":3.2,"pbo":0.1}'),
            ("s5", 3.4, 0.01, None, "{}"),
        ):
            rt.ledger.con.execute(
                "INSERT OR REPLACE INTO stage_result "
                "(trial_id, stage, status, statistic, p_value, dsr, detail_json, computed_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (trial_id, st, "pass", stat_v, pv, dsr_v, det, now),
            )
        rt.ledger.con.commit()
        card = rt.card_layer.cards.mint(
            trial_id=trial_id,
            family="pairs",
            scope_id="horizon_5y_top1k",
            config_hash=f"{tag:0<64}"[:64],
            data_vintage_hash="a1b2c3d4e5f67890",
            survivor_class="validated-green",
            owner_handle=owner,
            dsr=0.96,
            t_net_full=3.4,
            p_perm=0.005,
            s4_pass=True,
            s5_pass=True,
            s3_pass=True,
            horizon_years=5,
            history_status="full_depth",
            now=now,
        )
        return card.card_id

    return rt.engine_call(_do)


# ============================================================================
# 1. Compliance guard on FastAPI 422 RequestValidationError (zero reflection)
# ============================================================================


def test_422_validation_error_is_compliance_guarded_with_zero_reflection(tmp_path: Path):
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
    )
    with TestClient(app) as tc:
        _, h = _signup(tc, "val@example.com")
        poisoned_tokens = ("BUY_NOW", "GUARANTEED_PROFIT", "ZZZZZ", "leak@example.com")

        # Public typed query param (scale: int)
        r1 = tc.get("/api/public/cards/card-abc/face.png?scale=ZZZZZ_GUARANTEED_PROFIT")
        assert r1.status_code == 422
        assert r1.json() == {"ok": False, "error": "Invalid request parameters."}
        assert r1.headers.get("cache-control") == "no-store"
        assert r1.headers.get("x-content-type-options") == "nosniff"
        for tok in poisoned_tokens:
            assert tok not in r1.text

        # Authenticated typed path param (hook_id: int)
        r2 = tc.delete("/api/notifications/webhooks/ZZZZZ", headers=h)
        assert r2.status_code == 422
        assert r2.json() == {"ok": False, "error": "Invalid request parameters."}
        assert "ZZZZZ" not in r2.text

        # Authenticated typed bool query param (with_image: bool)
        r3 = tc.get("/api/cards/card-abc/face?with_image=guaranteed_profit_leak@example.com", headers=h)
        assert r3.status_code == 422
        assert r3.json() == {"ok": False, "error": "Invalid request parameters."}
        assert "guaranteed_profit" not in r3.text
        assert "leak@example.com" not in r3.text


# ============================================================================
# 2. Complete account deletion cleanup (API + CLI + nightly webhook silence)
# ============================================================================


def test_api_delete_account_revokes_rss_webhooks_prefs_and_queued_notifs(tmp_path: Path):
    data_dir = tmp_path / "data"
    app = create_app(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
    )
    with TestClient(app) as tc:
        rt = app.state.runtime
        uid, h = _signup(tc, "erase-me@example.com")
        card_id = _mint_card(rt, uid, "del01")

        # Enable notifications, set API channel, issue RSS token, register webhook, emit hit
        hook_secret = "whsec_erase_secret_999"
        r_tok = tc.post("/api/notifications/rss-tokens", headers=h)
        assert r_tok.status_code == 201
        feed_url = r_tok.json()["feed_url"]

        r_wh = tc.post(
            "/api/notifications/webhooks",
            headers=h,
            json={"url": "https://hooks.public-client.example/sift", "secret": hook_secret},
        )
        assert r_wh.status_code == 201
        hook_id = r_wh.json()["webhook"]["hook_id"]

        r_ch = tc.put(
            f"/api/notifications/cards/{card_id}/channel",
            headers=h,
            json={"channel": "api"},
        )
        assert r_ch.status_code == 200

        def _seed_hit() -> None:
            rt.card_layer.notify.set_pref(card_id, uid, True, mode=MODE_LIVE, entitlement="live")
            rt.card_layer.events.emit_hit(
                card_id, uid, statistic=2.5, threshold=2.0, entitlement="live"
            )

        rt.engine_call(_seed_hit)

        # RSS works before deletion
        tc.cookies.clear()
        assert tc.get(feed_url).status_code == 200

        # Delete account -> must revoke RSS, wipe webhook URL+secret, disable prefs, cancel queued rows
        r_del = tc.post("/api/auth/delete-account", headers=h, json={"confirm": True})
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True
        set_cookie_hdr = r_del.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie_hdr
        assert "samesite=lax" in set_cookie_hdr

        # RSS immediately fails with 404
        assert tc.get(feed_url).status_code == 404

        # Webhook is inactive and URL + secret are wiped in DB
        def _inspect_db():
            wh_row = rt.card_layer.events.con.execute(
                "SELECT active, url, secret FROM webhook WHERE hook_id=?", (hook_id,)
            ).fetchone()
            pref_row = rt.card_layer.notify.con.execute(
                "SELECT enabled FROM notify_pref WHERE card_id=? AND owner=?", (card_id, uid)
            ).fetchone()
            q_cnt = rt.card_layer.notify.con.execute(
                "SELECT COUNT(*) FROM notify_log WHERE owner=? AND state='queued'", (uid,)
            ).fetchone()[0]
            return dict(wh_row), dict(pref_row), int(q_cnt)

        wh_row, pref_row, q_cnt = rt.engine_call(_inspect_db)
        assert wh_row["active"] == 0
        assert wh_row["url"] == ""
        assert wh_row["secret"] == ""
        assert pref_row["enabled"] == 0
        assert q_cnt == 0

    # Nightly run afterwards dispatches ZERO webhooks for the deleted user
    posted: list[str] = []
    res = run_nightly(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        dispatch_webhooks=True,
        http_post=lambda url, **kw: posted.append(url),
    )
    assert res["ok"] is True
    assert posted == []
    assert res["notifications"]["due_count"] == 0


def test_cli_delete_user_also_revokes_rss_and_webhooks(tmp_path: Path):
    data_dir = tmp_path / "data"
    app = create_app(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
    )
    with TestClient(app) as tc:
        uid, h = _signup(tc, "cli-erase@example.com")
        r_tok = tc.post("/api/notifications/rss-tokens", headers=h)
        feed_url = r_tok.json()["feed_url"]
        r_wh = tc.post(
            "/api/notifications/webhooks",
            headers=h,
            json={"url": "https://hooks.public-client.example/cli", "secret": "whsec_cli_999"},
        )
        assert r_wh.status_code == 201

    # Run operator CLI delete-user
    os.environ["SIFT_CARD_HMAC_SECRET"] = TEST_SECRET.decode("ascii")
    rc = beta_cli_main(["delete-user", "--data-dir", str(data_dir), "--user-id", uid])
    assert rc == 0

    # Re-open app and verify RSS feed is 404 and webhooks are wiped
    app2 = create_app(
        data_dir=data_dir,
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
    )
    with TestClient(app2) as tc2:
        assert tc2.get(feed_url).status_code == 404
        assert app2.state.runtime.engine_call(
            app2.state.runtime.card_layer.events.active_webhooks, uid
        ) == []


# ============================================================================
# 3. RateLimiter anti-flush & per-bucket isolation
# ============================================================================


def test_rate_limiter_bucket_isolation_and_no_global_clear_bypass():
    rl = RateLimiter(enabled=True, max_keys_per_bucket=64)
    # Lock out victim in 'login'
    for _ in range(3):
        assert rl.check("login", "victim-ip", limit=3, window_s=60.0, now=100.0) is True
    assert rl.check("login", "victim-ip", limit=3, window_s=60.0, now=101.0) is False

    # Flood another bucket ('waitlist') well past cap -> 'login' stays completely untouched
    for i in range(500):
        rl.check("waitlist", f"attacker-{i}", limit=20, window_s=60.0, now=102.0)
    assert rl.check("login", "victim-ip", limit=3, window_s=60.0, now=103.0) is False

    # Even flooding the SAME bucket ('login') does NOT wipe recently-active entries
    for i in range(100):
        # Touch victim periodically or insert fresh attacker keys; victim moved to MRU on check
        if i % 40 == 0:
            assert rl.check("login", "victim-ip", limit=3, window_s=60.0, now=104.0 + i * 0.01) is False
        rl.check("login", f"flood-{i}", limit=3, window_s=60.0, now=104.0 + i * 0.01)
    assert rl.check("login", "victim-ip", limit=3, window_s=60.0, now=106.0) is False


# ============================================================================
# 4. API body size cap (413) & MAX_PASSWORD_LEN DoS guard
# ============================================================================


def test_api_body_size_cap_and_password_length_guard(tmp_path: Path):
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
    )
    with TestClient(app) as tc:
        # Oversized API body (> 256 KiB) rejected with 413 + security headers
        big_payload = '{"email":"a@example.com","pad":"' + ("x" * (MAX_API_BODY_BYTES + 1024)) + '"}'
        r_big = tc.post(
            "/api/auth/login",
            content=big_payload,
            headers={"Content-Type": "application/json"},
        )
        assert r_big.status_code == 413
        assert r_big.json() == {"ok": False, "error": "Request body too large."}
        assert r_big.headers.get("x-content-type-options") == "nosniff"

        # Signup rejects password > MAX_PASSWORD_LEN with 400
        rt = app.state.runtime
        inv = rt.fast_call(rt.auth.create_invite, wave="wave-4a", max_uses=1)
        r_su = tc.post(
            "/api/auth/signup",
            json={
                "email": "longpw@example.com",
                "password": "A" * (MAX_PASSWORD_LEN + 1),
                "invite_code": inv["code"],
                "tos_accepted": True,
            },
        )
        assert r_su.status_code == 400
        assert "at most" in r_su.json()["error"].lower()

        # Login with password > MAX_PASSWORD_LEN returns uniform 401 cleanly
        r_li = tc.post(
            "/api/auth/login",
            json={
                "email": "longpw@example.com",
                "password": "B" * (MAX_PASSWORD_LEN + 500),
            },
        )
        assert r_li.status_code == 401
        assert r_li.json() == {"ok": False, "error": "Invalid email or password."}

        # Direct AuthStore validation also refuses > MAX_PASSWORD_LEN
        with pytest.raises(AuthError):
            rt.auth.validate_signup_inputs(
                email="x@example.com",
                password="p" * (MAX_PASSWORD_LEN + 1),
                invite_code="VALID-INVITE-CODE",
                tos_accepted=True,
            )


# ============================================================================
# 5. Share post_url SSRF block & trusted-proxy client IP forwarding
# ============================================================================


def test_share_post_url_ssrf_blocked_and_proxy_ip_respected(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SIFT_TRUSTED_PROXIES", "127.0.0.1")
    fetched_urls: list[str] = []

    def _spy_fetcher(url: str) -> str:
        fetched_urls.append(url)
        return ""

    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
        share_post_fetcher=_spy_fetcher,
    )
    with TestClient(app, client=("127.0.0.1", 50000)) as tc:
        rt = app.state.runtime
        uid, h = _signup(tc, "share-sec@example.com")
        card_id = _mint_card(rt, uid, "sh01")

        # Seed share prerequisites
        rt.engine_call(
            rt.card_layer.shares.register_account,
            uid,
            email_verified=True,
            phone_otp_verified=True,
            created_at=time.time() - 10 * 86400.0,
            completed_runs=1,
        )
        rt.fast_call(
            rt.runs.insert_run,
            run_id="run-sh-sec",
            user_id=uid,
            trial_id="trial-4a-sh01",
            candidate_id="example-pair-cointegrated",
            scope_id="horizon_5y_top1k",
            cached=False,
            status="completed",
            verdict="survivor",
            survivor_class="validated-green",
        )

        # SSRF & bad-scheme URLs MUST be blocked with 400 BEFORE post_fetcher is called
        for bad_url in (
            "http://169.254.169.254/latest/meta-data",
            "https://127.0.0.1/post",
            "https://localhost/post",
            "file:///etc/passwd",
            "https://user:pass@example.org/post",
            "https://example.org/post?email=a@b.com",
        ):
            r_bad = tc.post(
                f"/api/cards/{card_id}/share",
                headers=h,
                json={"post_url": bad_url, "device_id": "dev-ssrf"},
            )
            assert r_bad.status_code == 400, (bad_url, r_bad.text)
        assert fetched_urls == []

        # Valid public URL behind trusted proxy records forwarded client IP (not 127.0.0.1)
        r_ok = tc.post(
            f"/api/cards/{card_id}/share",
            headers={**h, "X-Forwarded-For": "198.51.100.77, 127.0.0.1"},
            json={"post_url": "https://example.org/my-post", "device_id": "dev-proxy"},
        )
        assert r_ok.status_code == 200
        assert fetched_urls == ["https://example.org/my-post"]
        grants = rt.engine_call(rt.card_layer.shares.grants_for, uid)
        assert len(grants) == 1
        assert grants[0].ip == "198.51.100.77"


# ============================================================================
# 6. Per-user RSS/webhook object caps & rate limits on PNG / RSS endpoints
# ============================================================================


def test_rss_and_webhook_object_caps_and_png_rss_rate_limits(tmp_path: Path):
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=True,
    )
    with TestClient(app) as tc:
        _, h = _signup(tc, "caps@example.com")

        # Issue 10 active RSS tokens -> 11th rejected with 400
        tokens: list[str] = []
        for _ in range(10):
            r = tc.post("/api/notifications/rss-tokens", headers=h)
            assert r.status_code == 201, r.text
            tokens.append(r.json()["rss_token"])
        r_11 = tc.post("/api/notifications/rss-tokens", headers=h)
        assert r_11.status_code == 400
        assert "limit" in r_11.json()["error"].lower()

        # Revoking one frees a slot
        assert tc.delete(f"/api/notifications/rss-tokens/{tokens[0]}", headers=h).status_code == 200
        assert tc.post("/api/notifications/rss-tokens", headers=h).status_code == 201

        # Register 10 active webhooks -> 11th rejected with 400
        for i in range(10):
            r = tc.post(
                "/api/notifications/webhooks",
                headers=h,
                json={"url": f"https://hooks.example.org/hook-{i}"},
            )
            assert r.status_code == 201, r.text
        r_wh11 = tc.post(
            "/api/notifications/webhooks",
            headers=h,
            json={"url": "https://hooks.example.org/hook-11"},
        )
        assert r_wh11.status_code == 400
        assert "limit" in r_wh11.json()["error"].lower()

        # Public PNG endpoint rate-limited at 30/min per client IP
        statuses = [tc.get("/api/public/cards/card-missing/face.png").status_code for _ in range(31)]
        assert statuses[:30] == [404] * 30
        assert statuses[30] == 429

        # RSS feed endpoint rate-limited at 60/min per client IP
        rss_statuses = [tc.get("/api/feeds/rss/rss_nonexistent").status_code for _ in range(61)]
        assert rss_statuses[:60] == [404] * 60
        assert rss_statuses[60] == 429


# ============================================================================
# 7. Nightly IP-pinned webhook dispatch (anti-DNS-rebinding) & file perms
# ============================================================================


def test_pinned_webhook_dispatch_no_second_dns_no_redirects_and_ignores_env_proxy(monkeypatch):
    received: list[dict] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            received.append({
                "path": self.path,
                "host": self.headers.get("Host"),
                "body": body,
            })
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:1/secret")
                self.end_headers()
                return
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_args):
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Poison HTTP_PROXY env var — trust_env=False must completely ignore it.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")

        # Hostname `.invalid` is guaranteed unresolvable in DNS: succeeding proves
        # `_post_webhook_pinned` connected strictly to `pinned_ip="127.0.0.1"` with
        # ZERO second DNS lookup, while preserving the original `Host` header!
        resp = _post_webhook_pinned(
            f"http://rebind-test.invalid:{port}/hook",
            pinned_ip="127.0.0.1",
            data=b'{"event":"hit"}',
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        assert resp.status_code == 204
        assert len(received) == 1
        assert received[0]["host"] == f"rebind-test.invalid:{port}"
        assert received[0]["body"] == b'{"event":"hit"}'

        # Redirects must NOT be followed
        resp_redir = _post_webhook_pinned(
            f"http://rebind-test.invalid:{port}/redirect",
            pinned_ip="127.0.0.1",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        assert resp_redir.status_code == 302
    finally:
        server.shutdown()
        server.server_close()


def test_auth_db_and_nightly_backup_restrictive_permissions(tmp_path: Path):
    data_dir = tmp_path / "data"
    backup_dir = tmp_path / "backups"
    with AuthStore(data_dir / "auth.db") as auth:
        auth.create_invite(wave="w1")
    auth_mode = stat.S_IMODE((data_dir / "auth.db").stat().st_mode)
    assert auth_mode == 0o600

    now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC).timestamp()
    res = run_nightly(
        data_dir=data_dir,
        backup_dir=backup_dir,
        card_secret=TEST_SECRET,
        now=now,
    )
    assert res["ok"] is True
    snap_dir = backup_dir / res["backup"]["backup_name"]
    assert stat.S_IMODE(snap_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((snap_dir / "auth.db").stat().st_mode) == 0o600


# ============================================================================
# 8. Production fail-closed posture & ops hardening
# ============================================================================


def test_production_secret_and_license_fail_closed(tmp_path: Path, monkeypatch):
    # Case-insensitive SIFT_ENV=Production fails closed without secret
    monkeypatch.setenv("SIFT_ENV", "Production")
    with pytest.raises(RuntimeError, match="no card HMAC secret"):
        _default_secret(data_dir=tmp_path / "d1")

    # Rejects .env.prod.example placeholder verbatim
    monkeypatch.setenv("SIFT_CARD_HMAC_SECRET", "replace-with-openssl-rand-hex-32")
    with pytest.raises(RuntimeError, match="weak or placeholder"):
        _default_secret(data_dir=tmp_path / "d2")

    # Rejects tiny secret (< 16 bytes)
    monkeypatch.setenv("SIFT_CARD_HMAC_SECRET", "short-key")
    with pytest.raises(RuntimeError, match="weak or placeholder"):
        _default_secret(data_dir=tmp_path / "d3")

    # Accepts SIFT_CARD_SECRET fallback when SIFT_CARD_HMAC_SECRET is unset
    monkeypatch.delenv("SIFT_CARD_HMAC_SECRET", raising=False)
    monkeypatch.setenv("SIFT_CARD_SECRET", "a" * 64)
    assert _default_secret(data_dir=tmp_path / "d4") == b"a" * 64

    # Production with SIFT_EODHD_BETA_LICENSE_CONFIRMED=0 refuses warehouse & synthetics
    monkeypatch.setenv("SIFT_EODHD_BETA_LICENSE_CONFIRMED", "0")
    app = create_app(
        data_dir=tmp_path / "prod_data",
        warehouse_dir=REPO_ROOT / "data" / "warehouse",
        rate_limit_enabled=False,
    )
    with TestClient(app) as tc:
        r_h = tc.get("/api/health")
        assert r_h.status_code == 200
        assert r_h.json()["warehouse_ready"] is False
        assert app.state.runtime.catalog.allow_synthetic_examples is False
        # OpenAPI / Swagger endpoints remain disabled
        assert tc.get("/docs").status_code == 404
        assert tc.get("/openapi.json").status_code == 404


def test_caddyfile_redacts_rss_tokens_and_compose_hardens_caddy():
    caddyfile = (REPO_ROOT / "Caddyfile").read_text(encoding="utf-8")
    assert "Strict-Transport-Security" in caddyfile
    assert "request>uri regexp" in caddyfile
    assert "/api/feeds/rss/" in caddyfile
    assert "[REDACTED]" in caddyfile

    compose = yaml.safe_load((REPO_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"))
    caddy = compose["services"]["caddy"]
    assert caddy["read_only"] is True
    assert "/tmp" in caddy["tmpfs"]
    assert "ALL" in caddy["cap_drop"]
    assert "NET_BIND_SERVICE" in caddy["cap_add"]
    assert "no-new-privileges:true" in caddy["security_opt"]
    assert caddy["mem_limit"] == "512m"


# ============================================================================
# 9. Static traversal & frontend zero-XSS DOM sink invariant
# ============================================================================


def test_static_traversal_blocked_and_frontend_js_has_zero_xss_sinks(tmp_path: Path):
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=TEST_SECRET,
        allow_synthetic_examples=True,
        rate_limit_enabled=False,
    )
    with TestClient(app) as tc:
        for bad_path in (
            "/api/waitlist.py",
            "/../sift/web/auth.py",
            "/%2e%2e/sift/web/auth.py",
            "/.env",
            "/api/test_waitlist.py",
        ):
            r = tc.get(bad_path)
            assert r.status_code in (400, 403, 404), (bad_path, r.status_code)

    # Verify zero dangerous XSS / token-storage sinks across all frontend JS files
    sink_re = re.compile(
        r"\b(?:innerHTML|outerHTML|insertAdjacentHTML|document\.write|localStorage|sessionStorage)\b"
        r"|\beval\s*\(|\bnew\s+Function\s*\("
    )
    js_files = sorted((REPO_ROOT / "web").glob("*.js"))
    assert js_files, "expected frontend JS files under web/"
    for js_path in js_files:
        text = js_path.read_text(encoding="utf-8")
        # Strip block/line comments before checking for live code sinks
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        stripped = re.sub(r"//.*", "", stripped)
        match = sink_re.search(stripped)
        assert match is None, f"forbidden JS sink {match.group(0)!r} in {js_path.name}"

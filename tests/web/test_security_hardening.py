"""Tests for HTTP/proxy/cookie/CSRF/security-headers hardening and enriched /api/health."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from sift import flags
from sift.web.app import _client_ip, _cookie_secure, _is_trusted_proxy, create_app
from sift.web.compliance import guard_api_payload


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("SIFT_ENV", "test")
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    monkeypatch.setenv("SIFT_DECKS_V4_2", "1")
    monkeypatch.setenv("SIFT_FAMILY_LEAD_LAG", "1")
    monkeypatch.delenv("SIFT_TRUSTED_PROXIES", raising=False)
    monkeypatch.delenv("SIFT_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("SIFT_COOKIE_SECURE", raising=False)
    flags.reset()
    yield
    flags.reset()


def _make_fake_request(
    *,
    client_host: str | None = "198.51.100.7",
    scheme: str = "http",
    headers: dict[str, str] | None = None,
) -> Request:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "GET",
        "scheme": scheme,
        "path": "/api/health",
        "query_string": b"",
        "headers": raw_headers,
        "client": (client_host, 50000) if client_host is not None else None,
        "server": ("example.test", 80),
    }
    return Request(scope)


def test_trusted_vs_untrusted_proxy_client_ip(monkeypatch):
    # Empty SIFT_TRUSTED_PROXIES: ignore X-Forwarded-For completely
    req_untrusted = _make_fake_request(
        client_host="203.0.113.9",
        headers={"X-Forwarded-For": "1.2.3.4, 5.6.7.8"},
    )
    assert _is_trusted_proxy("203.0.113.9") is False
    assert _client_ip(req_untrusted) == "203.0.113.9"

    # Non-IP client host (e.g. TestClient) fails closed
    assert _is_trusted_proxy("testclient") is False
    assert _client_ip(_make_fake_request(client_host=None)) == "unknown"

    # Trusted proxy CIDR: walk right-to-left skipping trusted hops, ignoring spoofed left IP
    monkeypatch.setenv("SIFT_TRUSTED_PROXIES", "127.0.0.1, 10.0.0.0/8, not-a-cidr")
    assert _is_trusted_proxy("127.0.0.1") is True
    assert _is_trusted_proxy("10.2.3.4") is True
    assert _is_trusted_proxy("198.51.100.20") is False

    req_spoofed = _make_fake_request(
        client_host="10.1.0.5",
        headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.42, 10.0.0.1"},
    )
    assert _client_ip(req_spoofed) == "198.51.100.42"

    # Untrusted direct peer cannot spoof X-Forwarded-For even when proxy list is populated
    req_direct_spoof = _make_fake_request(
        client_host="198.51.100.99",
        headers={"X-Forwarded-For": "1.1.1.1"},
    )
    assert _client_ip(req_direct_spoof) == "198.51.100.99"


def test_trusted_vs_untrusted_forwarded_proto_cookie_secure(monkeypatch):
    monkeypatch.setenv("SIFT_ENV", "dev")
    req_http = _make_fake_request(
        client_host="10.0.0.2",
        scheme="http",
        headers={"X-Forwarded-Proto": "https, http"},
    )
    # Untrusted proxy: X-Forwarded-Proto ignored
    assert _cookie_secure(req_http) is False

    # Trusted proxy: X-Forwarded-Proto=https respected
    monkeypatch.setenv("SIFT_TRUSTED_PROXIES", "10.0.0.0/8")
    assert _cookie_secure(req_http) is True

    # Non-https X-Forwarded-Proto stays False
    req_plain = _make_fake_request(
        client_host="10.0.0.2",
        scheme="http",
        headers={"X-Forwarded-Proto": "http"},
    )
    assert _cookie_secure(req_plain) is False

    # Production always enforces Secure
    monkeypatch.setenv("SIFT_ENV", "production")
    assert _cookie_secure(req_plain) is True


def test_csrf_origin_middleware(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SIFT_ALLOWED_ORIGINS", "https://allowed.sift.example/")
    monkeypatch.setenv("SIFT_TRUSTED_PROXIES", "127.0.0.1")
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=b"sec-csrf-secret",
        rate_limit_enabled=False,
    )
    with TestClient(app, base_url="http://app.sift.local", client=("127.0.0.1", 50000)) as tc:
        # Mismatched Origin without Bearer -> 403 + security headers
        r_bad = tc.post(
            "/api/waitlist",
            json={"email": "x@example.com", "tos_accepted": True},
            headers={"Origin": "https://evil.attacker.example"},
        )
        assert r_bad.status_code == 403
        assert r_bad.json() == {"ok": False, "error": "Cross-origin request refused."}
        assert r_bad.headers["x-content-type-options"] == "nosniff"
        assert r_bad.headers["x-frame-options"] == "DENY"

        # Origin: null -> 403
        r_null = tc.post(
            "/api/waitlist",
            json={"email": "x@example.com", "tos_accepted": True},
            headers={"Origin": "null"},
        )
        assert r_null.status_code == 403

        # Matching same-origin via trusted X-Forwarded-Proto/Host -> allowed
        r_same = tc.post(
            "/api/waitlist",
            json={"email": "same@example.com", "tos_accepted": True},
            headers={
                "Origin": "https://edge.sift.example",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-Host": "edge.sift.example",
            },
        )
        assert r_same.status_code == 200
        assert r_same.json()["ok"] is True

        # Explicitly allowed origin -> allowed (case/trailing-slash normalized)
        r_allow = tc.post(
            "/api/waitlist",
            json={"email": "allow@example.com", "tos_accepted": True},
            headers={"Origin": "HTTPS://ALLOWED.SIFT.EXAMPLE/"},
        )
        assert r_allow.status_code == 200

        # Mismatched Origin WITH Authorization: Bearer ... -> passes CSRF middleware
        r_bearer = tc.post(
            "/api/auth/delete-account",
            json={"confirm": True},
            headers={
                "Origin": "https://evil.attacker.example",
                "Authorization": "Bearer some-token-value",
            },
        )
        assert r_bearer.status_code == 401  # reached auth handler, not CSRF 403

        # Missing Origin -> allowed (CLI / curl / TestClient)
        r_no_origin = tc.post(
            "/api/waitlist",
            json={"email": "cli@example.com", "tos_accepted": True},
        )
        assert r_no_origin.status_code == 200


def test_security_headers_csp_hsts_and_untrusted_xfp(tmp_path: Path, monkeypatch):
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=b"sec-hdr-secret",
        rate_limit_enabled=False,
    )
    with TestClient(app, base_url="http://app.sift.local", client=("198.51.100.5", 50000)) as tc:
        # Untrusted peer sending X-Forwarded-Proto: https must NOT trigger HSTS
        r_html = tc.get("/", headers={"X-Forwarded-Proto": "https"})
        assert r_html.status_code == 200
        assert r_html.headers["x-content-type-options"] == "nosniff"
        assert r_html.headers["x-frame-options"] == "DENY"
        assert r_html.headers["referrer-policy"] == "no-referrer"
        assert r_html.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"
        assert "strict-transport-security" not in r_html.headers
        csp = r_html.headers["content-security-policy"]
        assert "default-src 'self'" in csp
        assert "script-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp

        # JSON response gets base security headers but not HTML CSP
        r_json = tc.get("/api/health")
        assert r_json.status_code == 200
        assert r_json.headers["x-content-type-options"] == "nosniff"
        assert "content-security-policy" not in r_json.headers

    # Trusted proxy with X-Forwarded-Proto: https triggers HSTS
    monkeypatch.setenv("SIFT_TRUSTED_PROXIES", "127.0.0.1")
    with TestClient(app, base_url="http://app.sift.local", client=("127.0.0.1", 50000)) as tc:
        r_sec = tc.get("/api/health", headers={"X-Forwarded-Proto": "https"})
        assert r_sec.headers["strict-transport-security"] == "max-age=31536000; includeSubDomains"


def test_enriched_health_endpoint_compliance_guarded(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    monkeypatch.setenv("SIFT_DECKS_V4_2", "0")
    monkeypatch.setenv("SIFT_FAMILY_LEAD_LAG", "1")
    flags.reset()

    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=b"sec-health-secret",
        rate_limit_enabled=False,
    )
    app.state.runtime.catalog._wh_vintage = "a1b2c3d4e5f67890" * 4

    with TestClient(app) as tc:
        r = tc.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        guard_api_payload(body)
        assert body == {
            "ok": True,
            "service": "sift-beta",
            "signals_only": True,
            "warehouse_ready": False,
            "vintage_prefix": "a1b2c3d4e5f6",
            "cards_v4_1": True,
            "decks_v4_2": False,
            "family_lead_lag": True,
        }

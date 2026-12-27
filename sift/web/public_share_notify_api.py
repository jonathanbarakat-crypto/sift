"""Track 1B routes: PNG card faces, public discovery, registry stats,
share-for-capacity, and rich signal notifications / RSS / SSRF-safe webhooks.

Designed to be mounted onto the FastAPI app via
:func:`build_public_share_notify_router`.

Hard rules enforced fail-closed:
- Zero raw market prices or tickers in public/owner PNG faces, JSON responses,
  or RSS feeds (`guard_api_payload` + `render_face_png` + `CardFaceRenderer`).
- Zero email PII or webhook signing secrets in any HTTP response.
- Share-for-capacity NEVER auto-forges email/phone/identity verification; it
  preserves existing flags in `account_state` and calls `ShareService` directly
  (fail-closed when `post_fetcher` is not wired).
- Webhook URLs are validated strictly against SSRF (scheme, embedded
  credentials, control chars, localhost/internal suffixes, raw IPv4/IPv6
  including IPv4-mapped IPv6 and non-canonical IPv4 forms, email-shaped paths).
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import os
import socket
import xml.etree.ElementTree as ET
from collections.abc import Callable
from email.utils import formatdate
from typing import Any
from urllib.parse import unquote, urlparse, urlunparse

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from sift.cards import CardError
from sift.cards.face import FaceError
from sift.cards.notify import NotifyError
from sift.cards.render import render_face_png
from sift.cards.service import LayerError
from sift.cards.share import ATTRIBUTION_TAG, MAX_SHARE_SLOTS, ShareError
from sift.web.compliance import (
    _ENUM_FIELD_ALLOWLISTS,
    EMAIL_RE,
    ComplianceError,
    guard_api_payload,
)

_ALLOWED_FAMILIES = frozenset({"pairs", "lead_lag"})
_ALLOWED_SCOPES = _ENUM_FIELD_ALLOWLISTS["scope_id"]
_INTERNAL_SUFFIXES = (".localhost", ".local", ".internal")
_MAX_URL_LEN = 2048
_MAX_SECRET_LEN = 256
_MAX_RSS_ITEMS = 50
_MAX_ACTIVE_RSS_TOKENS = 10
_MAX_ACTIVE_WEBHOOKS = 10
_ALLOWED_CHANNELS = frozenset({"email", "rss", "api"})


def _check_ip_allowed(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    targets: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        targets.append(mapped)
    for addr in targets:
        if (
            addr.is_loopback
            or addr.is_private
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        ):
            raise ValueError("webhook host address is not allowed")


def validate_webhook_url(url: str, *, allow_http: bool = False) -> str:
    """Validate and normalize a webhook target against SSRF and PII leaks.

    Requires ``https`` unless ``allow_http=True``. Rejects embedded
    credentials, control characters/whitespace, missing host, local/internal
    hostnames, raw IPv4/IPv6 literals (including IPv4-mapped IPv6 and
    non-canonical IPv4 encodings) in non-public ranges, and email-shaped
    strings in path/query/fragment.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("webhook url is required")
    if len(url) > _MAX_URL_LEN:
        raise ValueError("webhook url is too long")
    if any(ord(ch) <= 0x1F or ord(ch) == 0x7F or ch.isspace() for ch in url):
        raise ValueError("webhook url contains invalid whitespace or control characters")

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if scheme not in allowed_schemes:
        raise ValueError("webhook url must use https" if not allow_http else "webhook url must use http or https")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("webhook url must not include embedded credentials")

    raw_host = parsed.hostname
    if not raw_host:
        raise ValueError("webhook url must include a host")
    if "%" in raw_host:
        raise ValueError("webhook url host is not allowed")
    host = raw_host.strip().lower().rstrip(".")
    if not host:
        raise ValueError("webhook url must include a host")

    if host == "localhost" or host.endswith(_INTERNAL_SUFFIXES):
        raise ValueError("webhook host is not allowed")

    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        _check_ip_allowed(ip_obj)
    else:
        # Catch non-canonical IPv4 encodings (e.g. 127.1, 0x7f000001, 2130706433).
        try:
            packed = socket.inet_aton(host)
        except OSError:
            packed = None
        if packed is not None:
            _check_ip_allowed(ipaddress.IPv4Address(packed))

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("webhook url port is invalid") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("webhook url port is invalid")

    for part in (parsed.path, parsed.query, parsed.fragment):
        if not part:
            continue
        if EMAIL_RE.search(part) or EMAIL_RE.search(unquote(part)):
            raise ValueError("webhook url must not contain email-shaped text")

    if isinstance(ip_obj, ipaddress.IPv6Address):
        host_netloc = f"[{host}]"
    else:
        host_netloc = host
    netloc = f"{host_netloc}:{port}" if port is not None else host_netloc
    path = parsed.path if parsed.path else ("/" if parsed.query else "")
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, parsed.fragment))


def _card_diagram(runtime, card) -> dict[str, Any]:
    """Deterministic anonymized diagram wave (matches app.py; zero raw prices)."""
    seed_val = int(
        hashlib.sha256(card.card_id.encode("utf-8")).hexdigest()[:8], 16
    )
    phase = (seed_val % 360) * math.pi / 180.0
    series = [
        round(
            2.15 * math.sin(phase + k * 0.24) * math.exp(-0.004 * k)
            + 0.45 * math.cos(phase * 0.5 + k * 0.61),
            4,
        )
        for k in range(64)
    ]
    if card.family == "lead_lag":
        s0 = runtime.ledger.stage(card.trial_id, "s0")
        lag_v = (
            int(round(float(s0["statistic"])))
            if s0 is not None and s0["statistic"] is not None
            else 1
        )
        return {
            "family": "lead_lag",
            "leader": series,
            "lag": max(1, min(lag_v, 10)),
        }
    return {"family": card.family, "series": series, "entry_z": 2.0}


def _allow_http_webhooks() -> bool:
    return os.environ.get("SIFT_ENV") in ("test", "development")


def _share_error_response(exc: ShareError, json_responder: Callable) -> JSONResponse:
    msg = str(exc)
    low = msg.lower()
    if "flag_off" in low:
        return json_responder(
            {"ok": False, "error": "Share feature is unavailable."},
            status_code=503,
        )
    if "belongs to" in low or "non-transferable" in low:
        return json_responder(
            {
                "ok": False,
                "error": "Card does not belong to this account (non-transferable).",
            },
            status_code=403,
        )
    if "share_disabled" in low:
        clean = "Share feature is disabled for this account."
    elif "email+phone" in low or "verified email" in low:
        clean = "Verified email and phone verification are required before the first grant."
    elif "minimum account age" in low:
        clean = "Minimum account age is required before the first grant."
    elif "completed mining run" in low:
        clean = "At least 1 completed mining run is required before the first grant."
    elif "kyc-lite" in low or "kyc_lite" in low:
        clean = "Identity verification is required for share slots beyond +3."
    elif "already granted" in low:
        clean = "This card already granted a share slot for this account."
    elif "cap reached" in low:
        clean = f"Share slot cap reached (+{MAX_SHARE_SLOTS} maximum)."
    else:
        clean = "Share request refused."
    return json_responder({"ok": False, "error": clean}, status_code=400)


def _notify_error_response(
    exc: NotifyError,
    json_responder: Callable,
    *,
    not_found_marker: str | None = None,
) -> JSONResponse:
    low = str(exc).lower()
    if "flag_off" in low:
        return json_responder(
            {"ok": False, "error": "Notification settings are unavailable."},
            status_code=503,
        )
    if "another owner" in low or "belongs to" in low:
        return json_responder(
            {"ok": False, "error": "Resource does not belong to this account."},
            status_code=403,
        )
    if not_found_marker and not_found_marker in low:
        return json_responder({"ok": False, "error": "Not found."}, status_code=404)
    if "unknown channel" in low:
        return json_responder(
            {"ok": False, "error": "Channel must be email, rss, or api."},
            status_code=400,
        )
    if "quiet_start" in low or "quiet_end" in low:
        return json_responder(
            {"ok": False, "error": "Quiet hours must be seconds of day in [0, 86400)."},
            status_code=400,
        )
    return json_responder(
        {"ok": False, "error": "Notification request refused."},
        status_code=400,
    )


def _card_error_response(exc: CardError, json_responder: Callable) -> JSONResponse:
    msg = str(exc)
    if "belongs to" in msg or "non-transferable" in msg:
        return json_responder(
            {
                "ok": False,
                "error": "Card does not belong to this account (non-transferable).",
            },
            status_code=403,
        )
    return json_responder({"ok": False, "error": "Card not found."}, status_code=404)


def _build_rss_xml(items: list[dict[str, Any]]) -> bytes:
    rss = ET.Element("rss", attrib={"version": "2.0"})
    channel = ET.SubElement(rss, "channel")
    ET.SubElement(channel, "title").text = "SIFT Signal Events"
    ET.SubElement(channel, "link").text = "/"
    ET.SubElement(channel, "description").text = (
        "Survival facts only. Signal delivery only; SIFT does not trade."
    )
    for row in items:
        payload = row["payload"]
        ev_name = str(payload.get("event") or row["event_kind"])
        tier = str(payload.get("tier") or "")
        title_text = f"Signal event: {ev_name}" + (f" ({tier})" if tier else "")
        desc_text = str(payload.get("copy") or payload.get("gloss") or "")
        item = ET.SubElement(channel, "item")
        ET.SubElement(item, "title").text = title_text
        ET.SubElement(item, "description").text = desc_text
        guid = ET.SubElement(item, "guid", attrib={"isPermaLink": "false"})
        guid.text = f"sift-notif-{int(row['notif_id'])}"
        ET.SubElement(item, "pubDate").text = formatdate(
            float(row["created_at"]), usegmt=True
        )
    return ET.tostring(rss, encoding="utf-8", xml_declaration=True)


def build_public_share_notify_router(
    runtime: Any,
    *,
    require_user: Callable,
    json_responder: Callable,
    require_json_ct: Callable,
    client_ip_fn: Callable[[Request], str] | None = None,
) -> APIRouter:
    """Build the FastAPI router for Track 1B endpoints."""
    router = APIRouter()

    def _get_client_ip(request: Request) -> str:
        if client_ip_fn is not None:
            return str(client_ip_fn(request))
        return (
            str(request.client.host)
            if request.client and request.client.host
            else "unknown"
        )

    # =========================================================================
    # PNG Card Faces (Owner & Public) + Public Card Face JSON
    # =========================================================================

    @router.get("/api/cards/{card_id}/face.png")
    async def api_owner_card_face_png(
        card_id: str, request: Request, scale: int = 2
    ) -> Response:
        user = await require_user(request)
        if not runtime.limiter.check("face_png_owner", user.user_id, limit=30, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Too many requests. Please try later."},
                status_code=429,
            )
        if scale not in (1, 2):
            return json_responder(
                {"ok": False, "error": "scale must be 1 or 2."},
                status_code=400,
            )

        def _render() -> bytes:
            runtime.card_layer.require_layer(user.user_id)
            card = runtime.card_layer.cards.assert_owned(card_id, user.user_id)
            face = runtime.card_layer.face.render(
                card_id,
                viewer_handle=user.user_id,
                with_image=False,
                current_abs_z=runtime.mining.current_abs_z(card_id),
            )
            diagram = _card_diagram(runtime, card)
            png_2x, png_1x = render_face_png(face, diagram)
            return png_2x if scale == 2 else png_1x

        try:
            png = await runtime.aengine(_render)
        except (LayerError, FaceError):
            return json_responder(
                {"ok": False, "error": "Card face rendering is unavailable."},
                status_code=503,
            )
        except CardError as exc:
            return _card_error_response(exc, json_responder)

        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/api/public/cards/{card_id}/face")
    async def api_public_card_face(card_id: str) -> JSONResponse:
        def _render() -> dict[str, Any]:
            runtime.card_layer.require_layer("public")
            return runtime.card_layer.face.render(
                card_id,
                viewer_handle="public",
                with_image=False,
                current_abs_z=runtime.mining.current_abs_z(card_id),
            )

        try:
            face = await runtime.aengine(_render)
        except (LayerError, FaceError):
            return json_responder(
                {"ok": False, "error": "Card face rendering is unavailable."},
                status_code=503,
            )
        except CardError:
            return json_responder(
                {"ok": False, "error": "Card not found."},
                status_code=404,
            )

        return json_responder({
            "ok": True,
            "face": face,
            "png_url": f"/api/public/cards/{card_id}/face.png",
            "share_url": f"/cards/{card_id}/face",
        })

    @router.get("/api/public/cards/{card_id}/face.png")
    async def api_public_card_face_png(
        card_id: str, request: Request, scale: int = 2
    ) -> Response:
        if not runtime.limiter.check(
            "face_png_public", _get_client_ip(request), limit=30, window_s=60.0
        ):
            return json_responder(
                {"ok": False, "error": "Too many requests. Please try later."},
                status_code=429,
            )
        if scale not in (1, 2):
            return json_responder(
                {"ok": False, "error": "scale must be 1 or 2."},
                status_code=400,
            )

        def _render() -> bytes:
            runtime.card_layer.require_layer("public")
            card = runtime.card_layer.cards.get_card(card_id)
            face = runtime.card_layer.face.render(
                card_id,
                viewer_handle="public",
                with_image=False,
                current_abs_z=runtime.mining.current_abs_z(card_id),
            )
            diagram = _card_diagram(runtime, card)
            png_2x, png_1x = render_face_png(face, diagram)
            return png_2x if scale == 2 else png_1x

        try:
            png = await runtime.aengine(_render)
        except (LayerError, FaceError):
            return json_responder(
                {"ok": False, "error": "Card face rendering is unavailable."},
                status_code=503,
            )
        except CardError:
            return json_responder(
                {"ok": False, "error": "Card not found."},
                status_code=404,
            )

        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=300"},
        )

    # =========================================================================
    # Public Trial Registry Aggregate Stats (NO auth)
    # =========================================================================

    @router.get("/api/registry/stats")
    async def api_registry_stats() -> JSONResponse:
        def _query() -> dict[str, Any]:
            t_con = runtime.ledger.con
            c_con = runtime.card_layer.cards.con
            d_con = runtime.card_layer.decks.con

            tot = t_con.execute(
                "SELECT COUNT(*) AS total,"
                " SUM(CASE WHEN verdict='killed' THEN 1 ELSE 0 END) AS killed,"
                " SUM(CASE WHEN verdict='survivor' THEN 1 ELSE 0 END) AS survivors"
                " FROM trial"
            ).fetchone()
            total_trials = int(tot["total"] or 0)
            total_killed = int(tot["killed"] or 0)
            total_survivors = int(tot["survivors"] or 0)
            overall_kill_rate = (
                round(total_killed / total_trials, 4) if total_trials > 0 else None
            )

            strata_rows = t_con.execute(
                "SELECT family, scope_id,"
                " COUNT(*) AS trials,"
                " SUM(CASE WHEN verdict='killed' THEN 1 ELSE 0 END) AS killed,"
                " SUM(CASE WHEN verdict='survivor' THEN 1 ELSE 0 END) AS survivors,"
                " SUM(CASE WHEN survivor_class='validated-green' THEN 1 ELSE 0 END) AS validated_green,"
                " SUM(CASE WHEN survivor_class LIKE 'on-watch-amber%' THEN 1 ELSE 0 END) AS on_watch_amber"
                " FROM trial"
                " GROUP BY family, scope_id"
                " ORDER BY family ASC, scope_id ASC"
            ).fetchall()
            by_stratum: list[dict[str, Any]] = []
            for r in strata_rows:
                fam = str(r["family"])
                scope = str(r["scope_id"])
                if fam not in _ALLOWED_FAMILIES or scope not in _ALLOWED_SCOPES:
                    continue
                n = int(r["trials"] or 0)
                k = int(r["killed"] or 0)
                by_stratum.append({
                    "family": fam,
                    "scope_id": scope,
                    "trials": n,
                    "killed": k,
                    "survivors": int(r["survivors"] or 0),
                    "kill_rate": round(k / n, 4) if n > 0 else None,
                    "validated_green": int(r["validated_green"] or 0),
                    "on_watch_amber": int(r["on_watch_amber"] or 0),
                })

            cards_row = c_con.execute(
                "SELECT COUNT(*) AS total,"
                " SUM(CASE WHEN kind='regular' THEN 1 ELSE 0 END) AS regular,"
                " SUM(CASE WHEN kind='ghost' THEN 1 ELSE 0 END) AS ghost"
                " FROM card"
            ).fetchone()
            total_cards = int(cards_row["total"] or 0)
            regular_cards = int(cards_row["regular"] or 0)
            ghost_cards = int(cards_row["ghost"] or 0)

            deck_row = d_con.execute("SELECT COUNT(*) AS total FROM deck").fetchone()
            total_decks = int(deck_row["total"] or 0)

            return {
                "ok": True,
                "total_trials": total_trials,
                "total_killed": total_killed,
                "total_survivors": total_survivors,
                "overall_kill_rate": overall_kill_rate,
                "by_stratum": by_stratum,
                "total_cards_minted": total_cards,
                "regular_cards": regular_cards,
                "ghost_cards": ghost_cards,
                "total_decks_evaluated": total_decks,
                # Note: compliance.py forbids the substring "return" inside non-legal prose.
                "note": (
                    "Aggregate survival counts from the append-only trial registry. "
                    "Zero tickers, zero directional calls, zero user identifiers."
                ),
            }

        return json_responder(await runtime.aengine(_query))

    # =========================================================================
    # Share-for-Capacity (Authenticated Owner)
    # =========================================================================

    @router.get("/api/share/status")
    async def api_share_status(request: Request) -> JSONResponse:
        user = await require_user(request)

        def _load() -> dict[str, Any]:
            shares = runtime.card_layer.shares
            slots = int(shares.share_slots(user.user_id))
            granted_rows = shares.con.execute(
                "SELECT card_id FROM share_unique WHERE owner=? ORDER BY granted_at ASC",
                (user.user_id,),
            ).fetchall()
            granted_card_ids = [str(r["card_id"]) for r in granted_rows]
            records = shares.grants_for(user.user_id)
            recent_attempts = [
                {
                    "seq": int(rec.seq),
                    "card_id": rec.card_id,
                    "outcome": rec.outcome,
                    "verified": bool(rec.verified),
                    "at": float(rec.at),
                }
                for rec in reversed(records[-20:])
            ]
            return {
                "ok": True,
                "share_slots": slots,
                "max_share_slots": MAX_SHARE_SLOTS,
                "attribution_tag": ATTRIBUTION_TAG,
                "granted_card_ids": granted_card_ids,
                "recent_attempts": recent_attempts,
            }

        return json_responder(await runtime.aengine(_load))

    @router.post("/api/cards/{card_id}/share")
    async def api_share_card(card_id: str, request: Request) -> JSONResponse:
        require_json_ct(request)
        user = await require_user(request)
        if not runtime.limiter.check("share", user.user_id, limit=10, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Share rate limit reached. Please wait a moment."},
                status_code=429,
            )

        try:
            body = await request.json()
        except ValueError:
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)

        post_url_raw = body.get("post_url")
        if not isinstance(post_url_raw, str) or not post_url_raw.strip():
            return json_responder(
                {"ok": False, "error": "post_url is required."},
                status_code=400,
            )
        try:
            post_url = validate_webhook_url(
                post_url_raw.strip(), allow_http=_allow_http_webhooks()
            )
        except ValueError:
            return json_responder(
                {"ok": False, "error": "post_url must be a valid public address."},
                status_code=400,
            )

        device_raw = body.get("device_id")
        if device_raw is None:
            device_id: str | None = None
        elif isinstance(device_raw, str) and len(device_raw.strip()) <= 128:
            device_id = device_raw.strip() or None
        else:
            return json_responder(
                {"ok": False, "error": "device_id is invalid."},
                status_code=400,
            )

        ip_str = _get_client_ip(request)
        client_ip = None if ip_str == "unknown" else ip_str

        def _count_completed_runs() -> int:
            row = runtime.runs.con.execute(
                "SELECT COUNT(*) AS c FROM beta_run WHERE user_id=? AND status='completed'",
                (user.user_id,),
            ).fetchone()
            return int(row["c"]) if row is not None else 0

        completed_runs = await runtime.afast(_count_completed_runs)

        def _request_share() -> dict[str, Any]:
            shares = runtime.card_layer.shares
            existing = shares.con.execute(
                "SELECT email_verified, phone_otp_verified, kyc_lite, created_at"
                " FROM account_state WHERE handle=?",
                (user.user_id,),
            ).fetchone()
            if existing is not None:
                # Preserve existing verification flags; NEVER auto-forge them.
                email_verified = bool(existing["email_verified"])
                phone_otp_verified = bool(existing["phone_otp_verified"])
                kyc_lite = bool(existing["kyc_lite"])
                created_at = min(float(existing["created_at"]), float(user.created_at))
            else:
                email_verified = False
                phone_otp_verified = False
                kyc_lite = False
                created_at = float(user.created_at)

            shares.register_account(
                user.user_id,
                email_verified=email_verified,
                phone_otp_verified=phone_otp_verified,
                kyc_lite=kyc_lite,
                created_at=created_at,
                completed_runs=completed_runs,
            )
            return shares.request_share(
                user.user_id,
                card_id,
                post_url=post_url,
                device_id=device_id,
                ip=client_ip,
            )

        try:
            result = await runtime.aengine(_request_share)
        except ShareError as exc:
            return _share_error_response(exc, json_responder)
        except CardError as exc:
            return _card_error_response(exc, json_responder)

        granted = bool(result.get("granted"))
        slots = int(result.get("slots", 0))
        if granted:
            await runtime.afast(
                runtime.telemetry.record,
                "share_grant",
                {"card_id": card_id, "slots": slots},
                user_id=user.user_id,
            )

        payload: dict[str, Any] = {
            "ok": True,
            "granted": granted,
            "slots": slots,
            "share_url": f"/cards/{card_id}/face",
            "attribution_tag": ATTRIBUTION_TAG,
        }
        if result.get("reason") is not None:
            payload["reason"] = str(result["reason"])
        return json_responder(payload)

    # =========================================================================
    # Rich Signal Notifications, RSS Token Feed & SSRF-Safe HMAC Webhooks
    # =========================================================================

    @router.get("/api/notifications/settings")
    async def api_notification_settings(request: Request) -> JSONResponse:
        user = await require_user(request)

        def _load() -> dict[str, Any]:
            cards = runtime.card_layer.cards.cards_for_owner(user.user_id)
            card_prefs = []
            for c in cards:
                npref = runtime.card_layer.notify.get_pref(c.card_id, user.user_id)
                cpref = runtime.card_layer.events.get_channel(c.card_id, user.user_id)
                card_prefs.append({
                    "card_id": c.card_id,
                    "enabled": bool(npref.enabled),
                    "delivery_mode": npref.mode,
                    "channel": cpref.channel,
                    "quiet_start": cpref.quiet_start,
                    "quiet_end": cpref.quiet_end,
                })
            tokens = [
                {
                    "rss_token": t.token,
                    "feed_url": f"/api/feeds/rss/{t.token}",
                    "created_at": float(t.created_at),
                    "revoked": bool(t.revoked),
                }
                for t in runtime.card_layer.events.rss_tokens_for_owner(user.user_id)
            ]
            webhooks = [
                {
                    "hook_id": int(w.hook_id),
                    "webhook_url": w.url,
                    "active": bool(w.active),
                    "created_at": float(w.created_at),
                }
                for w in runtime.card_layer.events.active_webhooks(user.user_id)
            ]
            return {
                "ok": True,
                "cards": card_prefs,
                "rss_tokens": tokens,
                "webhooks": webhooks,
            }

        return json_responder(await runtime.aengine(_load))

    @router.put("/api/notifications/cards/{card_id}/channel")
    async def api_set_card_channel(card_id: str, request: Request) -> JSONResponse:
        require_json_ct(request)
        user = await require_user(request)
        try:
            body = await request.json()
        except ValueError:
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)

        channel = body.get("channel")
        if not isinstance(channel, str) or channel not in _ALLOWED_CHANNELS:
            return json_responder(
                {"ok": False, "error": "Channel must be email, rss, or api."},
                status_code=400,
            )

        quiet_start = body.get("quiet_start")
        quiet_end = body.get("quiet_end")
        if quiet_start is not None and (isinstance(quiet_start, bool) or not isinstance(quiet_start, int)):
            return json_responder(
                {"ok": False, "error": "quiet_start must be an integer or null."},
                status_code=400,
            )
        if quiet_end is not None and (isinstance(quiet_end, bool) or not isinstance(quiet_end, int)):
            return json_responder(
                {"ok": False, "error": "quiet_end must be an integer or null."},
                status_code=400,
            )

        def _set():
            return runtime.card_layer.events.set_channel(
                card_id,
                user.user_id,
                channel,
                quiet_start=quiet_start,
                quiet_end=quiet_end,
            )

        try:
            pref = await runtime.aengine(_set)
        except NotifyError as exc:
            return _notify_error_response(exc, json_responder)
        except CardError as exc:
            return _card_error_response(exc, json_responder)

        return json_responder({
            "ok": True,
            "pref": {
                "card_id": pref.card_id,
                "channel": pref.channel,
                "quiet_start": pref.quiet_start,
                "quiet_end": pref.quiet_end,
                "updated_at": float(pref.updated_at),
            },
        })

    @router.post("/api/notifications/rss-tokens")
    async def api_issue_rss_token(request: Request) -> JSONResponse:
        user = await require_user(request)
        if not runtime.limiter.check("rss_issue", user.user_id, limit=20, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Too many requests. Please try later."},
                status_code=429,
            )

        def _issue():
            active = [
                t
                for t in runtime.card_layer.events.rss_tokens_for_owner(user.user_id)
                if not t.revoked
            ]
            if len(active) >= _MAX_ACTIVE_RSS_TOKENS:
                return None
            return runtime.card_layer.events.issue_rss_token(user.user_id)

        try:
            tok = await runtime.aengine(_issue)
        except NotifyError as exc:
            return _notify_error_response(exc, json_responder)
        if tok is None:
            return json_responder(
                {
                    "ok": False,
                    "error": f"Active RSS token limit reached ({_MAX_ACTIVE_RSS_TOKENS} maximum).",
                },
                status_code=400,
            )

        return json_responder(
            {
                "ok": True,
                "rss_token": tok.token,
                "feed_url": f"/api/feeds/rss/{tok.token}",
                "created_at": float(tok.created_at),
            },
            status_code=201,
        )

    @router.delete("/api/notifications/rss-tokens/{token}")
    async def api_revoke_rss_token(token: str, request: Request) -> JSONResponse:
        user = await require_user(request)

        def _revoke():
            return runtime.card_layer.events.revoke_rss_token(token, user.user_id)

        try:
            tok = await runtime.aengine(_revoke)
        except NotifyError as exc:
            return _notify_error_response(
                exc, json_responder, not_found_marker="unknown rss token"
            )

        return json_responder({
            "ok": True,
            "rss_token": tok.token,
            "revoked": bool(tok.revoked),
        })

    @router.get("/api/feeds/rss/{token}")
    async def api_rss_feed(token: str, request: Request) -> Response:
        if not runtime.limiter.check(
            "rss_feed", _get_client_ip(request), limit=60, window_s=60.0
        ):
            return json_responder(
                {"ok": False, "error": "Too many requests. Please try later."},
                status_code=429,
            )
        def _fetch() -> tuple[str | None, list[dict[str, Any]]]:
            owner = runtime.card_layer.events.owner_for_rss_token(token)
            if owner is None:
                return None, []
            rows = runtime.card_layer.notify.con.execute(
                "SELECT notif_id, card_id, event_kind, mode, payload_json, state, created_at"
                " FROM notify_log"
                " WHERE owner=?"
                " ORDER BY notif_id DESC"
                " LIMIT ?",
                (owner, _MAX_RSS_ITEMS),
            ).fetchall()
            import json as _json

            items: list[dict[str, Any]] = []
            for r in rows:
                try:
                    parsed_payload = _json.loads(r["payload_json"])
                except (TypeError, ValueError):
                    parsed_payload = {"_raw": str(r["payload_json"])}
                items.append({
                    "notif_id": int(r["notif_id"]),
                    "card_id": str(r["card_id"]),
                    "event_kind": str(r["event_kind"]),
                    "created_at": float(r["created_at"]),
                    "payload": parsed_payload,
                })
            return owner, items

        owner, items = await runtime.aengine(_fetch)
        if owner is None:
            return json_responder({"ok": False, "error": "Feed not found."}, status_code=404)

        extra_syms = runtime.catalog.forbidden_symbols
        try:
            for item in items:
                guard_api_payload(item["payload"], extra_symbols=extra_syms)
        except ComplianceError:
            return JSONResponse(
                content={"ok": False, "error": ComplianceError.public_message},
                status_code=500,
                headers={"Cache-Control": "no-store, private"},
            )

        xml_bytes = _build_rss_xml(items)
        return Response(
            content=xml_bytes,
            media_type="application/rss+xml; charset=utf-8",
            headers={"Cache-Control": "no-store, private"},
        )

    @router.post("/api/notifications/webhooks")
    async def api_register_webhook(request: Request) -> JSONResponse:
        require_json_ct(request)
        user = await require_user(request)
        if not runtime.limiter.check("webhook_reg", user.user_id, limit=20, window_s=60.0):
            return json_responder(
                {"ok": False, "error": "Too many requests. Please try later."},
                status_code=429,
            )
        try:
            body = await request.json()
        except ValueError:
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict):
            return json_responder({"ok": False, "error": "Invalid JSON body."}, status_code=400)

        raw_url = body.get("url")
        try:
            safe_url = validate_webhook_url(raw_url, allow_http=_allow_http_webhooks())
        except ValueError as exc:
            return json_responder({"ok": False, "error": str(exc)}, status_code=400)

        raw_secret = body.get("secret")
        if raw_secret is None:
            secret: str | None = None
        elif isinstance(raw_secret, str) and 1 <= len(raw_secret) <= _MAX_SECRET_LEN:
            secret = raw_secret
        else:
            return json_responder(
                {"ok": False, "error": "Webhook signing key is invalid."},
                status_code=400,
            )

        def _register():
            if len(runtime.card_layer.events.active_webhooks(user.user_id)) >= _MAX_ACTIVE_WEBHOOKS:
                return None
            return runtime.card_layer.events.register_webhook(
                user.user_id, safe_url, secret=secret
            )

        try:
            hook = await runtime.aengine(_register)
        except NotifyError as exc:
            return _notify_error_response(exc, json_responder)
        if hook is None:
            return json_responder(
                {
                    "ok": False,
                    "error": f"Active webhook limit reached ({_MAX_ACTIVE_WEBHOOKS} maximum).",
                },
                status_code=400,
            )

        return json_responder(
            {
                "ok": True,
                "webhook": {
                    "hook_id": int(hook.hook_id),
                    "webhook_url": hook.url,
                    "active": bool(hook.active),
                    "created_at": float(hook.created_at),
                },
            },
            status_code=201,
        )

    @router.delete("/api/notifications/webhooks/{hook_id}")
    async def api_revoke_webhook(hook_id: int, request: Request) -> JSONResponse:
        user = await require_user(request)

        def _revoke():
            return runtime.card_layer.events.revoke_webhook(hook_id, user.user_id)

        try:
            hook = await runtime.aengine(_revoke)
        except NotifyError as exc:
            return _notify_error_response(
                exc, json_responder, not_found_marker="unknown webhook"
            )

        return json_responder({
            "ok": True,
            "webhook": {
                "hook_id": int(hook.hook_id),
                "webhook_url": hook.url,
                "active": bool(hook.active),
                "created_at": float(hook.created_at),
            },
        })

    return router


__all__ = ["build_public_share_notify_router", "validate_webhook_url"]

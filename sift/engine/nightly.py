"""Nightly operational maintenance engine for SIFT (single-process, lock-safe).

Runs five deterministic, fail-closed steps under a non-blocking ``fcntl.flock``:
  A. SQLite online backup (``Connection.backup``) with ``PRAGMA integrity_check``,
     ``sha256sums.json``, and timestamped directory retention pruning.
  B. Optional read-only warehouse validation (``validate_warehouse`` with
     ``skip_vintage_rehash=True, check_calendar_breadth=True``).
  C. Card registry decay/upgrade pass (``RegistryDecayJob.run_pass``).
  D. Notification outbox drain (``deliver_due_channels``) with optional
     SSRF- and DNS-rebinding-safe HMAC webhook dispatch (``allow_redirects=False``).
  E. Gate-1 telemetry snapshot (reads ``telemetry.db`` only — NEVER opens
     ``auth.db``), validated through ``guard_api_payload`` and written
     atomically to ``<data_dir>/nightly_summary.json``.

Usage:
    python -m sift.engine.nightly --data-dir data --json
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from sift import flags
from sift.cards import _default_secret as _default_card_secret
from sift.cards.decay import DecayError, RegistryDecayJob
from sift.cards.events import WEBHOOK_SIG_HEADER
from sift.cards.notify import STATE_QUEUED, NotifyError
from sift.cards.service import CardLayer
from sift.registry import Ledger
from sift.web.compliance import ComplianceError, guard_api_payload
from sift.web.public_share_notify_api import _check_ip_allowed, validate_webhook_url
from sift.web.telemetry import TelemetryStore, gate1_report

ROOT = Path(__file__).resolve().parent.parent.parent
_BACKUP_TS_RE = re.compile(r"^\d{8}T\d{6}Z$")
_CORE_DBS = ("auth.db", "telemetry.db", "app.db", "ledger.db")
_WEBHOOK_TIMEOUT_S = 5.0


def _enable_wal(con: sqlite3.Connection) -> None:
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA busy_timeout = 10000")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _nightly_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                yield False
                return
            raise
        yield True
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _discover_sqlite_dbs(data_dir: Path) -> list[Path]:
    dbs: list[Path] = []
    for name in _CORE_DBS:
        p = data_dir / name
        if p.is_file():
            dbs.append(p)
    cards_dir = data_dir / "cards"
    if cards_dir.is_dir():
        for p in sorted(cards_dir.glob("*.db")):
            if p.is_file():
                dbs.append(p)
    return dbs


def _backup_sqlite_dbs(
    data_dir: Path,
    backup_root: Path,
    *,
    retain_days: int,
    now: float,
) -> tuple[bool, dict[str, Any]]:
    """Step A: online SQLite backup, integrity_check, sha256sums, retention prune."""
    ts_label = datetime.fromtimestamp(now, tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    dest_dir = backup_root / ts_label
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(dest_dir, 0o700)
    except OSError:
        pass

    sources = _discover_sqlite_dbs(data_dir)
    sha256sums: dict[str, str] = {}
    failed_count = 0
    integrity_verified = True

    for src in sources:
        rel = src.relative_to(data_dir)
        dest = dest_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        src_con: sqlite3.Connection | None = None
        dest_con: sqlite3.Connection | None = None
        try:
            src_uri = f"file:{src.resolve()}?mode=ro"
            src_con = sqlite3.connect(src_uri, uri=True, timeout=30.0)
            dest_con = sqlite3.connect(str(dest), timeout=30.0)
            src_con.backup(dest_con)
            src_con.close()
            src_con = None
            rows = dest_con.execute("PRAGMA integrity_check").fetchall()
            dest_con.close()
            dest_con = None
            try:
                os.chmod(dest, 0o600)
            except OSError:
                pass
            if len(rows) != 1 or str(rows[0][0]).lower() != "ok":
                integrity_verified = False
                failed_count += 1
                continue
            sha256sums[rel.as_posix()] = _sha256_file(dest)
        except Exception:
            integrity_verified = False
            failed_count += 1
        finally:
            if src_con is not None:
                src_con.close()
            if dest_con is not None:
                dest_con.close()

    _atomic_write_json(dest_dir / "sha256sums.json", sha256sums)

    backup_ok = failed_count == 0 and integrity_verified
    pruned_count = 0
    if backup_ok and retain_days >= 0:
        cutoff = now - float(retain_days) * 86400.0
        for child in sorted(backup_root.iterdir()):
            if not child.is_dir() or child.resolve() == dest_dir.resolve():
                continue
            if not _BACKUP_TS_RE.match(child.name):
                continue
            try:
                child_ts = (
                    datetime.strptime(child.name, "%Y%m%dT%H%M%SZ")
                    .replace(tzinfo=UTC)
                    .timestamp()
                )
            except ValueError:
                continue
            if child_ts < cutoff:
                shutil.rmtree(child)
                pruned_count += 1

    return backup_ok, {
        "status": "ok" if backup_ok else "failed",
        "backup_name": ts_label,
        "db_count": len(sources),
        "verified_count": len(sha256sums),
        "failed_count": failed_count,
        "integrity_verified": integrity_verified,
        "pruned_count": pruned_count,
    }


def _hex_vintage_prefix(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cand = raw.strip().lower()[:12]
    if len(cand) == 12 and all(ch in "0123456789abcdef" for ch in cand):
        return cand
    return None


def _run_warehouse_check(
    warehouse_dir: str | Path | None,
    *,
    max_rogue_dates: int,
) -> tuple[bool, dict[str, Any]]:
    """Step B: read-only warehouse validation without vintage rehash or API calls."""
    if warehouse_dir is None:
        return False, {"status": "failed", "missing_warehouse_dir": True}
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.validate_warehouse import validate_warehouse

    rep = validate_warehouse(
        str(warehouse_dir),
        skip_vintage_rehash=True,
        check_calendar_breadth=True,
        max_rogue_dates=int(max_rogue_dates),
    )
    checks = rep.get("checks") or {}
    checks_ok = {str(k): bool(v.get("ok")) for k, v in checks.items()}
    failed_checks = sorted(k for k, ok in checks_ok.items() if not ok)
    cb = checks.get("calendar_breadth")
    cb_summary: dict[str, Any] | None = None
    if isinstance(cb, dict) and isinstance(cb.get("detail"), dict):
        d = cb["detail"]
        cb_summary = {
            "ok": bool(cb.get("ok")),
            "dates_checked": int(d.get("dates_checked") or 0),
            "median_breadth": d.get("median_breadth"),
            "min_breadth_threshold": d.get("min_breadth_threshold"),
            "rogue_date_count": len(d.get("rogue_dates") or []),
            "max_rogue_dates": int(d.get("max_rogue_dates") or 0),
        }
    wh_ok = bool(rep.get("ok"))
    return wh_ok, {
        "status": "ok" if wh_ok else "failed",
        "vintage_prefix": _hex_vintage_prefix(rep.get("vintage")),
        "checks_ok": checks_ok,
        "failed_checks": failed_checks,
        "failure_count": len(rep.get("failures") or []),
        "calendar_breadth": cb_summary,
    }


def _resolve_and_check_webhook_ips(
    url: str,
    *,
    allow_http: bool,
    addrinfo_fn: Callable[..., Any] | None = None,
) -> tuple[str, list[str]]:
    """Re-validate webhook URL and verify every DNS-resolved IP is public.

    Returns ``(safe_url, validated_ips)`` so the caller can pin the TCP socket
    directly to a validated IP and eliminate DNS-rebinding TOCTOU windows.
    """
    safe_url = validate_webhook_url(url, allow_http=allow_http)
    parsed = urlparse(safe_url)
    host = parsed.hostname
    if not host:
        raise ValueError("webhook url missing host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    resolver = addrinfo_fn or socket.getaddrinfo
    infos = resolver(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError("webhook host resolution returned no addresses")
    validated_ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        raw_ip = sockaddr[0]
        ip_obj = ipaddress.ip_address(raw_ip)
        _check_ip_allowed(ip_obj)
        ip_str = str(ip_obj)
        if ip_str not in validated_ips:
            validated_ips.append(ip_str)
    return safe_url, validated_ips


def _resolve_and_check_webhook_url(
    url: str,
    *,
    allow_http: bool,
    addrinfo_fn: Callable[..., Any] | None = None,
) -> str:
    """Re-validate webhook URL and verify every DNS-resolved IP is public."""
    safe_url, _ = _resolve_and_check_webhook_ips(
        url, allow_http=allow_http, addrinfo_fn=addrinfo_fn
    )
    return safe_url


def _post_webhook_pinned(
    url: str,
    *,
    pinned_ip: str,
    data: bytes,
    headers: dict[str, str],
    timeout: float,
):
    """POST to `url` with TCP pinned strictly to `pinned_ip` (zero second DNS
    lookup, preventing DNS rebinding TOCTOU) while preserving TLS SNI, X.509
    hostname verification, and HTTP `Host` header, and disabling env proxies."""
    import requests
    import urllib3.connection
    import urllib3.connectionpool
    import urllib3.exceptions
    import urllib3.poolmanager
    import urllib3.util.connection
    from requests.adapters import HTTPAdapter

    def _pinned_new_conn(conn_self: Any) -> socket.socket:
        try:
            sock = urllib3.util.connection.create_connection(
                (pinned_ip, conn_self.port),
                conn_self.timeout,
                source_address=conn_self.source_address,
                socket_options=conn_self.socket_options,
            )
        except OSError as exc:
            raise urllib3.exceptions.NewConnectionError(
                conn_self, f"Failed to establish pinned connection to {conn_self.host}: {exc}"
            ) from exc
        sys.audit("http.client.connect", conn_self, pinned_ip, conn_self.port)
        return sock

    class _PinnedHTTPConn(urllib3.connection.HTTPConnection):
        _new_conn = _pinned_new_conn

    class _PinnedHTTPSConn(urllib3.connection.HTTPSConnection):
        _new_conn = _pinned_new_conn

    class _PinnedHTTPPool(urllib3.connectionpool.HTTPConnectionPool):
        ConnectionCls = _PinnedHTTPConn

    class _PinnedHTTPSPool(urllib3.connectionpool.HTTPSConnectionPool):
        ConnectionCls = _PinnedHTTPSConn

    class _PinnedAdapter(HTTPAdapter):
        def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
            pm = urllib3.poolmanager.PoolManager(
                num_pools=connections, maxsize=maxsize, block=block, **pool_kwargs
            )
            pm.pool_classes_by_scheme = {
                "http": _PinnedHTTPPool,
                "https": _PinnedHTTPSPool,
            }
            self.poolmanager = pm

    with requests.Session() as sess:
        sess.trust_env = False
        adapter = _PinnedAdapter(max_retries=0)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        return sess.post(
            url,
            data=data,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
        )


def _run_decay_and_notifications(
    data_dir: Path,
    *,
    card_secret: bytes | None,
    dispatch_webhooks: bool,
    allow_http_webhooks: bool,
    now: float,
    http_post: Callable[..., Any] | None,
    addrinfo_fn: Callable[..., Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Steps C & D: card decay/upgrade pass and notification outbox drain."""
    resolved_secret = (
        card_secret if card_secret is not None else _default_card_secret(data_dir=data_dir)
    )
    ledger: Ledger | None = None
    layer: CardLayer | None = None
    try:
        ledger = Ledger(data_dir / "ledger.db")
        _enable_wal(ledger.con)
        layer = CardLayer(ledger, data_dir / "cards", card_secret=resolved_secret)
        _enable_wal(layer.con)

        # Step C: Card decay/upgrade pass
        try:
            results = RegistryDecayJob(
                layer.cards, ledger, notifier=layer.notify
            ).run_pass(now=now)
            decay_summary: dict[str, Any] = {
                "status": "ok",
                "cards_evaluated": len(results),
                "downgraded": sum(1 for r in results if r.downgraded),
                "upgraded": sum(1 for r in results if r.upgraded),
                "notified": sum(1 for r in results if r.notified),
            }
        except DecayError as exc:
            if "flag_off" in str(exc).lower():
                decay_summary = {"status": "skipped", "skip_detail": "skipped_flag_off"}
            else:
                raise

        # Step D: Notification outbox & SSRF-safe HMAC webhook dispatch
        by_channel = {"email": 0, "rss": 0, "api": 0}
        owners_processed = 0
        due_count = 0
        webhooks_sent = 0
        webhooks_blocked = 0
        webhooks_failed = 0
        notify_skipped_flag = False

        if not flags.cards_v4_1_enabled():
            notify_skipped_flag = True
        else:
            owner_rows = layer.notify.con.execute(
                "SELECT DISTINCT owner FROM notify_log WHERE state=? ORDER BY owner",
                (STATE_QUEUED,),
            ).fetchall()
            poster = http_post
            for row in owner_rows:
                owner = str(row["owner"])
                try:
                    manifest = layer.events.deliver_due_channels(owner, now=now)
                except NotifyError as exc:
                    if "flag_off" in str(exc).lower():
                        notify_skipped_flag = True
                        break
                    raise
                owners_processed += 1
                due_count += len(manifest)
                for entry in manifest:
                    ch = str(entry.get("channel") or "email")
                    if ch in by_channel:
                        by_channel[ch] += 1
                    if not dispatch_webhooks or ch != "api":
                        continue
                    body_str = json.dumps(
                        entry["payload"],
                        sort_keys=True,
                        separators=(",", ":"),
                        default=str,
                    )
                    body_bytes = body_str.encode("utf-8")
                    for wh_item in entry.get("webhooks") or ():
                        try:
                            safe_url, validated_ips = _resolve_and_check_webhook_ips(
                                str(wh_item["url"]),
                                allow_http=allow_http_webhooks,
                                addrinfo_fn=addrinfo_fn,
                            )
                        except (OSError, ValueError):
                            webhooks_blocked += 1
                            continue
                        try:
                            wh_headers = {
                                "Content-Type": "application/json",
                                WEBHOOK_SIG_HEADER: str(wh_item["signature"]),
                            }
                            if poster is not None:
                                resp = poster(
                                    safe_url,
                                    data=body_bytes,
                                    headers=wh_headers,
                                    timeout=_WEBHOOK_TIMEOUT_S,
                                    allow_redirects=False,
                                )
                            else:
                                resp = _post_webhook_pinned(
                                    safe_url,
                                    pinned_ip=validated_ips[0],
                                    data=body_bytes,
                                    headers=wh_headers,
                                    timeout=_WEBHOOK_TIMEOUT_S,
                                )
                            code = int(getattr(resp, "status_code", 0))
                            if 200 <= code < 300:
                                webhooks_sent += 1
                            else:
                                webhooks_failed += 1
                        except Exception:
                            webhooks_failed += 1

        still_queued = int(
            layer.notify.con.execute(
                "SELECT COUNT(*) FROM notify_log WHERE state=?",
                (STATE_QUEUED,),
            ).fetchone()[0]
        )

        if notify_skipped_flag:
            notify_summary: dict[str, Any] = {
                "status": "skipped",
                "skip_detail": "skipped_flag_off",
                "still_queued": still_queued,
            }
        else:
            notify_summary = {
                "status": "ok",
                "owners_processed": owners_processed,
                "due_count": due_count,
                "still_queued": still_queued,
                "channel_counts": [
                    {"channel": ch_name, "count": int(by_channel[ch_name])}
                    for ch_name in ("email", "rss", "api")
                ],
                "webhooks_sent": webhooks_sent,
                "webhooks_blocked": webhooks_blocked,
                "webhooks_failed": webhooks_failed,
            }
        return decay_summary, notify_summary
    finally:
        if layer is not None:
            layer.close()
        if ledger is not None:
            ledger.close()


def _run_gate1_snapshot(data_dir: Path, *, now: float) -> dict[str, Any]:
    """Step E: compute Gate-1 telemetry summary from telemetry.db ONLY."""
    telemetry_db = data_dir / "telemetry.db"
    if not telemetry_db.is_file():
        return {"status": "skipped", "skip_detail": "no_telemetry_db"}
    store = TelemetryStore(telemetry_db)
    try:
        rep = gate1_report(store, now=now)
    finally:
        store.close()
    return {
        "status": "ok",
        "cohort_n": int(rep["cohort_n"]),
        "d30_early_stop_loss_triggered": bool(rep["d30_early_stop_loss_triggered"]),
        "horizons": rep["horizons"],
        "funnel_counts": rep["funnel_counts"],
    }


def run_nightly(
    *,
    data_dir: str | Path,
    warehouse_dir: str | Path | None = None,
    backup_dir: str | Path | None = None,
    retain_days: int = 14,
    validate_wh: bool = False,
    max_rogue_dates: int = 0,
    dispatch_webhooks: bool = False,
    allow_http_webhooks: bool = False,
    card_secret: bytes | None = None,
    now: float | None = None,
    http_post: Callable[..., Any] | None = None,
    addrinfo_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run all nightly maintenance tasks under a non-blocking exclusive lock."""
    data_path = Path(data_dir)
    backup_root = Path(backup_dir) if backup_dir is not None else (data_path / "backups")
    ts_now = time.time() if now is None else float(now)

    with _nightly_lock(data_path / ".nightly.lock") as acquired:
        if not acquired:
            return {"ok": True, "skipped": "lock_held"}

        backup_ok, backup_summary = _backup_sqlite_dbs(
            data_path,
            backup_root,
            retain_days=int(retain_days),
            now=ts_now,
        )

        if validate_wh:
            wh_ok, wh_summary = _run_warehouse_check(
                warehouse_dir, max_rogue_dates=int(max_rogue_dates)
            )
        else:
            wh_ok = True
            wh_summary = {"status": "skipped", "skip_detail": "not_requested"}

        decay_summary, notify_summary = _run_decay_and_notifications(
            data_path,
            card_secret=card_secret,
            dispatch_webhooks=bool(dispatch_webhooks),
            allow_http_webhooks=bool(allow_http_webhooks),
            now=ts_now,
            http_post=http_post,
            addrinfo_fn=addrinfo_fn,
        )

        gate1_summary = _run_gate1_snapshot(data_path, now=ts_now)

        summary: dict[str, Any] = {
            "ok": bool(backup_ok and wh_ok),
            "ts_utc": datetime.fromtimestamp(ts_now, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backup": backup_summary,
            "warehouse": wh_summary,
            "decay": decay_summary,
            "notifications": notify_summary,
            "gate1": gate1_summary,
        }
        try:
            guard_api_payload(summary)
        except ComplianceError:
            raise RuntimeError("nightly summary blocked by compliance guard") from None

        _atomic_write_json(data_path / "nightly_summary.json", summary)
        return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-dir",
        default=os.environ.get("SIFT_DATA_DIR", str(ROOT / "data")),
        help="SIFT runtime data directory",
    )
    ap.add_argument(
        "--warehouse",
        default=os.environ.get("SIFT_WAREHOUSE_DIR"),
        help="optional warehouse root directory",
    )
    ap.add_argument(
        "--backup-dir",
        default=None,
        help="backup root directory (default: <data-dir>/backups)",
    )
    ap.add_argument("--retain-days", type=int, default=14)
    ap.add_argument("--validate-warehouse", action="store_true")
    ap.add_argument("--max-rogue-dates", type=int, default=0)
    ap.add_argument("--dispatch-webhooks", action="store_true")
    ap.add_argument("--allow-http-webhooks", action="store_true")
    ap.add_argument("--json", action="store_true", help="emit JSON report to stdout")
    args = ap.parse_args(argv)

    result = run_nightly(
        data_dir=args.data_dir,
        warehouse_dir=args.warehouse,
        backup_dir=args.backup_dir,
        retain_days=args.retain_days,
        validate_wh=args.validate_warehouse,
        max_rogue_dates=args.max_rogue_dates,
        dispatch_webhooks=args.dispatch_webhooks,
        allow_http_webhooks=args.allow_http_webhooks,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["main", "run_nightly"]

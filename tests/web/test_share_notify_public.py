"""Tests for Track 1B: PNG card faces, public discovery API, trial registry
stats, share-for-capacity, RSS feeds, and SSRF-safe HMAC webhooks.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient

from data import sectors as sector_meta
from data import universe as pit_universe
from data import warehouse as wh
from sift import flags
from sift.cards.service import CardLayer
from sift.web.app import (
    _extract_token,
    _require_json_content_type,
    _safe_json,
    create_app,
)
from sift.web.auth import TOS_VERSION, BetaUser
from sift.web.public_share_notify_api import (
    build_public_share_notify_router,
    validate_webhook_url,
)

TEST_SECRET = b"track-1b-test-hmac-secret"


@pytest.fixture(autouse=True)
def _reset_env(monkeypatch):
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    monkeypatch.setenv("SIFT_DECKS_V4_2", "1")
    monkeypatch.setenv("SIFT_ENV", "test")
    flags.reset()
    yield
    flags.reset()


def _mount_track1b(app) -> None:
    rt = app.state.runtime

    async def _require_user(request: Request) -> BetaUser:
        token = _extract_token(request)
        user = await rt.afast(rt.auth.resolve_session, token)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        if user.tos_version != TOS_VERSION:
            raise HTTPException(status_code=403, detail="Updated terms acceptance required.")
        return user

    def _json(payload: dict, status_code: int = 200):
        return _safe_json(
            payload,
            status_code=status_code,
            extra_symbols=rt.catalog.forbidden_symbols,
        )

    router = build_public_share_notify_router(
        rt,
        require_user=_require_user,
        json_responder=_json,
        require_json_ct=_require_json_content_type,
    )
    # Insert before the catch-all static route `/{rel_path:path}` in app.py.
    insert_at = len(app.router.routes)
    for idx, route in enumerate(app.router.routes):
        if getattr(route, "path", None) == "/{rel_path:path}":
            insert_at = idx
            break
    app.router.routes[insert_at:insert_at] = router.routes


def _make_app(tmp_path: Path, **kwargs):
    app = create_app(
        data_dir=tmp_path / "data",
        card_secret=TEST_SECRET,
        s2_B=200,
        **kwargs,
    )
    _mount_track1b(app)
    return app


def _write_eod(wh_root: Path, sym: str, dates: pd.DatetimeIndex, px: np.ndarray) -> None:
    df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": px * 0.999,
        "high": px * 1.005,
        "low": px * 0.995,
        "close": px,
        "adjusted_close": px,
        "volume": np.full(len(dates), 1_000_000.0),
        "dollar_volume": px * 1_000_000.0,
        "symbol": f"{sym}.US",
        "exchange": "US",
    })
    wh.write_parquet_atomic(df, wh.eod_parquet_path(str(wh_root), "US", sym))
    wh.write_json_atomic([], wh.splits_json_path(str(wh_root), "US", sym))


def _us_trading_dates(start: str, n_bars: int) -> pd.DatetimeIndex:
    from data.dollar_volume import _observed_fixed_holiday, us_only_holidays

    raw = pd.bdate_range(start, periods=n_bars + 100)
    hols: set = set()
    for y in range(int(raw[0].year), int(raw[-1].year) + 2):
        hols.update(us_only_holidays(y))
        hols.add(_observed_fixed_holiday(y, 1, 1))
        hols.add(_observed_fixed_holiday(y, 12, 25))
    return pd.DatetimeIndex([d for d in raw if d.date() not in hols])[:n_bars]


def _seed_warehouse(wh_root: Path) -> str:
    rng = np.random.Generator(np.random.PCG64(2026))
    dates = _us_trading_dates("2019-01-02", 1600)
    asof = dates[-1].strftime("%Y-%m-%d")

    base = np.cumsum(rng.normal(0.0, 0.01, len(dates)))
    e = rng.normal(0.0, 1.0, len(dates))
    s = np.zeros(len(dates))
    for t in range(1, len(dates)):
        s[t] = 0.70 * s[t - 1] + 10.0 * e[t]
    _write_eod(wh_root, "AAPL", dates, 150.0 * np.exp(base))
    _write_eod(wh_root, "MSFT", dates, 150.0 * np.exp(base + s / 100.0))
    _write_eod(wh_root, "JPM", dates, 120.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates)))))
    _write_eod(wh_root, "BAC", dates, 35.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates)))))

    csv_path = wh_root / "seed_sectors.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "symbol,sic\n"
        "AAPL,3571\n"
        "MSFT,7372\n"
        "JPM,6021\n"
        "BAC,6021\n",
        encoding="utf-8",
    )
    sec_df = sector_meta.build_sectors_from_csv(str(csv_path), exchange="US")
    wh.write_parquet_atomic(sec_df, sector_meta.sectors_parquet_path(str(wh_root), "US"))
    csv_path.unlink()
    assert pit_universe.main(["--warehouse", str(wh_root), "--n", "20", "--asof", asof]) == 0
    return asof


def _signup(tc: TestClient, email: str) -> dict:
    rt = tc.app.state.runtime
    inv = rt.call(rt.auth.create_invite, wave="wave-1", max_uses=1)
    r = tc.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": "very-strong-password-99",
            "invite_code": inv["code"],
            "tos_accepted": True,
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def _wait_run(tc: TestClient, run_id: str, headers: dict, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = tc.get(f"/api/mining/runs/{run_id}", headers=headers)
        assert r.status_code == 200
        run = r.json()["run"]
        if run["status"] in ("completed", "failed"):
            return run
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} timed out")


def _mint_card_direct(rt, owner: str, tag: str, *, kind: str = "regular", scope: str = "horizon_5y_top1k") -> str:
    def _do() -> str:
        trial_id = f"trial-{tag}"
        cl: CardLayer = rt.card_layer
        rt.ledger.con.execute(
            "INSERT OR IGNORE INTO trial ("
            "  trial_id, family, scope_id, params_json, config_hash,"
            "  data_vintage_hash, provenance, registered_at, verdict,"
            "  survivor_class, discoverer_handle, engine_version, budget_consumed, beta"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                trial_id,
                "pairs",
                scope,
                f'{{"sym":"AAPL","other":"MSFT","tag":"{tag}"}}',
                f"{tag:0<64}"[:64],
                "v" * 16,
                "user_initiated",
                time.time(),
                "survivor",
                "validated-green",
                owner,
                "test-v1",
                1,
                1,
            ),
        )
        rt.ledger.con.execute(
            "INSERT OR REPLACE INTO stage_result (trial_id, stage, status, statistic, p_value, dsr, detail_json, computed_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (trial_id, "s0", "pass", 1.0, 0.01, None, "{}", time.time()),
        )
        rt.ledger.con.execute(
            "INSERT OR REPLACE INTO stage_result (trial_id, stage, status, statistic, p_value, dsr, detail_json, computed_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (trial_id, "s2", "pass", 3.5, 0.005, None, "{}", time.time()),
        )
        rt.ledger.con.execute(
            "INSERT OR REPLACE INTO stage_result (trial_id, stage, status, statistic, p_value, dsr, detail_json, computed_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (trial_id, "s3", "pass", 3.1, 0.01, 0.96, "{}", time.time()),
        )
        rt.ledger.con.execute(
            "INSERT OR REPLACE INTO stage_result (trial_id, stage, status, statistic, p_value, dsr, detail_json, computed_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (trial_id, "s4", "pass", 3.2, 0.01, None, '{"t_net":3.2,"pbo":0.1}', time.time()),
        )
        rt.ledger.con.execute(
            "INSERT OR REPLACE INTO stage_result (trial_id, stage, status, statistic, p_value, dsr, detail_json, computed_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (trial_id, "s5", "pass", 3.4, 0.01, None, "{}", time.time()),
        )
        rt.ledger.con.commit()
        card = cl.cards.mint(
            trial_id=trial_id,
            family="pairs",
            scope_id=scope,
            config_hash=f"{tag:0<64}"[:64],
            data_vintage_hash="v" * 16,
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
            now=time.time(),
        )
        if kind == "ghost":
            ghost = cl.cards.mint(
                trial_id=trial_id,
                family="pairs",
                scope_id=scope,
                config_hash=f"{tag:0<64}"[:64],
                data_vintage_hash="v" * 16,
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
                now=time.time(),
            )
            return ghost.card_id
        return card.card_id

    return rt.engine_call(_do)


# ============================================================================
# 1. PNG card faces + Public discovery (real AAPL/MSFT warehouse, zero leaks)
# ============================================================================


def test_owner_and_public_card_face_png_and_json_no_ticker_leaks(tmp_path: Path, monkeypatch):
    wh_root = tmp_path / "warehouse"
    _seed_warehouse(wh_root)
    app = _make_app(tmp_path, warehouse_dir=wh_root, allow_synthetic_examples=False)

    with TestClient(app) as tc:
        alice = _signup(tc, "alice@quant.io")
        bob = _signup(tc, "bob@quant.io")
        h_alice = {"Authorization": f"Bearer {alice['session_token']}"}
        h_bob = {"Authorization": f"Bearer {bob['session_token']}"}

        # Mine the real cointegrated AAPL/MSFT pair -> mints a card
        r_start = tc.post(
            "/api/mining/runs",
            headers=h_alice,
            json={
                "family": "pairs",
                "scope_id": "horizon_5y_top1k",
                "slot_a": {"kind": "symbol", "value": "AAPL"},
                "slot_b": {"kind": "symbol", "value": "MSFT"},
            },
        )
        assert r_start.status_code == 202, r_start.text
        run = _wait_run(tc, r_start.json()["run"]["run_id"], h_alice)
        assert run["status"] == "completed", run
        assert run["card_id"], run
        card_id = run["card_id"]

        # Owner PNG (2x & 1x)
        r_png2 = tc.get(f"/api/cards/{card_id}/face.png?scale=2", headers=h_alice)
        assert r_png2.status_code == 200
        assert r_png2.headers["content-type"] == "image/png"
        assert r_png2.headers["cache-control"] == "no-store"
        assert r_png2.content.startswith(b"\x89PNG\r\n\x1a\n")

        r_png1 = tc.get(f"/api/cards/{card_id}/face.png?scale=1", headers=h_alice)
        assert r_png1.status_code == 200
        assert r_png1.content.startswith(b"\x89PNG\r\n\x1a\n")
        import io

        from PIL import Image

        with Image.open(io.BytesIO(r_png2.content)) as im2:
            assert im2.size == (2400, 3000)
        with Image.open(io.BytesIO(r_png1.content)) as im1:
            assert im1.size == (1200, 1500)

        # Invalid scale -> 400
        assert tc.get(f"/api/cards/{card_id}/face.png?scale=3", headers=h_alice).status_code == 400

        # Foreign owner -> 403, unknown -> 404, unauth -> 401
        assert tc.get(f"/api/cards/{card_id}/face.png", headers=h_bob).status_code == 403
        assert tc.get("/api/cards/card-unknown/face.png", headers=h_alice).status_code == 404
        tc.cookies.clear()
        assert tc.get(f"/api/cards/{card_id}/face.png").status_code == 401

        # Public face JSON (NO auth) — zero warehouse ticker leaks
        r_pub = tc.get(f"/api/public/cards/{card_id}/face")
        assert r_pub.status_code == 200, r_pub.text
        pub_data = r_pub.json()
        assert pub_data["ok"] is True
        assert pub_data["png_url"] == f"/api/public/cards/{card_id}/face.png"
        assert pub_data["share_url"] == f"/cards/{card_id}/face"
        assert pub_data["face"]["watermark"]["handle"] == "public"
        import re

        for sym in ("AAPL", "MSFT", "JPM", "BAC"):
            assert re.search(rf"(?<![A-Za-z0-9_]){sym}(?![A-Za-z0-9_])", r_pub.text) is None
        assert "alice@quant.io" not in r_pub.text.lower()

        # Public PNG (NO auth) with public Cache-Control
        r_pub_png = tc.get(f"/api/public/cards/{card_id}/face.png?scale=2")
        assert r_pub_png.status_code == 200
        assert r_pub_png.headers["content-type"] == "image/png"
        assert r_pub_png.headers["cache-control"] == "public, max-age=300"
        assert r_pub_png.content.startswith(b"\x89PNG\r\n\x1a\n")

        # Unknown public card -> 404
        assert tc.get("/api/public/cards/card-does-not-exist/face").status_code == 404
        assert tc.get("/api/public/cards/card-does-not-exist/face.png").status_code == 404

        # Flag off -> 503
        monkeypatch.setenv("SIFT_CARDS_V4_1", "0")
        flags.reset()
        assert tc.get(f"/api/cards/{card_id}/face.png", headers=h_alice).status_code == 503
        assert tc.get(f"/api/public/cards/{card_id}/face").status_code == 503
        assert tc.get(f"/api/public/cards/{card_id}/face.png").status_code == 503


# ============================================================================
# 2. Public trial registry aggregate stats
# ============================================================================


def test_registry_stats_empty_and_stratified_zero_pii(tmp_path: Path):
    app = _make_app(tmp_path, allow_synthetic_examples=True)
    with TestClient(app) as tc:
        # Empty registry
        r0 = tc.get("/api/registry/stats")
        assert r0.status_code == 200, r0.text
        d0 = r0.json()
        assert d0["total_trials"] == 0
        assert d0["overall_kill_rate"] is None
        assert d0["by_stratum"] == []
        assert d0["total_cards_minted"] == 0
        assert d0["total_decks_evaluated"] == 0

        rt = tc.app.state.runtime
        alice = _signup(tc, "alice@quant.io")
        uid = alice["user"]["user_id"]
        _mint_card_direct(rt, uid, "a1", kind="regular", scope="horizon_5y_top1k")
        _mint_card_direct(rt, uid, "a2", kind="ghost", scope="horizon_10y_top1k")

        # Seed a killed trial + one non-allowlisted scope row (must be omitted from by_stratum)
        def _seed_trials() -> None:
            rt.ledger.con.execute(
                "INSERT INTO trial (trial_id, family, scope_id, params_json, config_hash,"
                " data_vintage_hash, provenance, registered_at, verdict, survivor_class,"
                " discoverer_handle, engine_version, budget_consumed, beta)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("trial-k1", "pairs", "horizon_5y_top1k", '{"sym":"AAPL"}', "k1" * 32, "v" * 16,
                 "user_initiated", time.time(), "killed", "none", uid, "test-v1", 1, 1),
            )
            rt.ledger.con.execute(
                "INSERT INTO trial (trial_id, family, scope_id, params_json, config_hash,"
                " data_vintage_hash, provenance, registered_at, verdict, survivor_class,"
                " discoverer_handle, engine_version, budget_consumed, beta)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("trial-amber", "lead_lag", "horizon_5y_top1k", '{"sym":"MSFT"}', "m1" * 32, "v" * 16,
                 "user_initiated", time.time(), "survivor", "on-watch-amber-s4-evidence", uid, "test-v1", 1, 1),
            )
            rt.ledger.con.execute(
                "INSERT INTO trial (trial_id, family, scope_id, params_json, config_hash,"
                " data_vintage_hash, provenance, registered_at, verdict, survivor_class,"
                " discoverer_handle, engine_version, budget_consumed, beta)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("trial-weird", "pairs", "AAPL_SECRET_SCOPE", "{}", "w1" * 32, "v" * 16,
                 "user_initiated", time.time(), "killed", "none", uid, "test-v1", 1, 1),
            )
            rt.ledger.con.commit()

        rt.engine_call(_seed_trials)

        r1 = tc.get("/api/registry/stats")
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["total_trials"] == 5
        assert d1["total_killed"] == 2
        assert d1["total_survivors"] == 3
        assert d1["overall_kill_rate"] == round(2 / 5, 4)
        assert d1["total_cards_minted"] == 3  # a1 (regular), a2 (regular + ghost)
        assert d1["regular_cards"] == 2
        assert d1["ghost_cards"] == 1
        assert d1["total_decks_evaluated"] == 0

        strata = {(s["family"], s["scope_id"]): s for s in d1["by_stratum"]}
        assert ("pairs", "AAPL_SECRET_SCOPE") not in strata
        assert strata[("pairs", "horizon_5y_top1k")] == {
            "family": "pairs",
            "scope_id": "horizon_5y_top1k",
            "trials": 2,
            "killed": 1,
            "survivors": 1,
            "kill_rate": 0.5,
            "validated_green": 1,
            "on_watch_amber": 0,
        }
        assert strata[("lead_lag", "horizon_5y_top1k")]["on_watch_amber"] == 1
        text_low = r1.text.lower()
        for banned in ("alice@quant.io", uid.lower(), "aapl", "msft"):
            assert banned not in text_low


# ============================================================================
# 3. Share-for-capacity (prereqs, fail-closed, stub grant, dup, +5 cap)
# ============================================================================


def test_share_for_capacity_prereqs_fail_closed_grant_dup_and_cap(tmp_path: Path):
    app = _make_app(tmp_path, allow_synthetic_examples=True, rate_limit_enabled=False)
    with TestClient(app) as tc:
        rt = tc.app.state.runtime
        alice = _signup(tc, "alice@quant.io")
        bob = _signup(tc, "bob@quant.io")
        uid = alice["user"]["user_id"]
        h_alice = {"Authorization": f"Bearer {alice['session_token']}"}
        h_bob = {"Authorization": f"Bearer {bob['session_token']}"}

        card_ids = [_mint_card_direct(rt, uid, f"s{i:02d}") for i in range(6)]

        # Unauthenticated / wrong content-type / foreign card
        tc.cookies.clear()
        assert tc.get("/api/share/status").status_code == 401
        assert tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers={**h_alice, "Content-Type": "text/plain"},
            content="{}",
        ).status_code == 415
        assert tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers=h_bob,
            json={"post_url": "https://example.org/p"},
        ).status_code == 403

        # Fresh user MUST fail prereqs (endpoint never auto-forges OTP/email verification!)
        r_prereq = tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers=h_alice,
            json={"post_url": "https://example.org/p"},
        )
        assert r_prereq.status_code == 400, r_prereq.text

        # Seed verified email+phone, aged >= 7d, and 1 completed run
        old_ts = time.time() - 10 * 86400.0
        rt.engine_call(
            rt.card_layer.shares.register_account,
            uid,
            email_verified=True,
            phone_otp_verified=True,
            kyc_lite=False,
            created_at=old_ts,
            completed_runs=0,
        )
        # Still fails because completed_runs in runtime.runs is 0
        r_norun = tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers=h_alice,
            json={"post_url": "https://example.org/p"},
        )
        assert r_norun.status_code == 400, r_norun.text

        # Record 1 completed run in runtime.runs
        rt.fast_call(
            rt.runs.insert_run,
            run_id="run-share-001",
            user_id=uid,
            trial_id="trial-s00",
            candidate_id="example-pair-cointegrated",
            scope_id="horizon_5y_top1k",
            cached=False,
            status="completed",
            verdict="survivor",
            survivor_class="validated-green",
        )

        # Without post_fetcher -> fail closed (granted=False, slots=0, no telemetry)
        r_unver = tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers=h_alice,
            json={"post_url": "https://example.org/p", "device_id": "dev-1"},
        )
        assert r_unver.status_code == 200, r_unver.text
        assert r_unver.json()["granted"] is False
        assert r_unver.json()["reason"] == "unverifiable_post"
        assert r_unver.json()["slots"] == 0
        assert rt.fast_call(rt.telemetry.count_events, "share_grant") == 0

        # Inject stub post_fetcher that echoes valid card link + #SIFT
        def _fetcher(url: str) -> str:
            for cid in card_ids:
                if url.endswith(cid):
                    return f"Look at my survivor card /cards/{cid}/face #SIFT"
            return ""

        rt.engine_call(setattr, rt.card_layer.shares, "post_fetcher", _fetcher)

        # Grant slot #1 (use distinct device ids to stay under per-device 3/30d limit)
        r_g1 = tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers=h_alice,
            json={"post_url": f"https://example.org/post/{card_ids[0]}", "device_id": "dev-a"},
        )
        assert r_g1.status_code == 200, r_g1.text
        assert r_g1.json() == {
            "ok": True,
            "granted": True,
            "slots": 1,
            "share_url": f"/cards/{card_ids[0]}/face",
            "attribution_tag": "#SIFT",
        }
        assert rt.fast_call(rt.telemetry.count_events, "share_grant") == 1

        # Duplicate same card -> 400
        r_dup = tc.post(
            f"/api/cards/{card_ids[0]}/share",
            headers=h_alice,
            json={"post_url": f"https://example.org/post/{card_ids[0]}", "device_id": "dev-a"},
        )
        assert r_dup.status_code == 400

        # Grant slots #2 and #3
        for idx in (1, 2):
            rg = tc.post(
                f"/api/cards/{card_ids[idx]}/share",
                headers=h_alice,
                json={"post_url": f"https://example.org/post/{card_ids[idx]}", "device_id": f"dev-{idx}"},
            )
            assert rg.status_code == 200 and rg.json()["granted"] is True
            assert rg.json()["slots"] == idx + 1

        # Slot #4 without kyc_lite -> 400
        r_kyc = tc.post(
            f"/api/cards/{card_ids[3]}/share",
            headers=h_alice,
            json={"post_url": f"https://example.org/post/{card_ids[3]}", "device_id": "dev-3"},
        )
        assert r_kyc.status_code == 400

        # Enable kyc_lite -> grant slots #4 and #5, then 6th card hits +5 cap
        rt.engine_call(
            rt.card_layer.shares.register_account,
            uid,
            email_verified=True,
            phone_otp_verified=True,
            kyc_lite=True,
            created_at=old_ts,
            completed_runs=1,
        )
        for idx in (3, 4):
            rg = tc.post(
                f"/api/cards/{card_ids[idx]}/share",
                headers=h_alice,
                json={"post_url": f"https://example.org/post/{card_ids[idx]}", "device_id": f"dev-{idx}"},
            )
            assert rg.status_code == 200 and rg.json()["granted"] is True
            assert rg.json()["slots"] == idx + 1

        r_cap = tc.post(
            f"/api/cards/{card_ids[5]}/share",
            headers=h_alice,
            json={"post_url": f"https://example.org/post/{card_ids[5]}", "device_id": "dev-5"},
        )
        assert r_cap.status_code == 400

        # Status endpoint returns sanitized fields only (zero IP/ASN/device_id/post_url)
        r_st = tc.get("/api/share/status", headers=h_alice)
        assert r_st.status_code == 200, r_st.text
        st = r_st.json()
        assert st["share_slots"] == 5
        assert st["max_share_slots"] == 5
        assert st["attribution_tag"] == "#SIFT"
        assert len(st["granted_card_ids"]) == 5
        assert len(st["recent_attempts"]) >= 5
        for attempt in st["recent_attempts"]:
            assert set(attempt.keys()) == {"seq", "card_id", "outcome", "verified", "at"}
        assert "127.0.0.1" not in r_st.text
        assert "dev-a" not in r_st.text
        assert "example.org" not in r_st.text


# ============================================================================
# 4. Notifications settings, RSS token issue / XML / leak guard / revoke
# ============================================================================


def test_notification_channel_rss_feed_leak_guard_and_revoke(tmp_path: Path):
    app = _make_app(tmp_path, allow_synthetic_examples=True)
    with TestClient(app) as tc:
        rt = tc.app.state.runtime
        alice = _signup(tc, "alice@quant.io")
        bob = _signup(tc, "bob@quant.io")
        uid = alice["user"]["user_id"]
        h_alice = {"Authorization": f"Bearer {alice['session_token']}"}
        h_bob = {"Authorization": f"Bearer {bob['session_token']}"}
        card_id = _mint_card_direct(rt, uid, "n01")

        # Update channel pref
        r_ch = tc.put(
            f"/api/notifications/cards/{card_id}/channel",
            headers=h_alice,
            json={"channel": "rss", "quiet_start": 79200, "quiet_end": 25200},
        )
        assert r_ch.status_code == 200, r_ch.text
        assert r_ch.json()["pref"]["channel"] == "rss"
        assert tc.put(
            f"/api/notifications/cards/{card_id}/channel",
            headers=h_bob,
            json={"channel": "rss"},
        ).status_code == 403
        assert tc.put(
            f"/api/notifications/cards/{card_id}/channel",
            headers=h_alice,
            json={"channel": "sms"},
        ).status_code == 400

        # Emit one real signal hit notification (without statistic/threshold detail
        # to avoid pre-existing notify.py:182 'against' substring collision with
        # copy.py:61 'gain' while keeping guard_api_payload strictly fail-closed)
        def _emit() -> None:
            rt.card_layer.notify.set_pref(card_id, uid, True, mode="live", entitlement="live")
            rt.card_layer.notify.notify(card_id, uid, "hit", entitlement="live")

        rt.engine_call(_emit)

        # Issue RSS token
        r_tok = tc.post("/api/notifications/rss-tokens", headers=h_alice)
        assert r_tok.status_code == 201, r_tok.text
        token = r_tok.json()["rss_token"]
        feed_url = r_tok.json()["feed_url"]
        assert feed_url == f"/api/feeds/rss/{token}"

        # Fetch RSS XML WITHOUT session cookie
        tc.cookies.clear()
        r_rss = tc.get(feed_url)
        assert r_rss.status_code == 200, r_rss.text
        assert "application/rss+xml" in r_rss.headers["content-type"]
        assert r_rss.headers["cache-control"] == "no-store, private"
        root = ET.fromstring(r_rss.content)
        assert root.tag == "rss"
        assert root.attrib.get("version") == "2.0"
        items = root.findall("./channel/item")
        assert len(items) == 1
        assert "AAPL" not in r_rss.text
        assert "MSFT" not in r_rss.text
        assert "Signal event on your saved connection" in (items[0].findtext("description") or "")

        # Settings reflects card channel + RSS token
        r_set = tc.get("/api/notifications/settings", headers=h_alice)
        assert r_set.status_code == 200, r_set.text
        assert r_set.json()["cards"][0]["channel"] == "rss"
        assert r_set.json()["rss_tokens"][0]["rss_token"] == token

        # Foreign user cannot revoke Alice's token -> 403
        assert tc.delete(f"/api/notifications/rss-tokens/{token}", headers=h_bob).status_code == 403

        # Fail-closed compliance check: poisoned notify_log row with ticker -> 500
        def _poison() -> None:
            rt.card_layer.notify.con.execute(
                "INSERT INTO notify_log (card_id, owner, event_kind, mode, payload_json, state, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (card_id, uid, "hit", "live", '{"event":"hit","copy":"Watch AAPL now"}', "queued", time.time()),
            )
            rt.card_layer.notify.con.commit()

        rt.engine_call(_poison)
        r_leak = tc.get(feed_url)
        assert r_leak.status_code == 500
        assert "AAPL" not in r_leak.text

        # Revoke token -> 404 on subsequent feed fetch
        r_rev = tc.delete(f"/api/notifications/rss-tokens/{token}", headers=h_alice)
        assert r_rev.status_code == 200 and r_rev.json()["revoked"] is True
        assert tc.get(feed_url).status_code == 404


# ============================================================================
# 5. Webhook SSRF validation + CRUD (never echoes secret)
# ============================================================================


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://127.0.0.1/hook",
        "http://127.0.0.1/hook",
        "https://localhost/hook",
        "https://sub.localhost/hook",
        "https://printer.local/hook",
        "https://meta.internal/hook",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.1/hook",
        "https://192.168.1.10/hook",
        "https://172.16.0.5/hook",
        "https://0.0.0.0/hook",
        "https://127.1/hook",
        "https://0x7f000001/hook",
        "https://2130706433/hook",
        "https://[::1]/hook",
        "https://[::ffff:127.0.0.1]/hook",
        "https://[::]/hook",
        "https://[fe80::1]/hook",
        "https://[fe80::1%eth0]/hook",
        "http://hooks.example.com/sift",
        "file:///etc/passwd",
        "ftp://hooks.example.com/sift",
        "https://user:pass@hooks.example.com/sift",
        "https://hooks.example.com/notify?addr=alice@quant.io",
        "https://hooks.example.com/bad\nline",
        "https:///missing-host",
    ],
)
def test_validate_webhook_url_ssrf_blocks(bad_url: str):
    with pytest.raises(ValueError):
        validate_webhook_url(bad_url, allow_http=False)


def test_webhook_register_ssrf_block_secret_hidden_and_revoke(tmp_path: Path, monkeypatch):
    # Test production mode (SIFT_ENV=production) enforces https-only
    monkeypatch.setenv("SIFT_ENV", "production")
    app = _make_app(tmp_path, allow_synthetic_examples=True)
    with TestClient(app) as tc:
        alice = _signup(tc, "alice@quant.io")
        bob = _signup(tc, "bob@quant.io")
        h_alice = {"Authorization": f"Bearer {alice['session_token']}"}
        h_bob = {"Authorization": f"Bearer {bob['session_token']}"}

        for bad in (
            "https://127.0.0.1/hook",
            "https://localhost/hook",
            "https://169.254.169.254/hook",
            "https://10.0.0.1/hook",
            "https://[::1]/hook",
            "https://[::ffff:127.0.0.1]/hook",
            "http://hooks.example.com/sift",
            "file:///etc/passwd",
            "https://u:p@hooks.example.com/sift",
        ):
            r_bad = tc.post("/api/notifications/webhooks", headers=h_alice, json={"url": bad})
            assert r_bad.status_code == 400, (bad, r_bad.text)

        # Valid https webhook with caller-supplied secret (must NEVER be echoed!)
        secret = "whsec_do_not_echo_this_999"
        r_ok = tc.post(
            "/api/notifications/webhooks",
            headers=h_alice,
            json={"url": "https://Hooks.Example.COM/sift", "secret": secret},
        )
        assert r_ok.status_code == 201, r_ok.text
        assert secret not in r_ok.text
        hook = r_ok.json()["webhook"]
        assert hook["webhook_url"] == "https://hooks.example.com/sift"
        assert hook["active"] is True
        hook_id = hook["hook_id"]

        r_set = tc.get("/api/notifications/settings", headers=h_alice)
        assert r_set.status_code == 200
        assert secret not in r_set.text
        assert len(r_set.json()["webhooks"]) == 1

        # Foreign user cannot revoke -> 403
        assert tc.delete(f"/api/notifications/webhooks/{hook_id}", headers=h_bob).status_code == 403

        # Owner revokes -> disappears from active webhooks
        r_del = tc.delete(f"/api/notifications/webhooks/{hook_id}", headers=h_alice)
        assert r_del.status_code == 200 and r_del.json()["webhook"]["active"] is False
        r_set2 = tc.get("/api/notifications/settings", headers=h_alice)
        assert r_set2.json()["webhooks"] == []

    # Verify allow_http=True accepts public http but still rejects loopback
    assert validate_webhook_url("http://hooks.example.com/sift", allow_http=True) == "http://hooks.example.com/sift"
    with pytest.raises(ValueError):
        validate_webhook_url("http://127.0.0.1/sift", allow_http=True)

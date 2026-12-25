"""Tests for Track 1A — Multi-Horizon Decks (S6) backend router (`sift/web/decks_api.py`).

Mounts `build_decks_router` onto a test FastAPI app wrapping `BetaRuntime`
with fail-closed `guard_api_payload(..., extra_symbols=runtime.catalog.forbidden_symbols)`.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from data import sectors as sector_meta
from data import universe as pit_universe
from data import warehouse as wh
from sift import flags
from sift.decks import GICS_SECTORS
from sift.decks import copy as deck_copy
from sift.gauntlet import config as cfg
from sift.web.app import BetaRuntime, _require_json_content_type
from sift.web.compliance import ComplianceError, guard_api_payload
from sift.web.decks_api import build_decks_router


@pytest.fixture(autouse=True)
def _reset_flags(monkeypatch):
    monkeypatch.setenv("SIFT_CARDS_V4_1", "1")
    monkeypatch.setenv("SIFT_DECKS_V4_2", "1")
    monkeypatch.setenv("SIFT_FAMILY_LEAD_LAG", "1")
    monkeypatch.setenv("SIFT_ENV", "test")
    flags.reset()
    yield
    flags.reset()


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

    raw = pd.bdate_range(start, periods=n_bars + 150)
    hols: set = set()
    for y in range(int(raw[0].year), int(raw[-1].year) + 2):
        hols.update(us_only_holidays(y))
        hols.add(_observed_fixed_holiday(y, 1, 1))
        hols.add(_observed_fixed_holiday(y, 12, 25))
    return pd.DatetimeIndex([d for d in raw if d.date() not in hols])[:n_bars]


def _seed_warehouse(wh_root: Path, *, n_bars: int = 2900) -> str:
    """Seed a PIT warehouse with AAPL/MSFT (technology), JPM/BAC/GS/WFC
    (financials), XOM (energy), and UNCL (no sector row — unclassified)."""
    rng = np.random.Generator(np.random.PCG64(4242))
    dates = _us_trading_dates("2014-01-02", n_bars)
    asof = dates[-1].strftime("%Y-%m-%d")

    def _coint_pair(s1: str, s2: str, p0: float = 120.0) -> None:
        base = np.cumsum(rng.normal(0.0, 0.01, len(dates)))
        e = rng.normal(0.0, 1.0, len(dates))
        sp = np.zeros(len(dates))
        for t in range(1, len(dates)):
            sp[t] = 0.70 * sp[t - 1] + 10.0 * e[t]
        _write_eod(wh_root, s1, dates, p0 * np.exp(base))
        _write_eod(wh_root, s2, dates, p0 * np.exp(base + sp / 100.0))

    _coint_pair("AAPL", "MSFT", 150.0)
    _coint_pair("JPM", "BAC", 100.0)
    _coint_pair("GS", "WFC", 110.0)
    _write_eod(wh_root, "XOM", dates, 90.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates)))))
    _write_eod(wh_root, "UNCL", dates, 75.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates)))))

    csv_path = wh_root / "seed_sectors.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "symbol,sic\n"
        "AAPL,3571\n"
        "MSFT,7372\n"
        "JPM,6021\n"
        "BAC,6021\n"
        "GS,6211\n"
        "WFC,6021\n"
        "XOM,2911\n",
        encoding="utf-8",
    )
    sec_df = sector_meta.build_sectors_from_csv(str(csv_path), exchange="US")
    wh.write_parquet_atomic(sec_df, sector_meta.sectors_parquet_path(str(wh_root), "US"))
    csv_path.unlink()

    rc = pit_universe.main(["--warehouse", str(wh_root), "--n", "20", "--asof", asof])
    assert rc == 0
    return asof


def _make_decks_test_app(
    tmp_path: Path,
    *,
    warehouse_dir: Path | None = None,
    allow_synthetic_examples: bool = True,
) -> tuple[FastAPI, BetaRuntime]:
    rt = BetaRuntime(
        data_dir=tmp_path / "data",
        warehouse_dir=warehouse_dir,
        card_secret=b"test-decks-secret-0123456789abcdef",
        allow_synthetic_examples=allow_synthetic_examples,
        rate_limit_enabled=False,
    )

    def _json(payload: dict[str, Any], status_code: int = 200) -> JSONResponse:
        guard_api_payload(payload, extra_symbols=rt.catalog.forbidden_symbols)
        return JSONResponse(content=payload, status_code=status_code)

    async def _require_user(request: Request):
        auth_hdr = request.headers.get("authorization", "").strip()
        tok = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else None
        user = await rt.afast(rt.auth.resolve_session, tok)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        return user

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            rt.close()

    app = FastAPI(lifespan=lifespan)
    app.state.runtime = rt
    app.include_router(
        build_decks_router(
            rt,
            require_user=_require_user,
            json_responder=_json,
            require_json_ct=_require_json_content_type,
        )
    )
    return app, rt


def _create_user(rt: BetaRuntime, email: str) -> tuple[str, dict[str, str]]:
    inv = rt.fast_call(rt.auth.create_invite, wave="wave-1", max_uses=1)
    user, token, _ = rt.fast_call(
        rt.auth.signup,
        email=email,
        password="strong-test-password-123",
        invite_code=inv["code"],
        tos_accepted=True,
    )
    return user.user_id, {"Authorization": f"Bearer {token}"}


def _mint_card(
    rt: BetaRuntime,
    *,
    owner_handle: str,
    family: str,
    scope_id: str,
    params: dict[str, Any],
    connection_key: str,
    horizon_years: int,
    vintage: str = "synthetic-example-v1",
    tier_stats: tuple[float, float, float] = (0.98, 4.2, 0.005),
) -> Any:
    def _do():
        trial = rt.ledger.register(
            family=family,
            scope_id=scope_id,
            params=params,
            data_vintage_hash=vintage,
            provenance="user_initiated",
            discoverer_handle=owner_handle,
        )
        dsr_v, t_v, p_v = tier_stats
        return rt.card_layer.cards.mint(
            trial_id=trial.trial_id,
            family=family,
            scope_id=scope_id,
            config_hash=trial.config_hash,
            data_vintage_hash=vintage,
            survivor_class="validated-green",
            owner_handle=owner_handle,
            dsr=dsr_v,
            t_net_full=t_v,
            p_perm=p_v,
            s4_pass=True,
            s5_pass=True,
            connection_key=connection_key,
            horizon_years=horizon_years,
            history_status="full_depth",
            available_horizons=(5, 10, 15, 25),
            t_net=t_v,
        )

    return rt.engine_call(_do)


def _assert_no_leaks(body: dict[str, Any], *, forbidden_symbols: set[str]) -> None:
    raw = json.dumps(body)
    assert "sr_ann" not in raw
    assert "params_json" not in raw
    assert "gross" not in body
    assert "net" not in body
    assert "returns" not in body
    for key in ("deck", "s6"):
        if isinstance(body.get(key), dict):
            assert "sr_ann" not in body[key]
            if isinstance(body[key].get("s6_summary"), dict):
                assert "sr_ann" not in body[key]["s6_summary"]
    guard_api_payload(body, extra_symbols=forbidden_symbols)


def test_buckets_grid_and_eligible_counts(tmp_path: Path):
    app, rt = _make_decks_test_app(tmp_path)
    with TestClient(app) as tc:
        uid, hdr = _create_user(rt, "buckets@example.com")

        # Two regular pairs cards sharing the SAME connection_key across 5Y and 10Y
        _mint_card(
            rt,
            owner_handle=uid,
            family="pairs",
            scope_id="synthetic_horizon_5y",
            params={"preset": "example-pair-cointegrated", "formation": 60, "open_z": 2.0, "close_z": 0.5},
            connection_key="conn-shared-1",
            horizon_years=5,
        )
        _mint_card(
            rt,
            owner_handle=uid,
            family="pairs",
            scope_id="synthetic_horizon_10y",
            params={"preset": "example-pair-cointegrated", "formation": 60, "open_z": 2.0, "close_z": 0.5},
            connection_key="conn-shared-1",
            horizon_years=10,
        )
        # Duplicate spec at 5Y -> ghost card (must be excluded from eligible counts)
        ghost = _mint_card(
            rt,
            owner_handle=uid,
            family="pairs",
            scope_id="synthetic_horizon_5y",
            params={"preset": "example-pair-cointegrated", "formation": 60, "open_z": 2.0, "close_z": 0.5},
            connection_key="conn-shared-1",
            horizon_years=5,
        )
        assert ghost.kind == "ghost"
        # One lead_lag card at 5Y
        _mint_card(
            rt,
            owner_handle=uid,
            family="lead_lag",
            scope_id="synthetic_horizon_5y",
            params={"preset": "example-lead-lag-directed", "lag_bars": 1, "formation": 120, "open_z": 1.5},
            connection_key="conn-ll-1",
            horizon_years=5,
        )

        r = tc.get("/api/decks/buckets", headers=hdr)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["ok"] is True
        assert data["sizes"] == list(cfg.DECK_BUCKET_SIZES)
        assert data["sectors"] == ["all", *GICS_SECTORS]
        assert data["families"] == ["pairs", "lead_lag"]
        assert data["horizons"] == ["mixed", "5y", "10y", "15y", "25y"]
        assert "synthetic_horizon_5y" in data["scopes"]
        assert data["telemetry_caveat"] == deck_copy.deck_telemetry_caveat(handle=uid)
        assert data["custom_warning"] == deck_copy.deck_custom_warning(handle=uid)
        assert data["cards_are_candidates"] == deck_copy.cards_are_candidates_line(handle=uid)
        assert data["decks_glossary"] == deck_copy.deck_glossary(handle=uid)
        # Shared connection_key counts once in mixed, once in 5y, once in 10y; ghost excluded.
        assert data["eligible_counts"]["mixed"] == {"pairs": 1, "lead_lag": 1, "mixed_families": 2}
        assert data["eligible_counts"]["5y"] == {"pairs": 1, "lead_lag": 1, "mixed_families": 2}
        assert data["eligible_counts"]["10y"] == {"pairs": 1, "lead_lag": 0, "mixed_families": 1}


def test_ranked_deck_synthetic_register_s6_and_face(tmp_path: Path):
    app, rt = _make_decks_test_app(tmp_path)
    with TestClient(app) as tc:
        uid, hdr = _create_user(rt, "synth@example.com")

        # Mint 5 unique-connection regular synthetic cards (mix of pairs & lead_lag)
        for idx, (fam, form, oz, preset) in enumerate([
            ("pairs", 40, 1.5, "example-pair-cointegrated"),
            ("pairs", 60, 2.0, "example-pair-cointegrated"),
            ("pairs", 80, 2.5, "example-pair-cointegrated"),
            ("lead_lag", 60, 1.0, "example-lead-lag-directed"),
            ("lead_lag", 120, 1.5, "example-lead-lag-directed"),
        ]):
            params: dict[str, Any] = {"preset": preset, "formation": form, "open_z": oz}
            if fam == "pairs":
                params["close_z"] = 0.5
            else:
                params["lag_bars"] = 1
            _mint_card(
                rt,
                owner_handle=uid,
                family=fam,
                scope_id="synthetic_horizon_5y",
                params=params,
                connection_key=f"conn-synth-{idx}",
                horizon_years=5,
            )

        r = tc.post(
            "/api/decks/ranked",
            json={
                "scope_id": "synthetic_horizon_5y",
                "size": 5,
                "sector": "all",
                "family_mix": ["pairs", "lead_lag"],
                "horizon": "5y",
                "run_s6": True,
            },
            headers=hdr,
        )
        assert r.status_code == 200, r.text
        body = r.json()
        _assert_no_leaks(body, forbidden_symbols=set(rt.catalog.forbidden_symbols))
        deck = body["deck"]
        s6 = body["s6"]
        assert deck["kind"] == "ranked"
        assert deck["shareable"] is True
        assert deck["size"] == 5
        assert deck["effective_horizon_years"] == 5
        assert deck["horizon_label"] == "pure 5Y deck"
        assert deck["rank"] in ("F", "D", "C", "B", "A", "S")
        assert s6["pbo_computed"] is True
        assert s6["pbo_S"] == cfg.horizon_cscv_s("synthetic_horizon_5y")
        assert s6["T_scope"] == cfg.scope_T("synthetic_horizon_5y")
        assert s6["cost_source"] == "data_estimate"
        assert s6["rebalance_cadence"] == cfg.S6_REBALANCE_CADENCE
        assert s6["informational_only"] is False
        assert deck["s6_summary"] == s6

        # Re-run S6 via POST /api/decks/{deck_id}/run-s6
        r2 = tc.post(f"/api/decks/{deck['deck_id']}/run-s6", headers=hdr)
        assert r2.status_code == 200, r2.text
        _assert_no_leaks(r2.json(), forbidden_symbols=set(rt.catalog.forbidden_symbols))

        # Inspect shareable deck face
        rf = tc.get(f"/api/decks/{deck['deck_id']}/face", headers=hdr)
        assert rf.status_code == 200, rf.text
        fbody = rf.json()
        _assert_no_leaks(fbody, forbidden_symbols=set(rt.catalog.forbidden_symbols))
        face = fbody["face"]
        assert face["bucket"] == "n5_all_lead_lag_pairs_5y"
        assert face["horizon_label"] == "pure 5Y deck"
        assert face["watermark"]["handle"] == uid
        assert "sr_ann" not in face["stage_stats"]


def test_ranked_deck_warehouse_zero_leaks_and_sector_isolation(tmp_path: Path):
    wh_root = tmp_path / "warehouse"
    _seed_warehouse(wh_root, n_bars=2900)
    app, rt = _make_decks_test_app(tmp_path, warehouse_dir=wh_root)
    forbidden = set(rt.catalog.forbidden_symbols) | {"AAPL", "MSFT", "JPM", "BAC", "GS", "WFC", "XOM", "UNCL"}

    with TestClient(app) as tc:
        uid, hdr = _create_user(rt, "wh@example.com")
        vintage = rt.catalog._wh_vintage

        specs = [
            ("pairs", {"pair": ["AAPL", "MSFT"], "formation": 60, "open_z": 2.0, "close_z": 0.5}, 5),
            ("pairs", {"pair": ["JPM", "BAC"], "formation": 60, "open_z": 2.0, "close_z": 0.5}, 5),
            ("pairs", {"pair": ["GS", "WFC"], "formation": 60, "open_z": 2.0, "close_z": 0.5}, 5),
            ("pairs", {"pair": ["AAPL", "UNCL"], "formation": 60, "open_z": 2.0, "close_z": 0.5}, 5),
            ("lead_lag", {"leader": "JPM", "follower": "BAC", "lag_bars": 1, "formation": 120, "open_z": 1.5}, 10),
        ]
        for idx, (fam, params, hy) in enumerate(specs):
            scope = cfg.horizon_scope_for_years(hy)
            _mint_card(
                rt,
                owner_handle=uid,
                family=fam,
                scope_id=scope,
                params=params,
                connection_key=f"conn-wh-{idx}",
                horizon_years=hy,
                vintage=vintage,
            )

        # Unclassified / technology / mixed-sector cards must NOT sneak into financials bucket
        r_sec = tc.post(
            "/api/decks/ranked",
            json={
                "scope_id": "horizon_5y_top1k",
                "size": 5,
                "sector": "financials",
                "family_mix": ["pairs", "lead_lag"],
                "horizon": "mixed",
            },
            headers=hdr,
        )
        assert r_sec.status_code == 400, r_sec.text
        _assert_no_leaks(r_sec.json(), forbidden_symbols=forbidden)

        # Mixed-horizon size=5 ranked deck across 5Y and 10Y warehouse cards resolves eff_h = 5
        r_ok = tc.post(
            "/api/decks/ranked",
            json={
                "scope_id": "horizon_10y_top1k",
                "size": 5,
                "sector": "all",
                "family_mix": ["pairs", "lead_lag"],
                "horizon": "mixed",
                "run_s6": True,
            },
            headers=hdr,
        )
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        _assert_no_leaks(body, forbidden_symbols=forbidden)
        deck = body["deck"]
        s6 = body["s6"]
        assert deck["effective_horizon_years"] == 5
        assert deck["horizon_label"] == "mixed deck — tested over 5Y"
        assert s6["effective_scope_id"] == "horizon_5y_top1k"
        assert s6["T_scope"] == cfg.scope_T("horizon_5y_top1k")
        assert s6["cost_source"] == "data_estimate"
        assert s6["pbo_computed"] is True

        # Listing decks and fetching face must also contain zero leaks
        rl = tc.get("/api/decks", headers=hdr)
        assert rl.status_code == 200
        _assert_no_leaks(rl.json(), forbidden_symbols=forbidden)

        rf = tc.get(f"/api/decks/{deck['deck_id']}/face", headers=hdr)
        assert rf.status_code == 200, rf.text
        _assert_no_leaks(rf.json(), forbidden_symbols=forbidden)

        # Confirm public compliance guard rejects a real ticker if injected
        with pytest.raises(ComplianceError):
            guard_api_payload({"ok": True, "error": "AAPL leaked"}, extra_symbols=forbidden)


def test_custom_deck_duplicate_connection_rejected_and_face_refused(tmp_path: Path):
    app, rt = _make_decks_test_app(tmp_path)
    with TestClient(app) as tc:
        uid, hdr = _create_user(rt, "custom@example.com")

        c5_a = _mint_card(
            rt,
            owner_handle=uid,
            family="pairs",
            scope_id="synthetic_horizon_5y",
            params={"preset": "example-pair-cointegrated", "formation": 60, "open_z": 2.0, "close_z": 0.5},
            connection_key="conn-dup",
            horizon_years=5,
        )
        c10_a = _mint_card(
            rt,
            owner_handle=uid,
            family="pairs",
            scope_id="synthetic_horizon_10y",
            params={"preset": "example-pair-cointegrated", "formation": 60, "open_z": 2.0, "close_z": 0.5},
            connection_key="conn-dup",
            horizon_years=10,
        )
        c5_b = _mint_card(
            rt,
            owner_handle=uid,
            family="lead_lag",
            scope_id="synthetic_horizon_5y",
            params={"preset": "example-lead-lag-directed", "lag_bars": 1, "formation": 120, "open_z": 1.5},
            connection_key="conn-other",
            horizon_years=5,
        )

        # Reject duplicate connection_key across 5Y and 10Y
        r_dup = tc.post(
            "/api/decks/custom",
            json={
                "scope_id": "synthetic_horizon_10y",
                "member_card_ids": [c5_a.card_id, c10_a.card_id],
            },
            headers=hdr,
        )
        assert r_dup.status_code == 400, r_dup.text

        # Register valid custom deck with run_s6=True -> rank stays None, unshareable
        r_ok = tc.post(
            "/api/decks/custom",
            json={
                "scope_id": "synthetic_horizon_10y",
                "member_card_ids": [c10_a.card_id, c5_b.card_id],
                "run_s6": True,
            },
            headers=hdr,
        )
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        _assert_no_leaks(body, forbidden_symbols=set(rt.catalog.forbidden_symbols))
        deck = body["deck"]
        assert deck["kind"] == "custom"
        assert deck["rank"] is None
        assert deck["shareable"] is False
        assert deck["effective_horizon_years"] == 5
        assert body["s6"]["informational_only"] is True

        # /face refuses custom decks with HTTP 403 and verbatim custom warning
        rf = tc.get(f"/api/decks/{deck['deck_id']}/face", headers=hdr)
        assert rf.status_code == 403
        assert rf.json()["error"] == deck_copy.deck_custom_warning(handle=uid)


def test_ownership_enforcement_and_cross_user_isolation(tmp_path: Path):
    app, rt = _make_decks_test_app(tmp_path)
    with TestClient(app) as tc:
        uid_a, hdr_a = _create_user(rt, "owner-a@example.com")
        _uid_b, hdr_b = _create_user(rt, "owner-b@example.com")

        card_ids_a = []
        for idx in range(5):
            c = _mint_card(
                rt,
                owner_handle=uid_a,
                family="pairs",
                scope_id="synthetic_horizon_5y",
                params={"preset": "example-pair-cointegrated", "formation": 40 + idx * 10, "open_z": 2.0, "close_z": 0.5},
                connection_key=f"conn-a-{idx}",
                horizon_years=5,
            )
            card_ids_a.append(c.card_id)

        r_a = tc.post(
            "/api/decks/ranked",
            json={
                "scope_id": "synthetic_horizon_5y",
                "size": 5,
                "sector": "all",
                "family_mix": ["pairs"],
                "horizon": "5y",
            },
            headers=hdr_a,
        )
        assert r_a.status_code == 200, r_a.text
        deck_id_a = r_a.json()["deck"]["deck_id"]

        # User B sees zero decks and cannot build a ranked deck from User A's cards
        assert tc.get("/api/decks", headers=hdr_b).json()["decks"] == []
        r_b_rank = tc.post(
            "/api/decks/ranked",
            json={
                "scope_id": "synthetic_horizon_5y",
                "size": 5,
                "sector": "all",
                "family_mix": ["pairs"],
                "horizon": "5y",
            },
            headers=hdr_b,
        )
        assert r_b_rank.status_code == 400

        # User B cannot build custom deck with User A's card, run S6 on User A's deck, or view face
        r_b_cust = tc.post(
            "/api/decks/custom",
            json={"scope_id": "synthetic_horizon_5y", "member_card_ids": [card_ids_a[0]]},
            headers=hdr_b,
        )
        assert r_b_cust.status_code == 404
        assert tc.post(f"/api/decks/{deck_id_a}/run-s6", headers=hdr_b).status_code == 404
        assert tc.get(f"/api/decks/{deck_id_a}/face", headers=hdr_b).status_code == 404


def test_decks_flag_off_fail_closed_503(tmp_path: Path, monkeypatch):
    app, rt = _make_decks_test_app(tmp_path)
    with TestClient(app) as tc:
        _uid, hdr = _create_user(rt, "flagoff@example.com")
        monkeypatch.setenv("SIFT_DECKS_V4_2", "0")
        flags.reset()

        assert tc.get("/api/decks/buckets", headers=hdr).status_code == 503
        assert tc.get("/api/decks", headers=hdr).status_code == 503
        assert (
            tc.post(
                "/api/decks/ranked",
                json={"scope_id": "synthetic_horizon_5y", "size": 5},
                headers=hdr,
            ).status_code
            == 503
        )
        assert (
            tc.post(
                "/api/decks/custom",
                json={"scope_id": "synthetic_horizon_5y", "member_card_ids": ["card-deadbeef"]},
                headers=hdr,
            ).status_code
            == 503
        )
        assert tc.post("/api/decks/deck-0123456789abcdef/run-s6", headers=hdr).status_code == 503
        assert tc.get("/api/decks/deck-0123456789abcdef/face", headers=hdr).status_code == 503

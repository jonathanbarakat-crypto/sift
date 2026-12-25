"""Fail-closed compliance guards for SIFT beta HTTP API & SSE responses.

Enforces v3 §12, v4.1 §6, and v4.2 §5 hard rules on every serialized
response payload leaving the server:

1. Zero raw market data (no prices, bars, OHLCV, volume, params_json).
2. Zero tickers (ticker-shaped tokens [A-Z]{2,5}, plus case-insensitive
   matching against any active warehouse symbols — fail closed).
3. Zero directional calls or P&L/return/profit/value keys.
4. Copy discipline: EVERY non-identifier string field (including `error`,
   `message`, `description`, `verdict_copy`, `explainer`, `label`, ...) is
   scanned by `assert_copy_clean`; mandated legal-clause fields pass
   `_assert_legal_clause_clean`.
5. Zero email PII outside auth inputs (telemetry and analytics exports
   refuse any email-shaped value or email key).
6. ComplianceError NEVER exposes raw offending tokens in public HTTP/log
   messages (prevents echoing blocked tickers/phrases back to callers).
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any

from data.sectors import SECTOR_BUCKETS
from data.security_type import strip_exchange_suffix
from sift.cards import copy as card_copy
from sift.cards.events import FORBIDDEN_PAYLOAD_KEYS as _EVENT_FORBIDDEN_KEYS

EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]{2,}")
_TICKER_RE = re.compile(r"\b[A-Z]{2,5}(?:\.[A-Z]{1,2})?\b")

# Minimal protocol/domain whitelist matching sift/cards/face.py + events.py.
# Kept intentionally narrow so real US stock tickers (AAPL, MSFT, JPM, ON, IT,
# BE, AN, ...) are NEVER whitelisted.
_RESPONSE_WHITELIST = frozenset({
    "SIFT",
    "JSON",
    "UTC",
    "API",
    "RSS",
    "HMAC",
    "DSR",
    "PBO",
    "FIFO",
    "PNG",
    "SSE",
    "US",
    "NO",
    "ID",
    "TS",
    "PL",
})

# Keys that must NEVER appear in any beta API response payload.
FORBIDDEN_RESPONSE_KEYS = frozenset(
    set(_EVENT_FORBIDDEN_KEYS)
    | {
        "price",
        "prices",
        "ohlcv",
        "open",
        "high",
        "low",
        "close",
        "adjusted_close",
        "volume",
        "dollar_volume",
        "bars",
        "raw_bars",
        "params_json",
        "gamma",
        "gamma_hat",
        "gamma_true",
        "phi_leader",
        "phi_follower",
        "password",
        "password_hash",
        "token_hash",
        "invite_code_hash",
        "secret",
        "connection_key",
    }
)

# Fields carrying mandated negated legal clauses (already guard-checked by
# sift/cards/copy.py::_assert_legal_clause_clean or face.py disclaimer).
_LEGAL_CLAUSE_FIELDS = frozenset({
    "statement",
    "tos_acceptance",
    "cards_are_candidates",
    "candidates_line",
    "disclaimer",
    "privacy_note",
})

# Identifier / machine-token fields that are NOT English prose. Instead of
# blindly exempting arbitrary values from ticker scans, every field here is
# validated strictly against either a fixed machine-enum allowlist or a strict
# opaque-ID format regex before exempting it from warehouse-symbol substring
# scans and English copy checks (fail-closed on any unexpected value).
_VALID_SUBSPACE_SEGMENTS = frozenset(
    {"all", "direct", "synthetic", "unclassified"} | set(SECTOR_BUCKETS)
)

_ENUM_FIELD_ALLOWLISTS: dict[str, frozenset[str]] = {
    "mining_mode": frozenset({"direct", "anchored", "uniform_random", "example"}),
    "mining_modes": frozenset({"direct", "anchored", "uniform_random", "example"}),
    "survivor_class": frozenset({
        "none",
        "on-watch-amber",
        "on-watch-amber-s4-evidence",
        "on-watch-amber-s3-evidence",
        "validated-green",
    }),
    "history_status": frozenset({
        "ok",
        "full_depth",
        "listing_limited",
        "deeper_available",
        "insufficient",
        "active",
        "delisted",
        "unknown",
    }),
    "horizon_badge": frozenset({"5Y", "10Y", "15Y", "25Y"}),
    "verdict": frozenset({"pending", "killed", "survivor"}),
    "status": frozenset({
        "running",
        "completed",
        "failed",
        "pending",
        "pass",
        "fail",
        "ok",
        "skipped",
    }),
    "s5_status": frozenset({"pending", "pass", "fail", "skipped"}),
    "stage": frozenset({"s0", "s1", "s2", "s3", "s4", "s5", "s6"}),
    "stages_passed": frozenset({"s0", "s1", "s2", "s3", "s4", "s5", "s6"}),
    "killed_at": frozenset({"s0", "s1", "s2", "s3", "s4", "s5", "screen", "bronze_floor_not_met"}),
    "ceremony_segment": frozenset({"flicker", "amber_control", "s5_validation"}),
    "family": frozenset({"pairs", "lead_lag", "deck"}),
    "allowed_families": frozenset({"pairs", "lead_lag"}),
    "kind": frozenset({"regular", "ghost", "ranked", "custom"}),
    "rank": frozenset({"F", "D", "C", "B", "A", "S"}),
    "horizon": frozenset({"mixed", "5y", "10y", "15y", "25y"}),
    "horizon_bucket": frozenset({"mixed", "5y", "10y", "15y", "25y"}),
    "family_mix": frozenset({"pairs", "lead_lag", "custom"}),
    "sector": frozenset({"all", "unclassified"} | set(SECTOR_BUCKETS)),
    "channel": frozenset({"email", "rss", "api"}),
    "outcome": frozenset({
        "granted",
        "denied_prereq",
        "denied_ratelimit",
        "denied_unverifiable",
        "flagged",
        "revoked",
    }),
    "reason": frozenset({
        "honeypot_account",
        "velocity_cluster",
        "device_ratelimit",
        "unverifiable_post",
    }),
    "cost_source": frozenset({"conservative_bound", "data_estimate"}),
    "half_spread_proxy": frozenset({
        "max(liquidity_concentration, dispersion)",
        "liquidity_concentration",
        "dispersion",
        "conservative_bound",
    }),
    "tier": frozenset({"bronze", "silver", "gold", "platinum"}),
    "decayed_from": frozenset({"bronze", "silver", "gold", "platinum"}),
    "vault_state": frozenset({
        "vault",
        "archive",
        "pooled",
        "unassigned",
        "active",
        "inactive",
    }),
    "state": frozenset({
        "vault",
        "archive",
        "pooled",
        "unassigned",
        "active",
        "inactive",
        "pending",
        "running",
        "completed",
        "failed",
    }),
    "band": frozenset({"compressed", "normal", "stretched", "unavailable"}),
    "anchor_role": frozenset({"slot_a", "slot_b", "leader", "follower"}),
    "anchor_sector": frozenset({"all", "unclassified"} | set(SECTOR_BUCKETS)),
    "sector_bucket": frozenset(
        {
            "all",
            "unclassified",
            "cross_sectional_pairs_aggregate",
            "directed_lead_lag_aggregate",
            "diversified_multi_sector",
            "sector_neutral_aggregate",
        }
        | set(SECTOR_BUCKETS)
    ),
    "bucket": frozenset(
        {
            "all",
            "unclassified",
            "cross_sectional_pairs_aggregate",
            "directed_lead_lag_aggregate",
            "diversified_multi_sector",
            "sector_neutral_aggregate",
        }
        | set(SECTOR_BUCKETS)
    ),
    "provenance": frozenset({
        "user_initiated",
        "operator_sweep",
        "peer_retest",
        "system",
        "research",
        "synthetic",
    }),
    "data_source": frozenset({
        "synthetic_example",
        "warehouse",
        "pit_warehouse",
        "eodhd",
        "eodhd_pit",
    }),
    "scope_id": frozenset({
        "free_1y_top1k",
        "free_5y_top1k",
        "pro_full",
        "registry_depth",
        "research_5y_top1k",
        "synthetic_1y",
        "synthetic_5y",
        "synthetic_horizon_5y",
        "synthetic_horizon_10y",
        "synthetic_horizon_15y",
        "synthetic_horizon_25y",
        "synthetic_registry_depth",
        "horizon_5y_top1k",
        "horizon_10y_top1k",
        "horizon_15y_top1k",
        "horizon_25y_top1k",
    }),
    "default_scope": frozenset({
        "free_1y_top1k",
        "free_5y_top1k",
        "pro_full",
        "registry_depth",
        "research_5y_top1k",
        "synthetic_1y",
        "synthetic_5y",
        "synthetic_horizon_5y",
        "synthetic_horizon_10y",
        "synthetic_horizon_15y",
        "synthetic_horizon_25y",
        "synthetic_registry_depth",
        "horizon_5y_top1k",
        "horizon_10y_top1k",
        "horizon_15y_top1k",
        "horizon_25y_top1k",
    }),
    "allowed_scopes": frozenset({
        "free_1y_top1k",
        "free_5y_top1k",
        "pro_full",
        "registry_depth",
        "research_5y_top1k",
        "synthetic_1y",
        "synthetic_5y",
        "synthetic_horizon_5y",
        "synthetic_horizon_10y",
        "synthetic_horizon_15y",
        "synthetic_horizon_25y",
        "synthetic_registry_depth",
        "horizon_5y_top1k",
        "horizon_10y_top1k",
        "horizon_15y_top1k",
        "horizon_25y_top1k",
    }),
    "effective_scope_id": frozenset({
        "free_1y_top1k",
        "free_5y_top1k",
        "pro_full",
        "registry_depth",
        "research_5y_top1k",
        "synthetic_1y",
        "synthetic_5y",
        "synthetic_horizon_5y",
        "synthetic_horizon_10y",
        "synthetic_horizon_15y",
        "synthetic_horizon_25y",
        "synthetic_registry_depth",
        "horizon_5y_top1k",
        "horizon_10y_top1k",
        "horizon_15y_top1k",
        "horizon_25y_top1k",
    }),
    "id": _VALID_SUBSPACE_SEGMENTS,
    "mode": frozenset({
        "direct",
        "anchored",
        "uniform_random",
        "example",
        "all",
        "symbol",
        "random",
        "pit_manifest",
        "pit_parquet",
        "eod_fallback",
        "synthetic",
        "none",
    }),
    "level": frozenset({"aggregate"}),
    "service": frozenset({"sift-beta"}),
    "source": frozenset({
        "sift.cards.copy + sift.decks.copy (cards_v4_1 + decks_v4_2)",
        "static fallback (cards_v4_1 off)",
        "landing",
    }),
    "tos_version": frozenset({"beta-v1-day1"}),
    "content_type": frozenset({"image/png", "application/json", "text/event-stream"}),
    "encoding": frozenset({"base64", "utf-8"}),
}

_OPAQUE_ID_REGEXES: dict[str, re.Pattern[str]] = {
    "user_id": re.compile(r"^(?:u-[0-9a-f]{4,64}|operator)$"),
    "handle": re.compile(r"^(?:u-[0-9a-f]{4,64}|operator|public)$"),
    "deck_id": re.compile(r"^deck-[0-9a-f]{16,64}$"),
    "member_card_ids": re.compile(r"^card-[0-9a-f]{4,64}(?::g\d+)?$"),
    "rss_token": re.compile(r"^rss_[A-Za-z0-9_-]{16,96}$"),
    "feed_url": re.compile(r"^/api/feeds/rss/rss_[A-Za-z0-9_-]{16,96}$"),
    "share_url": re.compile(r"^/cards/card-[0-9a-f]{4,64}(?::g\d+)?/face$"),
    "png_url": re.compile(
        r"^/api/(?:public/)?cards/card-[0-9a-f]{4,64}(?::g\d+)?/face\.png(?:\?scale=[12])?$"
    ),
    "attribution_tag": re.compile(r"^#SIFT$"),
    "webhook_url": re.compile(
        r"^https?://[a-z0-9.-]+(?::\d{1,5})?(?:/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?$"
    ),
    "session_token": re.compile(r"^[A-Za-z0-9_-]{24,128}$"),
    "run_id": re.compile(r"^run-(?:[0-9a-f]{6,48}|orphan-\d+)$"),
    "trial_id": re.compile(r"^trial-[0-9a-z-]{1,64}$"),
    "card_id": re.compile(r"^card-[0-9a-f]{4,64}(?::g\d+)?$"),
    "connection_id": re.compile(r"^conn-(?:v\d+-)?[0-9a-f]{6,64}$"),
    "connection_group_key": re.compile(r"^cgrp-v\d+-[0-9a-f]{6,64}$"),
    "removed": re.compile(r"^conn-(?:v\d+-)?[0-9a-f]{6,64}$"),
    "candidate_id": re.compile(
        r"^(?:example-(?:pair|lead-lag)-[a-z0-9-]+|slot-(?:direct|anchored|uniform_random)|cand-[0-9a-f]{6,64}|wh-[0-9a-f]{6,64})$"
    ),
    "stream_url": re.compile(r"^/api/mining/runs/run-(?:[0-9a-f]{6,48}|orphan-\d+)/stream$"),
    "poll_url": re.compile(r"^/api/mining/runs/run-(?:[0-9a-f]{6,48}|orphan-\d+)$"),
    "config_hash": re.compile(r"^[0-9a-f]{16,64}$"),
    "config_commitment": re.compile(r"^[0-9a-f]{16,64}$"),
    "anchor_id_hmac": re.compile(r"^[0-9a-f]{16,64}$"),
    "data_vintage_hash": re.compile(r"^(?:[0-9a-f]{16,64}|synthetic-example-v\d+)$"),
    "asof": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
}

_OPAQUE_ID_FIELDS = frozenset(
    {"subspace_filter"} | set(_ENUM_FIELD_ALLOWLISTS) | set(_OPAQUE_ID_REGEXES)
)

# Exact keys allowed to carry base64 PNG strings (already guarded at draw time
# inside sift/cards/render.py). Never skip arbitrary *_b64 keys or nested dicts.
_PNG_B64_KEYS = frozenset({
    "png_2x_b64",
    "png_1x_b64",
})


class ComplianceError(Exception):
    """Fail-closed response or telemetry compliance violation.

    `public_message` is a static, non-leaking message safe for HTTP responses
    and logs (never reflects offending tickers, phrases, or PII).
    """

    public_message = "Response blocked by compliance guard."

    def __init__(self, reason: str, *, rule: str = "compliance_violation"):
        super().__init__(reason)
        self.rule = rule


def assert_no_email_pii(obj: Any, *, path: str = "$") -> None:
    """Reject any email key or email-shaped string inside `obj`."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if "email" in kl:
                raise ComplianceError(
                    f"forbidden PII key at {path}", rule="email_key"
                )
            assert_no_email_pii(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_email_pii(item, path=f"{path}[{idx}]")
    elif isinstance(obj, str) and EMAIL_RE.search(obj):
        raise ComplianceError(
            f"email-shaped PII detected at {path}", rule="email_value"
        )


def _validate_subspace_filter(value: str) -> bool:
    if value in _VALID_SUBSPACE_SEGMENTS:
        return True
    if "_x_" in value:
        parts = value.split("_x_")
        return len(parts) == 2 and all(p in _VALID_SUBSPACE_SEGMENTS for p in parts)
    return False


_DECK_BUCKET_LABEL_RE = re.compile(
    r"^(?:n(?:5|10|20|50|100)_[a-z0-9_]+|custom_n\d+)$"
)


def _validate_machine_token(key_name: str | None, value: str, path: str) -> bool:
    """Validate structured machine enums and opaque IDs fail-closed.

    Returns ``True`` if `key_name` is a validated machine field (allowing callers
    to bypass prose/warehouse-symbol substring checks that would collide with
    lowercase tokens like ``all``, ``it``, ``on``, ``conn-...``, ``run-...``).
    Raises :class:`ComplianceError` if a machine field contains an unexpected
    or non-conforming token.
    """
    # Glossary tooltips map human terms (including "tier" and "bucket") to
    # English prose — never treat glossary values as machine enum tokens.
    if ".glossary." in path or ".decks_glossary." in path:
        return False
    if key_name == "bucket":
        if value in _ENUM_FIELD_ALLOWLISTS["bucket"] or _DECK_BUCKET_LABEL_RE.match(value):
            return True
        raise ComplianceError(
            f"invalid enum token at {path}", rule="invalid_machine_token"
        )
    if key_name == "subspace_filter":
        if not _validate_subspace_filter(value):
            raise ComplianceError(
                f"invalid subspace_filter token at {path}", rule="invalid_machine_token"
            )
        return True
    if key_name in _ENUM_FIELD_ALLOWLISTS:
        if value not in _ENUM_FIELD_ALLOWLISTS[key_name]:
            raise ComplianceError(
                f"invalid enum token at {path}", rule="invalid_machine_token"
            )
        return True
    if key_name in _OPAQUE_ID_REGEXES:
        if not _OPAQUE_ID_REGEXES[key_name].match(value):
            raise ComplianceError(
                f"invalid opaque id token at {path}", rule="invalid_machine_token"
            )
        return True
    return False


def assert_no_tickers(
    text: str,
    *,
    path: str = "$",
    extra_symbols: Collection[str] | None = None,
) -> None:
    """Fail closed if any unwhitelisted ticker-shaped token or known warehouse
    symbol appears in `text`."""
    for tok in _TICKER_RE.findall(text):
        if tok not in _RESPONSE_WHITELIST:
            raise ComplianceError(
                f"ticker-like token detected at {path}", rule="ticker_token"
            )
    if extra_symbols:
        # Mask sentence-initial English indefinite article "A <lowercase>" and
        # SIFT's exact canonical deck-grade phrases ("ranked F to S", "F-S rank",
        # "B — ...", "(F, D, C, B, A, S)") so real single-letter tickers
        # (A, B, C, D, F, S) still fail closed everywhere else while mandated
        # legal/deck UI copy never trips the warehouse guard.
        text_for_rank: str | None = None
        for sym in extra_symbols:
            clean = strip_exchange_suffix(str(sym)).strip()
            if not clean:
                continue
            if len(clean) == 1:
                upper_c = clean.upper()
                hay = text
                if upper_c in ("A", "B", "C", "D", "F", "S"):
                    if text_for_rank is None:
                        t = re.sub(r"(^|[.!?]\s+)A(?=\s+[a-z])", r"\1 ", text)
                        t = re.sub(r"\branked\s+F\s+to\s+S\b", "ranked   to  ", t)
                        t = re.sub(
                            r"(^|\s)[FDCBAS](?=\s+—\s+)", r"\1 ", t
                        )
                        t = re.sub(
                            r"\bF[–-]S(?=\s+(?:rank|evidence\s+ranks?)\b)",
                            "   ",
                            t,
                        )
                        t = re.sub(
                            r"\(F,\s*D,\s*C,\s*B,\s*A,\s*S\)",
                            "( ,  ,  ,  ,  ,  )",
                            t,
                        )
                        text_for_rank = t
                    hay = text_for_rank
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(upper_c)}(?![A-Za-z0-9_])", hay):
                    raise ComplianceError(
                        f"warehouse symbol detected at {path}", rule="warehouse_symbol"
                    )
            elif len(clean) <= 3:
                # Short 2-3 char tickers (ALL, IT, ON, DO, RUN, NOW, LOW, ...):
                # match case-sensitively in prose so lowercase/Title-case words
                # don't collide while uppercase tickers remain strictly blocked.
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(clean.upper())}(?![A-Za-z0-9_])", text):
                    raise ComplianceError(
                        f"warehouse symbol detected at {path}", rule="warehouse_symbol"
                    )
            else:
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(clean)}(?![A-Za-z0-9_])", text, re.IGNORECASE):
                    raise ComplianceError(
                        f"warehouse symbol detected at {path}", rule="warehouse_symbol"
                    )


def guard_api_payload(
    payload: Any,
    *,
    allow_email: bool = False,
    extra_symbols: Collection[str] | None = None,
    path: str = "$",
) -> Any:
    """Fail-closed compliance guard for every HTTP JSON / SSE payload.

    Checks:
    - No forbidden keys (tickers, raw prices, directions, P&L, secrets).
    - No ticker-shaped tokens or active warehouse symbols in string values
      (skipping only exact string blobs in `_PNG_B64_KEYS`).
    - Strict `assert_copy_clean` on EVERY non-identifier string field
      (including `error`, `message`, `description`, `detail`, `label`, ...),
      and `_assert_legal_clause_clean` on mandated legal clauses.
    - No email PII unless explicitly allowed (default False).
    """

    def _walk(obj: Any, cur_path: str, key_name: str | None = None) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                kl = ks.lower()
                if kl in FORBIDDEN_RESPONSE_KEYS:
                    raise ComplianceError(
                        f"forbidden response key at {cur_path}", rule="forbidden_key"
                    )
                if not allow_email and "email" in kl:
                    raise ComplianceError(
                        f"forbidden email key at {cur_path}", rule="email_key"
                    )
                # Only skip exact PNG base64 string blobs (never nested dicts/lists).
                if ks in _PNG_B64_KEYS and isinstance(v, str):
                    continue
                _walk(v, f"{cur_path}.{ks}", key_name=kl)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{cur_path}[{idx}]", key_name=key_name)
        elif isinstance(obj, str):
            if not allow_email and EMAIL_RE.search(obj):
                raise ComplianceError(
                    f"email-shaped PII detected at {cur_path}", rule="email_value"
                )
            if _validate_machine_token(key_name, obj, cur_path):
                return
            assert_no_tickers(obj, path=cur_path, extra_symbols=extra_symbols)
            if key_name in _LEGAL_CLAUSE_FIELDS:
                if key_name == "disclaimer":
                    if "does not trade" not in obj.lower():
                        raise ComplianceError(
                            f"invalid disclaimer at {cur_path}", rule="disclaimer"
                        )
                elif key_name == "privacy_note":
                    try:
                        card_copy.assert_copy_clean(obj)
                    except card_copy.CopyError as exc:
                        raise ComplianceError(
                            f"banned phrase at {cur_path}", rule="banned_phrase"
                        ) from exc
                else:
                    try:
                        card_copy._assert_legal_clause_clean(obj)
                    except card_copy.CopyError as exc:
                        raise ComplianceError(
                            f"banned phrase in legal clause at {cur_path}",
                            rule="banned_phrase",
                        ) from exc
            elif key_name not in _OPAQUE_ID_FIELDS:
                # Scan EVERY other string field (error, message, description,
                # verdict_copy, explainer, glossary entries, label, note, ...)
                try:
                    card_copy.assert_copy_clean(obj)
                except card_copy.CopyError as exc:
                    raise ComplianceError(
                        f"banned phrase at {cur_path}", rule="banned_phrase"
                    ) from exc

    _walk(payload, path)
    return payload


# Fields used by mining mode / subspace transparency (still checked for
# tickers, forbidden keys, and email PII — never bypasses ticker guard).
_PRIVATE_EXTRA_FORBIDDEN_KEYS = frozenset({
    "slope",
    "beta",
    "beta_hat",
    "beta_levels",
    "beta_true",
    "hedge_ratio",
    "z_signed",
    "signed_z",
    "spread_series",
    "residuals",
    "series",
    "prices_x",
    "prices_y",
})

PRIVATE_FORBIDDEN_KEYS = frozenset(FORBIDDEN_RESPONSE_KEYS | _PRIVATE_EXTRA_FORBIDDEN_KEYS)

_VALID_INSTRUMENT_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]{0,11}$")
_INSTRUMENT_SYMBOL_PATH_RE = re.compile(r"^\$\.private_spec\.instruments\[\d+\]\.symbol$")
_MAGNITUDE_KEYS = frozenset({"magnitude_z", "current_abs_z"})
_PRIVATE_ALLOWED_ROLES = frozenset({"leg", "leader", "follower", "anchor", "asset"})


def guard_owner_private_payload(
    payload: Any,
    *,
    allowed_symbols: Collection[str],
    extra_symbols: Collection[str] | None = None,
    max_instruments: int = 10,
    path: str = "$",
) -> Any:
    """Fail-closed compliance guard strictly for authenticated owner-only
    Private Spec responses (`/api/private/.../spec`, v4.2 §5.1).

    Preserves every red line except allowing the exact symbols of ONE owned
    trial/card inside `$.private_spec.instruments[i].symbol`:
    - Zero raw prices, OHLCV, volume, bars, or raw `params_json`.
    - Zero vendor-fitted slope / beta / hedge_ratio / spread_series.
    - Zero sign / direction / buy / sell / long / short / P&L / returns.
    - Zero negative `magnitude_z` / `current_abs_z` (magnitude only).
    - Zero email PII.
    - Zero banned phrases across every non-identifier string field.
    - Zero tickers or warehouse symbols anywhere OUTSIDE
      `$.private_spec.instruments[i].symbol`; inside that exact slot, every
      symbol MUST belong to `allowed_symbols` and `len(instruments) <= max_instruments`.
    """
    import math as _math

    allowed_set = frozenset(
        strip_exchange_suffix(str(s)).strip().upper()
        for s in allowed_symbols
        if strip_exchange_suffix(str(s)).strip()
    )

    if not isinstance(payload, dict) or "private_spec" not in payload:
        raise ComplianceError("missing private_spec container", rule="missing_private_spec")
    ps = payload["private_spec"]
    if not isinstance(ps, dict):
        raise ComplianceError("invalid private_spec container", rule="private_spec_shape")
    instruments = ps.get("instruments")
    if not isinstance(instruments, list) or len(instruments) > int(max_instruments):
        raise ComplianceError(
            "invalid or oversized private_spec.instruments",
            rule="private_instruments_limit",
        )
    wm = ps.get("watermark")
    if not isinstance(wm, dict) or wm.get("non_shareable") is not True:
        raise ComplianceError(
            "private_spec must carry watermark.non_shareable=True",
            rule="private_watermark",
        )
    disc = ps.get("disclaimer")
    if not isinstance(disc, str) or "does not trade" not in disc.lower() or "private" not in disc.lower():
        raise ComplianceError(
            "private_spec missing private non-trading disclaimer",
            rule="private_disclaimer",
        )

    def _walk(obj: Any, cur_path: str, key_name: str | None = None) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                kl = ks.lower()
                child_path = f"{cur_path}.{ks}"
                if kl == "symbol" and _INSTRUMENT_SYMBOL_PATH_RE.match(child_path):
                    if not isinstance(v, str):
                        raise ComplianceError(
                            f"non-string instrument symbol at {child_path}",
                            rule="private_symbol_type",
                        )
                    norm = v.strip().upper()
                    if not _VALID_INSTRUMENT_SYMBOL_RE.match(norm) or norm not in allowed_set:
                        raise ComplianceError(
                            f"unauthorized instrument symbol at {child_path}",
                            rule="unauthorized_symbol",
                        )
                    continue
                if kl in PRIVATE_FORBIDDEN_KEYS:
                    raise ComplianceError(
                        f"forbidden private response key at {cur_path}",
                        rule="forbidden_key",
                    )
                if "email" in kl:
                    raise ComplianceError(
                        f"forbidden email key at {cur_path}", rule="email_key"
                    )
                if kl in _MAGNITUDE_KEYS and v is not None:
                    if (
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not _math.isfinite(float(v))
                        or float(v) < 0.0
                    ):
                        raise ComplianceError(
                            f"invalid or signed magnitude at {child_path}",
                            rule="signed_magnitude",
                        )
                if kl == "role" and cur_path.startswith("$.private_spec.instruments["):
                    if not isinstance(v, str) or v not in _PRIVATE_ALLOWED_ROLES:
                        raise ComplianceError(
                            f"invalid instrument role at {child_path}",
                            rule="invalid_role",
                        )
                    continue
                _walk(v, child_path, key_name=kl)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{cur_path}[{idx}]", key_name=key_name)
        elif isinstance(obj, str):
            if EMAIL_RE.search(obj):
                raise ComplianceError(
                    f"email-shaped PII detected at {cur_path}", rule="email_value"
                )
            if _validate_machine_token(key_name, obj, cur_path):
                return
            assert_no_tickers(obj, path=cur_path, extra_symbols=extra_symbols)
            if key_name in _LEGAL_CLAUSE_FIELDS:
                if key_name == "disclaimer":
                    if "does not trade" not in obj.lower():
                        raise ComplianceError(
                            f"invalid disclaimer at {cur_path}", rule="disclaimer"
                        )
                    try:
                        card_copy._assert_legal_clause_clean(obj)
                    except card_copy.CopyError as exc:
                        raise ComplianceError(
                            f"banned phrase in disclaimer at {cur_path}",
                            rule="banned_phrase",
                        ) from exc
                elif key_name == "privacy_note":
                    try:
                        card_copy.assert_copy_clean(obj)
                    except card_copy.CopyError as exc:
                        raise ComplianceError(
                            f"banned phrase at {cur_path}", rule="banned_phrase"
                        ) from exc
                else:
                    try:
                        card_copy._assert_legal_clause_clean(obj)
                    except card_copy.CopyError as exc:
                        raise ComplianceError(
                            f"banned phrase in legal clause at {cur_path}",
                            rule="banned_phrase",
                        ) from exc
            elif key_name not in _OPAQUE_ID_FIELDS:
                try:
                    card_copy.assert_copy_clean(obj)
                except card_copy.CopyError as exc:
                    raise ComplianceError(
                        f"banned phrase at {cur_path}", rule="banned_phrase"
                    ) from exc

    _walk(payload, path)
    return payload


def sanitize_user_label(
    label: str, *, extra_symbols: Collection[str] | None = None
) -> str:
    """Validate and clean a user-supplied saved-connection label.

    Refuses tickers, warehouse symbols, banned phrases, email strings, or
    excessive length so user text can never smuggle forbidden content.
    """
    cleaned = " ".join(str(label or "").split()).strip()
    if not cleaned:
        raise ComplianceError("connection label must not be empty", rule="empty_label")
    if len(cleaned) > 80:
        raise ComplianceError("connection label too long", rule="label_length")
    assert_no_email_pii(cleaned, path="label")
    assert_no_tickers(cleaned, path="label", extra_symbols=extra_symbols)
    try:
        card_copy.assert_copy_clean(cleaned)
    except card_copy.CopyError as exc:
        raise ComplianceError("banned phrase in label", rule="banned_phrase") from exc
    return cleaned


__all__ = [
    "EMAIL_RE",
    "FORBIDDEN_RESPONSE_KEYS",
    "PRIVATE_FORBIDDEN_KEYS",
    "ComplianceError",
    "assert_no_email_pii",
    "assert_no_tickers",
    "guard_api_payload",
    "guard_owner_private_payload",
    "sanitize_user_label",
]

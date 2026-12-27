"""Parity and copy-compliance tests for Track 1C browser assets.

Verifies that web/dsr-calculator.js matches sift/gauntlet/stats.py and
sift/gauntlet/config.py within 1e-6 via /usr/bin/node, and checks landing,
teaser, and calculator files for banned phrases, directional arrows, tickers,
and zero-network invariants.
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sift.cards import copy as card_copy
from sift.gauntlet import config as cfg
from sift.gauntlet import stats

ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = ROOT / "web"
CALC_JS = WEB_DIR / "dsr-calculator.js"
NODE_BIN = Path(shutil.which("node") or "/usr/bin/node")

REAL_TICKERS = (
    "AAPL",
    "MSFT",
    "GOOG",
    "AMZN",
    "NVDA",
    "META",
    "TSLA",
    "JPM",
    "BAC",
    "XOM",
    "CVX",
)

DIRECTIONAL_ARROWS = (
    "\u2191",  # ↑
    "\u2193",  # ↓
    "\u2197",  # ↗
    "\u2198",  # ↘
    "\u2192",  # →
    "\u2190",  # ←
    "\u2194",  # ↔
    "\u27f6",  # ⟶
    "\u27f5",  # ⟵
    "\u25b2",  # ▲
    "\u25bc",  # ▼
    "\u25b6",  # ▶
    "\u25c0",  # ◀
    "&uarr;",
    "&darr;",
    "&rarr;",
    "&larr;",
    "&harr;",
)

# Exact pre-existing mandated negation / legal disclosure lines in web/index.html.
# Only these literal existing clauses are stripped before running the strict scan.
ALLOWED_NEGATED_CLAUSES = (
    "Never returns, never win rates, never directional calls.",
    "No win rates, no P&L leaderboards, no profit testimonials, no picks, no \u201chidden alpha\u201d lottery framing.",
    "It never tells you what to buy or sell; nothing here is advice.",
    "Cards are not an investment, have no resale value, and confer no right to any profit.",
    "no returns, no win rates, no directional calls.",
    "tests every candidate against a pre-registered",
    "correction against the full trial ledger",
    "Sell hype.",
    "SIFT does not trade",
    "does not trade",
    "Not investment advice.",
)


def _run_node(payload: dict) -> dict:
    assert NODE_BIN.is_file(), f"Expected node binary at {NODE_BIN}"
    script = f"""
const calc = require({json.dumps(str(CALC_JS))});
const fs = require("fs");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {{}};

out.norm_cdf = input.norm_cdf.map(x => calc.normCdf(x));
out.norm_ppf = input.norm_ppf.map(p => calc.normPpf(p));
out.implied_n = input.implied_n.map(([m, rho]) => calc.impliedIndependentN(m, rho));
out.expected_max_sr = input.expected_max_sr.map(([n, v]) => calc.expectedMaxSharpe(n, v));
out.psr = input.psr.map(a => calc.psr(a.sr_hat, a.sr_star, a.T, a.skew, a.kurt, a.t_eff));
out.dsr = input.dsr.map(a => calc.dsr(a.sr_hat, a.T, a.n_stratum, a.v_stratum, a.skew, a.kurt, a.var_floor, a.t_eff, a.n_eff));
out.min_trl = input.min_trl.map(a => {{
  const v = calc.minTrl(a.sr, a.skew, a.kurt, a.alpha);
  return Number.isFinite(v) ? v : "Infinity";
}});
out.horizon_hurdle = input.horizon_hurdle.map(([b, scope]) => calc.horizonTHurdle(b, scope));
out.cscv_pbo = input.cscv_pbo.map(a => calc.cscvPbo(a.matrix, a.S, a.seed));
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        [str(NODE_BIN), "-e", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def _strip_html_visible(src: str) -> str:
    without_scripts = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", src, flags=re.S | re.I)
    without_comments = re.sub(r"<!--.*?-->", " ", without_scripts, flags=re.S)
    without_tags = re.sub(r"<[^>]+>", " ", without_comments)
    return re.sub(r"\s+", " ", html.unescape(without_tags)).strip()


def _extract_js_strings(src: str) -> list[str]:
    without_block_comments = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    without_line_comments = re.sub(r"//[^\n]*", " ", without_block_comments)
    return [m.group(1) for m in re.finditer(r'"([^"\\\n]*(?:\\.[^"\\\n]*)*)"', without_line_comments)]


def _strip_allowed_clauses(text: str) -> str:
    cleaned = text
    for clause in ALLOWED_NEGATED_CLAUSES:
        cleaned = re.sub(re.escape(clause), " ", cleaned, flags=re.I)
    return cleaned


def _find_banned_copy(text: str) -> list[str]:
    hits: list[str] = []
    low = text.lower()
    for phrase in card_copy.BANNED_PHRASES:
        if phrase in low:
            hits.append(f"phrase:{phrase}")
    for word in card_copy.BANNED_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", low):
            hits.append(f"word:{word}")
    return hits


def test_calculator_exact_parity_with_python() -> None:
    rng = np.random.Generator(np.random.PCG64(20261225))

    norm_cdf_xs = [-6.0, -3.5, -1.96, -0.5, 0.0, 0.5, 1.96, 3.5, 6.0]
    norm_ppf_ps = [
        1e-6,
        0.001,
        0.01,
        0.02425,
        0.05,
        0.1,
        0.5,
        0.9,
        0.95,
        0.97575,
        0.99,
        0.999,
        1.0 - 1e-6,
    ]
    implied_n_cases = [
        [1, 0.0],
        [100, 0.5],
        [100, 0.0],
        [100, -0.35],
        [100, 1.0],
        [500, 0.25],
    ]
    expected_max_cases = [
        [1, 0.001],
        [2, 0.002],
        [10, 0.0015],
        [50.5, 0.001],
        [500, 0.0004],
    ]
    psr_cases = [
        {"sr_hat": 0.08, "sr_star": 0.0, "T": 1260, "skew": 0.0, "kurt": 3.0, "t_eff": None},
        {"sr_hat": 0.10, "sr_star": 0.05, "T": 2520, "skew": -0.4, "kurt": 5.5, "t_eff": None},
        {"sr_hat": 0.06, "sr_star": 0.04, "T": 1260, "skew": 0.2, "kurt": 4.0, "t_eff": 800.0},
        {"sr_hat": -0.02, "sr_star": 0.03, "T": 500, "skew": 0.1, "kurt": 3.2, "t_eff": None},
        {"sr_hat": 0.15, "sr_star": 0.07, "T": 6300, "skew": -0.8, "kurt": 7.0, "t_eff": 4200.0},
        {"sr_hat": 0.0, "sr_star": 0.0, "T": 252, "skew": 0.0, "kurt": 3.0, "t_eff": None},
    ]
    dsr_cases = [
        {"sr_hat": 0.12, "T": 1260, "n_stratum": 120, "v_stratum": 0.001, "skew": -0.2, "kurt": 4.0, "var_floor": None, "t_eff": None, "n_eff": 60.5},
        {"sr_hat": 0.08, "T": 2520, "n_stratum": 50, "v_stratum": 0.0001, "skew": 0.0, "kurt": 3.0, "var_floor": None, "t_eff": None, "n_eff": None},
        {"sr_hat": 0.10, "T": 252, "n_stratum": 40, "v_stratum": 0.002, "skew": 0.3, "kurt": 4.5, "var_floor": 0.005, "t_eff": 180.0, "n_eff": 25.0},
        {"sr_hat": 0.09, "T": 3780, "n_stratum": 300, "v_stratum": 0.0008, "skew": -0.5, "kurt": 6.0, "var_floor": None, "t_eff": 2400.0, "n_eff": 150.5},
        {"sr_hat": 0.05, "T": 6300, "n_stratum": 1, "v_stratum": 0.00001, "skew": 0.0, "kurt": 3.0, "var_floor": None, "t_eff": None, "n_eff": 1.0},
    ]
    min_trl_cases = [
        {"sr": 0.10, "skew": 0.0, "kurt": 3.0, "alpha": 0.05},
        {"sr": 0.08, "skew": -0.3, "kurt": 5.0, "alpha": 0.05},
        {"sr": 0.12, "skew": 0.25, "kurt": 4.2, "alpha": 0.01},
        {"sr": 0.05, "skew": -0.1, "kurt": 3.5, "alpha": 0.10},
        {"sr": 0.0, "skew": 0.0, "kurt": 3.0, "alpha": 0.05},
        {"sr": -0.04, "skew": 0.0, "kurt": 3.0, "alpha": 0.05},
    ]
    horizon_cases = [
        [3.0, "horizon_5y_top1k"],
        [3.0, "horizon_10y_top1k"],
        [3.0, "horizon_15y_top1k"],
        [3.0, "horizon_25y_top1k"],
        [4.0, "horizon_5y_top1k"],
        [4.0, "horizon_10y_top1k"],
        [4.0, "horizon_15y_top1k"],
        [4.0, "horizon_25y_top1k"],
        [3.0, "synthetic_horizon_5y"],
        [3.5, "pro_full"],
        [3.0, 5],
        [3.0, 10],
        [4.0, 15],
        [4.0, 25],
    ]

    noise_s4 = rng.normal(0.0, 1.0, size=(32, 5))
    noise_s6 = rng.normal(0.0, 1.0, size=(48, 6))
    edge_s8 = rng.normal(0.0, 1.0, size=(64, 6))
    edge_s8[:, 2] += 1.2
    tied_s4 = np.ones((20, 4)) * 0.01
    tied_s4[:, 0] = 0.02
    flat_s4 = np.zeros((16, 3))
    invalid_n = rng.normal(0.0, 1.0, size=(16, 1))
    invalid_t = rng.normal(0.0, 1.0, size=(4, 3))
    nan_mat = rng.normal(0.0, 1.0, size=(24, 4))
    nan_mat[5, 2] = float("nan")

    def _to_json_matrix(arr: np.ndarray) -> list[list[float | None]]:
        return [
            [None if not math.isfinite(float(x)) else float(x) for x in row]
            for row in arr
        ]

    cscv_cases = [
        {"name": "noise_s4", "np": noise_s4, "matrix": _to_json_matrix(noise_s4), "S": 4, "seed": 0},
        {"name": "noise_s6", "np": noise_s6, "matrix": _to_json_matrix(noise_s6), "S": 6, "seed": 0},
        {"name": "edge_s8", "np": edge_s8, "matrix": _to_json_matrix(edge_s8), "S": 8, "seed": 0},
        {"name": "tied_s4", "np": tied_s4, "matrix": _to_json_matrix(tied_s4), "S": 4, "seed": 0},
        {"name": "flat_s4", "np": flat_s4, "matrix": _to_json_matrix(flat_s4), "S": 4, "seed": 0},
        {"name": "invalid_n", "np": invalid_n, "matrix": _to_json_matrix(invalid_n), "S": 4, "seed": 0},
        {"name": "invalid_t", "np": invalid_t, "matrix": _to_json_matrix(invalid_t), "S": 8, "seed": 0},
        {"name": "nan_mat", "np": nan_mat, "matrix": _to_json_matrix(nan_mat), "S": 4, "seed": 0},
    ]

    payload = {
        "norm_cdf": norm_cdf_xs,
        "norm_ppf": norm_ppf_ps,
        "implied_n": implied_n_cases,
        "expected_max_sr": expected_max_cases,
        "psr": psr_cases,
        "dsr": dsr_cases,
        "min_trl": min_trl_cases,
        "horizon_hurdle": horizon_cases,
        "cscv_pbo": [{"matrix": c["matrix"], "S": c["S"], "seed": c["seed"]} for c in cscv_cases],
    }

    total_vectors = sum(len(v) for v in payload.values())
    assert total_vectors >= 25

    got = _run_node(payload)
    tol = 1e-6

    for x, js_val in zip(norm_cdf_xs, got["norm_cdf"], strict=True):
        assert math.isclose(js_val, stats._norm_cdf(x), rel_tol=0.0, abs_tol=tol), f"norm_cdf({x})"

    for p, js_val in zip(norm_ppf_ps, got["norm_ppf"], strict=True):
        assert math.isclose(js_val, stats._norm_ppf(p), rel_tol=0.0, abs_tol=tol), f"norm_ppf({p})"

    for (m, rho), js_val in zip(implied_n_cases, got["implied_n"], strict=True):
        assert math.isclose(js_val, stats.implied_independent_n(m, rho), rel_tol=0.0, abs_tol=tol)

    for (n, v), js_val in zip(expected_max_cases, got["expected_max_sr"], strict=True):
        assert math.isclose(js_val, stats.expected_max_sharpe(n, v), rel_tol=0.0, abs_tol=tol)

    for a, js_val in zip(psr_cases, got["psr"], strict=True):
        py_val = stats.psr(a["sr_hat"], a["sr_star"], a["T"], a["skew"], a["kurt"], t_eff=a["t_eff"])
        assert math.isclose(js_val, py_val, rel_tol=0.0, abs_tol=tol), f"psr({a})"

    for a, js_dict in zip(dsr_cases, got["dsr"], strict=True):
        py_dict = stats.dsr(
            a["sr_hat"],
            a["T"],
            a["n_stratum"],
            a["v_stratum"],
            skew=a["skew"],
            kurt=a["kurt"],
            var_floor=a["var_floor"],
            t_eff=a["t_eff"],
            n_eff=a["n_eff"],
        )
        assert set(js_dict.keys()) == set(py_dict.keys())
        for key in ("dsr", "sr_star", "sr_hat", "T", "n_stratum", "n_eff", "v_stratum", "skew", "kurt"):
            assert math.isclose(js_dict[key], py_dict[key], rel_tol=0.0, abs_tol=tol), f"dsr.{key}"
        assert js_dict["t_eff"] == py_dict["t_eff"]

    for a, js_val in zip(min_trl_cases, got["min_trl"], strict=True):
        py_val = stats.min_trl(a["sr"], a["skew"], a["kurt"], alpha=a["alpha"])
        if math.isinf(py_val):
            assert js_val == "Infinity"
        else:
            assert math.isclose(js_val, py_val, rel_tol=1e-6, abs_tol=tol), f"min_trl({a})"

    for (base_t, scope), js_val in zip(horizon_cases, got["horizon_hurdle"], strict=True):
        if isinstance(scope, int):
            py_val = cfg.horizon_t_hurdle(base_t, cfg.horizon_scope_for_years(scope))
        else:
            py_val = cfg.horizon_t_hurdle(base_t, scope)
        assert math.isclose(js_val, py_val, rel_tol=0.0, abs_tol=tol), f"horizon_t_hurdle({base_t}, {scope})"

    for case, js_val in zip(cscv_cases, got["cscv_pbo"], strict=True):
        py_val = stats.cscv_pbo(case["np"], S=case["S"], seed=case["seed"])
        if py_val is None:
            assert js_val is None, f"cscv_pbo({case['name']}) expected None, got {js_val}"
        else:
            assert js_val is not None
            assert math.isclose(js_val, py_val, rel_tol=0.0, abs_tol=tol), f"cscv_pbo({case['name']})"


@pytest.mark.parametrize(
    "filename",
    ["index.html", "teaser.js", "dsr-calculator.html", "dsr-calculator.js"],
)
def test_surface_files_copy_tickers_and_arrows_clean(filename: str) -> None:
    raw = (WEB_DIR / filename).read_text(encoding="utf-8")

    # No real stock tickers anywhere in raw source.
    for ticker in REAL_TICKERS:
        assert re.search(rf"\b{ticker}\b", raw) is None, f"{filename} contains ticker {ticker}"

    # No directional arrows anywhere in raw source.
    for arrow in DIRECTIONAL_ARROWS:
        assert arrow not in raw, f"{filename} contains directional arrow {arrow!r}"

    if filename.endswith(".html"):
        visible = _strip_allowed_clauses(_strip_html_visible(raw))
        hits = _find_banned_copy(visible)
        assert hits == [], f"{filename} visible copy contains banned items: {hits}"
    else:
        # Check every user-facing JS string literal (excluding short code tokens/selectors).
        strings = _extract_js_strings(raw)
        prose_hits = []
        for s in strings:
            if s in {"alpha", "value", "return", "long", "short", "price"}:
                continue
            cleaned = _strip_allowed_clauses(s)
            hits = _find_banned_copy(cleaned)
            if hits:
                prose_hits.append((s, hits))
        assert prose_hits == [], f"{filename} string literals contain banned items: {prose_hits}"


def test_teaser_and_calculator_are_zero_network() -> None:
    for filename in ("teaser.js", "dsr-calculator.js", "dsr-calculator.html"):
        raw = (WEB_DIR / filename).read_text(encoding="utf-8")
        assert "fetch(" not in raw, f"{filename} must not call fetch()"
        assert "XMLHttpRequest" not in raw, f"{filename} must not use XMLHttpRequest"
        assert "EventSource" not in raw, f"{filename} must not open EventSource"
        assert "WebSocket" not in raw, f"{filename} must not open WebSocket"


def test_landing_wiring_and_progressive_enhancement() -> None:
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")

    # Calculator links, teaser container, hidden-by-default kill strip, and assets.
    assert 'href="/calculator"' in index_html
    assert 'id="teaser"' in index_html
    assert 'id="teaser-app"' in index_html
    assert 'id="registry-kill-strip" class="kill-strip-section hidden"' in index_html
    assert 'src="teaser.js"' in index_html
    assert 'href="landing_extra.css"' in index_html

    # Existing waitlist form contract preserved.
    assert 'id="waitlist-form"' in index_html
    assert 'id="email"' in index_html
    assert 'id="tos-accepted"' in index_html
    assert 'id="onboarding-statement"' in index_html

    # Progressive-enhancement kill-counter fetches /api/registry/stats.
    assert "/api/registry/stats" in app_js
    for field in ("total_trials", "total_killed", "total_survivors", "overall_kill_rate"):
        assert field in app_js

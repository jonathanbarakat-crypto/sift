"""Static verification tests for Hetzner production packaging and ops artifacts."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

OPS_FILES = (
    "Dockerfile",
    ".dockerignore",
    "docker-compose.prod.yml",
    "Caddyfile",
    ".env.prod.example",
    "deploy/systemd/sift-nightly.service",
    "deploy/systemd/sift-nightly.timer",
    "docs/RUNBOOK.md",
)


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def test_all_ops_files_exist() -> None:
    missing = [rel for rel in OPS_FILES if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"missing ops files: {missing}"


def test_docker_compose_prod_hardening() -> None:
    cfg = yaml.safe_load(_read("docker-compose.prod.yml"))
    assert isinstance(cfg, dict)
    assert "version" not in cfg, "Compose v2 file must not include obsolete top-level version key"

    services = cfg["services"]
    assert {"caddy", "sift-web", "sift-nightly"}.issubset(services.keys())

    caddy = services["caddy"]
    assert caddy["image"] == "caddy:2-alpine"
    assert "80:80" in caddy["ports"]
    assert "443:443" in caddy["ports"]
    assert caddy["depends_on"]["sift-web"]["condition"] == "service_healthy"
    assert caddy["restart"] == "unless-stopped"

    web = services["sift-web"]
    assert "ports" not in web, "sift-web must not bind host ports directly"
    assert "8080" in {str(p) for p in web["expose"]}
    assert web["read_only"] is True
    assert "/tmp" in web["tmpfs"]
    assert any(v.endswith(":/app/warehouse:ro") for v in web["volumes"])
    assert any(v.endswith(":/app/data") for v in web["volumes"])
    assert web["environment"]["SIFT_ENV"] == "production"
    assert web["environment"]["SIFT_DATA_DIR"] == "/app/data"
    assert web["environment"]["SIFT_WAREHOUSE_DIR"] == "/app/warehouse"
    assert "SIFT_CARD_SECRET" in web["environment"]
    assert "SIFT_CARD_HMAC_SECRET" in web["environment"]
    assert "SIFT_TRUSTED_PROXIES" in web["environment"]
    assert "SIFT_ALLOWED_ORIGINS" in web["environment"]
    assert "SIFT_EODHD_BETA_LICENSE_CONFIRMED" in web["environment"]
    assert "SIFT_CARDS_V4_1" in web["environment"]
    assert "SIFT_DECKS_V4_2" in web["environment"]
    assert "SIFT_FAMILY_LEAD_LAG" in web["environment"]
    assert web["mem_limit"] == "4g"
    assert web["restart"] == "unless-stopped"

    nightly = services["sift-nightly"]
    assert "ops" in nightly["profiles"]
    assert nightly["read_only"] is True
    assert "/tmp" in nightly["tmpfs"]
    assert any(v.endswith(":/app/warehouse:ro") for v in nightly["volumes"])
    assert any(v.endswith(":/app/backups") for v in nightly["volumes"])
    assert nightly["restart"] == "no"
    assert nightly["environment"]["SIFT_ENV"] == "production"
    cmd = nightly["command"]
    assert "sift.engine.nightly" in cmd
    assert "--validate-warehouse" in cmd
    assert "--dispatch-webhooks" in cmd


def test_dockerignore_excludes_sensitive_and_bulky_paths() -> None:
    lines = {
        line.strip()
        for line in _read(".dockerignore").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "data/warehouse/" in lines
    assert any(pat in lines for pat in ("*.db", "*.db*"))
    assert "*.db-wal" in lines or "*.db*" in lines
    assert "*.db-shm" in lines or "*.db*" in lines
    assert "*.sqlite*" in lines
    assert ".env" in lines
    assert ".env.*" in lines
    assert "trials/" in lines
    assert "docs/trials/" in lines
    assert ".git" in lines
    assert ".venv" in lines
    assert "tests/" in lines


def test_dockerfile_multistage_nonroot_and_uvicorn_flags() -> None:
    content = _read("Dockerfile")
    from_lines = [ln for ln in content.splitlines() if ln.strip().upper().startswith("FROM ")]
    assert len(from_lines) >= 2, "Dockerfile must be multi-stage"
    assert all("python:3.12-slim" in ln for ln in from_lines)
    assert "data/warehouse" not in content, "Dockerfile must never copy or reference data/warehouse"
    assert re.search(r"^\s*COPY\s+data/\*\.py\s+\./data/", content, re.MULTILINE)
    assert re.search(r"^\s*USER\s+sift\s*$", content, re.MULTILINE)
    assert re.search(r"^\s*EXPOSE\s+8080\s*$", content, re.MULTILINE)
    assert "HEALTHCHECK" in content
    assert "/api/health" in content
    assert '"--workers", "1"' in content
    assert '"--no-proxy-headers"' in content
    assert '"--factory"' in content
    assert "sift.web.app:create_app" in content


def test_caddyfile_sse_limits_headers_and_redaction() -> None:
    content = _read("Caddyfile")
    assert "{$SIFT_DOMAIN}" in content
    assert "flush_interval -1" in content
    assert "max_size 1MB" in content
    assert "/api/mining/runs/*" in content
    assert "X-Content-Type-Options" in content
    assert "X-Frame-Options" in content
    assert "Referrer-Policy" in content
    assert "-Server" in content
    assert "request>headers>Authorization delete" in content
    assert "request>headers>Cookie delete" in content
    assert "resp_headers>Set-Cookie delete" in content


def test_env_prod_example_contains_placeholders_only() -> None:
    content = _read(".env.prod.example")
    env_pairs: dict[str, str] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env_pairs[k.strip()] = v.strip()

    assert env_pairs["SIFT_DOMAIN"] == "beta.example.com"
    assert "replace-with-" in env_pairs["SIFT_CARD_SECRET"]
    assert env_pairs["SIFT_EODHD_BETA_LICENSE_CONFIRMED"] == "0"
    assert env_pairs["SIFT_CARDS_V4_1"] == "1"
    assert env_pairs["SIFT_DECKS_V4_2"] == "1"
    assert env_pairs["SIFT_FAMILY_LEAD_LAG"] == "1"
    # Ensure no high-entropy hex secrets leaked into the example file.
    assert not re.search(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32,}(?![0-9a-fA-F])", content)


def test_systemd_nightly_service_and_timer() -> None:
    service = _read("deploy/systemd/sift-nightly.service")
    timer = _read("deploy/systemd/sift-nightly.timer")

    assert "Type=oneshot" in service
    assert "WorkingDirectory=/opt/sift" in service
    assert "TimeoutStartSec=1800" in service
    assert (
        "docker compose -f /opt/sift/docker-compose.prod.yml --profile ops run --rm sift-nightly"
        in service
    )
    assert "StandardOutput=journal" in service

    assert "OnCalendar=*-*-* 04:15:00 UTC" in timer
    assert "Persistent=true" in timer
    assert "RandomizedDelaySec=120" in timer


def test_runbook_covers_required_ops_procedures() -> None:
    doc = _read("docs/RUNBOOK.md")
    required_terms = (
        "4 vCPU / 8 GB RAM",
        "2.22 GB",
        "OPS-01",
        "SIFT_EODHD_BETA_LICENSE_CONFIRMED",
        "--check-calendar-breadth",
        "scripts/validate_warehouse.py",
        "sift.web.beta_cli",
        "integrity_check",
        "sha256sums.json",
        "SIFT_CARDS_V4_1=0",
        "SIFT_DECKS_V4_2=0",
        "SIFT_FAMILY_LEAD_LAG=0",
        "openssl rand -hex 32",
        "04:15:00 UTC",
    )
    for term in required_terms:
        assert term in doc, f"RUNBOOK.md missing required topic: {term}"

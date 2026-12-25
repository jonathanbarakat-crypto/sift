# SIFT Gate-1 Beta — Hetzner Production Runbook

Strictly operational and aggregate: zero ticker symbols, zero raw market bars, zero real secrets.

## 1. Host Sizing (Hetzner)

- **Recommended:** `4 vCPU / 8 GB RAM` (e.g., CX32 / CPX31 class) with SSD/NVMe storage or an attached Hetzner Volume for the read-only warehouse.
- **Minimum:** `4 GB RAM` + `4 GB` swap file on disk.
- **Why:** In Block 2 real-data runs against the PIT Top-1,000 US common-stock warehouse, panel loading hit **`2.22 GB` peak RSS** prior to the `OPS-01` single-array copy fix (`docs/econometrics-audit-backlog.md`). Both `sift-web` and `sift-nightly` enforce `mem_limit: 4g`, so `8 GB` host RAM prevents OOM contention when a web mining job overlaps the nightly run.
- **Disk:** Size root disk for Docker images, `/srv/sift/data` (SQLite DBs), and rolling `/srv/sift/backups`; keep the EODHD warehouse on a dedicated volume mounted under `/srv/sift/warehouse`.

## 2. Host Directory & Volume Layout

```bash
sudo mkdir -p /opt/sift /srv/sift/data /srv/sift/warehouse /srv/sift/backups
sudo chown 10001:10001 /srv/sift/data /srv/sift/backups
# Ensure uid:gid 10001 (container user `sift`) has read/traverse access to /srv/sift/warehouse
sudo chmod 0750 /srv/sift/data /srv/sift/backups
```

- `/opt/sift`: repository checkout, `docker-compose.prod.yml`, `Caddyfile`, and `.env.prod` (`chmod 600`).
- `/srv/sift/data`: mounted read-write at `/app/data` (`auth.db`, `app.db`, `telemetry.db`, card/deck SQLite DBs).
- `/srv/sift/warehouse`: mounted **read-only** (`:ro`) at `/app/warehouse` in both `sift-web` and `sift-nightly`.
- `/srv/sift/backups`: mounted read-write at `/app/backups` in `sift-nightly` only.

## 3. Firewall (UFW)

Expose SSH, HTTP, and HTTPS only. `sift-web` uses `expose: ["8080"]` with no host port binding; Caddy terminates TLS and proxies internally.

```bash
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw enable
sudo ufw status verbose
```

## 4. Secrets & Environment Configuration

```bash
cd /opt/sift
cp .env.prod.example .env.prod
chmod 600 /opt/sift/.env.prod
openssl rand -hex 32
```

Set inside `/opt/sift/.env.prod`:

- `SIFT_DOMAIN`: DNS A/AAAA record pointing at the Hetzner host before starting Caddy.
- `SIFT_CARD_SECRET`: paste the `openssl rand -hex 32` output. `docker-compose.prod.yml` exports it as both `SIFT_CARD_SECRET` and `SIFT_CARD_HMAC_SECRET` (the env var read by `sift/cards/__init__.py` in production fail-closed mode).
- Verify `SIFT_DATA_DIR`, `SIFT_WAREHOUSE_DIR`, and `SIFT_BACKUP_DIR` match `/srv/sift/{data,warehouse,backups}`.
- Never commit `.env.prod`, never print secret values in tickets or shell logs, and keep API ingestion tokens outside the web container (e.g., `pass eodhd/api-token` on the ingest host).

## 5. EODHD Beta License Gate

Per `docs/vendor-licensing.md`, personal EODHD plans do not cover serving derived statistics, cards, or signals to external beta users.

- Keep `SIFT_EODHD_BETA_LICENSE_CONFIRMED=0` until written confirmation covering derived-series display rights from `sales@eodhistoricaldata.com` is archived.
- Once approved, set `SIFT_EODHD_BETA_LICENSE_CONFIRMED=1` in `/opt/sift/.env.prod` and recreate `sift-web`:

```bash
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d sift-web
```

## 6. Warehouse Validation

Run the fail-closed warehouse validation gate before promoting any rebuilt or incrementally updated vintage (and before first launch). Note `DATA-01` in `docs/econometrics-audit-backlog.md`: a single stray vendor bar on a market-closure date (`active_count = 1` vs min `480` / median `622`) truncated 392 of 393 full-depth constituents before the load-time guard was added, so always include calendar-breadth checking once enabled on the ingest/validation script:

```bash
docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod \
  --profile ops run --rm --entrypoint python sift-nightly \
  scripts/validate_warehouse.py --warehouse /app/warehouse --check-calendar-breadth
```

Confirm `"ok": true` and exit code `0` before switching traffic or enabling beta invites.

## 7. First Deploy & Healthcheck

```bash
cd /opt/sift
docker compose -f docker-compose.prod.yml --env-file .env.prod config -q
docker compose -f docker-compose.prod.yml --env-file .env.prod up -d --build
docker compose -f docker-compose.prod.yml --env-file .env.prod ps
curl -fsS https://beta.example.com/api/health
```

Expected healthcheck response contains `"ok": true`, `"service": "sift-beta"`, and `"signals_only": true`.

Install and enable the daily nightly timer:

```bash
sudo cp /opt/sift/deploy/systemd/sift-nightly.service /etc/systemd/system/
sudo cp /opt/sift/deploy/systemd/sift-nightly.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now sift-nightly.timer
systemctl list-timers sift-nightly.timer
```

## 8. Beta Operator Commands (`sift.web.beta_cli`)

All commands run inside `sift-web` against `/app/data`:

- **Create wave invites** (writes `auth.db` + `beta_invited` to `telemetry.db`):

```bash
docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod \
  exec sift-web python -m sift.web.beta_cli invite-create \
  --data-dir /app/data --wave wave-1 --count 10 --max-uses 1
```

- **Gate-1 retention report** (read-only; opens `telemetry.db` only, never `auth.db`):

```bash
docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod \
  exec sift-web python -m sift.web.beta_cli report --data-dir /app/data
```

  Add `--json` for machine-readable output or `--as-of 2026-12-31T00:00:00Z` for reproducible snapshots.

- **Export PII-free telemetry events** (JSONL from `telemetry.db` only):

```bash
docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod \
  exec sift-web python -m sift.web.beta_cli export-events --data-dir /app/data > events.jsonl
```

- **Delete user account / erase PII** (erases email and sessions from `auth.db` and deactivates saved connections in `app.db`):

```bash
docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod \
  exec sift-web python -m sift.web.beta_cli delete-user \
  --data-dir /app/data --user-id <opaque-user-id>
```

## 9. Nightly Maintenance, Backup Inspection & Restore Drill

The systemd timer triggers `sift-nightly.service` daily at **`04:15:00 UTC`** (`Persistent=true`, `RandomizedDelaySec=120`), running `python -m sift.engine.nightly --data-dir /app/data --warehouse /app/warehouse --backup-dir /app/backups --validate-warehouse --dispatch-webhooks`.

- **Manual run & logs:**

```bash
sudo systemctl start sift-nightly.service
journalctl -u sift-nightly.service -n 100 --no-pager
```

- **Inspect latest backup (`sha256sums.json` + SQLite `integrity_check`):**

```bash
LATEST="$(ls -1dt /srv/sift/backups/* | head -n 1)"
cat "$LATEST/sha256sums.json"
python3 - "$LATEST" <<'PY'
import hashlib, json, pathlib, sqlite3, sys

bdir = pathlib.Path(sys.argv[1])
manifest = json.loads((bdir / "sha256sums.json").read_text())
files = manifest.get("files", manifest) if isinstance(manifest, dict) else {}
for rel, expected in sorted(files.items()):
    if not isinstance(expected, str):
        continue
    fp = bdir / rel
    actual = hashlib.sha256(fp.read_bytes()).hexdigest()
    assert actual == expected, f"checksum mismatch for {rel}: {actual} != {expected}"
    if fp.suffix == ".db":
        con = sqlite3.connect(f"file:{fp}?mode=ro", uri=True)
        res = con.execute("PRAGMA integrity_check;").fetchall()
        con.close()
        assert res == [("ok",)], f"integrity_check failed for {rel}: {res}"
print(f"Verified {len(files)} entries in {bdir}")
PY
```

- **Restore drill (run quarterly and before expanding beta waves):**
  1. Copy `$LATEST` to an isolated staging directory (e.g., `/srv/sift/restore-stage`) and run the `sha256sums.json` + `PRAGMA integrity_check;` script above against the staged copy.
  2. Stop `sift-web` briefly: `docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod stop sift-web`.
  3. Move current `/srv/sift/data` aside as `/srv/sift/data.pre-restore-$(date -u +%Y%m%dT%H%M%SZ)`.
  4. Move the verified SQLite files (without stale `-wal`/`-shm` sidecars) into `/srv/sift/data`, and run `sudo chown -R 10001:10001 /srv/sift/data`.
  5. Restart `sift-web`: `docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod up -d sift-web`.
  6. Verify `curl -fsS https://beta.example.com/api/health` and run `beta_cli report` to confirm counts and schema readability. Remove the pre-restore copy only after sign-off.

## 10. Feature Kill-Switches

All feature flags are read server-side from environment variables (`sift/flags.py`) and fail closed when disabled. Disabling a flag never deletes ledger or card records.

| Env var | Effect when set to `0` |
| --- | --- |
| `SIFT_CARDS_V4_1=0` | Disables card minting, vault mutations, and engagement grants; existing cards remain readable. Also disables decks because `decks_v4_2_enabled` ANDs both flags. |
| `SIFT_DECKS_V4_2=0` | Disables only the v4.2 deck layer while leaving v4.1 cards active. |
| `SIFT_FAMILY_LEAD_LAG=0` | Disables `lead_lag` family mining runs (fail-closed). |

`sift/flags.py` also defines `SIFT_OWNER_PRIVATE_SPEC=0` to disable `/api/private/.../spec` endpoints independently if needed.

Apply any kill-switch change in `/opt/sift/.env.prod` and recreate `sift-web`:

```bash
docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod up -d sift-web
```

## 11. Incident Triage & Privacy / Compliance Rules

- **Service unhealthy / 502 from Caddy:**
  - `docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod ps`
  - `docker compose -f /opt/sift/docker-compose.prod.yml --env-file /opt/sift/.env.prod logs --tail=100 sift-web caddy`
  - Confirm Caddy JSON access logs omit `Authorization`, `Cookie`, and `Set-Cookie`.
- **OOM or high memory:**
  - Check `dmesg -T | grep -i oom` and `docker stats --no-stream`.
  - If concurrent web + nightly runs hit memory pressure, verify host RAM (`>= 8 GB` recommended) and whether `OPS-01` has landed.
- **SSE progress stream drops (`/api/mining/runs/*/stream`):**
  - Confirm `Caddyfile` keeps `flush_interval -1` and skips compression on `/api/mining/runs/*`.
- **Econometrics governance:**
  - Never alter pre-registered gauntlet thresholds or cost bounds retroactively in production (`docs/GOVERNANCE.md` §4). Track estimator issues such as `ECON-01` (Roll half-spread formula/bias) in `docs/econometrics-audit-backlog.md` for versioned rollout.
- **Privacy & compliance invariants:**
  - Database isolation: `auth.db` is the **only** file containing email addresses; `telemetry.db` and `app.db` use opaque `user_id` values only.
  - Raw vendor bars and symbol lists never leave the server; never paste ticker symbols, directional calls, or user emails into logs, issues, screenshots, or reports.
  - SIFT is signals-only (no execution, no investment advice).

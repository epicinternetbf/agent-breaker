# Changelog

All notable changes to agent-breaker are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-27

### Added
- CLI (`python -m src.cli`): `serve`, `demo`, `check` (exit 2 on
  BLOCK), `runs`, `show`, `reset`, `stats`.
- Offline deterministic demo and examples (basic usage, AgentGate
  integration).
- `pyproject.toml` packaging metadata, SECURITY.md, CONTRIBUTING.md,
  issue templates, and a full README with a 10-second demo.

## [0.2.0] - 2026-12-27

### Added
- FastAPI server on `127.0.0.1:8002` (`python -m src.main`):
  `/health`, `/check`, `/runs`, `/runs/{id}`, `/runs/{id}/calls`,
  `/calls`, `/runs/{id}/reset`, `/stats`.
- TrustedHost allowlist, 1 MB streamed body cap, optional Bearer auth
  (`AGENTBREAKER_API_TOKEN`), localhost CSRF guards, security headers.
- Single-file vanilla HTML dashboard at `/` and `/dashboard`
  (textContent-only rendering, no external assets).
- Optional AgentGate `/evaluate` hook (`AGENTGATE_URL`): policy
  BLOCK/REQUIRE_APPROVAL overrides, unreachable AgentGate fails closed.
- Server config: `AGENTBREAKER_HOST/PORT/API_TOKEN/ALLOWED_HOSTS/
  MAX_BODY_BYTES`, `AGENTGATE_URL`, `AGENTGATE_API_TOKEN`.

## [0.1.0] - 2026-12-27

### Added
- Core circuit breaker: frozen validated `BreakerConfig` from
  `AGENTBREAKER_*` env vars, canonical-JSON `hash_payload` (shared
  suite contract), normalized-text near-duplicate loop detection,
  local cost estimation, SQLite WAL store with exact PRAGMA order.
- `CircuitBreaker.check_and_record` / `reset_run`: token/cost budgets
  with warn/downgrade and hard trip, exact + near-duplicate retry
  loops, per-minute rate limit, OPEN → HALF_OPEN → CLOSED recovery,
  fail-closed malformed-input handling, secret-redacted stored text,
  atomic check-and-record under concurrency.

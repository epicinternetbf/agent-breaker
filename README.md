# agent-breaker

[![tests](https://github.com/epicinternetbf/agent-breaker/actions/workflows/test.yml/badge.svg)](https://github.com/epicinternetbf/agent-breaker/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-151%20passed-brightgreen.svg)](#development)

**A token & retry circuit breaker for AI agents.** Local-first, zero-cost,
MIT-licensed. The core is Python 3.11+ standard library only — no paid
APIs, no LLM judges, no network calls in the decision path.

Agents fail expensively: a retry loop re-sends the same failing call
forever, or a run quietly burns its whole token budget on one task.
agent-breaker sits in front of every LLM/tool call and returns a
deterministic verdict *before* the call executes:

| Decision | Action | Meaning |
|----------|--------|---------|
| `ALLOW` | `PROCEED` | Within budget, no loop detected. |
| `WARN` | `INJECT_STEP_BACK` | Near-duplicate retries are forming — tell the agent to change approach. |
| `WARN` | `DOWNGRADE_MODEL` | Token/cost budget past the warning ratio — switch to a cheaper model or wrap up. |
| `BLOCK` | `HALT` | Loop, budget, rate limit, open circuit, malformed call, or policy block. Do not execute. |

![agent-breaker demo: a retry loop is warned, then blocked, then recovers](docs/demo.gif)

*10-second demo of a real run (`python -m src.cli demo`); also available
as [MP4](docs/demo.mp4). Near-duplicate retries with fresh UUIDs/order
ids are caught by normalized-text similarity, not just exact hashes.*

It is Project 3 of a four-project suite and syncs with its siblings by
contract, not by dependency: the same `run_id`/`agent_id` identity and
the same canonical-JSON `payload_sha256` as
[agent-replay](https://github.com/epicinternetbf/agent-replay) (replay &
time-travel debugging) and
[AgentGate](https://github.com/epicinternetbf/agentgate) (policy-as-code
firewall), so a breaker decision lines up with the recorded trace and the
policy verdict for the same call. With AgentGate running, the optional
`/evaluate` hook makes a call pass *both* gates.

## Quick start

```bash
git clone https://github.com/epicinternetbf/agent-breaker.git
cd agent-breaker
python -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m src.cli demo
```

Windows PowerShell:

```powershell
git clone https://github.com/epicinternetbf/agent-breaker.git
cd agent-breaker
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m src.cli demo
```

Expected demo output ends with attempt 3 `BLOCK HALT state=OPEN`, then a
clean half-open probe closing the circuit.

## Tutorial 1 — library (stdlib only, no server)

```python
from src.breaker import CircuitBreaker
from src.config import BreakerConfig

breaker = CircuitBreaker(BreakerConfig.from_env())

verdict = breaker.check_and_record(
    run_id="run-123",
    agent_id="research-agent",
    tool_or_model="gpt-4o-mini",
    payload={"prompt": "summarize the quarterly report"},
    input_tokens=1200,
    output_tokens=300,
)

if verdict["decision"] == "BLOCK":
    raise RuntimeError(verdict["reason"])
if verdict["action"] == "DOWNGRADE_MODEL":
    model = "gpt-4o-mini"  # cheaper model for the rest of the run
if verdict["action"] == "INJECT_STEP_BACK":
    prompt += "\nYou are repeating yourself. Step back and change approach."
```

Runnable version: `python examples/basic_usage.py`.

## Tutorial 2 — HTTP server + dashboard

```bash
.venv/bin/python -m src.main
# agent-breaker on http://127.0.0.1:8002 — dashboard at /
```

```bash
curl -s http://127.0.0.1:8002/health
curl -s -X POST http://127.0.0.1:8002/check \
  -H 'Content-Type: application/json' \
  -d '{"run_id":"r1","agent_id":"a1","tool_or_model":"gpt-4o-mini",
       "payload":{"prompt":"retry the failing query"},
       "input_tokens":100,"output_tokens":50}'
curl -s http://127.0.0.1:8002/runs
curl -s -X POST http://127.0.0.1:8002/runs/r1/reset \
  -H 'Content-Type: application/json' -d '{}'
```

Send the same `/check` payload three times and watch `ALLOW` → `WARN`
→ `BLOCK`, in the response and on the dashboard. To require auth:

```bash
AGENTBREAKER_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  .venv/bin/python -m src.main
# then send: Authorization: Bearer <token>
```

## Tutorial 3 — CLI

```bash
.venv/bin/python -m src.cli check --run-id r1 --agent-id a1 \
  --tool gpt-4o-mini --payload '{"prompt": "hi"}' \
  --input-tokens 100 --output-tokens 50
echo "exit code: $?"        # 0 = ALLOW/WARN, 2 = BLOCK
.venv/bin/python -m src.cli runs
.venv/bin/python -m src.cli show r1
.venv/bin/python -m src.cli reset r1
.venv/bin/python -m src.cli stats
```

## Tutorial 4 — with AgentGate (policy + budget)

Start [AgentGate](https://github.com/epicinternetbf/agentgate) on its
default port, then:

```bash
AGENTGATE_URL=http://127.0.0.1:8000 .venv/bin/python -m src.main
curl -s -X POST http://127.0.0.1:8002/check \
  -H 'Content-Type: application/json' \
  -d '{"run_id":"r1","agent_id":"a1","tool_or_model":"run_sql",
       "payload":{"sql":"DROP TABLE users"},
       "input_tokens":10,"output_tokens":5,
       "agentgate":true,"agentgate_action":"run_sql"}'
# -> decision BLOCK, agentgate.decision BLOCK (block-destructive-ddl)
```

Or from Python: `python examples/agentgate_integration.py` (breaker-only
mode when `AGENTGATE_URL` is unset). Evaluation order: breaker first
(budget/loop/rate/state); an AgentGate `BLOCK`/`REQUIRE_APPROVAL`
overrides to `BLOCK`; an unreachable AgentGate fails closed.

## How it works

Every `check_and_record` call runs inside one `BEGIN IMMEDIATE` SQLite
transaction, so concurrent threads or processes on the same `run_id`
serialize instead of racing past a budget. Rules are evaluated before
recording; only `ALLOW`/`WARN` calls are recorded and charged, so run
totals always equal the exact sum of recorded calls and a blocked call
never consumes budget.

1. **Fail-closed validation** — missing/oversized (>64,000 chars by
   default)/non-JSON payloads, negative or non-integer tokens, and bad
   identities return `BLOCK`/`HALT` with state `OPEN`. Malformed input
   never returns `ALLOW` and never corrupts totals. A locked/corrupt
   database also returns `BLOCK` instead of raising into the agent loop.
2. **Circuit state** — `OPEN` blocks until the cooldown expires, then one
   `HALF_OPEN` probe is allowed. A clean probe closes the circuit; a
   probe that loops or breaches budget re-opens it; a `WARN` probe stays
   `HALF_OPEN`.
3. **Rate limit** — more than `max_calls_per_minute` recorded calls in
   the last minute blocks (transiently; the circuit does not trip).
4. **Loop detection** — exact `payload_sha256` repeats *or* near-duplicates
   (normalized text with UUIDs/timestamps/row ids/numbers collapsed,
   Unicode-aware Jaccard similarity ≥ threshold) over the run's last 20
   recorded calls. `repeat_count` includes the current attempt: with the
   default `max_repeats=3`, the second similar call warns and the third
   trips the breaker.
5. **Budgets** — projected token/cost totals at ≥ `warn_ratio` of the cap
   warn with `DOWNGRADE_MODEL`; at ≥ 100% the call blocks and trips.
   Cost is estimated from a local, editable per-1M-token rate table
   (`MODEL_RATES_PER_1M` in `src/detector.py`); unknown models default
   conservatively, never to free. No pricing API is ever called.

`reset_run(run_id)` is the explicit human override: it closes the
circuit, zeroes the totals, and clears the run's recorded calls so loop
history cannot instantly re-trip a cleared run. A budget-tripped run
needs this — cooldown alone cannot recover it, because totals do not
decay.

Stored normalized text is redacted first: values under secret-looking
keys (`api_key`, `token`, `password`, …) and known secret formats
(GitHub/AWS/OpenAI/Stripe/Google-style tokens, JWTs, PEM blocks, bearer
and basic credentials, email addresses) never reach the database.
`payload_sha256` is always the hash of the original payload.

## Configuration

All settings are parsed and validated once at startup into a frozen
`BreakerConfig`. An invalid environment variable raises `ValueError`
immediately — never mid-request.

| Environment variable | Default | Constraint |
|----------------------|---------|------------|
| `AGENTBREAKER_DB` | `data/breaker.db` | non-empty path (`:memory:` allowed) |
| `AGENTBREAKER_MAX_TOKENS_PER_RUN` | `50000` | > 0 |
| `AGENTBREAKER_MAX_COST_USD_PER_RUN` | `1.00` | > 0 |
| `AGENTBREAKER_WARN_RATIO` | `0.80` | 0 < x < 1 |
| `AGENTBREAKER_MAX_REPEATS` | `3` | ≥ 2 |
| `AGENTBREAKER_SIMILARITY_THRESHOLD` | `0.85` | 0 < x ≤ 1 |
| `AGENTBREAKER_COOLDOWN_SECONDS` | `60` | ≥ 1 |
| `AGENTBREAKER_MAX_PAYLOAD_CHARS` | `64000` | ≥ 1024 |
| `AGENTBREAKER_MAX_CALLS_PER_MINUTE` | `60` | ≥ 1 |
| `AGENTBREAKER_HOST` | `127.0.0.1` | non-loopback requires API token |
| `AGENTBREAKER_PORT` | `8002` | 1–65535 |
| `AGENTBREAKER_API_TOKEN` | unset (auth off) | ≥ 16 chars when set |
| `AGENTBREAKER_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | plain hostnames, no `*` |
| `AGENTBREAKER_MAX_BODY_BYTES` | `1048576` | 1024 – 16 MiB |
| `AGENTGATE_URL` | unset (hook off) | http(s), no embedded credentials |
| `AGENTGATE_API_TOKEN` | unset | requires `AGENTGATE_URL` |

## API reference

### Verdict dict (library and `POST /check`)

```python
{
    "decision": "ALLOW" | "WARN" | "BLOCK",
    "action": "PROCEED" | "DOWNGRADE_MODEL" | "INJECT_STEP_BACK" | "HALT",
    "state": "CLOSED" | "OPEN" | "HALF_OPEN",
    "reason": str,               # human-readable, never contains payload text
    "run_id": str,
    "agent_id": str,
    "payload_sha256": str,       # canonical-JSON SHA-256 (suite contract)
    "run_tokens": int,           # recorded totals after this decision
    "run_cost_usd": float,
    "repeat_count": int,         # similar calls including this attempt
    "projected_tokens": int,     # totals if this call were recorded
    "projected_cost_usd": float,
    "recorded": bool,            # True for ALLOW/WARN, False for BLOCK
    "agentgate": dict | None,    # HTTP/agentgate path only
}
```

### HTTP endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | status, version, auth/AgentGate flags, aggregate stats |
| `POST /check` | verdict for a proposed call; optional `agentgate: true` + `agentgate_action` |
| `GET /runs?limit=50` | most recently updated runs |
| `GET /runs/{run_id}` | one run's state and totals (404 if unknown) |
| `GET /runs/{run_id}/calls?limit=100` | recorded calls (normalized text withheld) |
| `GET /calls?limit=50` | recent recorded calls across runs |
| `POST /runs/{run_id}/reset` | human override; JSON content type required |
| `GET /stats` | aggregate counts/totals |
| `GET /`, `GET /dashboard` | single-file dashboard |

`now_epoch` is deliberately not accepted over HTTP: the clock is a
host-side trust boundary. Mutating requests must send
`Content-Type: application/json` and are rejected cross-site
(localhost CSRF guard). Bodies over the cap get `413`; foreign Host
headers get `400`; missing/wrong Bearer token (when configured) gets
`401`.

### Library surface

- `src.config.BreakerConfig` — frozen validated config, `.from_env()`
- `src.breaker.CircuitBreaker` — `.check_and_record(...)`, `.reset_run(run_id)`, `.get_run(run_id)`
- `src.detector` — `hash_payload`, `normalize_text`, `jaccard_similarity`, `estimate_cost_usd`
- `src.agentgate` — `AgentGateClient`, `check_with_agentgate`
- `src.store.BreakerStore` — SQLite state (`list_runs`, `list_calls`, `list_recent_calls`, `stats`)

## The agent suite

| Project | Role |
|---------|------|
| [agent-replay](https://github.com/epicinternetbf/agent-replay) | Deterministic replay & time-travel debugging |
| [AgentGate](https://github.com/epicinternetbf/agentgate) | Policy-as-code firewall for tool calls |
| **agent-breaker** (this repo) | Token & retry circuit breaker |
| goal-harness (planned) | Verifiable goal completion with auto-rollback |

Shared `run_id`/`agent_id`, shared canonical-JSON `payload_sha256`, no
hard cross-repo dependencies, $0/local-first/SQLite throughout.

## Known limitations

- **Cost is an estimate.** The rate table is approximate list pricing;
  edit it for your provider. Cached/batch tiers are not modelled.
- **Loop window is the last 20 recorded calls.** A loop interleaved with
  more than 20 distinct calls between repeats will not be caught by
  similarity (budgets and rate limits still apply). Padding a repeated
  prompt with lots of filler words dilutes Jaccard similarity below the
  threshold, and a true paraphrase with different vocabulary is
  invisible to a deterministic detector — the price of no LLM judge.
- **Budgets are per run, not per agent or per day.** An agent that
  starts a fresh `run_id` gets a fresh budget.
- **The host is trusted, the agent is not.** Token counts, `now_epoch`,
  and `reset_run` are host-side inputs: feed token counts from the
  provider's usage response, never from the agent's own claim, and
  never let the agent supply the clock or call `reset_run` itself.
- **Single-host SQLite.** Correct under threads/processes on one machine
  (WAL + immediate transactions); not a distributed breaker.
- **`reset_run` deletes the run's recorded calls** in this store.
  agent-replay is the suite's audit trail; this database is operational
  state. The file is created owner-only (`0600`) on POSIX and `data/` is
  gitignored.
- **Server auth is a single shared Bearer token.** Per-agent tokens and
  TLS termination (via a reverse proxy) are deployment concerns beyond
  loopback use.

## Development

```bash
.venv/bin/python -m pytest -q        # 151 tests
.venv/bin/python -m src.cli demo     # offline demo
```

Windows: `.\.venv\Scripts\python.exe -m pytest -v tests\test_breaker.py`
(and `tests\test_server.py`, `tests\test_cli.py`). Server tests skip
cleanly if FastAPI/httpx are not installed, so a core-only checkout
still passes the Milestone 1 suite. Randomized tests are seeded
(`20261227`) so failures reproduce exactly.

## Raising issues

Open a GitHub issue with the verdict dict (redact payloads), your
`AGENTBREAKER_*` settings, and the Python version — templates are
provided. For security reports, see [SECURITY.md](SECURITY.md): use a
private security advisory, not a public issue.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: core stays
stdlib-only, decisions stay deterministic and fail-closed, every
behaviour change gets a (seeded, if randomized) test.

## License

MIT — see [LICENSE](LICENSE).

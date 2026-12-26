# agent-breaker

**A token & retry circuit breaker for AI agents.** Local-first, zero-cost,
MIT-licensed, Python 3.11+ standard library only — no paid APIs, no LLM
judges, no network calls in the decision path.

Agents fail expensively: a retry loop re-sends the same failing call
forever, or a run quietly burns its whole token budget on one task.
agent-breaker sits in front of every LLM/tool call and returns a
deterministic verdict before the call executes:

| Decision | Action | Meaning |
|----------|--------|---------|
| `ALLOW` | `PROCEED` | Within budget, no loop detected. |
| `WARN` | `INJECT_STEP_BACK` | Near-duplicate retries are forming — tell the agent to change approach. |
| `WARN` | `DOWNGRADE_MODEL` | Token/cost budget past the warning ratio — switch to a cheaper model or wrap up. |
| `BLOCK` | `HALT` | Loop, budget, rate limit, open circuit, or malformed call. Do not execute. |

It is Project 3 of a four-project suite and syncs with its siblings by
contract, not by dependency: the same `run_id`/`agent_id` identity and
the same canonical-JSON `payload_sha256` as
[agent-replay](https://github.com/epicinternetbf/agent-replay) (replay &
time-travel debugging) and
[AgentGate](https://github.com/epicinternetbf/agentgate) (policy-as-code
firewall), so a breaker decision lines up with the recorded trace and the
policy verdict for the same call.

## Status

Milestone 1 — the core breaker engine (`src/config.py`, `src/detector.py`,
`src/store.py`, `src/breaker.py`) with a comprehensive pytest suite.
Milestone 2 adds a FastAPI server on `127.0.0.1:8002`, a local dashboard,
and an optional AgentGate `/evaluate` hook.

## Quick start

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

Run the tests (Windows PowerShell, from the project folder):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v tests\test_breaker.py
```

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
   never returns `ALLOW` and never corrupts totals.
2. **Circuit state** — `OPEN` blocks until the cooldown expires, then one
   `HALF_OPEN` probe is allowed. A clean probe closes the circuit; a
   probe that loops or breaches budget re-opens it; a `WARN` probe stays
   `HALF_OPEN`.
3. **Rate limit** — more than `max_calls_per_minute` recorded calls in
   the last minute blocks (transiently; the circuit does not trip).
4. **Loop detection** — exact `payload_sha256` repeats *or* near-duplicates
   (normalized text with UUIDs/timestamps/row ids/numbers collapsed,
   Jaccard similarity ≥ threshold) over the run's last 20 recorded calls.
   The call that reaches `max_repeats` similar calls trips the breaker.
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
keys (`api_key`, `password`, …) and known secret formats (GitHub/AWS/
OpenAI-style tokens, JWTs, PEM blocks, bearer tokens) never reach the
database. `payload_sha256` is always the hash of the original payload.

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

## Verdict reference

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
}
```

## Known limitations (Milestone 1)

- **No server or dashboard yet** — library only until Milestone 2.
- **Cost is an estimate.** The rate table is approximate list pricing;
  edit it for your provider. Cached/batch tiers are not modelled.
- **Loop window is the last 20 recorded calls.** A loop interleaved with
  more than 20 distinct calls between repeats will not be caught by
  similarity (budgets and rate limits still apply). Likewise, padding a
  repeated prompt with lots of new filler words dilutes Jaccard
  similarity below the threshold, and a true paraphrase with different
  vocabulary is invisible to a deterministic detector — that is the
  price of no LLM judge.
- **Budgets are per run, not per agent or per day.** An agent that
  starts a fresh `run_id` gets a fresh budget. Cross-run caps are a
  later milestone.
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

## Raising issues

Open a GitHub issue with the verdict dict (redact payloads), your
`AGENTBREAKER_*` settings, and the Python version. For security reports,
please open a private security advisory on the repository instead of a
public issue.

## Contributing

Issues and pull requests are welcome. Keep `src/` standard-library only,
keep decisions deterministic and fail-closed, and add a test for every
behaviour change — randomized cases should be seeded so failures
reproduce.

## License

MIT — see [LICENSE](LICENSE).

# Security policy

agent-breaker is a local-first safety component: it decides whether an
agent's next call may proceed. Treat bypasses of that decision as
security bugs.

## Reporting a vulnerability

Please open a **private security advisory** on this repository
(Security tab → Report a vulnerability) instead of a public issue.
Include the verdict dict (redact payloads), your `AGENTBREAKER_*`
settings, and the Python version. You should get a response within a
few days; fixes ship as a patch release with a regression test.

## Security model

- **Fail closed.** Malformed/oversized payloads, negative tokens, bad
  identities, a locked/corrupt database, and an unreachable AgentGate
  (when the hook is enabled) all produce `BLOCK`, never `ALLOW`.
- **Host is trusted, agent is not.** Token counts, the clock
  (`now_epoch`, library-only — never accepted over HTTP), and
  `reset_run` are host-side inputs. Feed token counts from the
  provider's usage response, never from the agent's own claim.
- **Server binds loopback by default** (`127.0.0.1:8002`), refuses a
  non-loopback bind without `AGENTBREAKER_API_TOKEN`, allowlists Host
  headers (DNS-rebinding guard), caps request bodies at 1 MB on the
  streamed bytes, and rejects cross-site/form-encoded mutating
  requests (localhost CSRF guard).
- **Stored text is redacted.** Normalized payload text has
  secret-looking keys and known secret formats replaced before it
  reaches SQLite; the database file is created owner-only (`0600`) on
  POSIX and `data/` is gitignored. Still protect the DB file: it
  contains run metadata and normalized prompts.
- **No network in the core.** The breaker itself makes no network
  calls and uses no LLM judge; the only outbound call is the optional
  AgentGate `/evaluate` hook to an operator-configured URL, with
  redirects refused and the response size capped.

## Known ceilings

Deterministic detection has limits: filler-word padding dilutes
Jaccard similarity, true paraphrases are invisible, budgets are
per-`run_id` (a fresh run id gets a fresh budget), and cost is an
estimate from a local rate table. These are documented in the README
limitations and tracked as issues; they are mitigated by budgets and
rate limits, not eliminated.

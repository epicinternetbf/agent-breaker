# Contributing

Thanks for helping make agent-breaker safer and more useful.

## Ground rules

- **Core stays standard-library only.** `src/config.py`,
  `src/detector.py`, `src/store.py`, `src/breaker.py`,
  `src/agentgate.py`, and `src/cli.py` must not gain third-party
  imports. FastAPI/uvicorn are only for `src/main.py`.
- **Decisions stay deterministic and fail-closed.** No LLM judges, no
  network calls in the decision path, no `time.sleep` (inject
  `now_epoch`). Malformed input is a `BLOCK` verdict, not an exception
  an agent could crash past.
- **Every behaviour change gets a test.** Randomized cases must be
  seeded so failures reproduce; security fixes need a regression test
  with the exact bypass input.
- **No personal data or secrets** in code, tests, fixtures, or docs.
  Databases, `.env` files, and logs are gitignored — keep it that way.

## Development

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # Windows: .\.venv\Scripts\python.exe
.venv/bin/python -m pytest -q
.venv/bin/python -m src.cli demo
.venv/bin/python -m src.main        # dashboard at http://127.0.0.1:8002/
```

## Pull requests

Keep PRs focused, describe the verdict/behaviour change and its test,
and note any config or API surface change in the README and CHANGELOG.
Security fixes: see [SECURITY.md](SECURITY.md) first.

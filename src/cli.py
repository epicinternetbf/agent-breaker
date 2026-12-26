"""Command-line interface for agent-breaker (Milestone 3).

    python -m src.cli serve                 # HTTP server + dashboard
    python -m src.cli demo                  # offline retry-loop demo
    python -m src.cli check --run-id r1 --agent-id a1 \
        --tool gpt-4o-mini --payload '{"prompt": "hi"}' \
        --input-tokens 100 --output-tokens 50
    python -m src.cli runs                  # list runs
    python -m src.cli show r1               # one run + its calls
    python -m src.cli reset r1              # human override
    python -m src.cli stats

Configuration comes from the same ``AGENTBREAKER_*`` environment
variables as the library/server (validated at startup).  ``check``
exits 0 on ALLOW/WARN and 2 on BLOCK, so shell scripts can gate on it:

    python -m src.cli check ... || echo "breaker said no"
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from src import __version__
from src.breaker import CircuitBreaker
from src.config import BreakerConfig
from src.store import BreakerStore


def _breaker() -> CircuitBreaker:
    config = BreakerConfig.from_env()
    return CircuitBreaker(config, BreakerStore(config))


def _print_json(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def run_demo() -> int:
    """Offline, deterministic demo: a retry loop gets cut off.

    Uses a throwaway temp database and injected timestamps -- no
    network, no API keys, same output every run.
    """
    with tempfile.TemporaryDirectory(prefix="agentbreaker-demo-") as tmp:
        config = BreakerConfig(
            db_path=str(Path(tmp) / "demo.db"),
            max_tokens_per_run=1_000,
            max_cost_usd_per_run=1.00,
        )
        breaker = CircuitBreaker(config, BreakerStore(config))
        now = 1_800_000_000.0
        print("agent-breaker demo: a runaway retry loop meets the breaker")
        print("-" * 64)
        attempts = [
            {"prompt": "retry fetching order 88412, request "
                       "550e8400-e29b-41d4-a716-446655440000, attempt 1"},
            {"prompt": "retry fetching order 99120, request "
                       "6ba7b810-9dad-41d1-80b4-00c04fd430c8, attempt 2"},
            {"prompt": "retry fetching order 12345, request "
                       "123e4567-e89b-12d3-a456-426614174000, attempt 3"},
            {"prompt": "retry fetching order 77777, request "
                       "123e4567-e89b-12d3-a456-426614174001, attempt 4"},
        ]
        for index, payload in enumerate(attempts):
            verdict = breaker.check_and_record(
                run_id="demo-run", agent_id="demo-agent",
                tool_or_model="gpt-4o-mini", payload=payload,
                input_tokens=120, output_tokens=40,
                is_error=True, now_epoch=now + index,
            )
            print(
                f"attempt {index + 1}: {verdict['decision']:<5} "
                f"{verdict['action']:<16} state={verdict['state']:<9} "
                f"repeats={verdict['repeat_count']} "
                f"tokens={verdict['run_tokens']}"
            )
            print(f"           {verdict['reason']}")
        print("-" * 64)
        print("Near-duplicate retries (fresh UUID/order id each time) were")
        print("caught by normalized-text similarity, not just exact hashes.")
        print("After the cooldown a clean probe closes the circuit:")
        probe = breaker.check_and_record(
            run_id="demo-run", agent_id="demo-agent",
            tool_or_model="gpt-4o-mini",
            payload={"prompt": "summarize what went wrong and stop"},
            input_tokens=80, output_tokens=30, now_epoch=now + 120,
        )
        print(
            f"probe:     {probe['decision']:<5} {probe['action']:<16} "
            f"state={probe['state']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-breaker",
        description="Token & retry circuit breaker for AI agents.",
    )
    parser.add_argument("--version", action="version",
                        version=f"agent-breaker {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="run the HTTP server + dashboard")
    sub.add_parser("demo", help="offline deterministic retry-loop demo")
    sub.add_parser("runs", help="list runs, most recently updated first")
    sub.add_parser("stats", help="aggregate counts and totals")

    check = sub.add_parser("check", help="evaluate one proposed call")
    check.add_argument("--run-id", required=True)
    check.add_argument("--agent-id", required=True)
    check.add_argument("--tool", required=True, help="tool or model name")
    check.add_argument("--payload", required=True,
                       help="JSON object payload, e.g. '{\"prompt\": \"hi\"}'")
    check.add_argument("--input-tokens", type=int, default=0)
    check.add_argument("--output-tokens", type=int, default=0)
    check.add_argument("--error", action="store_true",
                       help="mark the call as an error result")

    show = sub.add_parser("show", help="show one run and its recorded calls")
    show.add_argument("run_id")
    show.add_argument("--limit", type=int, default=50)

    reset = sub.add_parser("reset", help="human override: reset a run")
    reset.add_argument("run_id")

    args = parser.parse_args(argv)

    if args.command == "demo":
        return run_demo()
    if args.command == "serve":
        from src.main import main as serve_main

        serve_main()
        return 0

    try:
        breaker = _breaker()
    except ValueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1

    if args.command == "check":
        try:
            payload = json.loads(args.payload)
        except json.JSONDecodeError as exc:
            print(f"--payload is not valid JSON: {exc}", file=sys.stderr)
            return 1
        if not isinstance(payload, dict):
            print("--payload must be a JSON object", file=sys.stderr)
            return 1
        verdict = breaker.check_and_record(
            run_id=args.run_id,
            agent_id=args.agent_id,
            tool_or_model=args.tool,
            payload=payload,
            input_tokens=args.input_tokens,
            output_tokens=args.output_tokens,
            is_error=args.error,
        )
        _print_json(verdict)
        return 2 if verdict["decision"] == "BLOCK" else 0

    if args.command == "runs":
        _print_json(breaker.store.list_runs())
        return 0

    if args.command == "stats":
        _print_json(breaker.store.stats())
        return 0

    if args.command == "show":
        run = breaker.get_run(args.run_id)
        if run is None:
            print(f"unknown run_id: {args.run_id!r}", file=sys.stderr)
            return 1
        calls = breaker.store.list_calls(args.run_id, limit=args.limit)
        for call in calls:
            call.pop("normalized_text", None)
        _print_json({"run": run, "calls": calls})
        return 0

    if args.command == "reset":
        try:
            breaker.reset_run(args.run_id)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_json({"run_id": args.run_id, "state": "CLOSED", "reset": True})
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

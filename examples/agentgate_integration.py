"""agent-breaker + AgentGate: budget/loop gate AND policy gate.

With AgentGate running (default http://127.0.0.1:8000):

    AGENTGATE_URL=http://127.0.0.1:8000 python examples/agentgate_integration.py

Without AGENTGATE_URL set, this prints how to enable it and runs the
breaker-only path, so it is safe to run offline.
"""
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import os
import tempfile
from pathlib import Path

from src.agentgate import AgentGateClient, check_with_agentgate
from src.breaker import CircuitBreaker
from src.config import BreakerConfig
from src.store import BreakerStore


def main() -> None:
    config = BreakerConfig.from_env()
    with tempfile.TemporaryDirectory(prefix="agentbreaker-ag-") as tmp:
        breaker = CircuitBreaker(
            BreakerConfig(db_path=str(Path(tmp) / "breaker.db"),
                          max_cost_usd_per_run=100.0),
            BreakerStore(str(Path(tmp) / "breaker.db")),
        )
        client = None
        if config.agentgate_url:
            client = AgentGateClient(
                config.agentgate_url, token=config.agentgate_token
            )
            print(f"AgentGate hook enabled: {config.agentgate_url}")
        else:
            print("AGENTGATE_URL not set: breaker-only mode.")
            print("Start AgentGate, then re-run with "
                  "AGENTGATE_URL=http://127.0.0.1:8000")

        for sql in ("SELECT * FROM users", "DROP TABLE users"):
            verdict = check_with_agentgate(
                breaker, client,
                run_id="example-run", agent_id="example-agent",
                tool_or_model="run_sql", payload={"sql": sql},
                input_tokens=10, output_tokens=5, action="run_sql",
            )
            agentgate = verdict.get("agentgate") or {}
            print(
                f"{sql:<22} breaker+policy={verdict['decision']:<5} "
                f"agentgate={agentgate.get('decision', 'not consulted')}"
            )
            if verdict["decision"] == "BLOCK":
                print(f"  {verdict['reason']}")


if __name__ == "__main__":
    main()

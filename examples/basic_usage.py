"""Basic agent-breaker usage: gate every call, act on the verdict.

Run from the repository root:

    python examples/basic_usage.py

Uses a throwaway temp database; no network, no API keys.
"""
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import tempfile
from pathlib import Path

from src.breaker import CircuitBreaker
from src.config import BreakerConfig
from src.store import BreakerStore


def fake_llm_call(prompt: str) -> dict:
    """Stand-in for a real provider call."""
    return {"text": "done", "input_tokens": 120,
            "output_tokens": 40}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="agentbreaker-example-") as tmp:
        config = BreakerConfig(db_path=str(Path(tmp) / "breaker.db"))
        breaker = CircuitBreaker(config, BreakerStore(config))
        model = "gpt-4o"
        prompts = [
            "summarize the quarterly report",
            "retry fetching order 88412, it keeps timing out",
            "retry fetching order 99120, it keeps timing out",
            "retry fetching order 12345, it keeps timing out",
        ]
        for prompt in prompts:
            verdict = breaker.check_and_record(
                run_id="example-run",
                agent_id="example-agent",
                tool_or_model=model,
                payload={"prompt": prompt},
                input_tokens=120,
                output_tokens=40,
            )
            print(f"{verdict['decision']:<5} {verdict['action']:<16} {prompt}")
            if verdict["decision"] == "BLOCK":
                print(f"  HALT: {verdict['reason']}")
                break
            if verdict["action"] == "DOWNGRADE_MODEL":
                model = "gpt-4o-mini"
                print(f"  budget warning: downgrading to {model}")
            if verdict["action"] == "INJECT_STEP_BACK":
                prompt += "\nYou are repeating yourself; change approach."
                print("  loop warning: injecting step-back instruction")
            result = fake_llm_call(prompt)
            print(f"  -> {result['text']}")


if __name__ == "__main__":
    main()

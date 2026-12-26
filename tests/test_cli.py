"""Milestone 3 tests: CLI, demo, examples, packaging metadata."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src import __version__
from src.cli import main, run_demo

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTBREAKER_DB", str(tmp_path / "cli.db"))
    monkeypatch.setenv("AGENTBREAKER_MAX_COST_USD_PER_RUN", "100")
    return tmp_path


def run_cli(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_demo_runs_offline(capsys):
    assert run_demo() == 0
    out = capsys.readouterr().out
    assert "attempt 1: ALLOW" in out
    assert "attempt 2: WARN" in out
    assert "attempt 3: BLOCK" in out
    assert "probe:" in out and "CLOSED" in out


def test_cli_check_exit_codes(cli_env, capsys):
    argv = [
        "check", "--run-id", "r1", "--agent-id", "a1",
        "--tool", "gpt-4o-mini",
        "--payload", '{"prompt": "retry the failing query"}',
        "--input-tokens", "10", "--output-tokens", "5",
    ]
    code, out, _ = run_cli(capsys, *argv)
    assert code == 0
    assert json.loads(out)["decision"] == "ALLOW"
    code, out, _ = run_cli(capsys, *argv)
    assert code == 0
    assert json.loads(out)["decision"] == "WARN"
    code, out, _ = run_cli(capsys, *argv)
    assert code == 2  # BLOCK gates shell scripts
    assert json.loads(out)["decision"] == "BLOCK"


def test_cli_runs_show_reset_stats(cli_env, capsys):
    run_cli(capsys, "check", "--run-id", "r1", "--agent-id", "a1",
            "--tool", "gpt-4o-mini", "--payload", '{"prompt": "hello world"}',
            "--input-tokens", "10", "--output-tokens", "5")
    code, out, _ = run_cli(capsys, "runs")
    assert code == 0 and json.loads(out)[0]["run_id"] == "r1"
    code, out, _ = run_cli(capsys, "show", "r1")
    data = json.loads(out)
    assert data["run"]["total_input_tokens"] == 10
    assert len(data["calls"]) == 1
    assert "normalized_text" not in data["calls"][0]
    code, out, _ = run_cli(capsys, "stats")
    assert json.loads(out)["recorded_calls"] == 1
    code, out, _ = run_cli(capsys, "reset", "r1")
    assert code == 0 and json.loads(out)["reset"] is True
    code, _, err = run_cli(capsys, "show", "missing")
    assert code == 1 and "unknown run_id" in err
    code, _, err = run_cli(capsys, "reset", "missing")
    assert code == 1


def test_cli_bad_payload_and_bad_config(cli_env, capsys, monkeypatch):
    code, _, err = run_cli(
        capsys, "check", "--run-id", "r", "--agent-id", "a",
        "--tool", "m", "--payload", "not json")
    assert code == 1 and "not valid JSON" in err
    code, _, err = run_cli(
        capsys, "check", "--run-id", "r", "--agent-id", "a",
        "--tool", "m", "--payload", "[1,2]")
    assert code == 1 and "JSON object" in err
    monkeypatch.setenv("AGENTBREAKER_MAX_REPEATS", "1")
    code, _, err = run_cli(capsys, "runs")
    assert code == 1 and "configuration error" in err


def test_examples_run_offline():
    for example in ("basic_usage.py", "agentgate_integration.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "examples" / example)],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip()


def test_version_and_packaging_metadata():
    assert __version__ == "1.0.0"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.0.0"' in pyproject
    assert 'name = "agent-breaker"' in pyproject
    for name in ("SECURITY.md", "CHANGELOG.md", "CONTRIBUTING.md",
                 ".github/ISSUE_TEMPLATE/bug_report.md",
                 ".github/ISSUE_TEMPLATE/feature_request.md"):
        assert (ROOT / name).exists(), name
    # Demo binaries are uploaded separately from the text snapshot
    # (docs/demo.gif + docs/demo.mp4); the README must reference them,
    # and when present they must be non-empty.  CI must not go red
    # just because the binary upload has not landed yet.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/demo.gif" in readme and "docs/demo.mp4" in readme
    for name in ("docs/demo.gif", "docs/demo.mp4"):
        path = ROOT / name
        if path.exists():
            assert path.stat().st_size > 0, name

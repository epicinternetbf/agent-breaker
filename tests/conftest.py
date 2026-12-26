"""Isolated temp-DB fixtures for agent-breaker tests.

Every test gets its own throwaway SQLite file under pytest's
``tmp_path``, and ``AGENTBREAKER_DB`` is pointed at a temp file via
``monkeypatch``/module setup -- so the suite can never touch the real
``data/breaker.db``, no matter how it is invoked:

    python -m pytest -q
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Make `from src.breaker import ...` work from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Belt and braces: even code that builds a config from the environment
# outside the fixtures below (e.g. at import time) lands in a temp
# directory, never in data/breaker.db.  Fixtures override this per test.
os.environ.setdefault(
    "AGENTBREAKER_DB",
    os.path.join(tempfile.mkdtemp(prefix="agentbreaker-test-"), "breaker.db"),
)

from src.breaker import CircuitBreaker  # noqa: E402
from src.config import BreakerConfig  # noqa: E402
from src.store import BreakerStore  # noqa: E402


@pytest.fixture()
def breaker_db_path(tmp_path, monkeypatch):
    """Path to this test's isolated breaker DB, wired into the env var."""
    path = tmp_path / "breaker.db"
    monkeypatch.setenv("AGENTBREAKER_DB", str(path))
    return path


@pytest.fixture()
def make_breaker(tmp_path, monkeypatch):
    """Factory: a CircuitBreaker on its own isolated DB, with overrides.

    Defaults are test-friendly (cost cap high enough that token/loop
    tests are not shadowed by the $1 default); pass any BreakerConfig
    field to override.
    """
    counter = {"n": 0}

    def _make(**overrides):
        counter["n"] += 1
        db_path = tmp_path / f"breaker-{counter['n']}.db"
        monkeypatch.setenv("AGENTBREAKER_DB", str(db_path))
        settings = {"db_path": str(db_path), "max_cost_usd_per_run": 100.0}
        settings.update(overrides)
        config = BreakerConfig(**settings)
        return CircuitBreaker(config, BreakerStore(config))

    return _make


@pytest.fixture()
def breaker(make_breaker):
    """A default CircuitBreaker on an isolated temp DB."""
    return make_breaker()

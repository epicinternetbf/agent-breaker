"""SQLite state store for agent-breaker (Milestone 1).

One local SQLite file holds every run's breaker state, token/cost
totals, and the recorded calls the loop detector compares against.
Design rules, carried over from AgentGate / agent-replay hardening:

* Parameterized queries only -- no f-strings, no ``%`` formatting, no
  string-built SQL anywhere in this file.
* The exact PRAGMA order on every connection:
  ``busy_timeout`` first (so a contended writer waits instead of
  erroring), then ``journal_mode = WAL``, ``synchronous = NORMAL``,
  ``foreign_keys = ON``.
* A fresh connection per operation for file databases, so one store
  instance is safe to share across threads and several processes can
  use the same file under WAL.  ``":memory:"`` keeps a single shared
  connection guarded by a lock, so the database survives between
  calls; WAL does not apply to in-memory databases.
* Check-and-record runs inside one ``BEGIN IMMEDIATE`` transaction
  (see :meth:`BreakerStore.transaction`), so two threads racing the
  same ``run_id`` cannot both pass the budget/loop check and then both
  record -- the second writer waits, then re-reads the first writer's
  committed totals.

Standard library only.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from src.config import DEFAULT_DB_PATH, BreakerConfig

__all__ = ["BreakerStore", "iso_from_epoch"]

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('CLOSED','OPEN','HALF_OPEN'))
            DEFAULT 'CLOSED',
        total_input_tokens INTEGER NOT NULL DEFAULT 0,
        total_output_tokens INTEGER NOT NULL DEFAULT 0,
        total_cost_usd REAL NOT NULL DEFAULT 0.0,
        trip_reason TEXT,
        opened_at REAL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS calls (
        call_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        agent_id TEXT NOT NULL,
        tool_or_model TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        normalized_text TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        cost_usd REAL NOT NULL,
        is_error INTEGER NOT NULL DEFAULT 0,
        decision TEXT NOT NULL,
        created_at TEXT NOT NULL,
        created_epoch REAL NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_calls_run_epoch
        ON calls(run_id, created_epoch)
    """,
)


def iso_from_epoch(epoch: float) -> str:
    """ISO-8601 UTC string for an epoch second, e.g. 2026-12-27T00:20:54+00:00."""
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


class BreakerStore:
    """SQLite-backed breaker state: runs, totals, and recorded calls."""

    def __init__(self, db_path: str | Path | BreakerConfig | None = None) -> None:
        if isinstance(db_path, BreakerConfig):
            db_path = db_path.db_path
        if db_path is None:
            db_path = DEFAULT_DB_PATH
        db_path = os.fspath(db_path)
        if not isinstance(db_path, str) or not db_path.strip():
            raise ValueError("db_path must be a non-empty string")
        self.db_path = db_path.strip()
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None

        if not self._is_memory:
            path = Path(self.db_path).expanduser()
            self.db_path = str(path)
            if path.exists() and path.is_dir():
                raise ValueError(f"db_path is a directory: {self.db_path}")
            parent = path.parent
            if str(parent) and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)

        with self.transaction() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)

        if not self._is_memory:
            # The DB holds normalized payload text; keep it owner-only
            # where the platform supports it (POSIX).  Best effort on
            # Windows, where chmod only toggles the read-only bit.
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    # -- connections ------------------------------------------------------

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            isolation_level=None,  # explicit BEGIN/COMMIT below
            check_same_thread=not self._is_memory,
        )
        conn.row_factory = sqlite3.Row
        # Exact PRAGMA order on every connection (see module docstring).
        conn.execute("PRAGMA busy_timeout = 5000;")
        journal_mode = conn.execute("PRAGMA journal_mode = WAL;").fetchone()[0]
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory and str(journal_mode).lower() != "wal":
            conn.close()
            raise RuntimeError(
                f"could not enable WAL journal mode for {self.db_path} "
                f"(got {journal_mode!r}); refusing to run without it"
            )
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """One ``BEGIN IMMEDIATE`` write transaction.

        The whole check-and-record sequence runs inside this block, so
        the state a decision was based on cannot change underneath it.
        Commits on clean exit, rolls back on any exception, and always
        closes a file connection.
        """
        if self._is_memory:
            with self._lock:
                if self._memory_conn is None:
                    self._memory_conn = self._open_connection()
                conn = self._memory_conn
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                else:
                    conn.execute("COMMIT")
            return

        conn = self._open_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """A pragma-configured connection for read-only queries/tests."""
        if self._is_memory:
            with self._lock:
                if self._memory_conn is None:
                    self._memory_conn = self._open_connection()
                yield self._memory_conn
            return
        conn = self._open_connection()
        try:
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """Close the shared in-memory connection, if any.  Idempotent."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    # -- run rows ----------------------------------------------------------

    @staticmethod
    def fetch_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
        row = conn.execute(
            "SELECT run_id, agent_id, state, total_input_tokens, "
            "total_output_tokens, total_cost_usd, trip_reason, opened_at, "
            "updated_at FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def ensure_run(
        conn: sqlite3.Connection, run_id: str, agent_id: str, now_epoch: float
    ) -> dict:
        """Return the run row, creating it CLOSED on first sight.

        ``runs.agent_id`` records the agent that started the run; later
        calls in the same run may come from other agents (orchestrator
        plus sub-agents) and are recorded per-call in ``calls.agent_id``.
        """
        conn.execute(
            "INSERT OR IGNORE INTO runs (run_id, agent_id, state, updated_at) "
            "VALUES (?, ?, 'CLOSED', ?)",
            (run_id, agent_id, iso_from_epoch(now_epoch)),
        )
        run = BreakerStore.fetch_run(conn, run_id)
        assert run is not None  # just inserted or already present
        return run

    @staticmethod
    def set_state(
        conn: sqlite3.Connection,
        run_id: str,
        state: str,
        *,
        trip_reason: str | None,
        opened_at: float | None,
        now_epoch: float,
    ) -> None:
        conn.execute(
            "UPDATE runs SET state = ?, trip_reason = ?, opened_at = ?, "
            "updated_at = ? WHERE run_id = ?",
            (state, trip_reason, opened_at, iso_from_epoch(now_epoch), run_id),
        )

    # -- call rows ----------------------------------------------------------

    @staticmethod
    def recent_calls(
        conn: sqlite3.Connection, run_id: str, limit: int
    ) -> list[dict]:
        """The run's most recent recorded calls, newest first."""
        rows = conn.execute(
            "SELECT call_id, payload_sha256, normalized_text, decision, "
            "created_epoch FROM calls WHERE run_id = ? "
            "ORDER BY call_id DESC LIMIT ?",
            (run_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def count_calls_since(
        conn: sqlite3.Connection, run_id: str, since_epoch: float
    ) -> int:
        """Recorded calls with ``created_epoch`` after ``since_epoch``.

        Future-dated rows (clock skew, injected test clocks) also count:
        when in doubt, the rate limiter fails closed.
        """
        row = conn.execute(
            "SELECT COUNT(*) FROM calls WHERE run_id = ? AND created_epoch > ?",
            (run_id, since_epoch),
        ).fetchone()
        return int(row[0])

    @staticmethod
    def record_call(
        conn: sqlite3.Connection,
        *,
        run_id: str,
        agent_id: str,
        tool_or_model: str,
        payload_sha256: str,
        normalized_text: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        is_error: bool,
        decision: str,
        now_epoch: float,
    ) -> None:
        """Insert one call row and add its tokens/cost to the run totals.

        Both writes happen in the caller's transaction, and the totals
        update is atomic (``total = total + ?``), so concurrent writers
        can never lose an increment.  Only ALLOW/WARN calls are ever
        recorded -- a BLOCKed call never executed, so it must not
        consume budget or pollute the loop/rate windows.
        """
        conn.execute(
            "INSERT INTO calls (run_id, agent_id, tool_or_model, "
            "payload_sha256, normalized_text, input_tokens, output_tokens, "
            "cost_usd, is_error, decision, created_at, created_epoch) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                agent_id,
                tool_or_model,
                payload_sha256,
                normalized_text,
                input_tokens,
                output_tokens,
                cost_usd,
                1 if is_error else 0,
                decision,
                iso_from_epoch(now_epoch),
                now_epoch,
            ),
        )
        conn.execute(
            "UPDATE runs SET "
            "total_input_tokens = total_input_tokens + ?, "
            "total_output_tokens = total_output_tokens + ?, "
            "total_cost_usd = total_cost_usd + ?, "
            "updated_at = ? WHERE run_id = ?",
            (
                input_tokens,
                output_tokens,
                cost_usd,
                iso_from_epoch(now_epoch),
                run_id,
            ),
        )

    # -- convenience reads (own connection) --------------------------------

    def get_run(self, run_id: str) -> dict | None:
        with self.read_connection() as conn:
            return self.fetch_run(conn, run_id)

    @staticmethod
    def _check_limit(limit: int) -> int:
        if isinstance(limit, bool) or not isinstance(limit, int) \
                or limit < 1 or limit > 1000:
            raise ValueError("limit must be an integer between 1 and 1000")
        return limit

    def list_runs(self, limit: int = 50) -> list[dict]:
        """Most recently updated runs first (dashboard/API listing)."""
        self._check_limit(limit)
        with self.read_connection() as conn:
            rows = conn.execute(
                "SELECT run_id, agent_id, state, total_input_tokens, "
                "total_output_tokens, total_cost_usd, trip_reason, "
                "opened_at, updated_at FROM runs "
                "ORDER BY updated_at DESC, run_id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def list_recent_calls(self, limit: int = 50) -> list[dict]:
        """Most recent recorded calls across all runs, newest first."""
        self._check_limit(limit)
        with self.read_connection() as conn:
            rows = conn.execute(
                "SELECT call_id, run_id, agent_id, tool_or_model, "
                "payload_sha256, input_tokens, output_tokens, cost_usd, "
                "is_error, decision, created_at, created_epoch "
                "FROM calls ORDER BY call_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def stats(self) -> dict:
        """Aggregate counts/totals for health and dashboard KPIs."""
        with self.read_connection() as conn:
            run_row = conn.execute(
                "SELECT COUNT(*) AS runs, "
                "SUM(CASE WHEN state = 'OPEN' THEN 1 ELSE 0 END) AS open_runs, "
                "SUM(CASE WHEN state = 'HALF_OPEN' THEN 1 ELSE 0 END) "
                "AS half_open_runs, "
                "COALESCE(SUM(total_input_tokens), 0) AS input_tokens, "
                "COALESCE(SUM(total_output_tokens), 0) AS output_tokens, "
                "COALESCE(SUM(total_cost_usd), 0.0) AS cost_usd FROM runs"
            ).fetchone()
            call_row = conn.execute(
                "SELECT COUNT(*) AS calls, "
                "SUM(CASE WHEN decision = 'WARN' THEN 1 ELSE 0 END) AS warns, "
                "SUM(CASE WHEN is_error = 1 THEN 1 ELSE 0 END) AS errors "
                "FROM calls"
            ).fetchone()
        return {
            "runs": int(run_row["runs"]),
            "open_runs": int(run_row["open_runs"] or 0),
            "half_open_runs": int(run_row["half_open_runs"] or 0),
            "total_input_tokens": int(run_row["input_tokens"]),
            "total_output_tokens": int(run_row["output_tokens"]),
            "total_cost_usd": round(float(run_row["cost_usd"]), 10),
            "recorded_calls": int(call_row["calls"]),
            "warn_calls": int(call_row["warns"] or 0),
            "error_calls": int(call_row["errors"] or 0),
        }

    def list_calls(self, run_id: str, limit: int = 100) -> list[dict]:
        self._check_limit(limit)
        with self.read_connection() as conn:
            rows = conn.execute(
                "SELECT call_id, run_id, agent_id, tool_or_model, "
                "payload_sha256, normalized_text, input_tokens, "
                "output_tokens, cost_usd, is_error, decision, created_at, "
                "created_epoch FROM calls WHERE run_id = ? "
                "ORDER BY call_id ASC LIMIT ?",
                (run_id, limit),
            ).fetchall()
            return [dict(row) for row in rows]

"""Circuit-breaker engine for agent-breaker (Milestone 1).

:class:`CircuitBreaker.check_and_record` is the whole product surface
for this milestone: hand it a run/agent identity, the tool or model
about to be called, the call payload, and the call's token counts, and
it returns a structured verdict -- ``ALLOW``/``WARN``/``BLOCK`` plus the
action the caller should take (``PROCEED``, ``DOWNGRADE_MODEL``,
``INJECT_STEP_BACK``, or ``HALT``).

Semantics worth knowing before integrating:

* Rules are evaluated *before* recording.  Only ``ALLOW`` and ``WARN``
  calls are recorded and charged against the run's token/cost totals;
  a ``BLOCK``ed call never executed, so it consumes no budget and does
  not pollute the loop/rate windows.  Run totals therefore always
  equal the exact sum of recorded calls.
* ``repeat_count`` counts similar calls *including* the current
  attempt.  With the default ``max_repeats=3`` the second identical
  call warns (``INJECT_STEP_BACK``) and the third trips the breaker
  ``OPEN`` and blocks.  (With ``max_repeats=2`` there is no warn stage:
  first call proceeds, second blocks -- warning on every first-ever
  call would be noise.)
* Budgets are ceilings that recorded totals never reach: a call whose
  projected total would hit 100% of the token or cost cap is blocked
  and trips the breaker.  A budget-tripped run cannot recover through
  cooldown alone (the totals do not decay); a human calls
  :meth:`CircuitBreaker.reset_run`.
* Malformed input fails closed: missing/oversized/non-JSON payloads,
  negative or non-integer tokens, and bad identities return
  ``BLOCK``/``HALT`` with state ``OPEN`` and trip the run when the
  run/agent identity is usable.  Nothing malformed ever returns
  ``ALLOW`` and nothing malformed corrupts the totals.
* The normalized text stored for loop detection is redacted first:
  values under secret-looking keys and known secret formats never
  reach the database.  ``payload_sha256`` is always the hash of the
  original payload (the shared suite contract).

The entire check-and-record sequence runs in one ``BEGIN IMMEDIATE``
SQLite transaction, so concurrent threads/processes on the same
``run_id`` serialize instead of racing past the budget.

Standard library only.  No ``time.sleep`` anywhere: cooldowns are
evaluated against an injectable ``now_epoch``.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from typing import Any

from src.config import BreakerConfig
from src.detector import (
    canonical_json,
    estimate_cost_usd,
    hash_payload,
    jaccard_similarity,
    normalize_text,
)
from src.store import BreakerStore, iso_from_epoch

__all__ = ["CircuitBreaker", "RECENT_WINDOW"]

# How many of a run's most recent recorded calls the loop detector
# compares against.  A window (not the whole history) keeps a
# legitimate repeat much later in a long run from looking like a
# retry loop, and bounds the per-call similarity work.
RECENT_WINDOW = 20

_MAX_ID_CHARS = 256
_MAX_TOKENS_PER_CALL = 10**15
_MAX_EPOCH = 4_102_444_800.0  # 2100-01-01 UTC; beyond this is a bug, not a clock
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

# A key is sensitive when its separator/camelCase parts name a secret
# ("token", "auth", "pwd", "api_key", "x-api-key", ...) or its squashed
# form contains a known compound ("apiKey" -> "apikey", "accessToken"
# -> "accesstoken").  Bare "token"/"auth"/"pwd" keys are covered --
# the first audit round caught those leaking into stored text.
_SENSITIVE_KEY_PARTS = {
    "token", "auth", "secret", "password", "passwd", "pwd", "key",
    "credential", "credentials", "bearer", "session", "private",
    "authorization", "apikey",
}
_SENSITIVE_KEY_MARKERS = (
    "apikey", "secret", "password", "passwd", "privatekey",
    "credential", "authorization", "accesstoken", "refreshtoken",
    "authtoken", "sessiontoken", "clientsecret",
)


def _is_sensitive_key(key: str) -> bool:
    squashed = re.sub(r"[^a-z0-9]", "", key.lower())
    if any(marker in squashed for marker in _SENSITIVE_KEY_MARKERS):
        return True
    parts = {
        part.lower()
        for part in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", key)
    }
    parts.update(part for part in re.split(r"[^A-Za-z0-9]+", key.lower()) if part)
    return bool(parts & _SENSITIVE_KEY_PARTS)


_SECRET_FORMAT_RES = (
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{10,}"),
    re.compile(r"(?i)basic\s+[A-Za-z0-9+/]{8,}={0,2}"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
)


def _redacted_copy(value: Any) -> Any:
    """Deep-copy a validated payload with secrets replaced by a marker."""
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>" if _is_sensitive_key(key) else _redacted_copy(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redacted_copy(item) for item in value]
    if isinstance(value, str):
        result = value
        for pattern in _SECRET_FORMAT_RES:
            result = pattern.sub("<redacted>", result)
        return result
    return value


def _valid_label(value: object) -> str | None:
    """Return the stripped label, or None if it is not a usable identity."""
    if not isinstance(value, str):
        return None
    label = value.strip()
    if not label or len(label) > _MAX_ID_CHARS:
        return None
    if _CONTROL_CHARS_RE.search(label):
        return None
    return label


def _valid_epoch(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    epoch = float(value)
    if not math.isfinite(epoch) or epoch < 0 or epoch > _MAX_EPOCH:
        return None
    return epoch


def _at_or_above(value: float, threshold: float) -> bool:
    return value >= threshold or math.isclose(
        value, threshold, rel_tol=1e-9, abs_tol=1e-12
    )


class CircuitBreaker:
    """Token/cost budget + retry-loop circuit breaker for agent runs."""

    def __init__(
        self,
        config: BreakerConfig | None = None,
        store: BreakerStore | None = None,
    ) -> None:
        self.config = config if config is not None else BreakerConfig.from_env()
        # An explicitly supplied store wins for the database location;
        # the config still governs every threshold.
        self.store = store if store is not None else BreakerStore(self.config)

    # -- verdict construction ----------------------------------------------

    @staticmethod
    def _verdict(
        *,
        decision: str,
        action: str,
        state: str,
        reason: str,
        run_id: str,
        agent_id: str,
        payload_sha256: str,
        run_tokens: int,
        run_cost_usd: float,
        repeat_count: int,
        projected_tokens: int,
        projected_cost_usd: float,
        recorded: bool,
    ) -> dict:
        return {
            "decision": decision,
            "action": action,
            "state": state,
            "reason": reason,
            "run_id": run_id,
            "agent_id": agent_id,
            "payload_sha256": payload_sha256,
            "run_tokens": run_tokens,
            "run_cost_usd": round(run_cost_usd, 10),
            "repeat_count": repeat_count,
            "projected_tokens": projected_tokens,
            "projected_cost_usd": round(projected_cost_usd, 10),
            "recorded": recorded,
        }

    # -- main entry point ----------------------------------------------------

    def check_and_record(
        self,
        run_id: str,
        agent_id: str,
        tool_or_model: str,
        payload: dict,
        input_tokens: int = 0,
        output_tokens: int = 0,
        is_error: bool = False,
        now_epoch: float | None = None,
    ) -> dict:
        """Evaluate one intended call and record it if it may proceed.

        Returns the verdict dict described in the module docstring.
        Never raises for malformed *call* input -- that is a ``BLOCK``
        verdict, not an exception -- so a buggy agent cannot crash its
        way past the breaker.
        """
        cfg = self.config

        # --- validate identity / clock / tokens / payload (no DB yet) ---
        clean_run_id = _valid_label(run_id)
        clean_agent_id = _valid_label(agent_id)
        clean_tool = _valid_label(tool_or_model)

        if now_epoch is None:
            now = time.time()
            clock_error: str | None = None
        else:
            parsed_now = _valid_epoch(now_epoch)
            if parsed_now is None:
                now = time.time()
                clock_error = f"now_epoch is not a valid epoch time: {now_epoch!r}"
            else:
                now = parsed_now
                clock_error = None

        errors: list[str] = []
        if clean_run_id is None:
            errors.append("run_id must be a non-empty string (max 256 chars)")
        if clean_agent_id is None:
            errors.append("agent_id must be a non-empty string (max 256 chars)")
        if clean_tool is None:
            errors.append("tool_or_model must be a non-empty string (max 256 chars)")
        if clock_error is not None:
            errors.append(clock_error)
        for label, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{label} must be an integer, got {value!r}")
            elif value < 0:
                errors.append(f"{label} must be >= 0, got {value}")
            elif value > _MAX_TOKENS_PER_CALL:
                errors.append(f"{label} is implausibly large: {value}")
        if not isinstance(is_error, bool):
            errors.append(f"is_error must be a bool, got {is_error!r}")

        payload_sha256 = ""
        normalized_text = ""
        if not isinstance(payload, dict) or not payload:
            errors.append("payload must be a non-empty dict")
        else:
            try:
                canonical = canonical_json(payload)
            except (TypeError, ValueError, RecursionError) as exc:
                errors.append(f"payload is not canonical JSON: {exc}")
            else:
                payload_sha256 = hash_payload(payload)
                if len(canonical) > cfg.max_payload_chars:
                    errors.append(
                        f"payload is {len(canonical)} chars, over the "
                        f"{cfg.max_payload_chars}-char limit"
                    )
                else:
                    # ensure_ascii=False here (unlike the hash's
                    # canonical form, which must match agent-replay
                    # byte-for-byte) so non-ASCII text stays readable
                    # and tokenizes by meaning, not by \uXXXX escapes.
                    normalized_text = normalize_text(
                        json.dumps(
                            _redacted_copy(payload),
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                        )
                    )

        # Without a usable identity there is no run to trip or charge;
        # fail closed synthetically.
        if clean_run_id is None or clean_agent_id is None:
            return self._verdict(
                decision="BLOCK",
                action="HALT",
                state="OPEN",
                reason="malformed call: " + "; ".join(errors),
                run_id=clean_run_id or "",
                agent_id=clean_agent_id or "",
                payload_sha256=payload_sha256,
                run_tokens=0,
                run_cost_usd=0.0,
                repeat_count=0,
                projected_tokens=0,
                projected_cost_usd=0.0,
                recorded=False,
            )

        assert clean_tool is not None or errors  # tool error handled below

        try:
            return self._check_and_record_in_db(
                cfg=cfg,
                clean_run_id=clean_run_id,
                clean_agent_id=clean_agent_id,
                clean_tool=clean_tool,
                errors=errors,
                now=now,
                payload_sha256=payload_sha256,
                normalized_text=normalized_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                is_error=is_error,
            )
        except sqlite3.Error as exc:
            # Locked/corrupt/full database: fail closed with a BLOCK
            # verdict instead of raising into the agent loop, where a
            # careless caller might treat an exception as "proceed".
            return self._verdict(
                decision="BLOCK",
                action="HALT",
                state="OPEN",
                reason=f"breaker database unavailable ({exc}); failing closed",
                run_id=clean_run_id,
                agent_id=clean_agent_id,
                payload_sha256=payload_sha256,
                run_tokens=0,
                run_cost_usd=0.0,
                repeat_count=0,
                projected_tokens=0,
                projected_cost_usd=0.0,
                recorded=False,
            )

    def _check_and_record_in_db(
        self,
        *,
        cfg: BreakerConfig,
        clean_run_id: str,
        clean_agent_id: str,
        clean_tool: str | None,
        errors: list[str],
        now: float,
        payload_sha256: str,
        normalized_text: str,
        input_tokens: int,
        output_tokens: int,
        is_error: bool,
    ) -> dict:
        with self.store.transaction() as conn:
            run = self.store.ensure_run(conn, clean_run_id, clean_agent_id, now)
            run_tokens = run["total_input_tokens"] + run["total_output_tokens"]
            run_cost = float(run["total_cost_usd"])

            # --- malformed call: BLOCK / OPEN, totals untouched ---
            if errors:
                reason = "malformed call: " + "; ".join(errors)
                if run["state"] != "OPEN":
                    self.store.set_state(
                        conn,
                        clean_run_id,
                        "OPEN",
                        trip_reason=reason,
                        opened_at=now,
                        now_epoch=now,
                    )
                # Already OPEN: keep the original opened_at so garbage
                # input cannot extend the cooldown indefinitely.
                return self._verdict(
                    decision="BLOCK",
                    action="HALT",
                    state="OPEN",
                    reason=reason,
                    run_id=clean_run_id,
                    agent_id=clean_agent_id,
                    payload_sha256=payload_sha256,
                    run_tokens=run_tokens,
                    run_cost_usd=run_cost,
                    repeat_count=0,
                    projected_tokens=run_tokens,
                    projected_cost_usd=run_cost,
                    recorded=False,
                )

            assert clean_tool is not None
            call_tokens = input_tokens + output_tokens
            call_cost = estimate_cost_usd(clean_tool, input_tokens, output_tokens)
            projected_tokens = run_tokens + call_tokens
            projected_cost = run_cost + call_cost

            # Loop similarity against the recent window (computed for
            # every verdict so repeat_count is always meaningful).
            recent = self.store.recent_calls(conn, clean_run_id, RECENT_WINDOW)
            similar = 0
            for prior in recent:
                if prior["payload_sha256"] == payload_sha256 or (
                    jaccard_similarity(normalized_text, prior["normalized_text"])
                    >= cfg.similarity_threshold
                ):
                    similar += 1
            repeat_count = similar + 1

            def block(state: str, reason: str) -> dict:
                return self._verdict(
                    decision="BLOCK",
                    action="HALT",
                    state=state,
                    reason=reason,
                    run_id=clean_run_id,
                    agent_id=clean_agent_id,
                    payload_sha256=payload_sha256,
                    run_tokens=run_tokens,
                    run_cost_usd=run_cost,
                    repeat_count=repeat_count,
                    projected_tokens=projected_tokens,
                    projected_cost_usd=projected_cost,
                    recorded=False,
                )

            # --- circuit state ---
            state = run["state"]
            was_half_open = False
            if state == "OPEN":
                opened_at = run["opened_at"]
                if opened_at is None:
                    # Corrupt/manual state: an OPEN circuit with no
                    # opened_at has no provable cooldown expiry, so it
                    # stays shut until a human resets the run.
                    return block(
                        "OPEN",
                        "circuit is OPEN with no opened_at timestamp; "
                        "reset the run to recover",
                    )
                elapsed = now - opened_at
                if elapsed < cfg.cooldown_seconds:
                    remaining = math.ceil(cfg.cooldown_seconds - elapsed)
                    return block(
                        "OPEN",
                        f"circuit is OPEN ({run['trip_reason'] or 'tripped'}); "
                        f"retry after {remaining}s or reset the run",
                    )
                # Cooldown expired: exactly one probe gets through the
                # remaining checks as HALF_OPEN.
                state = "HALF_OPEN"
                was_half_open = True
                self.store.set_state(
                    conn,
                    clean_run_id,
                    "HALF_OPEN",
                    trip_reason=run["trip_reason"],
                    opened_at=opened_at,
                    now_epoch=now,
                )
            elif state == "HALF_OPEN":
                was_half_open = True

            # --- per-run rate limit (transient: block, do not trip) ---
            calls_last_minute = self.store.count_calls_since(
                conn, clean_run_id, now - 60.0
            )
            if calls_last_minute >= cfg.max_calls_per_minute:
                return block(
                    state,
                    f"rate limit: {calls_last_minute} recorded calls in the "
                    f"last minute (max {cfg.max_calls_per_minute})",
                )

            # --- loop detection + budgets ---
            loop_hard = repeat_count >= cfg.max_repeats
            loop_warn = (
                repeat_count == cfg.max_repeats - 1 and repeat_count >= 2
            )
            token_hard = projected_tokens >= cfg.max_tokens_per_run
            cost_hard = _at_or_above(projected_cost, cfg.max_cost_usd_per_run)
            token_warn = projected_tokens >= cfg.warn_ratio * cfg.max_tokens_per_run
            cost_warn = _at_or_above(
                projected_cost, cfg.warn_ratio * cfg.max_cost_usd_per_run
            )

            if loop_hard or token_hard or cost_hard:
                reasons: list[str] = []
                if loop_hard:
                    reasons.append(
                        f"retry loop: {repeat_count} similar calls "
                        f"(max_repeats={cfg.max_repeats})"
                    )
                if token_hard:
                    reasons.append(
                        f"token budget: projected {projected_tokens} tokens "
                        f"reaches the {cfg.max_tokens_per_run}-token cap"
                    )
                if cost_hard:
                    reasons.append(
                        f"cost budget: projected ${projected_cost:.6f} "
                        f"reaches the ${cfg.max_cost_usd_per_run:.2f} cap"
                    )
                reason = "; ".join(reasons)
                self.store.set_state(
                    conn,
                    clean_run_id,
                    "OPEN",
                    trip_reason=reason,
                    opened_at=now,
                    now_epoch=now,
                )
                return block("OPEN", reason)

            if loop_warn:
                decision, action = "WARN", "INJECT_STEP_BACK"
                reason = (
                    f"possible retry loop: {repeat_count} similar calls; "
                    "step back and change approach before retrying"
                )
            elif token_warn or cost_warn:
                decision, action = "WARN", "DOWNGRADE_MODEL"
                which = "token" if token_warn else "cost"
                reason = (
                    f"{which} budget at or over "
                    f"{int(cfg.warn_ratio * 100)}% of the per-run cap; "
                    "downgrade the model or wrap up"
                )
            else:
                decision, action = "ALLOW", "PROCEED"
                reason = "within budget; no retry loop detected"

            # --- record the proceeding call and charge the run ---
            self.store.record_call(
                conn,
                run_id=clean_run_id,
                agent_id=clean_agent_id,
                tool_or_model=clean_tool,
                payload_sha256=payload_sha256,
                normalized_text=normalized_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=call_cost,
                is_error=is_error,
                decision=decision,
                now_epoch=now,
            )

            final_state = state
            if was_half_open and decision == "ALLOW":
                # Clean probe: the run has recovered.
                final_state = "CLOSED"
                self.store.set_state(
                    conn,
                    clean_run_id,
                    "CLOSED",
                    trip_reason=None,
                    opened_at=None,
                    now_epoch=now,
                )
                reason = "half-open probe succeeded; circuit closed"
            # A WARN probe stays HALF_OPEN: it proceeded, but it has not
            # proven the run healthy yet.  The next clean call closes it.

            updated = self.store.fetch_run(conn, clean_run_id)
            assert updated is not None
            return self._verdict(
                decision=decision,
                action=action,
                state=final_state,
                reason=reason,
                run_id=clean_run_id,
                agent_id=clean_agent_id,
                payload_sha256=payload_sha256,
                run_tokens=updated["total_input_tokens"]
                + updated["total_output_tokens"],
                run_cost_usd=float(updated["total_cost_usd"]),
                repeat_count=repeat_count,
                projected_tokens=projected_tokens,
                projected_cost_usd=projected_cost,
                recorded=True,
            )

    # -- human override ------------------------------------------------------

    def reset_run(self, run_id: str, now_epoch: float | None = None) -> None:
        """Explicit human override: close the circuit and start fresh.

        Zeroes the token/cost totals and deletes the run's recorded
        calls, so loop/rate history cannot instantly re-trip a run a
        human has deliberately cleared.  (agent-replay remains the
        audit trail; this store is operational state.)  Raises
        ``ValueError`` for a malformed or unknown ``run_id`` -- a typo
        in an override must never silently reset nothing.
        """
        clean_run_id = _valid_label(run_id)
        if clean_run_id is None:
            raise ValueError("run_id must be a non-empty string (max 256 chars)")
        if now_epoch is None:
            now = time.time()
        else:
            parsed = _valid_epoch(now_epoch)
            if parsed is None:
                raise ValueError(f"now_epoch is not a valid epoch time: {now_epoch!r}")
            now = parsed

        with self.store.transaction() as conn:
            if self.store.fetch_run(conn, clean_run_id) is None:
                raise ValueError(f"unknown run_id: {clean_run_id!r}")
            conn.execute("DELETE FROM calls WHERE run_id = ?", (clean_run_id,))
            conn.execute(
                "UPDATE runs SET state = 'CLOSED', total_input_tokens = 0, "
                "total_output_tokens = 0, total_cost_usd = 0.0, "
                "trip_reason = NULL, opened_at = NULL, updated_at = ? "
                "WHERE run_id = ?",
                (iso_from_epoch(now), clean_run_id),
            )

    def get_run(self, run_id: str) -> dict | None:
        """Current stored state for a run, or None if never seen."""
        return self.store.get_run(run_id)

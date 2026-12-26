"""Optional AgentGate ``/evaluate`` hook (Milestone 2).

agent-breaker caps *how much* an agent may spend and how often it may
repeat itself; AgentGate decides whether a specific tool call is
*allowed by policy*.  When both run, a call should have to pass both.

Order of evaluation in :func:`check_with_agentgate`:

1. The breaker checks first (budget/loop/rate/state).  A breaker
   ``BLOCK`` short-circuits -- AgentGate is not consulted for a call
   that is not going to happen anyway.
2. If the breaker allows/warns, AgentGate evaluates the same payload.
   An AgentGate ``BLOCK`` or ``REQUIRE_APPROVAL`` overrides the final
   decision to ``BLOCK``/``HALT``.  The breaker call stays recorded:
   the attempt happened, it consumed budget, and repeated policy-blocked
   retries are exactly the loop the breaker exists to catch.
3. If AgentGate is configured but unreachable or returns garbage, the
   final decision is ``BLOCK`` -- a policy check that cannot run must
   never silently become an allow.

Standard library only (``urllib``); the core breaker stays dependency
free and this hook is entirely optional.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

__all__ = [
    "AgentGateClient",
    "AgentGateUnavailable",
    "check_with_agentgate",
]

_MAX_RESPONSE_BYTES = 1_048_576
_VALID_DECISIONS = ("ALLOW", "BLOCK", "REQUIRE_APPROVAL")


class AgentGateUnavailable(RuntimeError):
    """AgentGate could not be reached or returned an unusable verdict."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: a policy verdict must come from the configured
    origin, not wherever a 3xx points."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        raise AgentGateUnavailable(
            f"AgentGate redirected ({code}) to {newurl!r}; refusing to follow"
        )


class AgentGateClient:
    """Minimal client for AgentGate's ``POST /evaluate`` endpoint."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        self.base_url = base_url.strip().rstrip("/")
        self._token = token
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        self.timeout_seconds = float(timeout_seconds)
        self._opener = urllib.request.build_opener(_NoRedirectHandler)

    def evaluate(self, agent_id: str, action: str, payload: dict) -> dict:
        """Return AgentGate's verdict dict, or raise AgentGateUnavailable."""
        body = json.dumps(
            {"agent_id": agent_id, "action": action, "payload": payload}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/evaluate",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        if self._token:
            request.add_header("Authorization", f"Bearer {self._token}")
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
        except AgentGateUnavailable:
            raise
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AgentGateUnavailable(f"AgentGate unreachable: {exc}") from exc
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise AgentGateUnavailable("AgentGate response exceeded 1 MB")
        try:
            verdict = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgentGateUnavailable(
                f"AgentGate returned non-JSON response: {exc}"
            ) from exc
        if not isinstance(verdict, dict) or verdict.get("decision") not in _VALID_DECISIONS:
            raise AgentGateUnavailable(
                f"AgentGate returned an unusable verdict: {verdict!r}"
            )
        return verdict


def check_with_agentgate(
    breaker: Any,
    client: AgentGateClient | None,
    *,
    run_id: str,
    agent_id: str,
    tool_or_model: str,
    payload: dict,
    input_tokens: int = 0,
    output_tokens: int = 0,
    is_error: bool = False,
    action: str | None = None,
) -> dict:
    """Breaker check, then (if configured) AgentGate policy evaluation.

    Returns the breaker verdict dict plus an ``agentgate`` field: the
    AgentGate verdict, ``None`` when no client is configured or the
    breaker already blocked, or ``{"error": ...}`` when AgentGate
    could not be consulted (final decision forced to ``BLOCK``).
    """
    verdict = breaker.check_and_record(
        run_id=run_id,
        agent_id=agent_id,
        tool_or_model=tool_or_model,
        payload=payload,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        is_error=is_error,
    )
    if client is None or verdict["decision"] == "BLOCK":
        verdict["agentgate"] = None
        return verdict

    effective_action = action if action is not None else tool_or_model
    try:
        agentgate_verdict = client.evaluate(agent_id, effective_action, payload)
    except AgentGateUnavailable as exc:
        verdict["agentgate"] = {"error": str(exc)}
        verdict["decision"] = "BLOCK"
        verdict["action"] = "HALT"
        verdict["reason"] = (
            f"AgentGate policy check unavailable, failing closed: {exc}"
        )
        return verdict

    verdict["agentgate"] = agentgate_verdict
    if agentgate_verdict["decision"] in ("BLOCK", "REQUIRE_APPROVAL"):
        verdict["decision"] = "BLOCK"
        verdict["action"] = "HALT"
        rule = agentgate_verdict.get("rule_id", "unknown-rule")
        reason = agentgate_verdict.get("reason", "")
        verdict["reason"] = (
            f"AgentGate {agentgate_verdict['decision']} ({rule}): {reason}"
        ).strip()
    return verdict

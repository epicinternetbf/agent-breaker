"""Pure detection helpers for agent-breaker (Milestone 1).

No database, no network, no clock, no randomness: every function here
is deterministic, so the same payload always produces the same hash,
the same normalized text, and the same similarity score -- in this
project, in agent-replay, and in AgentGate.  That shared determinism
is the suite contract: loop detection here, divergence detection in
agent-replay, and policy verdicts in AgentGate must agree about what
"the same call" means.

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

__all__ = [
    "hash_payload",
    "canonical_json",
    "normalize_text",
    "jaccard_similarity",
    "estimate_cost_usd",
    "MODEL_RATES_PER_1M",
    "DEFAULT_RATE_PER_1M",
]

# ---------------------------------------------------------------------------
# Canonical JSON hashing (shared suite contract)
# ---------------------------------------------------------------------------


def _validate_json_value(value: object, path: str = "payload", depth: int = 0) -> None:
    """Reject values whose canonical JSON would not round-trip exactly.

    Non-string dict keys are coerced by ``json.dumps`` (``{1: "a"}`` and
    ``{"1": "a"}`` would hash identically, hiding a real difference),
    and NaN/Infinity serialize to tokens that are not valid JSON.  Both
    are rejected so a stored hash always identifies one exact payload.
    The depth cap turns a pathological nested payload into a clean
    ``ValueError`` instead of a ``RecursionError`` deep in the encoder.
    """
    if depth > 100:
        raise ValueError(f"{path} is nested too deeply (over 100 levels)")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path} keys must be strings, got {type(key).__name__}"
                )
            _validate_json_value(item, f"{path}.{key}", depth + 1)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]", depth + 1)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number, got {value!r}")
    elif value is None or isinstance(value, (str, bool, int)):
        return
    else:
        raise TypeError(
            f"{path} has unsupported type {type(value).__name__}; "
            "payloads must be JSON values (dict/list/str/int/float/bool/None)"
        )


def canonical_json(payload: dict) -> str:
    """Canonical JSON encoding: the one true byte form of a payload.

    Sorted keys, tight separators, UTF-8 when encoded -- byte-for-byte
    the same encoding agent-replay uses, so a payload hashed here
    matches the ``payload_sha256`` agent-replay records for the same
    call.
    """
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict, got {type(payload).__name__}")
    _validate_json_value(payload)
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def hash_payload(payload: dict) -> str:
    """Return the SHA-256 hex digest of ``payload``'s canonical JSON.

    Pure and deterministic: key order in the input dict does not affect
    the result, so ``hash_payload({"a": 1, "b": 2})`` always equals
    ``hash_payload({"b": 2, "a": 1})``.
    """
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Text normalization for near-duplicate retry detection
# ---------------------------------------------------------------------------

# Order matters: UUIDs and timestamps first (they contain digits and
# hyphens the later rules would mangle), then long hex / opaque ids,
# then plain numbers.
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)
# ISO-8601-ish timestamps and dates: 2026-12-27, 2026-12-27T00:20:54,
# 2026-12-27 00:20:54.123+05:30, 00:20:54, 12/27/2026 ...
_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:z|[+-]\d{2}:?\d{2})?)?\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\b"
)
# Long hex strings (hashes, request ids) and opaque alphanumeric ids
# that mix letters and digits (e.g. req_9f8e7d6c5b, ord-88412-x7).
_HEX_RE = re.compile(r"\b[0-9a-f]{16,}\b")
_OPAQUE_ID_RE = re.compile(r"\b(?=[a-z0-9_-]*\d)(?=[a-z0-9_-]*[a-z])[a-z0-9]+(?:[_-][a-z0-9]+)+\b")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?\b")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Collapse volatile details so near-identical retries match.

    Lowercases, replaces UUIDs, timestamps/dates/times, long hex and
    opaque ids, and plain numbers with stable placeholders, then
    collapses whitespace.  A failing retry that differs only by a fresh
    request UUID, a new timestamp, or a different row id therefore
    normalizes to exactly the same string as the attempt before it --
    which is what lets the loop detector catch retries that exact-hash
    matching alone would miss.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    result = text.lower()
    result = _UUID_RE.sub("<uuid>", result)
    result = _TIMESTAMP_RE.sub("<ts>", result)
    result = _HEX_RE.sub("<hex>", result)
    result = _OPAQUE_ID_RE.sub("<id>", result)
    result = _NUMBER_RE.sub("<num>", result)
    result = _WHITESPACE_RE.sub(" ", result)
    return result.strip()


def _tokens(text: str) -> set[str]:
    # Unicode-aware tokenization: placeholders (<uuid>, <num>, ...) stay
    # whole, CJK characters tokenize singly (they are not space
    # separated), and everything else splits on non-word characters.
    # An ASCII-only pattern would score two completely different
    # Chinese texts as identical (both token sets empty).
    return set(
        re.findall(
            r"<[a-z]+>|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W_]+",
            text.lower(),
            flags=re.UNICODE,
        )
    )


def jaccard_similarity(a: str, b: str) -> float:
    """Word/token-set Jaccard similarity of two texts, in [0.0, 1.0].

    Inputs are expected to be normalized already (see
    :func:`normalize_text`); tokenization lowercases defensively.
    Two empty texts are identical (1.0); an empty text against a
    non-empty one scores 0.0.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("jaccard_similarity expects two strings")
    tokens_a = _tokens(a)
    tokens_b = _tokens(b)
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


# ---------------------------------------------------------------------------
# Local cost estimation (editable rate table, never an API call)
# ---------------------------------------------------------------------------

# Approximate list prices in USD per 1M tokens: (input, output).
# These are estimates for budget enforcement, not billing truth --
# providers change prices, and cached/batch tiers differ.  Edit this
# table to match your provider; the breaker never calls a pricing API
# (zero-cost, local-first, and a network call in the budget path would
# be one more thing that can fail open).
MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1-mini": (1.10, 4.40),
    "o1": (15.00, 60.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-opus": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.1-8b": (0.05, 0.08),
    "llama-3.1-70b": (0.35, 0.40),
    "llama-3.1-405b": (2.70, 2.70),
    "mistral-small": (0.20, 0.60),
    "mistral-large": (2.00, 6.00),
}

# Unknown model with non-zero tokens: assume a mid-to-expensive model
# rather than free.  Underestimating cost is how budgets get blown;
# overestimating only trips the breaker early, which a human can reset.
DEFAULT_RATE_PER_1M: tuple[float, float] = (5.00, 15.00)


def _rate_for(model: str) -> tuple[float, float]:
    name = model.strip().lower()
    # Strip a provider prefix such as "openai/gpt-4o" or
    # "anthropic.claude-3-5-sonnet".
    for separator in ("/", ":"):
        if separator in name:
            name = name.rsplit(separator, 1)[-1]
    if name in MODEL_RATES_PER_1M:
        return MODEL_RATES_PER_1M[name]
    # Longest-prefix match so dated variants ("gpt-4o-mini-2024-07-18")
    # resolve to the most specific entry, never to a shorter prefix
    # that happens to be a different, pricier model.
    best: str | None = None
    for known in MODEL_RATES_PER_1M:
        if name.startswith(known) and (best is None or len(known) > len(best)):
            best = known
    if best is not None:
        return MODEL_RATES_PER_1M[best]
    return DEFAULT_RATE_PER_1M


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate the USD cost of one call from the local rate table.

    Pure and offline.  Raises ``ValueError`` for negative token counts
    (the breaker turns those into a BLOCK verdict before ever calling
    this) and ``TypeError`` for non-integer token counts.
    """
    if not isinstance(model, str):
        raise TypeError(f"model must be a string, got {type(model).__name__}")
    for label, value in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an integer, got {value!r}")
        if value < 0:
            raise ValueError(f"{label} must be >= 0, got {value}")
    input_rate, output_rate = _rate_for(model)
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000

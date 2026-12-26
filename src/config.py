"""Startup configuration for agent-breaker (Milestone 1).

Every setting is parsed and validated exactly once, at startup, into a
frozen :class:`BreakerConfig`.  An invalid value -- whether it arrives
through an ``AGENTBREAKER_*`` environment variable or through direct
construction in code -- raises :class:`ValueError` immediately, before
any request is served.  Nothing in this module is re-read mid-request,
so a bad deployment fails loudly at boot instead of silently widening a
budget or disabling loop detection while agents are running.

Standard library only.  No paid APIs, no LLM judges, no network.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

__all__ = ["BreakerConfig", "DEFAULT_DB_PATH"]

DEFAULT_DB_PATH = "data/breaker.db"

# Sanity ceilings.  These are not policy choices -- they exist so a typo
# such as AGENTBREAKER_MAX_TOKENS_PER_RUN=50000000000000000000 cannot
# overflow SQLite's 64-bit INTEGER columns or turn a budget into
# "effectively unlimited" by accident.  Every ceiling is far above any
# realistic single-run agent budget.
_MAX_TOKENS_CEILING = 10**12
_MAX_COST_CEILING = 10**9
_MAX_REPEATS_CEILING = 10**6
_MAX_COOLDOWN_CEILING = 365 * 24 * 60 * 60  # one year, in seconds
_MAX_PAYLOAD_CEILING = 10**7
_MAX_CALLS_PER_MINUTE_CEILING = 10**6

# Strict numeric shapes for environment values.  Python's int()/float()
# happily accept "1_000", "nan", "inf" and surrounding whitespace; a
# config file that says AGENTBREAKER_WARN_RATIO=nan must crash at
# startup, never produce a NaN threshold that compares False against
# everything and quietly disables the warning.
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _check_int(name: str, value: object, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}, got {value}"
        )
    return value


def _check_float(
    name: str,
    value: object,
    *,
    minimum: float,
    maximum: float,
    minimum_exclusive: bool = False,
    maximum_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    too_low = result <= minimum if minimum_exclusive else result < minimum
    too_high = result >= maximum if maximum_exclusive else result > maximum
    if too_low or too_high:
        low = "(" if minimum_exclusive else "["
        high = ")" if maximum_exclusive else "]"
        raise ValueError(
            f"{name} must be in {low}{minimum}, {maximum}{high}, got {result}"
        )
    return result


@dataclass(frozen=True)
class BreakerConfig:
    """Validated, immutable breaker settings.

    Construct directly in code, or use :meth:`from_env` to read the
    ``AGENTBREAKER_*`` environment variables.  Either way the same
    validation runs in ``__post_init__`` and raises ``ValueError`` on
    the first bad value.
    """

    db_path: str = DEFAULT_DB_PATH
    max_tokens_per_run: int = 50_000
    max_cost_usd_per_run: float = 1.00
    warn_ratio: float = 0.80
    max_repeats: int = 3
    similarity_threshold: float = 0.85
    cooldown_seconds: int = 60
    max_payload_chars: int = 64_000
    max_calls_per_minute: int = 60
    # Milestone 2 server settings.
    host: str = "127.0.0.1"
    port: int = 8002
    api_token: str | None = field(default=None, repr=False)
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
    max_body_bytes: int = 1_048_576
    agentgate_url: str | None = None
    agentgate_token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # db_path: a non-empty string (pathlib.Path is accepted and
        # normalised).  ":memory:" is allowed for tests and demos.
        raw_path = self.db_path
        if isinstance(raw_path, Path):
            raw_path = os.fspath(raw_path)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"db_path must be a non-empty string, got {raw_path!r}")
        if "\x00" in raw_path:
            raise ValueError("db_path must not contain NUL bytes")
        object.__setattr__(self, "db_path", raw_path.strip())

        _check_int(
            "max_tokens_per_run", self.max_tokens_per_run, 1, _MAX_TOKENS_CEILING
        )
        object.__setattr__(
            self,
            "max_cost_usd_per_run",
            _check_float(
                "max_cost_usd_per_run",
                self.max_cost_usd_per_run,
                minimum=0.0,
                maximum=_MAX_COST_CEILING,
                minimum_exclusive=True,
            ),
        )
        object.__setattr__(
            self,
            "warn_ratio",
            _check_float(
                "warn_ratio",
                self.warn_ratio,
                minimum=0.0,
                maximum=1.0,
                minimum_exclusive=True,
                maximum_exclusive=True,
            ),
        )
        _check_int("max_repeats", self.max_repeats, 2, _MAX_REPEATS_CEILING)
        object.__setattr__(
            self,
            "similarity_threshold",
            _check_float(
                "similarity_threshold",
                self.similarity_threshold,
                minimum=0.0,
                maximum=1.0,
                minimum_exclusive=True,
            ),
        )
        _check_int(
            "cooldown_seconds", self.cooldown_seconds, 1, _MAX_COOLDOWN_CEILING
        )
        _check_int(
            "max_payload_chars", self.max_payload_chars, 1024, _MAX_PAYLOAD_CEILING
        )
        _check_int(
            "max_calls_per_minute",
            self.max_calls_per_minute,
            1,
            _MAX_CALLS_PER_MINUTE_CEILING,
        )

        # --- Milestone 2 server settings ---
        if not isinstance(self.host, str) or not self.host.strip() \
                or any(c.isspace() for c in self.host) or "\x00" in self.host:
            raise ValueError(f"host must be a non-empty hostname/IP, got {self.host!r}")
        object.__setattr__(self, "host", self.host.strip())
        _check_int("port", self.port, 1, 65535)
        _check_int("max_body_bytes", self.max_body_bytes, 1024, 16 * 1024 * 1024)
        if self.api_token is not None:
            if not isinstance(self.api_token, str) or len(self.api_token) < 16:
                raise ValueError(
                    "api_token must be at least 16 characters when set; "
                    "generate a long random token"
                )
        hosts = self.allowed_hosts
        if isinstance(hosts, str):
            hosts = tuple(h.strip() for h in hosts.split(",") if h.strip())
        if not isinstance(hosts, (tuple, list)) or not hosts:
            raise ValueError("allowed_hosts must be a non-empty tuple of hostnames")
        cleaned_hosts = []
        for entry in hosts:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError(f"allowed_hosts entry must be a hostname, got {entry!r}")
            entry = entry.strip().lower()
            if entry == "*" or "://" in entry or "/" in entry or any(
                c.isspace() for c in entry
            ):
                raise ValueError(
                    f"allowed_hosts entry {entry!r} is not a plain hostname; "
                    "wildcards would disable the DNS-rebinding guard"
                )
            cleaned_hosts.append(entry)
        object.__setattr__(self, "allowed_hosts", tuple(cleaned_hosts))
        if self.agentgate_url is not None:
            if not isinstance(self.agentgate_url, str) or not self.agentgate_url.strip():
                raise ValueError("agentgate_url must be a non-empty URL when set")
            url = self.agentgate_url.strip().rstrip("/")
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"agentgate_url must be an http(s) URL, got {url!r}")
            if parsed.username or parsed.password:
                raise ValueError(
                    "agentgate_url must not embed credentials; "
                    "use AGENTGATE_API_TOKEN instead"
                )
            if parsed.query or parsed.fragment:
                raise ValueError("agentgate_url must not contain a query or fragment")
            object.__setattr__(self, "agentgate_url", url)
        if self.agentgate_token is not None:
            if not isinstance(self.agentgate_token, str) or not self.agentgate_token:
                raise ValueError("agentgate_token must be non-empty when set")
            if self.agentgate_url is None:
                raise ValueError(
                    "agentgate_token is set but agentgate_url is not; "
                    "set AGENTGATE_URL or remove the token"
                )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "BreakerConfig":
        """Build a config from ``AGENTBREAKER_*`` environment variables.

        ``env`` defaults to ``os.environ``; tests pass an explicit
        mapping.  A variable that is present but empty, malformed, or
        out of range raises ``ValueError`` naming the variable -- it is
        never silently replaced with the default.
        """
        source: Mapping[str, str] = os.environ if env is None else env
        kwargs: dict[str, object] = {}

        db_raw = source.get("AGENTBREAKER_DB")
        if db_raw is not None:
            if not db_raw.strip():
                raise ValueError("AGENTBREAKER_DB must not be empty")
            kwargs["db_path"] = db_raw.strip()

        int_vars = (
            ("AGENTBREAKER_MAX_TOKENS_PER_RUN", "max_tokens_per_run"),
            ("AGENTBREAKER_MAX_REPEATS", "max_repeats"),
            ("AGENTBREAKER_COOLDOWN_SECONDS", "cooldown_seconds"),
            ("AGENTBREAKER_MAX_PAYLOAD_CHARS", "max_payload_chars"),
            ("AGENTBREAKER_MAX_CALLS_PER_MINUTE", "max_calls_per_minute"),
        )
        for var_name, field_name in int_vars:
            raw = source.get(var_name)
            if raw is None:
                continue
            text = raw.strip()
            if not _INT_RE.match(text):
                raise ValueError(
                    f"{var_name} must be an integer, got {raw!r}"
                )
            kwargs[field_name] = int(text)

        float_vars = (
            ("AGENTBREAKER_MAX_COST_USD_PER_RUN", "max_cost_usd_per_run"),
            ("AGENTBREAKER_WARN_RATIO", "warn_ratio"),
            ("AGENTBREAKER_SIMILARITY_THRESHOLD", "similarity_threshold"),
        )
        for var_name, field_name in float_vars:
            raw = source.get(var_name)
            if raw is None:
                continue
            text = raw.strip()
            if not _FLOAT_RE.match(text):
                raise ValueError(f"{var_name} must be a number, got {raw!r}")
            kwargs[field_name] = float(text)

        # Milestone 2 server settings.
        for var_name, field_name in (
            ("AGENTBREAKER_HOST", "host"),
            ("AGENTBREAKER_API_TOKEN", "api_token"),
            ("AGENTBREAKER_ALLOWED_HOSTS", "allowed_hosts"),
            ("AGENTGATE_URL", "agentgate_url"),
        ):
            raw = source.get(var_name)
            if raw is not None:
                if not raw.strip():
                    raise ValueError(f"{var_name} must not be empty")
                kwargs[field_name] = raw.strip()
        agentgate_token = source.get("AGENTGATE_API_TOKEN") or source.get(
            "AGENTGATE_TOKEN"
        )
        if agentgate_token is not None:
            if not agentgate_token.strip():
                raise ValueError("AGENTGATE_API_TOKEN must not be empty")
            kwargs["agentgate_token"] = agentgate_token.strip()
        for var_name, field_name in (
            ("AGENTBREAKER_PORT", "port"),
            ("AGENTBREAKER_MAX_BODY_BYTES", "max_body_bytes"),
        ):
            raw = source.get(var_name)
            if raw is None:
                continue
            text = raw.strip()
            if not _INT_RE.match(text):
                raise ValueError(f"{var_name} must be an integer, got {raw!r}")
            kwargs[field_name] = int(text)

        try:
            return cls(**kwargs)  # type: ignore[arg-type]
        except ValueError as exc:
            # Re-raise with the environment context attached so the
            # operator sees which knob to fix.  The field name in the
            # original message maps 1:1 onto the AGENTBREAKER_* name.
            raise ValueError(f"invalid agent-breaker configuration: {exc}") from None

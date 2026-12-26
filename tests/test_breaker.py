"""Milestone 1 tests for agent-breaker.

Covers config validation, canonical hashing, exact/near-duplicate loop
detection, token/cost budgets, OPEN -> HALF_OPEN -> CLOSED recovery,
rate limiting, malformed-input fail-closed behaviour, SQLite hygiene
(WAL, foreign keys, schema), secret redaction, and concurrent safety.
Randomized cases are seeded (SEED below) so failures reproduce exactly.
"""
import hashlib
import os
import random
import sqlite3
import stat
import threading
import uuid
from dataclasses import FrozenInstanceError

import pytest

from src.breaker import CircuitBreaker
from src.config import BreakerConfig
from src.detector import (
    estimate_cost_usd,
    hash_payload,
    jaccard_similarity,
    normalize_text,
)
from src.store import BreakerStore

SEED = 20261227
NOW = 1_800_000_000.0  # fixed injected clock for deterministic tests


def call(breaker, payload, run_id="run-1", agent_id="agent-1",
         tool="gpt-4o-mini", input_tokens=10, output_tokens=5,
         is_error=False, now=NOW):
    return breaker.check_and_record(
        run_id, agent_id, tool, payload,
        input_tokens=input_tokens, output_tokens=output_tokens,
        is_error=is_error, now_epoch=now,
    )


# ---------------------------------------------------------------------------
# Config: validated once at startup, loudly
# ---------------------------------------------------------------------------

def test_config_defaults():
    cfg = BreakerConfig()
    assert cfg.db_path == "data/breaker.db"
    assert cfg.max_tokens_per_run == 50_000
    assert cfg.max_cost_usd_per_run == 1.00
    assert cfg.warn_ratio == 0.80
    assert cfg.max_repeats == 3
    assert cfg.similarity_threshold == 0.85
    assert cfg.cooldown_seconds == 60
    assert cfg.max_payload_chars == 64_000
    assert cfg.max_calls_per_minute == 60


def test_config_from_env_parses_every_variable():
    cfg = BreakerConfig.from_env({
        "AGENTBREAKER_DB": "custom/b.db",
        "AGENTBREAKER_MAX_TOKENS_PER_RUN": "12345",
        "AGENTBREAKER_MAX_COST_USD_PER_RUN": "2.50",
        "AGENTBREAKER_WARN_RATIO": "0.5",
        "AGENTBREAKER_MAX_REPEATS": "5",
        "AGENTBREAKER_SIMILARITY_THRESHOLD": "0.9",
        "AGENTBREAKER_COOLDOWN_SECONDS": "30",
        "AGENTBREAKER_MAX_PAYLOAD_CHARS": "2048",
        "AGENTBREAKER_MAX_CALLS_PER_MINUTE": "10",
    })
    assert cfg.db_path == "custom/b.db"
    assert cfg.max_tokens_per_run == 12345
    assert cfg.max_cost_usd_per_run == 2.50
    assert cfg.warn_ratio == 0.5
    assert cfg.max_repeats == 5
    assert cfg.similarity_threshold == 0.9
    assert cfg.cooldown_seconds == 30
    assert cfg.max_payload_chars == 2048
    assert cfg.max_calls_per_minute == 10


@pytest.mark.parametrize("env", [
    {"AGENTBREAKER_DB": ""},
    {"AGENTBREAKER_DB": "   "},
    {"AGENTBREAKER_MAX_TOKENS_PER_RUN": "0"},
    {"AGENTBREAKER_MAX_TOKENS_PER_RUN": "-100"},
    {"AGENTBREAKER_MAX_TOKENS_PER_RUN": "abc"},
    {"AGENTBREAKER_MAX_TOKENS_PER_RUN": "1.5"},
    {"AGENTBREAKER_MAX_TOKENS_PER_RUN": "1_000"},
    {"AGENTBREAKER_MAX_TOKENS_PER_RUN": ""},
    {"AGENTBREAKER_MAX_COST_USD_PER_RUN": "0"},
    {"AGENTBREAKER_MAX_COST_USD_PER_RUN": "-1.00"},
    {"AGENTBREAKER_MAX_COST_USD_PER_RUN": "nan"},
    {"AGENTBREAKER_MAX_COST_USD_PER_RUN": "inf"},
    {"AGENTBREAKER_WARN_RATIO": "0"},
    {"AGENTBREAKER_WARN_RATIO": "1"},
    {"AGENTBREAKER_WARN_RATIO": "1.5"},
    {"AGENTBREAKER_WARN_RATIO": "nan"},
    {"AGENTBREAKER_MAX_REPEATS": "1"},
    {"AGENTBREAKER_MAX_REPEATS": "0"},
    {"AGENTBREAKER_SIMILARITY_THRESHOLD": "0"},
    {"AGENTBREAKER_SIMILARITY_THRESHOLD": "1.01"},
    {"AGENTBREAKER_COOLDOWN_SECONDS": "0"},
    {"AGENTBREAKER_COOLDOWN_SECONDS": "-60"},
    {"AGENTBREAKER_MAX_PAYLOAD_CHARS": "512"},
    {"AGENTBREAKER_MAX_CALLS_PER_MINUTE": "0"},
    {"AGENTBREAKER_MAX_CALLS_PER_MINUTE": "-5"},
])
def test_bad_env_vars_crash_at_startup(env):
    with pytest.raises(ValueError):
        BreakerConfig.from_env(env)


@pytest.mark.parametrize("kwargs", [
    {"max_tokens_per_run": 0},
    {"max_tokens_per_run": True},
    {"max_tokens_per_run": 100.5},
    {"max_cost_usd_per_run": float("nan")},
    {"max_cost_usd_per_run": float("inf")},
    {"warn_ratio": 1.0},
    {"warn_ratio": "0.8"},
    {"max_repeats": 1},
    {"similarity_threshold": 0},
    {"cooldown_seconds": 0},
    {"max_payload_chars": 100},
    {"max_calls_per_minute": 0},
    {"db_path": ""},
    {"db_path": None},
])
def test_bad_direct_config_crashes_at_startup(kwargs):
    with pytest.raises(ValueError):
        BreakerConfig(**kwargs)


def test_config_is_frozen():
    cfg = BreakerConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.max_tokens_per_run = 1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Detector: hashing, normalization, similarity, cost
# ---------------------------------------------------------------------------

def test_hash_payload_key_order_independent():
    assert hash_payload({"a": 1, "b": 2}) == hash_payload({"b": 2, "a": 1})
    nested_a = {"x": {"p": 1, "q": [1, 2]}, "y": "z"}
    nested_b = {"y": "z", "x": {"q": [1, 2], "p": 1}}
    assert hash_payload(nested_a) == hash_payload(nested_b)


def test_hash_payload_is_canonical_json_sha256():
    expected = hashlib.sha256(b'{"a":1,"b":2}').hexdigest()
    assert hash_payload({"b": 2, "a": 1}) == expected


def test_hash_payload_randomized_key_shuffle():
    rng = random.Random(SEED)
    for _ in range(200):
        payload = {f"key_{i}": rng.randint(0, 10**6) for i in range(rng.randint(1, 12))}
        items = list(payload.items())
        rng.shuffle(items)
        assert hash_payload(payload) == hash_payload(dict(items))


@pytest.mark.parametrize("payload", [
    "not a dict",
    [1, 2, 3],
    None,
    {1: "int key"},
    {"a": float("nan")},
    {"a": float("inf")},
    {"a": {1, 2}},
    {"a": b"bytes"},
])
def test_hash_payload_rejects_non_canonical(payload):
    with pytest.raises((TypeError, ValueError)):
        hash_payload(payload)


def test_hash_payload_rejects_deep_nesting_cleanly():
    payload = current = {}
    for _ in range(150):
        current["next"] = {}
        current = current["next"]
    with pytest.raises(ValueError):
        hash_payload(payload)


def test_normalize_collapses_volatile_details():
    a = ("Retry failed for row 88412 at 2026-12-27T00:20:54+05:30 "
         "request 550e8400-e29b-41d4-a716-446655440000 attempt 3")
    b = ("retry   FAILED for row 99120 at 2026-12-27T01:02:03+05:30 "
         "request 6ba7b810-9dad-41d1-80b4-00c04fd430c8 attempt 7")
    assert normalize_text(a) == normalize_text(b)


def test_normalize_keeps_meaningful_words():
    assert normalize_text("SELECT name FROM users") == "select name from users"
    assert normalize_text("  Hello\t World \n") == "hello world"


def test_jaccard_similarity_bounds_and_values():
    assert jaccard_similarity("a b c", "a b c") == 1.0
    assert jaccard_similarity("a b", "c d") == 0.0
    assert jaccard_similarity("", "") == 1.0
    assert jaccard_similarity("a", "") == 0.0
    assert jaccard_similarity("a b c", "b c d") == pytest.approx(0.5)


def test_estimate_cost_known_and_variant_models():
    # gpt-4o-mini: $0.15 / $0.60 per 1M tokens.
    assert estimate_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    # Dated variant resolves to the mini rate, not the pricier gpt-4o.
    assert estimate_cost_usd("gpt-4o-mini-2024-07-18", 1_000_000, 0) == pytest.approx(0.15)
    # Provider prefix is stripped.
    assert estimate_cost_usd("openai/gpt-4o", 1_000_000, 0) == pytest.approx(2.50)
    assert estimate_cost_usd("gpt-4o-mini", 0, 0) == 0.0


def test_estimate_cost_unknown_model_is_conservative_not_free():
    assert estimate_cost_usd("some-unknown-model", 1_000_000, 0) > 0
    assert estimate_cost_usd("some-unknown-model", 0, 1_000_000) > 0


@pytest.mark.parametrize("args", [
    ("gpt-4o", -1, 0),
    ("gpt-4o", 0, -5),
])
def test_estimate_cost_rejects_negative_tokens(args):
    with pytest.raises(ValueError):
        estimate_cost_usd(*args)


def test_estimate_cost_rejects_bool_tokens():
    with pytest.raises(TypeError):
        estimate_cost_usd("gpt-4o", True, 0)


# ---------------------------------------------------------------------------
# Breaker: allow path and verdict shape
# ---------------------------------------------------------------------------

def test_allow_records_and_reports_totals(breaker):
    verdict = call(breaker, {"prompt": "summarize the quarterly report"})
    assert verdict["decision"] == "ALLOW"
    assert verdict["action"] == "PROCEED"
    assert verdict["state"] == "CLOSED"
    assert verdict["run_id"] == "run-1"
    assert verdict["agent_id"] == "agent-1"
    assert verdict["payload_sha256"] == hash_payload(
        {"prompt": "summarize the quarterly report"})
    assert verdict["run_tokens"] == 15
    assert verdict["run_cost_usd"] > 0
    assert verdict["repeat_count"] == 1
    assert verdict["recorded"] is True

    run = breaker.get_run("run-1")
    assert run["state"] == "CLOSED"
    assert run["total_input_tokens"] == 10
    assert run["total_output_tokens"] == 5
    calls = breaker.store.list_calls("run-1")
    assert len(calls) == 1
    assert calls[0]["decision"] == "ALLOW"
    assert calls[0]["payload_sha256"] == verdict["payload_sha256"]


def test_distinct_calls_do_not_look_like_a_loop(breaker):
    rng = random.Random(SEED)
    words = ["invoice", "weather", "database", "poem", "flight", "recipe",
             "stock", "garden", "compiler", "museum", "harbor", "violin"]
    for i in range(10):
        payload = {"prompt": " ".join(rng.sample(words, 6)) + f" task{i}"}
        verdict = call(breaker, payload, now=NOW + i)
        assert verdict["decision"] == "ALLOW", verdict


def test_multi_agent_run_records_each_agent(breaker):
    call(breaker, {"prompt": "plan the migration steps in detail"})
    call(breaker, {"prompt": "execute step one of the migration"},
         agent_id="worker-2", now=NOW + 1)
    run = breaker.get_run("run-1")
    assert run["agent_id"] == "agent-1"  # the agent that started the run
    agents = [c["agent_id"] for c in breaker.store.list_calls("run-1")]
    assert agents == ["agent-1", "worker-2"]


def test_is_error_is_recorded(breaker):
    call(breaker, {"prompt": "call the flaky downstream service"}, is_error=True)
    assert breaker.store.list_calls("run-1")[0]["is_error"] == 1


# ---------------------------------------------------------------------------
# Loop detection: exact and near-duplicate
# ---------------------------------------------------------------------------

def test_exact_duplicate_loop_warns_then_trips(breaker):
    payload = {"tool": "run_sql", "query": "SELECT * FROM orders WHERE id = 42"}
    first = call(breaker, payload, now=NOW)
    second = call(breaker, payload, now=NOW + 1)
    third = call(breaker, payload, now=NOW + 2)

    assert (first["decision"], first["repeat_count"]) == ("ALLOW", 1)
    assert (second["decision"], second["action"], second["repeat_count"]) == (
        "WARN", "INJECT_STEP_BACK", 2)
    assert (third["decision"], third["action"], third["state"],
            third["repeat_count"]) == ("BLOCK", "HALT", "OPEN", 3)

    # The blocked call was not recorded and consumed no budget.
    assert third["recorded"] is False
    assert third["run_tokens"] == 30
    assert len(breaker.store.list_calls("run-1")) == 2
    assert breaker.get_run("run-1")["state"] == "OPEN"


def test_near_duplicate_retries_trip_the_loop_detector(breaker):
    rng = random.Random(SEED)
    verdicts = []
    for i in range(3):
        payload = {
            "prompt": (
                f"retry fetching order {rng.randint(10000, 99999)} "
                f"request {uuid.UUID(int=rng.getrandbits(128))} "
                f"at 2026-12-27T00:{rng.randint(10, 59)}:{rng.randint(10, 59)} "
                f"attempt {i + 1} the upstream keeps timing out"
            )
        }
        verdicts.append(call(breaker, payload, now=NOW + i))
    assert [v["decision"] for v in verdicts] == ["ALLOW", "WARN", "BLOCK"]
    assert verdicts[-1]["state"] == "OPEN"
    # Hashes all differ (volatile details changed); normalization caught it.
    assert len({v["payload_sha256"] for v in verdicts}) == 3


def test_max_repeats_two_has_no_warn_on_first_call(make_breaker):
    breaker = make_breaker(max_repeats=2)
    payload = {"prompt": "ping the health endpoint and report status"}
    assert call(breaker, payload, now=NOW)["decision"] == "ALLOW"
    blocked = call(breaker, payload, now=NOW + 1)
    assert blocked["decision"] == "BLOCK"
    assert blocked["state"] == "OPEN"


def test_open_circuit_blocks_until_cooldown_then_probe_closes(breaker):
    payload = {"prompt": "same failing call over and over again"}
    for i in range(3):
        call(breaker, payload, now=NOW + i)
    assert breaker.get_run("run-1")["state"] == "OPEN"

    # Inside the 60s cooldown (opened at NOW+2): still blocked.
    during = call(breaker, {"prompt": "a completely different request"},
                  now=NOW + 30)
    assert during["decision"] == "BLOCK"
    assert during["state"] == "OPEN"

    # Exactly at cooldown expiry: one HALF_OPEN probe, clean -> CLOSED.
    probe = call(breaker, {"prompt": "a completely different request"},
                 now=NOW + 2 + 60)
    assert probe["decision"] == "ALLOW"
    assert probe["state"] == "CLOSED"
    assert breaker.get_run("run-1")["state"] == "CLOSED"
    assert breaker.get_run("run-1")["trip_reason"] is None


def test_half_open_probe_repeating_the_loop_reopens(breaker):
    payload = {"prompt": "same failing call over and over again"}
    for i in range(3):
        call(breaker, payload, now=NOW + i)
    probe = call(breaker, payload, now=NOW + 2 + 60)
    assert probe["decision"] == "BLOCK"
    assert probe["state"] == "OPEN"
    # opened_at refreshed: another full cooldown from the probe.
    assert breaker.get_run("run-1")["opened_at"] == NOW + 62
    still = call(breaker, {"prompt": "fresh idea entirely"}, now=NOW + 90)
    assert still["decision"] == "BLOCK"


def test_half_open_warn_probe_stays_half_open(make_breaker):
    breaker = make_breaker(max_tokens_per_run=1000)
    payload = {"prompt": "same expensive failing call again"}
    call(breaker, payload, input_tokens=400, output_tokens=0, now=NOW)
    call(breaker, payload, input_tokens=400, output_tokens=0, now=NOW + 1)
    blocked = call(breaker, payload, input_tokens=10, output_tokens=0,
                   now=NOW + 2)
    assert blocked["state"] == "OPEN"  # loop trip; totals now 800/1000

    probe = call(breaker, {"prompt": "a new cheaper approach to the task"},
                 input_tokens=10, output_tokens=0, now=NOW + 62)
    assert probe["decision"] == "WARN"  # budget soft warning (>=80%)
    assert probe["action"] == "DOWNGRADE_MODEL"
    assert probe["state"] == "HALF_OPEN"
    assert breaker.get_run("run-1")["state"] == "HALF_OPEN"


# ---------------------------------------------------------------------------
# Budgets: token and cost, warn vs hard trip
# ---------------------------------------------------------------------------

def test_token_budget_warn_then_hard_trip(make_breaker):
    breaker = make_breaker(max_tokens_per_run=1000)
    first = call(breaker, {"prompt": "draft the long report section one"},
                 input_tokens=700, output_tokens=0, now=NOW)
    assert first["decision"] == "ALLOW"

    warn = call(breaker, {"prompt": "draft the long report section two"},
                input_tokens=150, output_tokens=0, now=NOW + 1)
    assert (warn["decision"], warn["action"]) == ("WARN", "DOWNGRADE_MODEL")
    assert warn["run_tokens"] == 850

    blocked = call(breaker, {"prompt": "draft the long report section three"},
                   input_tokens=150, output_tokens=0, now=NOW + 2)
    assert (blocked["decision"], blocked["action"], blocked["state"]) == (
        "BLOCK", "HALT", "OPEN")
    assert blocked["projected_tokens"] == 1000
    assert blocked["run_tokens"] == 850  # blocked call not charged
    assert len(breaker.store.list_calls("run-1")) == 2


def test_cost_budget_warn_then_hard_trip(make_breaker):
    # gpt-4o input is $2.50/1M: 320k tokens = $0.80 (warn at 80% of $1),
    # another 80k reaches exactly $1.00 (hard trip).
    breaker = make_breaker(max_tokens_per_run=10_000_000,
                           max_cost_usd_per_run=1.00)
    warn = call(breaker, {"prompt": "analyze the entire codebase deeply"},
                tool="gpt-4o", input_tokens=320_000, output_tokens=0, now=NOW)
    assert (warn["decision"], warn["action"]) == ("WARN", "DOWNGRADE_MODEL")
    assert warn["run_cost_usd"] == pytest.approx(0.80)

    blocked = call(breaker, {"prompt": "analyze the remaining modules too"},
                   tool="gpt-4o", input_tokens=80_000, output_tokens=0,
                   now=NOW + 1)
    assert blocked["decision"] == "BLOCK"
    assert blocked["state"] == "OPEN"
    assert blocked["run_cost_usd"] == pytest.approx(0.80)
    assert blocked["projected_cost_usd"] == pytest.approx(1.00)


def test_budget_trip_needs_human_reset_not_just_cooldown(make_breaker):
    breaker = make_breaker(max_tokens_per_run=100)
    call(breaker, {"prompt": "spend almost the whole token budget"},
         input_tokens=90, output_tokens=0, now=NOW)
    blocked = call(breaker, {"prompt": "spend the rest and then some more"},
                   input_tokens=20, output_tokens=0, now=NOW + 1)
    assert blocked["state"] == "OPEN"

    # Cooldown expires but totals do not decay: probe re-blocks.
    probe = call(breaker, {"prompt": "one tiny call after waiting"},
                 input_tokens=20, output_tokens=0, now=NOW + 1 + 60)
    assert probe["decision"] == "BLOCK"
    assert probe["state"] == "OPEN"

    breaker.reset_run("run-1", now_epoch=NOW + 120)
    run = breaker.get_run("run-1")
    assert run["state"] == "CLOSED"
    assert run["total_input_tokens"] == 0
    assert breaker.store.list_calls("run-1") == []
    after = call(breaker, {"prompt": "fresh start after human reset"},
                 input_tokens=20, output_tokens=0, now=NOW + 121)
    assert after["decision"] == "ALLOW"


def test_reset_run_unknown_or_malformed_raises(breaker):
    with pytest.raises(ValueError):
        breaker.reset_run("never-seen")
    with pytest.raises(ValueError):
        breaker.reset_run("")
    with pytest.raises(ValueError):
        breaker.reset_run(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Rate limit
# ---------------------------------------------------------------------------

def test_rate_limit_blocks_without_tripping(make_breaker):
    breaker = make_breaker(max_calls_per_minute=3)
    for i in range(3):
        verdict = call(breaker, {"prompt": f"distinct task number {i} alpha{i}"},
                       now=NOW + i)
        assert verdict["decision"] == "ALLOW"
    blocked = call(breaker, {"prompt": "one call too many this minute"},
                   now=NOW + 3)
    assert blocked["decision"] == "BLOCK"
    assert blocked["action"] == "HALT"
    assert blocked["state"] == "CLOSED"  # transient: no trip
    assert blocked["recorded"] is False

    # Exactly 60s after the first call, that call leaves the window.
    later = call(breaker, {"prompt": "one call too many this minute"},
                 now=NOW + 60)
    assert later["decision"] == "ALLOW"


# ---------------------------------------------------------------------------
# Fail-closed malformed input
# ---------------------------------------------------------------------------

def test_oversized_payload_blocks_and_trips(make_breaker):
    breaker = make_breaker(max_payload_chars=1024)
    exact = {"x": "a" * 1016}  # canonical JSON is exactly 1024 chars
    assert call(breaker, exact, now=NOW)["decision"] == "ALLOW"

    breaker2 = make_breaker(max_payload_chars=1024)
    oversized = {"x": "a" * 1017}
    verdict = call(breaker2, oversized, now=NOW)
    assert (verdict["decision"], verdict["action"], verdict["state"]) == (
        "BLOCK", "HALT", "OPEN")
    assert verdict["run_tokens"] == 0
    assert breaker2.store.list_calls("run-1") == []
    # Subsequent valid call is blocked by the OPEN circuit.
    follow = call(breaker2, {"prompt": "small valid call"}, now=NOW + 1)
    assert follow["decision"] == "BLOCK"
    # Human reset recovers.
    breaker2.reset_run("run-1", now_epoch=NOW + 2)
    assert call(breaker2, {"prompt": "small valid call"},
                now=NOW + 3)["decision"] == "ALLOW"


def test_negative_tokens_block_without_corrupting_totals(breaker):
    call(breaker, {"prompt": "a legitimate first call here"}, now=NOW)
    verdict = call(breaker, {"prompt": "sneaky negative token call"},
                   input_tokens=-1000, output_tokens=0, now=NOW + 1)
    assert (verdict["decision"], verdict["state"]) == ("BLOCK", "OPEN")
    assert verdict["run_tokens"] == 15
    run = breaker.get_run("run-1")
    assert run["total_input_tokens"] == 10
    assert run["total_output_tokens"] == 5


@pytest.mark.parametrize("kwargs", [
    {"payload": None},
    {"payload": []},
    {"payload": {}},
    {"payload": "text"},
    {"payload": {1: "int key"}},
    {"payload": {"a": float("nan")}},
    {"payload": {"a": {1, 2}}},
    {"input_tokens": 1.5},
    {"input_tokens": True},
    {"input_tokens": "10"},
    {"output_tokens": -1},
    {"is_error": "yes"},
    {"run_id": ""},
    {"run_id": None},
    {"run_id": "x" * 300},
    {"agent_id": ""},
    {"agent_id": None},
    {"tool": ""},
    {"tool": None},
    {"now": float("nan")},
    {"now": float("inf")},
    {"now": -5},
    {"now": "soon"},
])
def test_malformed_calls_always_block_open(breaker, kwargs):
    base = {"payload": {"prompt": "perfectly normal call payload"}}
    base.update(kwargs)
    verdict = call(breaker, **base)
    assert verdict["decision"] == "BLOCK"
    assert verdict["action"] == "HALT"
    assert verdict["state"] == "OPEN"
    assert verdict["recorded"] is False


def test_malformed_input_does_not_extend_cooldown(breaker):
    payload = {"prompt": "same failing call over and over again"}
    for i in range(3):
        call(breaker, payload, now=NOW + i)
    opened_at = breaker.get_run("run-1")["opened_at"]
    call(breaker, {"prompt": "garbage"}, input_tokens=-1, now=NOW + 30)
    assert breaker.get_run("run-1")["opened_at"] == opened_at


def test_sql_injection_run_id_is_literal(breaker):
    evil = "run-1'; DROP TABLE runs; --"
    verdict = call(breaker, {"prompt": "ordinary payload here"}, run_id=evil)
    assert verdict["decision"] == "ALLOW"
    assert breaker.get_run(evil) is not None
    assert breaker.get_run("run-1") is None
    # Tables intact: a normal run still works afterwards.
    assert call(breaker, {"prompt": "another ordinary payload"},
                now=NOW + 1)["decision"] == "ALLOW"


def test_secrets_never_reach_the_database(breaker):
    secret = "ghp_" + "A" * 36
    payload = {
        "prompt": f"deploy using token {secret} to production now",
        "api_key": "sk-" + "B" * 32,
        "password": "hunter2-hunter2",
    }
    verdict = call(breaker, payload)
    assert verdict["decision"] == "ALLOW"
    assert verdict["payload_sha256"] == hash_payload(payload)
    stored = breaker.store.list_calls("run-1")[0]["normalized_text"]
    assert secret.lower() not in stored
    assert "sk-" not in stored
    assert "hunter2" not in stored
    assert "<redacted>" in stored


# ---------------------------------------------------------------------------
# Totals, persistence, SQLite hygiene
# ---------------------------------------------------------------------------

def test_totals_equal_sum_of_recorded_calls_randomized(make_breaker):
    rng = random.Random(SEED)
    breaker = make_breaker(max_tokens_per_run=10_000_000,
                           max_calls_per_minute=10_000)
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
             "golf", "hotel", "india", "juliet", "kilo", "lima", "mike",
             "november", "oscar", "papa", "quebec", "romeo", "sierra",
             "tango"]
    total_in = total_out = 0
    last = None
    for i in range(60):
        in_tok, out_tok = rng.randint(0, 500), rng.randint(0, 500)
        payload = {"prompt": " ".join(rng.sample(words, 8)) + f" batch{i}"}
        last = call(breaker, payload, input_tokens=in_tok,
                    output_tokens=out_tok, now=NOW + i)
        assert last["decision"] in ("ALLOW", "WARN")
        if last["recorded"]:
            total_in += in_tok
            total_out += out_tok
    run = breaker.get_run("run-1")
    assert run["total_input_tokens"] == total_in
    assert run["total_output_tokens"] == total_out
    calls = breaker.store.list_calls("run-1", limit=1000)
    assert sum(c["input_tokens"] for c in calls) == total_in
    assert sum(c["output_tokens"] for c in calls) == total_out
    assert sum(c["cost_usd"] for c in calls) == pytest.approx(
        run["total_cost_usd"])
    assert last["run_tokens"] == total_in + total_out


def test_state_persists_across_store_instances(breaker_db_path):
    config = BreakerConfig(db_path=str(breaker_db_path),
                           max_cost_usd_per_run=100.0)
    first = CircuitBreaker(config, BreakerStore(config))
    payload = {"prompt": "same failing call over and over again"}
    for i in range(3):
        call(first, payload, now=NOW + i)

    second = CircuitBreaker(config, BreakerStore(config))
    assert second.get_run("run-1")["state"] == "OPEN"
    verdict = call(second, {"prompt": "trying again too soon"}, now=NOW + 10)
    assert verdict["decision"] == "BLOCK"


def test_wal_mode_and_foreign_keys(breaker):
    with breaker.store.read_connection() as conn:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
    assert str(journal).lower() == "wal"
    assert foreign == 1
    assert busy == 5000


def test_foreign_key_enforced_on_calls(breaker):
    with pytest.raises(sqlite3.IntegrityError):
        with breaker.store.transaction() as conn:
            conn.execute(
                "INSERT INTO calls (run_id, agent_id, tool_or_model, "
                "payload_sha256, normalized_text, input_tokens, "
                "output_tokens, cost_usd, decision, created_at, "
                "created_epoch) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("ghost-run", "agent-1", "gpt-4o-mini", "0" * 64, "x",
                 1, 1, 0.0, "ALLOW", "2026-12-27T00:00:00+00:00", NOW),
            )


def test_schema_shape(breaker):
    with breaker.store.read_connection() as conn:
        run_cols = [r[1] for r in conn.execute("PRAGMA table_info(runs);")]
        call_cols = [r[1] for r in conn.execute("PRAGMA table_info(calls);")]
        indexes = [r[1] for r in conn.execute("PRAGMA index_list(calls);")]
    assert run_cols == [
        "run_id", "agent_id", "state", "total_input_tokens",
        "total_output_tokens", "total_cost_usd", "trip_reason",
        "opened_at", "updated_at",
    ]
    assert call_cols == [
        "call_id", "run_id", "agent_id", "tool_or_model", "payload_sha256",
        "normalized_text", "input_tokens", "output_tokens", "cost_usd",
        "is_error", "decision", "created_at", "created_epoch",
    ]
    assert "idx_calls_run_epoch" in indexes


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_db_file_is_owner_only(breaker):
    mode = stat.S_IMODE(os.stat(breaker.store.db_path).st_mode)
    assert mode == 0o600


def test_memory_store_works():
    config = BreakerConfig(db_path=":memory:", max_cost_usd_per_run=100.0)
    breaker = CircuitBreaker(config, BreakerStore(config))
    assert call(breaker, {"prompt": "in memory call one"})["decision"] == "ALLOW"
    assert call(breaker, {"prompt": "in memory call two different"},
                now=NOW + 1)["decision"] == "ALLOW"
    breaker.store.close()


def test_tests_never_touch_real_db(breaker, breaker_db_path):
    # The fixture DB lives under tmp_path; the default data/breaker.db
    # path is not where this breaker writes.
    assert "data" not in breaker.store.db_path.split(os.sep)[-2:]
    assert os.environ["AGENTBREAKER_DB"] == str(breaker_db_path)


# ---------------------------------------------------------------------------
# Concurrency: parallel threads on the same run
# ---------------------------------------------------------------------------

def test_concurrent_distinct_calls_lose_no_tokens(make_breaker):
    breaker = make_breaker(max_tokens_per_run=10_000_000,
                           max_calls_per_minute=10_000)
    rng = random.Random(SEED)
    words = [f"word{i}" for i in range(200)]
    payloads = [
        {"prompt": " ".join(rng.sample(words, 10)) + f" job{i}"}
        for i in range(100)
    ]
    barrier = threading.Barrier(2)
    verdicts: list[dict] = []
    lock = threading.Lock()

    def worker(chunk):
        barrier.wait(timeout=10)
        for payload in chunk:
            verdict = call(breaker, payload, input_tokens=7,
                           output_tokens=3, now=NOW)
            with lock:
                verdicts.append(verdict)

    threads = [threading.Thread(target=worker, args=(payloads[:50],)),
               threading.Thread(target=worker, args=(payloads[50:],))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(not t.is_alive() for t in threads)

    assert len(verdicts) == 100
    assert all(v["recorded"] for v in verdicts), verdicts
    run = breaker.get_run("run-1")
    assert run["total_input_tokens"] == 700
    assert run["total_output_tokens"] == 300
    assert len(breaker.store.list_calls("run-1", limit=1000)) == 100


def test_concurrent_identical_calls_trip_exactly_once(make_breaker):
    breaker = make_breaker(max_calls_per_minute=10_000)
    payload = {"prompt": "every thread retries the identical call"}
    barrier = threading.Barrier(10)
    verdicts: list[dict] = []
    lock = threading.Lock()

    def worker():
        barrier.wait(timeout=10)
        verdict = call(breaker, payload, now=NOW)
        with lock:
            verdicts.append(verdict)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(not t.is_alive() for t in threads)

    decisions = sorted(v["decision"] for v in verdicts)
    # Exactly one ALLOW + one WARN are recorded; the rest BLOCK.  No
    # race lets a third identical call slip through.
    assert decisions == sorted(["ALLOW", "WARN"] + ["BLOCK"] * 8)
    assert len(breaker.store.list_calls("run-1")) == 2
    run = breaker.get_run("run-1")
    assert run["state"] == "OPEN"
    assert run["total_input_tokens"] == 20
    assert run["total_output_tokens"] == 10


# ---------------------------------------------------------------------------
# Audit-round regressions (4-angle verification findings)
# ---------------------------------------------------------------------------

def test_secret_key_variants_and_formats_never_reach_db(breaker):
    payload = {
        "token": "supersecretvalue123",
        "auth": "myauthtokenvalue",
        "apiKey": "camelcasekeyvalue",
        "accessToken": "accesstokenvalue",
        "pwd": "mypasswordvalue",
        "note": (
            "mail jane.doe@example.com key AIza" + "A" * 35
            + " stripe sk_live_" + "B" * 24
            + " Basic dXNlcjpwYXNzd29yZA=="
        ),
    }
    assert call(breaker, payload)["decision"] == "ALLOW"
    stored = breaker.store.list_calls("run-1")[0]["normalized_text"]
    for needle in ("supersecretvalue", "myauthtokenvalue",
                   "camelcasekeyvalue", "accesstokenvalue",
                   "mypasswordvalue", "jane.doe@example.com", "aiza",
                   "sk_live", "dxnlcjpwyn", "basic"):
        assert needle not in stored, needle


def test_jaccard_unicode_texts_are_not_all_identical():
    assert jaccard_similarity("你好世界这是一个测试",
                              "完全不同的内容在这里") < 0.5
    assert jaccard_similarity("你好世界", "你好世界") == 1.0
    assert jaccard_similarity("résumé café", "résumé café") == 1.0


def test_chinese_distinct_calls_allow_and_exact_repeat_trips(breaker):
    prompts = ["你好世界这是一个测试请求", "完全不同的内容在这里出现",
               "另一个毫不相关的中文请求内容"]
    for i, prompt in enumerate(prompts):
        verdict = call(breaker, {"prompt": prompt}, now=NOW + i)
        assert verdict["decision"] == "ALLOW", verdict

    breaker.reset_run("run-1", now_epoch=NOW + 10)
    decisions = [
        call(breaker, {"prompt": "重复的中文请求内容测试"}, now=NOW + 11 + i)["decision"]
        for i in range(3)
    ]
    assert decisions == ["ALLOW", "WARN", "BLOCK"]


def test_open_without_opened_at_stays_shut(breaker):
    call(breaker, {"prompt": "normal first call here"}, now=NOW)
    with breaker.store.transaction() as conn:
        conn.execute(
            "UPDATE runs SET state = 'OPEN', opened_at = NULL, "
            "trip_reason = 'manual' WHERE run_id = ?",
            ("run-1",),
        )
    verdict = call(breaker, {"prompt": "probe after manual open"},
                   now=NOW + 10_000)
    assert verdict["decision"] == "BLOCK"
    assert verdict["state"] == "OPEN"
    breaker.reset_run("run-1", now_epoch=NOW + 10_001)
    assert call(breaker, {"prompt": "probe after manual open"},
                now=NOW + 10_002)["decision"] == "ALLOW"


def test_database_failure_fails_closed_with_block(breaker, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def locked_transaction():
        raise sqlite3.OperationalError("database is locked")
        yield  # pragma: no cover

    monkeypatch.setattr(breaker.store, "transaction", locked_transaction)
    verdict = call(breaker, {"prompt": "call while the database is locked"})
    assert verdict["decision"] == "BLOCK"
    assert verdict["action"] == "HALT"
    assert verdict["state"] == "OPEN"
    assert verdict["recorded"] is False


def test_half_open_rate_limited_probe_stays_half_open(make_breaker):
    breaker = make_breaker(max_calls_per_minute=2, cooldown_seconds=10)
    call(breaker, {"prompt": "first distinct task alpha"}, now=NOW)
    call(breaker, {"prompt": "second distinct task bravo"}, now=NOW + 1)
    # Malformed call trips OPEN while the rate window is full.
    tripped = call(breaker, {"prompt": "garbage"}, input_tokens=-1,
                   now=NOW + 2)
    assert tripped["state"] == "OPEN"
    assert breaker.get_run("run-1")["state"] == "OPEN"
    # Cooldown (10s) expired but the 60s rate window still holds the
    # two recorded calls: probe blocks, circuit stays HALF_OPEN.
    probe = call(breaker, {"prompt": "fresh probe idea"}, now=NOW + 12)
    assert probe["decision"] == "BLOCK"
    assert probe["state"] == "HALF_OPEN"
    assert breaker.get_run("run-1")["state"] == "HALF_OPEN"
    # Once the rate window slides past, a clean probe closes it.
    later = call(breaker, {"prompt": "fresh probe idea"}, now=NOW + 61)
    assert later["decision"] == "ALLOW"
    assert later["state"] == "CLOSED"

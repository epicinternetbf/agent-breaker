"""Milestone 2 tests: FastAPI server, dashboard, AgentGate hook.

Skipped cleanly when FastAPI/httpx are not installed (core-only
installs still pass the Milestone 1 suite).
"""
import random

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.agentgate import AgentGateUnavailable  # noqa: E402
from src.config import BreakerConfig  # noqa: E402
from src.main import create_app  # noqa: E402

SEED = 20261227
TOKEN = "test-token-at-least-16-chars"


def make_client(tmp_path, agentgate_client=None, **overrides):
    settings = {
        "db_path": str(tmp_path / "breaker.db"),
        "max_cost_usd_per_run": 100.0,
    }
    settings.update(overrides)
    config = BreakerConfig(**settings)
    app = create_app(config, agentgate_client=agentgate_client)
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture()
def client(tmp_path):
    return make_client(tmp_path)


def check(client, payload=None, headers=None, **extra):
    body = {
        "run_id": "run-1",
        "agent_id": "agent-1",
        "tool_or_model": "gpt-4o-mini",
        "payload": payload or {"prompt": "summarize the quarterly report"},
        "input_tokens": 10,
        "output_tokens": 5,
    }
    body.update(extra)
    return client.post("/check", json=body, headers=headers or {})


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def test_health_and_stats(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["agentgate_configured"] is False
    assert data["stats"]["runs"] == 0
    assert client.get("/stats").json()["recorded_calls"] == 0


def test_check_allow_warn_block_over_http(client):
    payload = {"prompt": "retry the failing database query"}
    decisions = [check(client, payload).json()["decision"] for _ in range(3)]
    assert decisions == ["ALLOW", "WARN", "BLOCK"]
    runs = client.get("/runs").json()
    assert runs[0]["state"] == "OPEN"
    assert runs[0]["total_input_tokens"] == 20
    run = client.get("/runs/run-1").json()
    assert run["run_id"] == "run-1"
    calls = client.get("/runs/run-1/calls").json()
    assert len(calls) == 2
    assert "normalized_text" not in calls[0]
    recent = client.get("/calls").json()
    assert len(recent) == 2
    assert client.get("/stats").json()["open_runs"] == 1


def test_unknown_run_404(client):
    assert client.get("/runs/nope").status_code == 404
    assert client.get("/runs/nope/calls").status_code == 404
    assert client.post("/runs/nope/reset", json={}).status_code == 404


def test_reset_over_http(client):
    payload = {"prompt": "retry the failing database query"}
    for _ in range(3):
        check(client, payload)
    assert client.get("/runs/run-1").json()["state"] == "OPEN"
    resp = client.post("/runs/run-1/reset", json={})
    assert resp.status_code == 200
    assert resp.json()["state"] == "CLOSED"
    assert check(client, payload).json()["decision"] == "ALLOW"


def test_negative_tokens_return_block_verdict_not_422(client):
    resp = check(client, input_tokens=-100)
    assert resp.status_code == 200
    assert resp.json()["decision"] == "BLOCK"
    assert resp.json()["state"] == "OPEN"


def test_now_epoch_is_not_accepted_over_http(client):
    resp = check(client, now_epoch=9999999999)
    assert resp.status_code == 422


def test_malformed_bodies_rejected(client):
    assert client.post("/check", json={"run_id": "r"}).status_code == 422
    assert client.post(
        "/check", content=b"not json",
        headers={"Content-Type": "application/json"},
    ).status_code == 422
    assert check(client, payload="text").status_code == 422
    assert check(client, unexpected_field=1).status_code == 422


def test_randomized_checks_totals(client):
    rng = random.Random(SEED)
    words = [f"word{i}" for i in range(100)]
    total = 0
    for i in range(30):
        in_tok = rng.randint(0, 200)
        resp = check(
            client,
            {"prompt": " ".join(rng.sample(words, 8)) + f" job{i}"},
            input_tokens=in_tok, output_tokens=0,
        )
        assert resp.json()["recorded"] is True
        total += in_tok
    assert client.get("/runs/run-1").json()["total_input_tokens"] == total


# ---------------------------------------------------------------------------
# Security: host guard, body cap, auth, headers
# ---------------------------------------------------------------------------

def test_trusted_host_rejects_foreign_host(client):
    assert client.get("/", headers={"host": "evil.example.com"}).status_code == 400
    assert client.get(
        "/health", headers={"host": "attacker.test"}
    ).status_code == 400
    assert client.get("/health", headers={"host": "localhost"}).status_code == 200


def test_body_cap_content_length(tmp_path):
    client = make_client(tmp_path, max_body_bytes=1024)
    resp = check(client, {"prompt": "x " * 2000})
    assert resp.status_code == 413


def test_body_cap_streamed_without_content_length(tmp_path):
    client = make_client(tmp_path, max_body_bytes=1024)

    def chunks():
        yield b'{"run_id":"r","agent_id":"a","tool_or_model":"m",'
        yield b'"payload":{"prompt":"' + b"x" * 5000 + b'"}}'

    resp = client.post(
        "/check", content=chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_auth_required_when_token_configured(tmp_path):
    client = make_client(tmp_path, api_token=TOKEN)
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200  # static shell, no data
    assert client.get("/runs").status_code == 401
    assert check(client).status_code == 401
    assert client.post("/runs/run-1/reset", json={}).status_code == 401
    wrong = {"Authorization": "Bearer wrong-token-wrong-token"}
    assert client.get("/runs", headers=wrong).status_code == 401
    right = {"Authorization": f"Bearer {TOKEN}"}
    assert client.get("/runs", headers=right).status_code == 200
    assert check(client, headers=right).status_code == 200
    # Scheme is case-insensitive, token is case-sensitive.
    assert client.get(
        "/runs", headers={"Authorization": f"bearer {TOKEN}"}
    ).status_code == 200
    assert client.get(
        "/runs", headers={"Authorization": f"Bearer {TOKEN.upper()}"}
    ).status_code == 401


def test_non_loopback_host_without_token_refuses_to_start(tmp_path):
    with pytest.raises(ValueError):
        make_client(tmp_path, host="0.0.0.0")
    # With a token it is allowed (operator's explicit choice).
    client = make_client(tmp_path, host="0.0.0.0", api_token=TOKEN)
    assert client.get("/health").status_code == 200


def test_security_headers(client):
    resp = client.get("/")
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]
    assert client.get("/runs").headers["cache-control"] == "no-store"


def test_dashboard_is_single_file_and_xss_safe(client):
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    html = resp.text
    assert "agent-breaker" in html
    assert "innerHTML" not in html
    assert "textContent" in html
    # No external assets: fully offline single file.
    assert "http://" not in html and "https://" not in html
    assert client.get("/").text == html


def test_config_server_validation():
    for kwargs in (
        {"port": 0}, {"port": 70000}, {"api_token": "short"},
        {"allowed_hosts": ("*",)}, {"allowed_hosts": ()},
        {"max_body_bytes": 10},
        {"agentgate_url": "ftp://example.com"},
        {"agentgate_url": "http://user:pass@127.0.0.1:8000"},
        {"agentgate_token": "x" * 20},
    ):
        with pytest.raises(ValueError):
            BreakerConfig(**kwargs)
    cfg = BreakerConfig.from_env({
        "AGENTBREAKER_PORT": "8002",
        "AGENTGATE_URL": "http://127.0.0.1:8000/",
        "AGENTGATE_API_TOKEN": "x" * 20,
    })
    assert cfg.port == 8002
    assert cfg.agentgate_url == "http://127.0.0.1:8000"
    # Tokens never appear in the config repr (log safety).
    assert "x" * 20 not in repr(cfg)


# ---------------------------------------------------------------------------
# AgentGate hook
# ---------------------------------------------------------------------------

class FakeAgentGate:
    def __init__(self, verdict=None, error=None):
        self.verdict = verdict or {"decision": "ALLOW", "rule_id": "ok"}
        self.error = error
        self.calls = []

    def evaluate(self, agent_id, action, payload):
        self.calls.append((agent_id, action, payload))
        if self.error:
            raise self.error
        return self.verdict


def test_agentgate_allow_passes_through(tmp_path):
    fake = FakeAgentGate()
    client = make_client(tmp_path, agentgate_client=fake)
    resp = check(client, agentgate=True, agentgate_action="run_sql")
    data = resp.json()
    assert data["decision"] == "ALLOW"
    assert data["agentgate"]["decision"] == "ALLOW"
    assert fake.calls[0][1] == "run_sql"


def test_agentgate_block_overrides(tmp_path):
    fake = FakeAgentGate(verdict={
        "decision": "BLOCK", "rule_id": "block-destructive-ddl",
        "reason": "DROP TABLE is destructive",
    })
    client = make_client(tmp_path, agentgate_client=fake)
    data = check(client, agentgate=True).json()
    assert data["decision"] == "BLOCK"
    assert data["action"] == "HALT"
    assert "block-destructive-ddl" in data["reason"]
    assert data["agentgate"]["decision"] == "BLOCK"


def test_agentgate_require_approval_blocks(tmp_path):
    fake = FakeAgentGate(verdict={
        "decision": "REQUIRE_APPROVAL", "rule_id": "approve-updates",
        "reason": "UPDATE needs a human",
    })
    client = make_client(tmp_path, agentgate_client=fake)
    assert check(client, agentgate=True).json()["decision"] == "BLOCK"


def test_agentgate_unavailable_fails_closed(tmp_path):
    fake = FakeAgentGate(error=AgentGateUnavailable("connection refused"))
    client = make_client(tmp_path, agentgate_client=fake)
    data = check(client, agentgate=True).json()
    assert data["decision"] == "BLOCK"
    assert "failing closed" in data["reason"]
    assert "error" in data["agentgate"]


def test_agentgate_not_consulted_when_breaker_blocks(tmp_path):
    fake = FakeAgentGate()
    client = make_client(tmp_path, agentgate_client=fake)
    payload = {"prompt": "retry the failing database query"}
    for _ in range(3):
        check(client, payload, agentgate=True)
    # Only the ALLOW and WARN calls reached AgentGate.
    assert len(fake.calls) == 2


def test_agentgate_requested_but_not_configured_503(client):
    assert check(client, agentgate=True).status_code == 503
    # Without the flag, no AgentGate needed.
    assert check(client).status_code == 200


def test_csrf_guards_on_mutating_endpoints(client):
    check(client)
    # Cross-origin form POST (no JSON content type) cannot reset a run.
    assert client.post("/runs/run-1/reset", data={"x": "y"}).status_code == 415
    assert client.post("/runs/run-1/reset").status_code == 415
    # Cross-site fetch metadata is rejected even with JSON.
    assert client.post(
        "/runs/run-1/reset", json={},
        headers={"Sec-Fetch-Site": "cross-site"},
    ).status_code == 403
    # Same-origin JSON reset still works.
    assert client.post("/runs/run-1/reset", json={}).status_code == 200


def test_docs_protected_when_token_configured(tmp_path):
    client = make_client(tmp_path, api_token=TOKEN)
    assert client.get("/docs").status_code == 401
    assert client.get("/openapi.json").status_code == 401
    right = {"Authorization": f"Bearer {TOKEN}"}
    assert client.get("/openapi.json", headers=right).status_code == 200

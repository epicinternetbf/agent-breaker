"""agent-breaker HTTP server (Milestone 2).

Run from the repository root:

    python -m src.main
    # or: uvicorn src.main:app --host 127.0.0.1 --port 8002

Endpoints
---------
    GET  /health                 status + aggregate stats
    POST /check                  breaker verdict for a proposed call
                                 (optionally also AgentGate /evaluate)
    GET  /runs?limit=50          most recently updated runs
    GET  /runs/{run_id}          one run's state and totals
    GET  /runs/{run_id}/calls    recorded calls for a run
    GET  /calls?limit=50         recent recorded calls across runs
    POST /runs/{run_id}/reset    human override: close + zero a run
    GET  /stats                  aggregate counts/totals
    GET  /  and  /dashboard      single-file vanilla HTML dashboard

Security posture, carried over from AgentGate hardening:

* Binds ``127.0.0.1:8002`` by default.  Configuring a non-loopback
  host without ``AGENTBREAKER_API_TOKEN`` refuses to start.
* ``TrustedHostMiddleware`` allowlists local Host headers by default
  (``AGENTBREAKER_ALLOWED_HOSTS`` to override; ``*`` is rejected at
  config time) as a DNS-rebinding guard.
* Request bodies are capped at 1 MB by default
  (``AGENTBREAKER_MAX_BODY_BYTES``), enforced on the actual streamed
  bytes, not only the Content-Length header.
* When ``AGENTBREAKER_API_TOKEN`` is set, every endpoint except
  ``/health`` and the static dashboard shell requires
  ``Authorization: Bearer <token>`` (constant-time comparison).  The
  dashboard holds no data; its API calls still need the token.
* ``now_epoch`` is deliberately *not* accepted over HTTP: the clock is
  a host-side trust boundary, and an agent that could supply it could
  skip cooldowns and rate windows.
"""
from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src import __version__
from src.agentgate import AgentGateClient, check_with_agentgate
from src.breaker import CircuitBreaker
from src.config import BreakerConfig
from src.store import BreakerStore

_DASHBOARD_PATH = Path(__file__).resolve().parent / "dashboard.html"
_PUBLIC_PATHS = frozenset({"/health", "/", "/dashboard"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class BodyCapMiddleware:
    """Pure-ASGI request-body cap (default 1 MB).

    Checks Content-Length up front when present, then counts the
    actual streamed bytes so a chunked or lying client cannot smuggle
    an oversized body past the header check.
    """

    def __init__(self, app: Any, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > self.max_body_bytes:
            await self._reject(send)
            return

        received = 0
        too_large = False

        async def counting_receive() -> dict:
            nonlocal received, too_large
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    too_large = True
                    # Drain signal to the app: an empty final chunk.
                    # The response is replaced with 413 below either way.
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        response_started = False

        async def guarded_send(message: dict) -> None:
            nonlocal response_started
            if too_large:
                if not response_started:
                    response_started = True
                    await self._reject(send)
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        await self.app(scope, counting_receive, guarded_send)

    async def _reject(self, send: Any) -> None:
        body = b'{"detail":"request body too large"}'
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


def _is_authorized(authorization: str | None, token: str | None) -> bool:
    if not token:
        return True
    if not authorization:
        return False
    scheme, _, presented = authorization.partition(" ")
    if scheme.lower() != "bearer" or not presented:
        return False
    return secrets.compare_digest(presented, token)


class CheckRequest(BaseModel):
    model_config = {"extra": "forbid"}

    run_id: str = Field(max_length=256)
    agent_id: str = Field(max_length=256)
    tool_or_model: str = Field(max_length=256)
    payload: dict[str, Any]
    # No ge=0 here on purpose: negative tokens must reach the breaker
    # and come back as a fail-closed BLOCK verdict, not a bare 422.
    input_tokens: int = 0
    output_tokens: int = 0
    is_error: bool = False
    agentgate: bool = False
    agentgate_action: str | None = Field(default=None, max_length=64)


def create_app(
    config: BreakerConfig | None = None,
    breaker: CircuitBreaker | None = None,
    agentgate_client: AgentGateClient | None = None,
) -> FastAPI:
    cfg = config if config is not None else BreakerConfig.from_env()
    if cfg.host not in _LOOPBACK_HOSTS and not cfg.api_token:
        raise ValueError(
            f"refusing to bind non-loopback host {cfg.host!r} without "
            "AGENTBREAKER_API_TOKEN set"
        )
    engine = breaker if breaker is not None else CircuitBreaker(
        cfg, BreakerStore(cfg)
    )
    client = agentgate_client
    if client is None and cfg.agentgate_url:
        client = AgentGateClient(cfg.agentgate_url, token=cfg.agentgate_token)

    app = FastAPI(title="agent-breaker", version=__version__)
    app.state.config = cfg
    app.state.breaker = engine
    app.state.agentgate_client = client

    # Middleware executes in reverse order of registration: the last
    # added runs first.  TrustedHost outermost, then body cap, then
    # auth/security headers closest to the routes.
    @app.middleware("http")
    async def auth_and_headers(request: Request, call_next: Any) -> Any:
        # CSRF guard for localhost mode: a malicious web page can form-
        # POST to 127.0.0.1 with a valid Host header.  Mutating calls
        # must declare JSON (which triggers a CORS preflight this app
        # never approves) and must not arrive as cross-site fetches.
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse(
                    {"detail": "cross-site requests are not accepted"},
                    status_code=403,
                )
            content_type = (
                request.headers.get("content-type", "")
                .split(";")[0].strip().lower()
            )
            if content_type != "application/json":
                return JSONResponse(
                    {"detail": "Content-Type must be application/json"},
                    status_code=415,
                )
        if request.url.path not in _PUBLIC_PATHS and not _is_authorized(
            request.headers.get("authorization"), cfg.api_token
        ):
            return JSONResponse(
                {"detail": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
            "form-action 'self'"
        )
        if request.url.path not in ("/", "/dashboard"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(BodyCapMiddleware, max_body_bytes=cfg.max_body_bytes)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=list(cfg.allowed_hosts)
    )

    def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        return dashboard()

    @app.get("/dashboard", include_in_schema=False)
    def dashboard_page() -> HTMLResponse:
        return dashboard()

    @app.get("/health")
    def health() -> dict:
        try:
            stats = engine.store.stats()
        except Exception as exc:  # DB locked/corrupt: report, don't crash
            raise HTTPException(
                status_code=503, detail=f"breaker database unavailable: {exc}"
            ) from exc
        return {
            "status": "ok",
            "version": __version__,
            "agentgate_configured": client is not None,
            "auth_enabled": bool(cfg.api_token),
            "stats": stats,
        }

    @app.post("/check")
    async def check(req: CheckRequest) -> dict:
        if req.agentgate and client is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "agentgate check requested but AGENTGATE_URL is not "
                    "configured; failing closed"
                ),
            )
        # Breaker + AgentGate client are blocking (SQLite / urllib);
        # keep them off the event loop.
        return await run_in_threadpool(
            check_with_agentgate,
            engine,
            client if req.agentgate else None,
            run_id=req.run_id,
            agent_id=req.agent_id,
            tool_or_model=req.tool_or_model,
            payload=req.payload,
            input_tokens=req.input_tokens,
            output_tokens=req.output_tokens,
            is_error=req.is_error,
            action=req.agentgate_action,
        )

    @app.get("/runs")
    def list_runs(limit: int = Query(50, ge=1, le=1000)) -> list[dict]:
        return engine.store.list_runs(limit=limit)

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = engine.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return run

    @app.get("/runs/{run_id}/calls")
    def get_run_calls(
        run_id: str, limit: int = Query(100, ge=1, le=1000)
    ) -> list[dict]:
        if engine.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail="run not found")
        calls = engine.store.list_calls(run_id, limit=limit)
        # normalized_text stays server-side: it is loop-detection state,
        # not something API consumers need.
        for call in calls:
            call.pop("normalized_text", None)
        return calls

    @app.get("/calls")
    def list_calls(limit: int = Query(50, ge=1, le=1000)) -> list[dict]:
        return engine.store.list_recent_calls(limit=limit)

    @app.post("/runs/{run_id}/reset")
    def reset_run(run_id: str) -> dict:
        try:
            engine.reset_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"run_id": run_id, "state": "CLOSED", "reset": True}

    @app.get("/stats")
    def stats() -> dict:
        return engine.store.stats()

    return app


app = create_app()


def main() -> None:
    import uvicorn

    cfg = app.state.config
    if not cfg.api_token:
        print(
            "WARNING: auth is OFF (zero-config localhost mode). Set "
            "AGENTBREAKER_API_TOKEN before exposing agent-breaker "
            "beyond localhost."
        )
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()

"""HTTP API. Run: uvicorn agent.api:create_app --factory"""
import logging
import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Path
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints

from . import store
from . import config
from .core import Agent

UserId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]


class Message(BaseModel):
    user_id: UserId
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Feedback(BaseModel):
    prediction_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    correct_intent: str


def create_app(agent=None, api_key=None):
    logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    api_key = api_key or os.getenv("AGENT_API_KEY")
    if not api_key:
        raise RuntimeError("Set AGENT_API_KEY before starting the server")
    agent = agent or Agent()
    app = FastAPI(title="Actual AI Support Router", version=config.APP_VERSION)
    if config.CORS_ORIGINS:
        app.add_middleware(CORSMiddleware, allow_origins=list(config.CORS_ORIGINS),
                           allow_credentials=False, allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"])

    request_windows = defaultdict(deque)

    @app.middleware("http")
    async def request_context(request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = str(round((time.perf_counter() - started) * 1000, 2))
        return response

    def throttle(client_key: str):
        now = time.monotonic()
        window = request_windows[client_key]
        while window and now - window[0] >= 60:
            window.popleft()
        if len(window) >= config.RATE_LIMIT_PER_MINUTE:
            raise HTTPException(429, "Rate limit exceeded; retry after one minute")
        window.append(now)

    def auth(x_api_key: str = Header(default="")):
        if not secrets.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(401, "Invalid API key")

    @app.get("/health")
    def health():
        return {"status": "ok", "version": config.APP_VERSION,
                "model": agent.model.meta["version"], "memory": agent.memory.name}

    @app.get("/ready")
    def ready():
        """Readiness probe: verifies the model and writable prediction store."""
        try:
            model_version = agent.model.meta["version"]
            store.log_prediction("__readiness__", "health check", "__health__", 1.0, model_version)
            store.forget_user("__readiness__")
        except Exception as exc:
            raise HTTPException(503, "Service is not ready") from exc
        return {"status": "ready", "model": model_version}

    @app.post("/v1/messages", dependencies=[Depends(auth)])
    def messages(body: Message, x_api_key: str = Header(default="")):
        throttle(x_api_key)
        return agent.handle(body.user_id, body.message)

    @app.post("/v1/feedback", dependencies=[Depends(auth)])
    def feedback(body: Feedback):
        if body.correct_intent not in agent.model.labels:
            raise HTTPException(422, "Unknown intent")
        if not store.add_correction(body.prediction_id, body.correct_intent):
            raise HTTPException(404, "Unknown prediction_id")
        return {"saved": True}

    @app.delete("/v1/users/{user_id}", dependencies=[Depends(auth)])
    def forget(user_id: str = Path(pattern=r"^[A-Za-z0-9_.-]{1,64}$")):
        agent.forget(user_id)
        return {"deleted": True}

    return app

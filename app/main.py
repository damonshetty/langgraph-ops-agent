"""FastAPI app: JSON API + a tiny static dashboard (no CDN, works offline)."""
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .service import Conflict, NotFound, TicketService, build_checkpointer

STATIC = Path(__file__).parent / "static"
EVAL_RESULTS = Path(__file__).resolve().parent.parent / "evals" / "last_results.json"


class TicketIn(BaseModel):
    subject: str = Field(default="", max_length=200)
    body: str = Field(min_length=1, max_length=4000)


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str = Field(default="demo-reviewer", max_length=80)
    note: str = Field(default="", max_length=500)


def create_app(service: TicketService | None = None) -> FastAPI:
    svc = service or TicketService(checkpointer=build_checkpointer(), db_path=_runs_db())
    app = FastAPI(title="LangGraph Ops Triage Agent", version=__version__,
                  description="Local, zero-spend LangGraph demo with human-in-the-loop approval.")
    app.state.service = svc

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "provider": svc.provider.name}

    @app.post("/tickets", status_code=201)
    def submit(t: TicketIn):
        return svc.submit(t.subject, t.body)

    @app.get("/tickets")
    def list_tickets():
        return svc.list_runs()

    @app.get("/tickets/{thread_id}")
    def get_ticket(thread_id: str):
        try:
            return svc.view(thread_id)
        except NotFound:
            raise HTTPException(404, "unknown ticket")

    @app.get("/tickets/{thread_id}/history")
    def history(thread_id: str):
        try:
            return svc.history(thread_id)
        except NotFound:
            raise HTTPException(404, "unknown ticket")

    @app.post("/tickets/{thread_id}/review")
    def review(thread_id: str, r: ReviewIn):
        try:
            return svc.review(thread_id, r.decision, r.reviewer, r.note)
        except NotFound:
            raise HTTPException(404, "unknown ticket")
        except Conflict as e:
            raise HTTPException(409, str(e))

    @app.get("/pending")
    def pending():
        return svc.pending()

    @app.get("/actions")
    def actions():
        return svc.actions()

    @app.get("/stats")
    def stats():
        return svc.stats()

    @app.get("/graph", response_class=PlainTextResponse)
    def graph_mermaid():
        return svc.graph.get_graph().draw_mermaid()

    @app.get("/evals/latest")
    def latest_evals():
        if not EVAL_RESULTS.exists():
            raise HTTPException(404, "run: python evals/run_evals.py")
        return json.loads(EVAL_RESULTS.read_text())

    return app


def _runs_db() -> str:
    import os
    d = Path(os.getenv("DATA_DIR", "data"))
    d.mkdir(parents=True, exist_ok=True)
    return str(d / "runs.sqlite")


def app_factory() -> FastAPI:   # uvicorn --factory app.main:app_factory
    return create_app()

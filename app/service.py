"""Service layer: owns the compiled graph, thread ids, the run index and telemetry.

Threads: every ticket is a LangGraph *thread* (thread_id in the config). The checkpointer stores state per
thread after every step, which is what lets a paused run be resumed later - even after a server restart
when the SQLite checkpointer is used.
"""
import json
import os
import sqlite3
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from .graph import build_graph
from .providers import LLMProvider, make_provider
from .tools import ActionExecutor


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def build_checkpointer(kind: str | None = None, data_dir: str | None = None):
    kind = (kind or os.getenv("CHECKPOINTER", "sqlite")).lower()
    if kind == "memory":
        return MemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver
    d = Path(data_dir or os.getenv("DATA_DIR", "data"))
    d.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(d / "checkpoints.sqlite"), check_same_thread=False))


class TicketService:
    def __init__(self, provider: LLMProvider | None = None, checkpointer=None, db_path: str = ":memory:") -> None:
        self.provider = provider or make_provider()
        self.executor = ActionExecutor()
        self.graph = build_graph(self.provider, self.executor, checkpointer or MemorySaver())
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS runs (thread_id TEXT PRIMARY KEY, created REAL, "
                         "updated REAL, view TEXT, meta TEXT)")
        self._db_lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ---- helpers -------------------------------------------------------------------------------
    def _cfg(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _lock(self, thread_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(thread_id, threading.Lock())

    def view(self, thread_id: str) -> dict[str, Any]:
        snap = self.graph.get_state(self._cfg(thread_id))
        if not snap.values:
            raise NotFound(thread_id)
        v = snap.values
        interrupts = [i.value for t in snap.tasks for i in t.interrupts]
        awaiting = bool(snap.next) and bool(interrupts)
        return {
            "thread_id": thread_id,
            "status": "awaiting_approval" if awaiting else v.get("status", "in_progress"),
            "subject": v.get("subject", ""),
            "body": v.get("body", ""),
            "category": v.get("category"),
            "confidence": v.get("confidence"),
            "injection_hits": v.get("injection_hits", []),
            "snippets": [{"id": s["id"], "title": s["title"], "score": s.get("score")} for s in v.get("snippets", [])],
            "attempts": v.get("attempts", 0),
            "critic": v.get("critic"),
            "action": v.get("action"),
            "requires_approval": v.get("requires_approval", False),
            "interrupt": interrupts[0] if awaiting else None,
            "human": v.get("human"),
            "execution": v.get("execution"),
            "final_reply": v.get("final_reply"),
            "next": list(snap.next),
            "trace": v.get("trace", []),
        }

    def _save(self, thread_id: str, view: dict, latency_ms: float, created: bool) -> None:
        now = time.time()
        with self._db_lock:
            if created:
                self._db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?)",
                                 (thread_id, now, now, json.dumps(view), json.dumps({"submit_ms": latency_ms, "resume_ms": None})))
            else:
                row = self._db.execute("SELECT meta FROM runs WHERE thread_id=?", (thread_id,)).fetchone()
                meta = json.loads(row[0]) if row else {}
                meta["resume_ms"] = latency_ms
                self._db.execute("UPDATE runs SET updated=?, view=?, meta=? WHERE thread_id=?",
                                 (now, json.dumps(view), json.dumps(meta), thread_id))
            self._db.commit()

    # ---- operations ----------------------------------------------------------------------------
    def submit(self, subject: str, body: str) -> dict[str, Any]:
        thread_id = "t-" + uuid.uuid4().hex[:10]
        t0 = time.perf_counter()
        self.graph.invoke({"ticket_id": thread_id, "subject": subject, "body": body, "trace": []}, self._cfg(thread_id))
        ms = (time.perf_counter() - t0) * 1000
        v = self.view(thread_id)
        self._save(thread_id, v, ms, created=True)
        return v

    def review(self, thread_id: str, decision: str, reviewer: str, note: str) -> dict[str, Any]:
        with self._lock(thread_id):
            current = self.view(thread_id)     # raises NotFound
            if current["status"] != "awaiting_approval":
                raise Conflict(f"thread {thread_id} is not awaiting approval (status={current['status']})")
            t0 = time.perf_counter()
            self.graph.invoke(Command(resume={"decision": decision, "reviewer": reviewer, "note": note}),
                              self._cfg(thread_id))
            ms = (time.perf_counter() - t0) * 1000
            v = self.view(thread_id)
            self._save(thread_id, v, ms, created=False)
            return v

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        """Checkpoint history (newest first) - the basis of LangGraph 'time travel'."""
        self.view(thread_id)
        out = []
        for s in self.graph.get_state_history(self._cfg(thread_id)):
            out.append({"checkpoint_id": s.config["configurable"]["checkpoint_id"], "next": list(s.next),
                        "step": s.metadata.get("step"), "trace_len": len(s.values.get("trace", []))})
        return out

    def list_runs(self) -> list[dict[str, Any]]:
        with self._db_lock:
            rows = self._db.execute("SELECT thread_id, created, view FROM runs ORDER BY created DESC").fetchall()
        out = []
        for tid, created, view in rows:
            v = json.loads(view)
            out.append({"thread_id": tid, "created": created, "subject": v["subject"] or v["body"][:60],
                        "category": v["category"], "status": v["status"]})
        return out

    def pending(self) -> list[dict[str, Any]]:
        return [r for r in self.list_runs() if r["status"] == "awaiting_approval"]

    def actions(self) -> list[dict[str, Any]]:
        return list(self.executor.audit)

    def stats(self) -> dict[str, Any]:
        with self._db_lock:
            rows = self._db.execute("SELECT view, meta FROM runs").fetchall()
        views = [(json.loads(v), json.loads(m)) for v, m in rows]
        # statuses are read live from the graph so they are always current
        statuses = Counter()
        for v, _ in views:
            try:
                statuses[self.view(v["thread_id"])["status"]] += 1
            except NotFound:
                statuses["unknown"] += 1
        submit_ms = [m["submit_ms"] for _, m in views]
        humans = [v["human"] for v, _ in views if v.get("human")]
        return {
            "provider": self.provider.name,
            "total_tickets": len(views),
            "by_status": dict(statuses),
            "injection_blocked": sum(1 for v, _ in views if v["injection_hits"]),
            "retried_drafts": sum(1 for v, _ in views if v["attempts"] > 1),
            "approvals": sum(1 for h in humans if h["approved"]),
            "rejections": sum(1 for h in humans if not h["approved"]),
            "actions_executed": len(self.executor.audit),
            "avg_submit_ms": round(sum(submit_ms) / len(submit_ms), 2) if submit_ms else None,
            "estimated_cost_gbp": 0.0,
        }

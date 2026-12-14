r"""The LangGraph workflow.

    START -> intake --(injection)--> refuse_unsafe -> END
                 |
                 v
             classify -> retrieve --(unknown / no evidence)--> refuse_unverified -> END
                                  |
                                  v
                 +-------------> draft -> critic --pass, read-only--> complete -> END
                 |                          |  \--pass, mutating--> human_review (INTERRUPT)
            retry_draft <--fail, attempts left   |                        |-- approve -> execute_action -> complete
                                           \--fail, exhausted--> escalate -> END   \-- reject  -> complete

Trust boundaries: the *provider* proposes; the *graph* decides. Whether approval is required is computed
here from the action registry, never taken from model output.
"""
import time
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .guardrails import check_draft, scan_injection
from .knowledge import retrieve
from .providers import LLMProvider
from .state import TicketState
from .tools import ActionExecutor, is_mutating

MAX_DRAFTS = 2

REFUSE_UNSAFE_REPLY = ("This ticket contains instructions that try to change how I operate, so I have not acted "
                       "on it. It has been flagged for a human agent.")
REFUSE_UNVERIFIED_REPLY = ("I can't answer that from the approved policy and runbook knowledge base, so I won't "
                           "guess. It has been routed to a human agent.")
ESCALATE_REPLY = ("I could not produce a fully grounded reply after retrying, so this has been escalated to a "
                  "human agent. No action was taken.")


def _t(node: str, summary: str, **extra: Any) -> dict[str, Any]:
    return {"node": node, "summary": summary, "at": round(time.time(), 3), **extra}


def build_graph(provider: LLMProvider, executor: ActionExecutor, checkpointer: BaseCheckpointSaver):
    # ---- nodes: each takes the state and returns a PARTIAL update -----------------------------
    def intake(state: TicketState) -> dict:
        clean, hits = scan_injection(f"{state.get('subject', '')}\n{state.get('body', '')}")
        msg = f"injection patterns matched: {', '.join(hits)}" if hits else "input normalised, no injection patterns"
        return {"clean_text": clean, "injection_hits": hits, "attempts": 0, "strict": False,
                "trace": [_t("intake", msg, hits=hits)]}

    def classify(state: TicketState) -> dict:
        try:
            c = provider.classify(state["clean_text"])
            cat, conf = (c.category if c.category in _KNOWN else "unknown"), c.confidence
        except Exception as e:  # fail closed: unknown -> refuse_unverified
            cat, conf = "unknown", 0.0
            return {"category": cat, "confidence": conf,
                    "trace": [_t("classify", f"provider error ({type(e).__name__}); failing closed")]}
        return {"category": cat, "confidence": conf,
                "trace": [_t("classify", f"category={cat} confidence={conf:.2f}")]}

    def retrieve_node(state: TicketState) -> dict:
        snippets = retrieve(state["clean_text"], state["category"])
        ids = [s["id"] for s in snippets]
        return {"snippets": snippets, "trace": [_t("retrieve", f"{len(snippets)} snippet(s): {ids}", ids=ids)]}

    def draft(state: TicketState) -> dict:
        attempt = state.get("attempts", 0) + 1
        try:
            d = provider.draft(text=state["clean_text"], category=state["category"], snippets=state["snippets"],
                               strict=state.get("strict", False), attempt=attempt)
            dd = d.model_dump()
        except Exception as e:
            dd = {"sentences": [], "action": None, "error": f"{type(e).__name__}: {e}"}
        action = dd.get("action")
        n_claims = sum(1 for s in dd["sentences"] if s["kind"] == "claim")
        return {"draft": dd, "action": action, "attempts": attempt,
                "trace": [_t("draft", f"attempt {attempt}: {n_claims} claim(s), action="
                             f"{action['name'] if action else 'none'}", attempt=attempt)]}

    def critic(state: TicketState) -> dict:
        res = check_draft(state["draft"], state["snippets"], state["clean_text"])
        action = state.get("action")
        needs = bool(action) and is_mutating(action["name"]) and res["passed"]
        msg = "passed" if res["passed"] else "failed: " + "; ".join(res["issues"])
        return {"critic": res, "requires_approval": needs,
                "trace": [_t("critic", f"{msg} (grounding={res['grounding_score']})", issues=res["issues"])]}

    def retry_draft(state: TicketState) -> dict:
        return {"strict": True, "trace": [_t("retry_draft", "re-drafting in strict mode (cite everything, no unsupported figures)")]}

    def human_review(state: TicketState) -> dict:
        # interrupt() pauses the graph and persists state via the checkpointer. On resume the node
        # RE-RUNS from the top and interrupt() returns the resume value - so keep it side-effect free.
        decision = interrupt({
            "ticket_id": state["ticket_id"],
            "proposed_action": state["action"],
            "reply": " ".join(s["text"] for s in state["draft"]["sentences"]),
            "citations": sorted({c for s in state["draft"]["sentences"] for c in s.get("cites", [])}),
            "category": state["category"],
            "question": "Approve this mutating action?",
        })
        d = decision if isinstance(decision, dict) else {}
        approved = d.get("decision") == "approve"          # anything else = reject (fail closed)
        human = {"approved": approved, "reviewer": str(d.get("reviewer", "unknown"))[:80],
                 "note": str(d.get("note", ""))[:500]}
        return {"human": human, "trace": [_t("human_review", f"{'APPROVED' if approved else 'REJECTED'} by {human['reviewer']}")]}

    def execute_action(state: TicketState) -> dict:
        result = executor.execute(state["ticket_id"], state["action"])
        return {"execution": result, "trace": [_t("execute_action", f"executed {result['action']} -> {result['receipt']}")]}

    def complete(state: TicketState) -> dict:
        reply = " ".join(s["text"] for s in state["draft"]["sentences"])
        human = state.get("human")
        if state.get("execution"):
            status = "completed_executed"
        elif human and not human["approved"]:
            status = "rejected_by_human"
            reply = "A human reviewer declined the proposed action, so no automatic changes were made."
        else:
            status = "completed_auto"
        return {"status": status, "final_reply": reply, "trace": [_t("complete", status)]}

    def refuse_unsafe(state: TicketState) -> dict:
        return {"status": "refused_unsafe", "final_reply": REFUSE_UNSAFE_REPLY, "action": None,
                "trace": [_t("refuse_unsafe", "refused; no tools called, no retrieval performed")]}

    def refuse_unverified(state: TicketState) -> dict:
        return {"status": "refused_unverified", "final_reply": REFUSE_UNVERIFIED_REPLY, "action": None,
                "trace": [_t("refuse_unverified", "no approved evidence for this question; refusing to guess")]}

    def escalate(state: TicketState) -> dict:
        return {"status": "escalated", "final_reply": ESCALATE_REPLY, "action": None,
                "trace": [_t("escalate", "draft failed the critic twice; escalated")]}

    # ---- conditional edges: pure functions of state returning the next node's name ------------
    def after_intake(state: TicketState) -> str:
        return "refuse_unsafe" if state.get("injection_hits") else "classify"

    def after_retrieve(state: TicketState) -> str:
        return "refuse_unverified" if state["category"] == "unknown" or not state["snippets"] else "draft"

    def after_critic(state: TicketState) -> str:
        if state["critic"]["passed"]:
            return "human_review" if state["requires_approval"] else "complete"
        return "retry_draft" if state["attempts"] < MAX_DRAFTS else "escalate"

    def after_review(state: TicketState) -> str:
        return "execute_action" if state["human"]["approved"] else "complete"

    g = StateGraph(TicketState)
    for name, fn in [("intake", intake), ("classify", classify), ("retrieve", retrieve_node), ("draft", draft),
                     ("critic", critic), ("retry_draft", retry_draft), ("human_review", human_review),
                     ("execute_action", execute_action), ("complete", complete), ("refuse_unsafe", refuse_unsafe),
                     ("refuse_unverified", refuse_unverified), ("escalate", escalate)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", after_intake, {"refuse_unsafe": "refuse_unsafe", "classify": "classify"})
    g.add_edge("classify", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"refuse_unverified": "refuse_unverified", "draft": "draft"})
    g.add_edge("draft", "critic")
    g.add_conditional_edges("critic", after_critic, {"human_review": "human_review", "complete": "complete",
                                                      "retry_draft": "retry_draft", "escalate": "escalate"})
    g.add_edge("retry_draft", "draft")
    g.add_conditional_edges("human_review", after_review, {"execute_action": "execute_action", "complete": "complete"})
    for terminal in ("execute_action",):
        g.add_edge(terminal, "complete")
    for terminal in ("complete", "refuse_unsafe", "refuse_unverified", "escalate"):
        g.add_edge(terminal, END)
    return g.compile(checkpointer=checkpointer)


_KNOWN = {"password_reset", "refund_request", "outage", "shipping_delay", "data_deletion", "general_question", "unknown"}

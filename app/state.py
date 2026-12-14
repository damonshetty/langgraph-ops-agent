"""Typed graph state.

LangGraph state is a TypedDict. Every node returns a *partial* update that is merged
into the state. Fields annotated with a reducer (see `trace`) are combined instead of
overwritten - the reducer is how parallel/loop nodes append safely.
"""
import operator
from typing import Annotated, Any, TypedDict


class TicketState(TypedDict, total=False):
    # input
    ticket_id: str
    subject: str
    body: str
    clean_text: str            # normalised text (NFKC, zero-width chars removed)
    # guardrail: input side
    injection_hits: list[str]
    # understanding
    category: str
    confidence: float
    snippets: list[dict[str, Any]]   # retrieved policy / runbook evidence
    # drafting loop
    draft: dict[str, Any]
    action: dict[str, Any] | None
    attempts: int
    strict: bool
    critic: dict[str, Any]
    requires_approval: bool
    # human in the loop
    human: dict[str, Any]
    execution: dict[str, Any]
    # outcome
    status: str
    final_reply: str
    # reducer: nodes *append* trace entries rather than replace the list
    trace: Annotated[list[dict[str, Any]], operator.add]

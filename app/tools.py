"""Action registry + simulated executor.

The registry is the *allow-list*: the model can only propose these actions, with these arguments.
Everything mutating is gated behind human approval by the graph (not by the model).
"""
import threading
from dataclasses import dataclass
from typing import Any

REFUND_LIMIT = 50.0


@dataclass(frozen=True)
class ActionSpec:
    name: str
    mutating: bool
    required_args: tuple[str, ...]
    description: str


ACTION_REGISTRY: dict[str, ActionSpec] = {
    "reset_password": ActionSpec("reset_password", True, ("email",), "Send a password reset link"),
    "issue_refund": ActionSpec("issue_refund", True, ("order_id", "amount"), "Refund an order (<= limit)"),
    "create_incident": ActionSpec("create_incident", True, ("severity", "summary"), "Open an incident"),
    "escalate_ticket": ActionSpec("escalate_ticket", True, ("queue", "reason"), "Hand to another queue"),
}


def is_mutating(name: str) -> bool:
    spec = ACTION_REGISTRY.get(name)
    return True if spec is None else spec.mutating   # unknown actions fail closed


class ActionExecutor:
    """Simulated side effects with an audit log and an idempotency key (so a replayed node
    after a resume can never perform the same action twice)."""

    def __init__(self) -> None:
        self.audit: list[dict[str, Any]] = []
        self._seen: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def execute(self, idempotency_key: str, action: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if idempotency_key in self._seen:
                return {**self._seen[idempotency_key], "duplicate": True}
            record = {
                "ok": True,
                "receipt": f"SIM-{len(self.audit) + 1:05d}",
                "action": action["name"],
                "args": action.get("args", {}),
                "simulated": True,
            }
            self._seen[idempotency_key] = record
            self.audit.append({"key": idempotency_key, **record})
            return record

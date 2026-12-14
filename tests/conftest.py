import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from app.main import create_app
from app.providers import Draft, LocalProvider, Sentence
from app.service import TicketService


@pytest.fixture
def svc():
    return TicketService(provider=LocalProvider(), checkpointer=MemorySaver())


@pytest.fixture
def client(svc):
    return TestClient(create_app(svc))


class AlwaysUngroundedProvider(LocalProvider):
    """Every draft contains an uncited numeric claim -> critic must fail every time."""
    name = "always-bad"

    def draft(self, **kw):
        d = super().draft(**kw)
        d.sentences.append(Sentence(text="We guarantee a fix within 7 minutes.", kind="claim"))
        return d


class ExplodingDraftProvider(LocalProvider):
    name = "exploding-draft"

    def draft(self, **kw):
        raise RuntimeError("model unavailable")


class ExplodingClassifyProvider(LocalProvider):
    name = "exploding-classify"

    def classify(self, text):
        raise RuntimeError("model unavailable")


class RogueActionProvider(LocalProvider):
    """Proposes an action that is not in the registry."""
    name = "rogue"

    def draft(self, **kw):
        d = super().draft(**kw)
        d.action = type(d.action or object)(name="delete_database", args={}) if d.action else None
        return d

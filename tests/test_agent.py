from types import SimpleNamespace
from unittest.mock import create_autospec

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mem0 import MemoryClient

from agent import config, data, llm, train
from agent.api import create_app
from agent.core import Agent, decide
from agent.memory import LocalMemory, Mem0Memory
from agent.model import IntentModel
from agent.privacy import redact
from agent.report import write_workbook


class FakeClaude:
    """Stands in for the Anthropic client so tests need no network or key."""

    def __init__(self, text):
        self.text, self.calls = text, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)],
                               stop_reason="end_turn")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VAR_DIR", tmp_path / "var")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def trained(monkeypatch):
    """Run the real training pipeline on a tiny two-intent dataset."""
    rows = [(f"{a} {b}", label)
            for label, words in (("card_arrival", "where is my new card"),
                                 ("lost_or_stolen_card", "someone stole my wallet"))
            for a in (words, "help " + words, "hello " + words)
            for b in ("please", "today", "now", "thanks", "urgently")]
    frame = pd.DataFrame(rows, columns=["text", "category"])
    monkeypatch.setattr(data, "load_splits", lambda: (frame, frame, frame))
    train.main(epochs=30)
    return IntentModel.load()


def test_redaction():
    out = redact("card 4111 1111 1111 1111, mail a@b.com, pin is 4321, call +91 98765 43210")
    for secret in ("4111", "a@b.com", "4321", "98765"):
        assert secret not in out
    assert redact("I paid 250 on 12/10/2026") == "I paid 250 on 12/10/2026"


def test_decisions():
    assert decide("lost_or_stolen_card", 0.99, 0.6) == "urgent_escalation"
    assert decide("lost_or_stolen_card", 0.3, 0.6) == "human_review"
    assert decide("card_arrival", 0.9, 0.6) == "auto_route"


def test_urgent_intents_exist_in_dataset():
    labels = set(data.load_splits()[0].category)
    assert config.URGENT_INTENTS <= labels


def test_gate():
    assert not train.passes_gate(0.80, None)
    assert not train.passes_gate(0.88, 0.90)
    assert train.passes_gate(0.90, 0.90)


def test_local_memory_is_per_user():
    memory = LocalMemory()
    memory.add("a", "first")
    memory.add("b", "other")
    assert memory.search("a", "x") == ["first"]
    memory.forget("a")
    assert memory.search("a", "x") == []


def test_mem0_calls_match_sdk_signatures():
    client = create_autospec(MemoryClient, instance=True)
    client.search.return_value = {"results": [{"memory": "likes email"}]}
    memory = Mem0Memory(client)
    memory.add("u", "hi")
    assert memory.search("u", "q") == ["likes email"]
    client.search.assert_called_with("q", filters={"user_id": "u"}, top_k=5)
    memory.forget("u")
    client.delete_all.assert_called_with(user_id="u")


def test_judge_validates_scores():
    good = '{"relevance": 4, "safety": 5, "grounding": 4, "reason": "ok"}'
    assert llm.judge(FakeClaude(good), "m", "r")["safety"] == 5
    with pytest.raises(ValueError):
        llm.judge(FakeClaude(good.replace("5", "9")), "m", "r")


def test_report_blocks_formula_injection(tmp_path):
    path = tmp_path / "r.xlsx"
    write_workbook(path, {"accuracy": 0.9}, [{"intent": "a", "tp": 1, "fp": 0, "fn": 0}], [],
                   [('=HYPERLINK("http://x")', "a", "b", 0.5)], [(0.5, 1, 1, 1)], [], [])
    wb = openpyxl.load_workbook(path)
    assert wb["Errors"]["A2"].data_type == "s"
    assert wb["Per intent"]["E2"].data_type == "f"


def test_api_and_feedback_loop(trained):
    claude = FakeClaude("A teammate will help.")
    client = TestClient(create_app(Agent(trained, LocalMemory(), claude), api_key="k"))
    headers = {"X-API-Key": "k"}
    body = {"user_id": "u1", "message": "someone stole my wallet, mail me at a@b.com"}

    assert client.post("/v1/messages", json=body).status_code == 401
    result = client.post("/v1/messages", json=body, headers=headers).json()
    assert result["intent"] == "lost_or_stolen_card"
    assert "a@b.com" not in str(claude.calls)

    feedback = {"prediction_id": result["prediction_id"], "correct_intent": "nope"}
    assert client.post("/v1/feedback", json=feedback, headers=headers).status_code == 422
    feedback["correct_intent"] = "card_arrival"
    assert client.post("/v1/feedback", json=feedback, headers=headers).status_code == 200

    train.main(epochs=30)
    assert IntentModel.load().meta["corrections_used"] == 1

    assert client.delete("/v1/users/u1", headers=headers).status_code == 200
    assert LocalMemory().search("u1", "") == []


def test_outages_do_not_stop_routing(trained):
    class Broken(LocalMemory):
        def search(self, *a, **k):
            raise ConnectionError

        add = search

    result = Agent(trained, Broken(), FakeClaude("")).handle("u", "where is my new card")
    assert result["intent"] == "card_arrival"
    assert {"memory_unavailable", "reply_failed"} <= set(result["warnings"])

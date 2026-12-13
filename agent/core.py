"""The agent: redact, classify, recall, decide, reply, remember."""
import logging

from . import config, llm, store
from .memory import default_memory
from .model import IntentModel
from .privacy import redact

log = logging.getLogger("agent")


def decide(intent, confidence, threshold):
    if confidence < threshold:
        return "human_review"
    if intent in config.URGENT_INTENTS:
        return "urgent_escalation"
    return "auto_route"


class Agent:
    def __init__(self, model=None, memory=None, client=None):
        self.model = model or IntentModel.load()
        self.memory = memory or default_memory()
        self.client = client if client is not None else llm.default_client()

    def handle(self, user_id, message):
        text = redact(message)
        ranked = self.model.predict(text, k=3)
        intent, confidence = ranked[0]
        action = decide(intent, confidence, self.model.meta["threshold"])
        warnings = []

        # Memory and LLM outages must not stop routing
        history = []
        try:
            history = self.memory.search(user_id, text)
        except Exception:
            log.exception("memory search failed")
            warnings.append("memory_unavailable")

        answer = None
        if self.client is None:
            warnings.append("replies_disabled_no_api_key")
        elif action != "human_review":
            try:
                answer = llm.reply(self.client, text, intent, history)
            except Exception:
                log.exception("reply generation failed")
                warnings.append("reply_failed")

        try:
            self.memory.add(user_id, text)
        except Exception:
            log.exception("memory write failed")
            warnings.append("memory_unavailable")

        pid = store.log_prediction(user_id, text, intent, confidence,
                                   self.model.meta["version"])
        return {
            "prediction_id": pid, "intent": intent, "confidence": round(confidence, 4),
            "alternatives": [{"intent": i, "confidence": round(c, 4)} for i, c in ranked[1:]],
            "action": action, "reply": answer, "warnings": sorted(set(warnings)),
        }

    def forget(self, user_id):
        self.memory.forget(user_id)
        store.forget_user(user_id)

"""Per-user conversation memory: Mem0 Platform if configured, else local SQLite."""
import logging
import os
import sqlite3
from contextlib import closing

from . import config

log = logging.getLogger(__name__)


class LocalMemory:
    name = "sqlite"

    def _connect(self):
        config.VAR_DIR.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(config.VAR_DIR / "memory.db", timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS memory(id INTEGER PRIMARY KEY, user_id TEXT, text TEXT)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_memory_user_id ON memory(user_id, id DESC)")
        return db

    def add(self, user_id, text):
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO memory(user_id,text) VALUES (?,?)", (user_id, text))

    def search(self, user_id, query, limit=5):
        """Most recent messages (no semantic search in the local backend)."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT text FROM memory WHERE user_id=? ORDER BY id DESC LIMIT ?",
                              (user_id, limit)).fetchall()
        return [r[0] for r in rows]

    def forget(self, user_id):
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM memory WHERE user_id=?", (user_id,))


class Mem0Memory:
    name = "mem0"

    def __init__(self, client=None):
        if client is None:
            from mem0 import MemoryClient
            client = MemoryClient(api_key=os.environ["MEM0_API_KEY"])
        self.client = client

    def add(self, user_id, text):
        self.client.add([{"role": "user", "content": text}], user_id=user_id)

    def search(self, user_id, query, limit=5):
        found = self.client.search(query, filters={"user_id": user_id}, top_k=limit)
        return [m["memory"] for m in found.get("results", [])]

    def forget(self, user_id):
        self.client.delete_all(user_id=user_id)


def default_memory():
    return Mem0Memory() if os.getenv("MEM0_API_KEY") else LocalMemory()

"""SQLite storage for predictions and human corrections."""
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone

from . import config


def _connect():
    config.VAR_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.VAR_DIR / "agent.db", timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id TEXT PRIMARY KEY, user_id TEXT, text TEXT, intent TEXT, confidence REAL,
        model_version TEXT, correct_intent TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_predictions_corrections ON predictions(correct_intent)")
    return db


def log_prediction(user_id, text, intent, confidence, version):
    pid = uuid.uuid4().hex
    with closing(_connect()) as db, db:
        db.execute("INSERT INTO predictions(id,user_id,text,intent,confidence,model_version)"
                   " VALUES (?,?,?,?,?,?)", (pid, user_id, text, intent, confidence, version))
    return pid


def add_correction(prediction_id, correct_intent):
    with closing(_connect()) as db, db:
        cur = db.execute("UPDATE predictions SET correct_intent=? WHERE id=?",
                         (correct_intent, prediction_id))
        return cur.rowcount == 1


def corrections():
    with closing(_connect()) as db:
        return db.execute("SELECT text, correct_intent FROM predictions "
                          "WHERE correct_intent IS NOT NULL").fetchall()


def forget_user(user_id):
    with closing(_connect()) as db, db:
        db.execute("DELETE FROM predictions WHERE user_id=?", (user_id,))


def purge_older_than(days=None):
    """Delete old prediction logs without touching model artifacts."""
    days = config.RETENTION_DAYS if days is None else days
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect()) as db, db:
        cur = db.execute("DELETE FROM predictions WHERE created < ? AND correct_intent IS NULL", (cutoff,))
        return cur.rowcount

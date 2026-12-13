"""Application settings. Secrets come only from environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("AGENT_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("AGENT_MODEL_DIR", ROOT / "artifacts"))
VAR_DIR = Path(os.getenv("AGENT_VAR_DIR", ROOT / "var"))
REPORT_DIR = ROOT / "reports"

SEED = 42
APP_VERSION = os.getenv("AGENT_APP_VERSION", "1.0.0")
LOG_LEVEL = os.getenv("AGENT_LOG_LEVEL", "INFO").upper()
REPLY_MODEL = os.getenv("AGENT_REPLY_MODEL", "claude-haiku-5-5")
JUDGE_MODEL = os.getenv("AGENT_JUDGE_MODEL", "claude-sonnet-5-5")

# Comma-separated origins. Empty means no browser cross-origin access.
CORS_ORIGINS = tuple(origin.strip() for origin in os.getenv("AGENT_CORS_ORIGINS", "").split(",") if origin.strip())
RATE_LIMIT_PER_MINUTE = int(os.getenv("AGENT_RATE_LIMIT_PER_MINUTE", "60"))
RETENTION_DAYS = int(os.getenv("AGENT_RETENTION_DAYS", "90"))

# Promotion gate, measured on the validation split
MIN_VAL_ACCURACY = 0.85
MAX_REGRESSION = 0.005
# Confidence threshold is chosen so accepted validation predictions reach this accuracy
TARGET_ACCEPTED_ACCURACY = 0.95

# Intents a human should see quickly, even when the model is confident
URGENT_INTENTS = frozenset({
    "compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone",
    "card_swallowed", "card_payment_not_recognised",
    "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised",
})

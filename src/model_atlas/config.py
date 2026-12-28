"""Configuration constants for ModelAtlas."""

from pathlib import Path

# Cache and storage
CACHE_DIR = Path.home() / ".cache" / "model-atlas"
MODEL_CARD_CACHE_DIR = CACHE_DIR / "model_cards"
NETWORK_DB_PATH = CACHE_DIR / "network.db"
OBSERVATION_STORE_DIR = CACHE_DIR / "observations"
LEDGER_DB_PATH = CACHE_DIR / "reread-ledger.db"

# Cache TTL (seconds)
MODEL_CARD_TTL = 60 * 60 * 24  # 24 hours

# Maximum model card text length for extraction (chars)
MAX_CARD_TEXT_LENGTH = 2000

# Navigate (structured scoring) constants
NAVIGATE_MISSING_BANK_PENALTY = 0.3  # Absent-bank penalty, applied only where the candidate set has evidence for that bank (T-G3a); absence in a bank no candidate has is neutral
NAVIGATE_AVOID_DECAY = 0.5  # Each avoided anchor multiplies score by this

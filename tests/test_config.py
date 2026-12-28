"""Tests for configuration constants."""

from __future__ import annotations

from pathlib import Path

from model_atlas.config import (
    CACHE_DIR,
    MAX_CARD_TEXT_LENGTH,
    MODEL_CARD_CACHE_DIR,
    MODEL_CARD_TTL,
    NETWORK_DB_PATH,
)


class TestPathConstants:
    def test_cache_dir_is_path(self):
        assert isinstance(CACHE_DIR, Path)

    def test_model_card_cache_dir_is_path(self):
        assert isinstance(MODEL_CARD_CACHE_DIR, Path)

    def test_network_db_path_is_path(self):
        assert isinstance(NETWORK_DB_PATH, Path)

    def test_cache_dir_under_home(self):
        """Cache directory should be under the user's home directory."""
        assert CACHE_DIR.parts[0] == "/"
        assert ".cache" in CACHE_DIR.parts
        assert "model-atlas" in CACHE_DIR.parts

    def test_model_card_cache_is_under_cache_dir(self):
        assert MODEL_CARD_CACHE_DIR.parent == CACHE_DIR

    def test_network_db_is_under_cache_dir(self):
        assert NETWORK_DB_PATH.parent == CACHE_DIR


class TestTTLConstants:
    def test_model_card_ttl_positive(self):
        assert MODEL_CARD_TTL > 0

    def test_model_card_ttl_is_24_hours(self):
        assert MODEL_CARD_TTL == 86400


class TestLimitConstants:
    def test_max_card_text_length_positive(self):
        assert MAX_CARD_TEXT_LENGTH > 0

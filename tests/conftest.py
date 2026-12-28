"""Shared test fixtures for ModelAtlas tests."""

from __future__ import annotations

import sqlite3

import pytest

from model_atlas import admin, db


@pytest.fixture(autouse=True)
def _isolate_audit_log(tmp_path, monkeypatch):
    """Route the audit log to a per-test tmp path.

    Migrated canonical-write paths (admin.patch_field, admin.insert_canonical,
    admin.ensure_anchor) require a derivable audit log location. In-memory
    test connections cannot derive one, so we set MODEL_ATLAS_PATCHES_PATH
    for every test. Tests that explicitly pass audit_log_path= override
    this fixture per-call.
    """
    monkeypatch.setenv("MODEL_ATLAS_PATCHES_PATH", str(tmp_path / "patches.jsonl"))


@pytest.fixture
def conn():
    """In-memory SQLite database with schema initialized."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    db.init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def populated_conn(conn):
    """Database pre-populated with sample models for query testing."""
    # Model 1: A standard 7B instruct model
    admin.insert_canonical(
        "models",
        {"model_id": "meta-llama/Llama-3.1-8B-Instruct", "author": "meta-llama", "source": "huggingface", "display_name": "Llama-3.1-8B-Instruct"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "ARCHITECTURE",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": '["decoder-only"]',
            "zero_state": db.ZERO_STATES.get("ARCHITECTURE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "EFFICIENCY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "CAPABILITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("CAPABILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "LINEAGE",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "QUALITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "DOMAIN",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("DOMAIN", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "COMPATIBILITY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("COMPATIBILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "bank": "TRAINING",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    for label in [
        "decoder-only",
        "instruction-following",
        "chat",
        "7B-class",
        "Llama-family",
        "community-favorite",
    ]:
        aid = admin.ensure_anchor(conn, label, "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, "meta-llama/Llama-3.1-8B-Instruct", aid)

    # Model 2: A small code model
    admin.insert_canonical(
        "models",
        {"model_id": "Qwen/Qwen2.5-Coder-1.5B", "author": "Qwen", "source": "huggingface", "display_name": "Qwen2.5-Coder-1.5B"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "ARCHITECTURE",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": '["decoder-only"]',
            "zero_state": db.ZERO_STATES.get("ARCHITECTURE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "EFFICIENCY",
            "path_sign": -1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "CAPABILITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("CAPABILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "LINEAGE",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "QUALITY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "DOMAIN",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("DOMAIN", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "COMPATIBILITY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("COMPATIBILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "Qwen/Qwen2.5-Coder-1.5B",
            "bank": "TRAINING",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    for label in [
        "decoder-only",
        "code-generation",
        "1B-class",
        "consumer-GPU-viable",
        "Qwen-family",
        "code-domain",
    ]:
        aid = admin.ensure_anchor(conn, label, "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, "Qwen/Qwen2.5-Coder-1.5B", aid)

    # Model 3: A GGUF quantized derivative
    admin.insert_canonical(
        "models",
        {"model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF", "author": "TheBloke", "source": "huggingface", "display_name": "Llama-3.1-8B-Instruct-GGUF"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "ARCHITECTURE",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("ARCHITECTURE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "EFFICIENCY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "CAPABILITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("CAPABILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "LINEAGE",
            "path_sign": 1,
            "path_depth": 3,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "QUALITY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "DOMAIN",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("DOMAIN", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "COMPATIBILITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("COMPATIBILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF",
            "bank": "TRAINING",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    for label in [
        "decoder-only",
        "instruction-following",
        "GGUF-available",
        "Llama-family",
        "quantized",
    ]:
        aid = admin.ensure_anchor(conn, label, "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, "TheBloke/Llama-3.1-8B-Instruct-GGUF", aid)
    admin.insert_canonical(
        "model_links",
        {"source_id": "TheBloke/Llama-3.1-8B-Instruct-GGUF", "target_id": "meta-llama/Llama-3.1-8B-Instruct", "relation": "quantized_from", "weight": 1.0},
        reason="test fixture",
        apply=True,
        conn=conn,
    )

    # Model 4: A domain-specialized medical model (large, specialized)
    admin.insert_canonical(
        "models",
        {"model_id": "medicalai/BioMedGPT-LM-7B", "author": "medicalai", "source": "huggingface", "display_name": "BioMedGPT-LM-7B"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "ARCHITECTURE",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("ARCHITECTURE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "EFFICIENCY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "CAPABILITY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("CAPABILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "LINEAGE",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "QUALITY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "DOMAIN",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("DOMAIN", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "COMPATIBILITY",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("COMPATIBILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "medicalai/BioMedGPT-LM-7B",
            "bank": "TRAINING",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    for label in [
        "decoder-only",
        "instruction-following",
        "7B-class",
        "medical-domain",
        "fine-tune",
        "science-domain",
    ]:
        aid = admin.ensure_anchor(conn, label, "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, "medicalai/BioMedGPT-LM-7B", aid)

    conn.commit()
    return conn

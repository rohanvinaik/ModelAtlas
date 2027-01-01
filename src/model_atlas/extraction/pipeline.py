"""Helpers for the trusted ingest in ``model_atlas.ingest_model``.

The functions here build one model's reconciler-shaped canonical items, its placement and its
hardware-requirement estimate. They write nothing. ``model_atlas.ingest_model`` assembles them into one record, and
``model_atlas.ingest_model.apply_record`` writes that record.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..cards.evidence import collect_evidence
from ..cards.geometry_seed import SEED_GEOMETRY
from ..cards.object_theory_seed import SEED_THEORY
from ..cards.place import Placement, place
from ..cards.semantic_read import read_semantic_card
from ..sources.context import ModelContext
from .deterministic import ModelInput
from .primitives import _license_from_tags


def build_placement(ctx: ModelContext, captured_at: str) -> Placement:
    """The single pure reader and placement path shared with the frozen census."""
    inp = ctx.model_input
    reading = read_semantic_card(ctx.card_text, inp.model_id)
    evidence = collect_evidence(
        reading,
        config=inp.config,
        safetensors_info=inp.safetensors_info,
        base_model=ctx.base_model,
        pipeline_tag=inp.pipeline_tag,
        library_name=inp.library_name,
        license_id=inp.license_str or _license_from_tags(inp.tags),
        captured_at=captured_at,
        model_id=inp.model_id,
    )
    return place(reading, inp.model_id, SEED_GEOMETRY, SEED_THEORY, evidence=evidence)


def _utc_iso_z() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def _build_canonical_items(inp: ModelInput, captured_at: str) -> list[dict[str, Any]]:
    """Only the primary entity. Every position comes through placement."""
    items: list[dict[str, Any]] = []

    # Primary model entity
    display_name = inp.model_id.split("/")[-1]
    items.append(
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": inp.model_id},
            "row": {
                "author": inp.author,
                "source": inp.source,
                "display_name": display_name,
            },
            "host": "ingest_model",
            "captured_at": captured_at,
        }
    )

    return items


def _infer_hardware_requirement(param_b_str: str, quantization: str) -> str:
    """Estimate inference hardware requirement from param count and quantization."""
    param_val = float(param_b_str)
    if quantization and any(
        q in quantization.upper() for q in ("Q4", "Q5", "Q3", "Q2")
    ):
        return "consumer-GPU" if param_val <= 13 else "high-end-GPU"
    if param_val <= 3:
        return "consumer-GPU"
    if param_val <= 13:
        return "mid-range-GPU"
    if param_val <= 70:
        return "high-end-GPU"
    return "multi-GPU"

"""Encode: a model card's statements as the atlas's canonical items.

`predicate_destination(predicate)` is the pure routing decision: a predicate of the card vocabulary
names the destination it is encoded into, or "" when it has none. `_position_for` resolves a value of
a position bank to `(sign, depth, nodes)` through the reused deterministic tables and the card-confirmed
tables below, or to None when no table matches it. `encode` turns a card's `Statement`s into
reconciler-shaped item dicts for the canonical tables, plus `model_metadata` items for held content,
which the caller routes to `db.set_metadata`.

`encode` is the gate between a card and this model's canonical state. A position, cell or link is
written only for a statement scoped `this_model`, whose standing is admitted (RESOLVED, and KNOWN or
INTERPOLATED) and whose polarity is positive. Held content is gated by scope alone.

This module performs no I/O and no DB access: it returns items, and the caller writes them. It imports
the `ZERO_STATES` constant from `db`, the reused tables and parser from `extraction.deterministic`, and the
`FACET_BANK` lookup from `claims`.
"""

from __future__ import annotations

import json
from typing import Any

from ..cell import NEG, POS, ZERO
from ..db import ZERO_STATES
from ..extraction.deterministic import _MODEL_TYPE_MAP, _PARAM_RANGES, _parse_param_from_text
from ..standing import Status
from .claims import FACET_BANK
from .statement import Literal, Statement, admission_code, canonical


def predicate_destination(predicate: str) -> str:
    """The destination of a predicate, or "" when the predicate has no destination.

    An exact match on the predicate string; no case folding.
    """
    return {
        "parameter_size": "EFFICIENCY",
        "architecture": "ARCHITECTURE",
        "task": "CAPABILITY",
        "library": "COMPATIBILITY",
        "quant_format": "COMPATIBILITY",
        "base_model": "LINEAGE",
        "quantized_from": "LINEAGE",
        "merged_from": "LINEAGE",
        "license": "HELD",
        "benchmark": "HELD",
        "language": "DEFERRED",
        "training_data": "DEFERRED",
        "facet": "ANCHOR",
    }.get(predicate, "")


# Card-confirmed value -> (sign, depth, nodes) tables, for the banks whose values have no reused table.
_TASK_POSITION: dict[str, tuple[int, int, list[str]]] = {
    "text-generation": (0, 0, ["general-lm"]),
    "text2text-generation": (0, 0, ["general-lm"]),
    "fill-mask": (0, 0, ["general-lm"]),
    "text-classification": (1, 1, ["nlp-task"]),
    "token-classification": (1, 1, ["nlp-task"]),
    "question-answering": (1, 1, ["nlp-task"]),
    "translation": (1, 1, ["nlp-task"]),
    "summarization": (1, 1, ["nlp-task"]),
    "sentence-similarity": (1, 1, ["nlp-task"]),
    "feature-extraction": (1, 1, ["nlp-task"]),
    "automatic-speech-recognition": (1, 2, ["audio"]),
    "text-to-speech": (1, 2, ["audio"]),
    "audio-to-audio": (1, 2, ["audio"]),
    "text-to-image": (1, 2, ["vision"]),
    "image-to-text": (1, 2, ["vision"]),
    "image-text-to-text": (1, 2, ["vision"]),
    "image-to-image": (1, 2, ["vision"]),
    "image-classification": (1, 2, ["vision"]),
    "text-to-video": (1, 2, ["vision"]),
    "image-to-video": (1, 2, ["vision"]),
    "any-to-any": (1, 2, ["vision"]),
}

_LIBRARY_POSITION: dict[str, tuple[int, int, list[str]]] = {
    "transformers": (0, 0, ["standard"]),
    "diffusers": (1, 1, ["diffusion-runtime"]),
    "gguf": (1, 1, ["gguf"]),
    "llama.cpp": (1, 1, ["gguf"]),
    "mlx": (1, 1, ["mlx"]),
    "peft": (1, 1, ["adapter-runtime"]),
    "sentence-transformers": (1, 1, ["specialized-runtime"]),
    "vllm": (1, 1, ["specialized-runtime"]),
    "onnx": (1, 1, ["specialized-runtime"]),
    "onnxruntime": (1, 1, ["specialized-runtime"]),
    "transformers.js": (1, 1, ["specialized-runtime"]),
    "timm": (1, 1, ["specialized-runtime"]),
    "nemo": (1, 1, ["specialized-runtime"]),
}

_LINK_RELATION: dict[str, str] = {
    "base_model": "fine_tuned_from",
    "quantized_from": "quantized_from",
    "merged_from": "merged_from",
}

_POSITION_BANKS: tuple[str, ...] = ("EFFICIENCY", "ARCHITECTURE", "CAPABILITY", "COMPATIBILITY")


def _position_for(bank: str, value: str) -> tuple[int, int, list[str]] | None:
    """The (sign, depth, nodes) of a position bank's value, or None when no table matches it.

    EFFICIENCY reads the parameter count of the value and takes the first band that holds it.
    ARCHITECTURE matches the lowercased value against the model-type table; CAPABILITY and
    COMPATIBILITY match the value exactly against their tables.
    """
    if bank == "EFFICIENCY":
        billions = _parse_param_from_text(value)
        if billions is None:
            return None
        for min_b, max_b, sign, depth, anchor in _PARAM_RANGES:
            if min_b <= billions < max_b:
                return (sign, depth, [anchor])
        return None
    if bank == "ARCHITECTURE":
        return _MODEL_TYPE_MAP.get(value.lower())
    if bank == "CAPABILITY":
        return _TASK_POSITION.get(value)
    if bank == "COMPATIBILITY":
        return _LIBRARY_POSITION.get(value)
    return None


def _cell_mask(sign: int) -> int:
    """The four-state mask of a decided sign: +1 is POS, 0 is ZERO, -1 is NEG."""
    if sign == 1:
        return POS
    if sign == 0:
        return ZERO
    if sign == -1:
        return NEG
    raise ValueError(f"_cell_mask: no cell mask for sign {sign!r}")


def _cell_item(
    model_id: str, bank: str, st: Statement, sign: int, captured_at: str
) -> dict[str, Any]:
    """The model_position_cells upsert for a decided sign, warranted by the statement's standing.

    The layer is "known" for a KNOWN standing and "interpolated" otherwise (T-A2b). `encode` writes
    no PROPOSED statement, so the standing that reaches here is KNOWN or INTERPOLATED.
    """
    layer = "known" if st.standing.status is Status.KNOWN else "interpolated"
    return {
        "op": "upsert",
        "table": "model_position_cells",
        "key": {"model_id": model_id, "bank": bank, "layer": layer},
        "row": {
            "mask": format(_cell_mask(sign), "x"),
            "warrant": canonical(st.standing.warrant),
            "reader_version": f"{st.rule.id}:{st.rule.version}",
        },
        "host": "card_encode",
        "captured_at": captured_at,
    }


def _position_item(
    model_id: str,
    bank: str,
    st: Statement,
    sign: int,
    depth: int,
    nodes: list[str],
    captured_at: str,
) -> dict[str, Any]:
    """The model_positions upsert for a bank position, evidenced by the statement's predicate."""
    # `encode` passes only statements with a Literal body; this narrows the type for the predicate.
    assert isinstance(st.body, Literal)
    return {
        "op": "upsert",
        "table": "model_positions",
        "key": {"model_id": model_id, "bank": bank},
        "row": {
            "path_sign": sign,
            "path_depth": depth,
            "path_nodes": json.dumps(nodes),
            "zero_state": ZERO_STATES.get(bank, ""),
            "confidence": 1.0,
            "evidence": f"card:{st.body.predicate}",
            "status": st.standing.status.value,
            "resolution": st.standing.resolution.value,
            "reader_version": f"{st.rule.id}:{st.rule.version}",
        },
        "host": "card_encode",
        "captured_at": captured_at,
    }


def encode(
    model_id: str, statements: list[Statement], captured_at: str = ""
) -> list[dict[str, Any]]:
    """The canonical items of a card's statements, in statement order.

    An Opaque statement emits nothing. A HELD statement emits one model_metadata item when it is
    scoped this_model, whatever its standing. A position, cell or link is written only for a
    this_model statement whose standing is admitted (RESOLVED, KNOWN or INTERPOLATED) and whose
    polarity is positive: a statement scoped elsewhere, a PROPOSED or unresolved one, or a negative
    or unresolved literal, emits none of them. A facet statement (predicate `facet`) emits one
    label-keyed model_anchors item, in the bank that `FACET_BANK` gives its value, under the same
    scope and admission gates, weighted +1 when its polarity is positive and -1 when negative; an
    unresolved one emits nothing. A position-bank value that matches no table emits nothing, so it has
    no position (UNRESOLVED). A LINEAGE statement emits a stub model, a link and a LINEAGE position together.
    DEFERRED and undestined predicates emit nothing.
    """
    items: list[dict[str, Any]] = []
    for st in statements:
        body = st.body
        if not isinstance(body, Literal):
            continue
        dest = predicate_destination(body.predicate)
        if dest == "HELD":
            # Held content is the recorded channel: scope alone gates it, not admission.
            if st.scope == "this_model":
                items.append(
                    {
                        "op": "upsert",
                        "table": "model_metadata",
                        "key": {"model_id": model_id, "key": body.predicate},
                        "row": {"value": body.value, "value_type": "held_content"},
                        "host": "card_encode",
                        "captured_at": captured_at,
                    }
                )
            continue
        if dest not in _POSITION_BANKS and dest not in ("LINEAGE", "ANCHOR"):
            continue
        if st.scope != "this_model":
            continue
        if admission_code(st.standing, accepts_interpolated=True) != "accepted":
            continue
        if dest == "ANCHOR":
            # A facet's polarity is its weight: a negative literal is kept at -1, not skipped.
            if body.polarity == "unresolved":
                continue
            items.append(
                {
                    "op": "upsert",
                    "table": "model_anchors",
                    "key": {
                        "model_id": model_id,
                        "anchor_label": body.value,
                        "bank": FACET_BANK[body.value],
                    },
                    "row": {
                        "weight": 1.0 if body.polarity == "positive" else -1.0,
                        "status": st.standing.status.value,
                        "resolution": st.standing.resolution.value,
                        "warrant": canonical(st.standing.warrant),
                        "reader_version": f"{st.rule.id}:{st.rule.version}",
                    },
                    "host": "card_encode",
                    "captured_at": captured_at,
                }
            )
            continue
        # Negation is DEFERRED: a negative or unresolved literal writes no position, cell or link.
        if body.polarity != "positive":
            continue
        if dest in _POSITION_BANKS:
            resolved = _position_for(dest, body.value)
            if resolved is None:
                continue
            sign, depth, nodes = resolved
            items.append(_cell_item(model_id, dest, st, sign, captured_at))
            items.append(_position_item(model_id, dest, st, sign, depth, nodes, captured_at))
        elif dest == "LINEAGE":
            relation = _LINK_RELATION[body.predicate]
            items.append(
                {
                    "op": "upsert",
                    "table": "models",
                    "key": {"model_id": body.value},
                    "row": {
                        "source": "stub",
                        "author": "",
                        "display_name": body.value.split("/")[-1],
                    },
                    "host": "card_encode",
                    "captured_at": captured_at,
                }
            )
            items.append(
                {
                    "op": "upsert",
                    "table": "model_links",
                    "key": {
                        "source_id": model_id,
                        "target_id": body.value,
                        "relation": relation,
                    },
                    "row": {
                        "weight": 1.0,
                        "reader_version": f"{st.rule.id}:{st.rule.version}",
                        "status": st.standing.status.value,
                        "resolution": st.standing.resolution.value,
                        "warrant": canonical(st.standing.warrant),
                    },
                    "host": "card_encode",
                    "captured_at": captured_at,
                }
            )
            items.append(_cell_item(model_id, "LINEAGE", st, 1, captured_at))
            items.append(_position_item(model_id, "LINEAGE", st, 1, 1, ["derived"], captured_at))
    return items

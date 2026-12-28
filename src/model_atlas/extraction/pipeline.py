"""Helpers for the trusted ingest in ``model_atlas.ingest_model``.

The functions here build one model's reconciler-shaped canonical items, its certified anchor specs and its
hardware-requirement estimate. They write nothing. ``model_atlas.ingest_model`` assembles them into one record, and
``model_atlas.ingest_model.apply_record`` writes that record.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from ..standing import Status
from .deterministic import (
    DeterministicResult,
    ModelInput,
)
from .primitives import AnchorTag, BankPosition
from .patterns import PatternResult

if TYPE_CHECKING:
    from ..contract import Bank


def _utc_iso_z() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


# Banks the trusted path does not write from extraction. QUALITY is derive-only (R35). LINEAGE comes only from the
# card reader, so the pattern-tag lineage position is dropped (R34).
_TRUSTED_DROPPED_BANKS: frozenset[str] = frozenset({"QUALITY", "LINEAGE"})


def _position_reader_version(bank: str, pos: BankPosition) -> str | None:
    """The trust stamp of an extracted position (R34, R36).

    An ARCHITECTURE or EFFICIENCY position is deterministic, and it is trusted only when its basis is observed,
    which is status KNOWN. An INTERPOLATED one (a name parse or a pipeline_tag fallback) is inferred and stays
    unstamped. Every pattern position stays unstamped.
    """
    if bank in ("ARCHITECTURE", "EFFICIENCY") and pos.status is Status.KNOWN:
        return "deterministic:1"
    return None


def _build_canonical_items(
    inp: ModelInput,
    det: DeterministicResult,
    pat: PatternResult,
    captured_at: str,
    *,
    trusted: bool = False,
) -> list[dict[str, Any]]:
    """Build the list of reconciler-shaped items for one extraction.

    With ``trusted=False`` the items carry no reader_version, include every known position (QUALITY and LINEAGE
    included), and include the pattern-tag lineage links. With ``trusted=True`` (the trusted ingest) each position
    carries its trust stamp (see `_position_reader_version`), the QUALITY and LINEAGE positions are not written, and
    the pattern-tag lineage links are not written.
    """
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
            "host": "extract_and_store",
            "captured_at": captured_at,
        }
    )

    # 8 bank positions
    position_specs: list[tuple[str, BankPosition, list[str] | None]] = [
        ("ARCHITECTURE", det.architecture, det.architecture.nodes),
        ("EFFICIENCY", det.efficiency, None),
        ("QUALITY", det.quality, None),
        ("CAPABILITY", pat.capability, None),
        ("COMPATIBILITY", pat.compatibility, None),
        ("LINEAGE", pat.lineage, None),
        ("DOMAIN", pat.domain, None),
        ("TRAINING", pat.training, None),
    ]
    from ..db import ZERO_STATES

    for bank, pos, nodes in position_specs:
        if trusted and bank in _TRUSTED_DROPPED_BANKS:
            continue
        # An unknown position is left ABSENT. Writing the zero state instead
        # would claim "this model sits at the corpus mode", which is a very
        # different statement from "we could not tell". See BankPosition.known.
        if not pos.known:
            continue
        sign, depth = pos.sign, pos.depth
        row: dict[str, Any] = {
            "path_sign": sign,
            "path_depth": depth,
            "path_nodes": json.dumps(nodes) if nodes else None,
            "zero_state": ZERO_STATES.get(bank, ""),
            # The signal half — see docs/architecture-upgrade.md. Carrying
            # these to the row is what lets a later coherence layer ask "how
            # much do this bank's sources agree" without re-deriving where
            # every position came from.
            "confidence": pos.confidence,
            "evidence": pos.evidence,
            "status": pos.status.value,
            "resolution": pos.resolution.value,
        }
        if trusted:
            row["reader_version"] = _position_reader_version(bank, pos)
        items.append(
            {
                "op": "upsert",
                "table": "model_positions",
                "key": {"model_id": inp.model_id, "bank": bank},
                "row": row,
                "host": "extract_and_store",
                "captured_at": captured_at,
            }
        )

    # Lineage links: stub the target model if absent, then add the link
    for base_id, relation in ([] if trusted else pat.base_models):
        items.append(
            {
                "op": "upsert",
                "table": "models",
                "key": {"model_id": base_id},
                "row": {"source": "stub", "author": "", "display_name": base_id.split("/")[-1]},
                "host": "extract_and_store",
                "captured_at": captured_at,
            }
        )
        items.append(
            {
                "op": "upsert",
                "table": "model_links",
                "key": {
                    "source_id": inp.model_id,
                    "target_id": base_id,
                    "relation": relation,
                },
                "row": {"weight": 1.0},
                "host": "extract_and_store",
                "captured_at": captured_at,
            }
        )

    return items


def _anchor_reader_version(deterministic: bool, inferred: bool) -> str | None:
    """The trust stamp of an extracted anchor (R34, R36).

    A deterministic anchor from observed config or author-stated tags is trusted ("deterministic:1"). An inferred
    one is not. A pattern anchor (deterministic False) is never trusted.
    """
    return "deterministic:1" if deterministic and not inferred else None


def _certified_anchor_specs(
    inp: ModelInput,
    det_anchors: list[AnchorTag],
    pat_anchors: list[AnchorTag],
    *,
    live_vocab: dict[str, Bank],
    trusted: bool = False,
) -> list[dict[str, Any]]:
    """Route deterministic + pattern anchors through the certifier and return the anchors it writes, as specs.

    This decides and writes nothing: it takes no connection. ``live_vocab`` is the {label: bank} the live database
    holds for anchors already registered. The trusted build side passes ``{}``, which is the static vocabulary only.

    Each spec is {label, bank, source, reason, confidence, reader_version}, in verdict order. ``source`` and
    ``reason`` are the arguments ensure_anchor takes; ``confidence`` and ``reader_version`` are link_anchor's.

    Deterministic anchors carry structural evidence (CONFIG_JSON /
    SAFETENSORS_METADATA / MODEL_TYPE etc.) — the certifier will never
    reject those. Pattern anchors carry NAME_PATTERN evidence which the
    certifier can reject when a Tier-1 HF-fact rule fires (e.g. Falcon-family
    on a non-Falcon repo).

    AUTO_ADDED emissions from the certifier ARE written — these are anchors
    that structural HF facts require but neither extractor produced.
    """
    from ..certifier import certify, HFFacts
    from ..contract import (
        AnchorEmission,
        Bank,
        CertificationOutcome,
        EvidenceType,
        Provenance,
        VOCABULARY,
    )

    facts = HFFacts(
        model_id=inp.model_id,
        pipeline_tag=inp.pipeline_tag or "",
        library_name=inp.library_name or "",
        license=inp.license_str or "",
        tags=tuple(str(t) for t in (inp.tags or ())),
        safetensors_present=bool(inp.safetensors_info),
        model_type=str((inp.config or {}).get("model_type", "")),
        config=dict(inp.config or {}),
    )

    seen: set[str] = set()
    proposed: list[AnchorEmission] = []
    stamp_of: dict[str, str | None] = {}
    for anchor, ev_type, extractor, default_conf in (
        [(a, EvidenceType.CONFIG_JSON, "extract_deterministic", 1.0) for a in det_anchors]
        + [(a, EvidenceType.NAME_PATTERN, "extract_patterns", 0.8) for a in pat_anchors]
    ):
        if trusted and anchor.bank == "QUALITY":
            continue  # QUALITY is derive-only (R35): no QUALITY anchor is written at ingest
        if anchor.label in seen:
            continue
        seen.add(anchor.label)
        stamp_of[anchor.label] = _anchor_reader_version(
            ev_type is EvidenceType.CONFIG_JSON, anchor.inferred
        )
        static = VOCABULARY.get(anchor.label)
        bank_v = static[0] if static else live_vocab.get(anchor.label)
        if bank_v is None:
            # Anchor label not registered anywhere — ensure_anchor may create it
            # later, so just fall through with the extractor-declared bank.
            try:
                bank_v = Bank(anchor.bank)
            except ValueError:
                continue
        conf = anchor.confidence if anchor.confidence is not None else default_conf
        try:
            proposed.append(AnchorEmission(
                model_id=inp.model_id,
                label=anchor.label,
                bank=bank_v,
                confidence=conf,
                evidence=Provenance(ev_type, extractor, "extract_and_store"),
            ))
        except ValueError:
            continue

    result = certify(facts, proposed, live_vocab=live_vocab)

    # Every verdict except REJECTED is written. On the trusted path an AUTO_ADDED anchor is derived from trusted facts
    # ("certifier:1"); any other anchor takes the stamp of its origin.
    specs: list[dict[str, Any]] = []
    for v in result.verdicts:
        if v.outcome is CertificationOutcome.REJECTED:
            continue
        e = v.emission
        reader_version: str | None = None
        if trusted:
            if v.outcome is CertificationOutcome.AUTO_ADDED:
                reader_version = "certifier:1"
            else:
                reader_version = stamp_of.get(e.label)
        specs.append(
            {
                "label": e.label,
                "bank": e.bank.value,
                "source": e.evidence.extractor or "extract_and_store",
                "reason": f"{e.evidence.extractor} for {inp.model_id} ({v.outcome.value})",
                "confidence": e.confidence,
                "reader_version": reader_version,
            }
        )
    return specs


def _infer_hardware_requirement(param_b_str: str, quantization: str) -> str:
    """Estimate inference hardware requirement from param count and quantization."""
    param_val = float(param_b_str)
    if quantization and any(q in quantization.upper() for q in ("Q4", "Q5", "Q3", "Q2")):
        return "consumer-GPU" if param_val <= 13 else "high-end-GPU"
    if param_val <= 3:
        return "consumer-GPU"
    if param_val <= 13:
        return "mid-range-GPU"
    if param_val <= 70:
        return "high-end-GPU"
    return "multi-GPU"

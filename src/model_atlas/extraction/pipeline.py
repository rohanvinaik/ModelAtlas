"""Extraction pipeline orchestrator.

Takes raw HF API model data, runs it through all three extraction tiers,
and writes the results into the semantic network database.

Canonical writes (``models``, ``model_positions``, ``model_links``,
``anchors``) are dispatched through
:func:`model_atlas.reconciler.reconcile_items` so every change is
audit-logged with the extraction context as its reason. Observation
writes (``model_metadata``, ``model_anchors`` assignments) remain
direct — those tables are Mode 2 in the bi-modal split.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from .. import db
from ..admin import ensure_anchor
from ..reconciler import reconcile_items
from ..standing import Status
from .benchmarks import derive_benchmark_anchors, extract_benchmarks
from .deterministic import (
    DeterministicResult,
    ModelInput,
)
from .primitives import AnchorTag, BankPosition
from .deterministic import (
    extract as extract_deterministic,
)
from .patterns import PatternResult
from .patterns import extract as extract_patterns
from .vibes import extract_vibe_summary

if TYPE_CHECKING:
    from ..contract import Bank

logger = logging.getLogger(__name__)


def _utc_iso_z() -> str:
    return (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def extract_and_store(
    conn: sqlite3.Connection, inp: ModelInput, card_text: str = ""
) -> None:
    """Run full extraction pipeline and store results in the network.

    This is the main entry point for indexing a single model. It:

    1. Inserts/updates the model entity (canonical, audit-logged)
    2. Runs tier-1 deterministic extraction (API fields -> positions)
    3. Runs tier-2 pattern extraction (tags/names -> anchors/positions)
    4. Runs tier-3 vibe extraction (card text -> vibe_summary)
    5. Writes positions and lineage links via the reconciler (canonical)
    6. **Routes all anchor emissions through the certifier before writing**
       so structural HF-fact contradictions (Falcon-family on a non-Falcon,
       Rust-code on a non-generative model, etc.) never enter the DB
    """
    captured_at = _utc_iso_z()

    # Tier 1: Deterministic
    det = extract_deterministic(inp)

    # Tier 2: Patterns
    pat = extract_patterns(
        model_id=inp.model_id,
        author=inp.author,
        tags=inp.tags,
        library_name=inp.library_name,
        pipeline_tag=inp.pipeline_tag,
    )

    # Extract enrichment data from Tier 1+2 for vibe prompt
    param_count, family, capabilities, training_methods = _extract_enrichment_context(det, pat)
    param_b = det.metadata.get("parameter_count_b")

    # Tier 3: Vibes
    vibe = extract_vibe_summary(
        model_id=inp.model_id,
        card_text=card_text,
        pipeline_tag=inp.pipeline_tag,
        tags=inp.tags,
        author=inp.author,
        param_count=param_count,
        family=family,
        capabilities=capabilities,
        training_method=", ".join(training_methods) if training_methods else "unknown",
    )

    # --- Build canonical items for reconciler dispatch ---
    items = _build_canonical_items(inp, det, pat, captured_at)
    reconcile_items(items, conn, apply=True, source_label="extract_and_store")

    # --- Mode 2: observation writes (direct, not audit-logged) ---

    # Route both anchor tiers through the certifier before writing.
    # Deterministic anchors carry structural evidence types (CONFIG_JSON /
    # SAFETENSORS_METADATA) — the certifier never rejects those. Pattern
    # anchors carry NAME_PATTERN evidence — those can be rejected when
    # an HF fact says otherwise.
    _certified_link_anchors(conn, inp, det.anchors, pat.anchors)

    # Write metadata (deterministic + pattern)
    for key, (value, value_type) in det.metadata.items():
        db.set_metadata(conn, inp.model_id, key, value, value_type)
    for key, (value, value_type) in pat.metadata.items():
        db.set_metadata(conn, inp.model_id, key, value, value_type)

    # Store vibe summary
    if vibe:
        db.set_metadata(conn, inp.model_id, "vibe_summary", vibe, "str")

    # Extract and store benchmark scores from card text
    if card_text:
        benchmarks = extract_benchmarks(card_text)
        for key, (value, value_type) in benchmarks.items():
            db.set_metadata(conn, inp.model_id, key, value, value_type)

        # Derive QUALITY anchors from benchmark thresholds
        bench_anchors = derive_benchmark_anchors(benchmarks)
        _link_anchors(conn, inp.model_id, bench_anchors, source="benchmark",
                      default_confidence=0.75)

        # Card quality score
        from .patterns import _compute_card_quality

        card_quality = _compute_card_quality(card_text)
        if card_quality > 0:
            db.set_metadata(
                conn, inp.model_id, "card_quality", str(card_quality), "float"
            )

    # Inference hardware requirement estimate
    if param_b:
        quant = pat.metadata.get("quantization_level", ("", ""))[0]
        hw_req = _infer_hardware_requirement(param_b[0], quant)
        db.set_metadata(conn, inp.model_id, "inference_hardware_req", hw_req, "str")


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

    With ``trusted=False`` (the legacy path) the items carry no reader_version and include every position. With
    ``trusted=True`` (the trusted ingest) each position carries its trust stamp (see `_position_reader_version`),
    the QUALITY and LINEAGE positions are not written, and the pattern-tag lineage links are not written.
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


def _link_anchors(
    conn: sqlite3.Connection,
    model_id: str,
    anchors: list[AnchorTag],
    source: str,
    default_confidence: float,
) -> None:
    """Ensure anchor vocabulary exists (canonical, audit-logged) and link
    the model to each (observation, direct write).
    """
    seen: set[str] = set()
    for anchor in anchors:
        if anchor.label in seen:
            continue
        seen.add(anchor.label)
        anchor_id = ensure_anchor(
            conn,
            anchor.label,
            anchor.bank,
            source=source,
            reason=f"{source} extraction tier for {model_id}",
        )
        conf = (
            anchor.confidence if anchor.confidence is not None else default_confidence
        )
        db.link_anchor(conn, model_id, anchor_id, confidence=conf)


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
    holds for anchors already registered. The legacy writer reads it from its connection; the trusted build side
    passes ``{}``, which is the static vocabulary only.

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


def _certified_link_anchors(
    conn: sqlite3.Connection,
    inp: ModelInput,
    det_anchors: list[AnchorTag],
    pat_anchors: list[AnchorTag],
    *,
    trusted: bool = False,
) -> int:
    """Write the certifier's anchors for one model (Mode 2). Each spec from `_certified_anchor_specs` goes through
    `ensure_anchor` and `db.link_anchor`. Returns how many were written.

    The live vocabulary is read from ``conn`` before the decision, as the writer always did.
    """
    from ..contract import Bank

    live_vocab: dict[str, Bank] = {}
    for label, bank_str in conn.execute("SELECT label, bank FROM anchors"):
        try:
            live_vocab[label] = Bank(bank_str)
        except ValueError:
            continue
    specs = _certified_anchor_specs(
        inp, det_anchors, pat_anchors, live_vocab=live_vocab, trusted=trusted
    )
    for spec in specs:
        anchor_id = ensure_anchor(
            conn,
            spec["label"],
            spec["bank"],
            source=spec["source"],
            reason=spec["reason"],
        )
        db.link_anchor(
            conn,
            inp.model_id,
            anchor_id,
            confidence=spec["confidence"],
            reader_version=spec["reader_version"],
        )
    return len(specs)


def extract_batch(conn: sqlite3.Connection, models: list[dict]) -> int:
    """Extract and store a batch of models. Returns count of models processed."""
    count = 0
    for m in models:
        try:
            inp = ModelInput(
                model_id=m.get("model_id", ""),
                author=m.get("author", ""),
                pipeline_tag=m.get("pipeline_tag", ""),
                tags=m.get("tags", []),
                library_name=m.get("library_name", ""),
                likes=m.get("likes", 0),
                downloads=m.get("downloads", 0),
                created_at=m.get("created_at"),
                license_str=m.get("license", ""),
                safetensors_info=m.get("safetensors_info"),
                config=m.get("config"),
            )
            extract_and_store(conn, inp, card_text=m.get("card_text", ""))
            count += 1
        except Exception:
            logger.warning(
                "Failed to extract model: %s",
                m.get("model_id", "?"),
                exc_info=True,
            )
    if count > 1:
        infer_relationships(conn)
    return count


# --- Post-batch relationship inference ---


def _infer_sibling_links(conn: sqlite3.Connection) -> int:
    """Create variant_of links between models that share the same base model.

    Uses SQL GROUP BY on model_links target_id to find siblings.
    Caps at 20 siblings per group to avoid combinatorial explosion.
    """
    rows = conn.execute(
        """SELECT target_id, GROUP_CONCAT(source_id) AS sources
           FROM model_links
           WHERE relation IN ('fine_tuned_from', 'quantized_from', 'merged_from')
           GROUP BY target_id
           HAVING COUNT(source_id) > 1"""
    ).fetchall()

    count = 0
    for row in rows:
        siblings = row[1].split(",")[:20]  # cap
        for i, a in enumerate(siblings):
            for b in siblings[i + 1 :]:
                conn.execute(
                    """INSERT OR IGNORE INTO model_links (source_id, target_id, relation, weight)
                       VALUES (?, ?, 'variant_of', 0.6)""",
                    (a, b),
                )
                count += 1
    return count


def _infer_variant_links(conn: sqlite3.Connection) -> int:
    """Create variant_of links between models from the same author with shared name prefix.

    Groups by author, then checks for shared name prefix >= 3 chars.
    Caps at 50 models per author to avoid O(n^2) blowup.
    """
    rows = conn.execute(
        """SELECT author, GROUP_CONCAT(model_id) AS models
           FROM models
           WHERE author != ''
           GROUP BY author
           HAVING COUNT(model_id) > 1"""
    ).fetchall()

    count = 0
    for row in rows:
        model_ids = row[1].split(",")[:50]  # cap
        for i, a in enumerate(model_ids):
            name_a = a.split("/")[-1].lower()
            for b in model_ids[i + 1 :]:
                name_b = b.split("/")[-1].lower()
                # Find shared prefix length
                prefix_len = 0
                for ca, cb in zip(name_a, name_b):
                    if ca != cb:
                        break
                    prefix_len += 1
                if prefix_len >= 3:
                    conn.execute(
                        """INSERT OR IGNORE INTO model_links
                           (source_id, target_id, relation, weight)
                           VALUES (?, ?, 'variant_of', 0.5)""",
                        (a, b),
                    )
                    count += 1
    return count


def _infer_fingerprint_links(conn: sqlite3.Connection) -> int:
    """Create same_family links between models sharing a structural fingerprint.

    Uses SQL GROUP BY on model_metadata structural_fingerprint.
    """
    rows = conn.execute(
        """SELECT value, GROUP_CONCAT(model_id) AS models
           FROM model_metadata
           WHERE key = 'structural_fingerprint'
           GROUP BY value
           HAVING COUNT(model_id) > 1"""
    ).fetchall()

    count = 0
    for row in rows:
        model_ids = row[1].split(",")[:50]  # cap
        for i, a in enumerate(model_ids):
            for b in model_ids[i + 1 :]:
                conn.execute(
                    """INSERT OR IGNORE INTO model_links
                       (source_id, target_id, relation, weight)
                       VALUES (?, ?, 'same_family', 0.5)""",
                    (a, b),
                )
                count += 1
    return count


def infer_relationships(conn: sqlite3.Connection) -> int:
    """Run all post-batch relationship inference. Returns total links created."""
    total = 0
    total += _infer_sibling_links(conn)
    total += _infer_variant_links(conn)
    total += _infer_fingerprint_links(conn)
    if total:
        logger.info("Inferred %d relationship links", total)
    return total


def _extract_enrichment_context(
    det: DeterministicResult, pat: PatternResult
) -> tuple[str, str, list[str], list[str]]:
    """Extract enrichment data from Tier 1+2 results for vibe prompt.

    Returns (param_count, family, capabilities, training_methods).
    """
    param_b = det.metadata.get("parameter_count_b")
    param_count = param_b[0] + "B" if param_b else "unknown"
    family = "unknown"
    capabilities: list[str] = []
    training_methods: list[str] = []
    for anchor in pat.anchors:
        if anchor.bank == "LINEAGE" and anchor.label.endswith("-family"):
            family = anchor.label
        elif anchor.bank == "CAPABILITY":
            capabilities.append(anchor.label)
        elif anchor.bank == "TRAINING":
            training_methods.append(anchor.label)
    return param_count, family, capabilities, training_methods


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

"""The pure bridge between a semantic reading and object-bound placement.

Schema fields become ordinary warranted statements. No second path writes
positions. Object attachment uses their IDs exactly as it does for card records.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..contract import EvidenceType, Provenance
from ..extraction.primitives import (
    _ARCH_MAP,
    _MODEL_TYPE_MAP,
    _extract_from_config,
    _license_anchors,
    is_moe_config,
    name_active_billions,
    name_size_billions,
    parameter_totals,
    positive_count,
)
from ..kinds.profiles import kind_rules
from ..standing import Resolution, Standing, Status
from .measurements import measurements, normalize_measurement
from .object_theory import Quantity
from .objects import DISCLOSED
from .read import with_kind
from .reconcile import LINEAGE_KINDS
from .relations import Relation, Residual
from .semantic_read import CardReading
from .statement import Literal, Rule, Statement, admission_code


@dataclass(frozen=True)
class Evidence:
    reading: CardReading
    quantities: tuple[Quantity, ...]
    sources: Mapping[str, str]
    captured_at: str
    original: CardReading | None = None


def _structured(
    ref: str, predicate: str, value: str, kind: EvidenceType = EvidenceType.CONFIG_JSON
) -> Statement:
    witness = (Provenance(kind, ref, "structural_field"),)
    return Statement(
        id=f"field:{ref}:{predicate}",
        source_ref=ref,
        body=Literal(DISCLOSED, predicate, value, "positive", evidence=witness),
        rule=Rule("structural_field", "1"),
        span=None,
        standing=Standing(Status.KNOWN, Resolution.RESOLVED, witness),
        scope="this_model",
    )


NAME_BAND_RULE = "name_band"
NAME_BAND_PREFIX = "name_band:"
"""Statement ids that rest on a model NAME, a non-structural signal. They are INTERPOLATED: find-only, never evidence."""


def _name_band(ref: str, predicate: str, billions: float) -> Statement:
    witness = (Provenance(EvidenceType.NAME_PATTERN, ref, NAME_BAND_RULE),)
    return Statement(
        id=f"{NAME_BAND_PREFIX}{ref}:{predicate}",
        source_ref=ref,
        body=Literal(
            DISCLOSED, predicate, f"{billions:.10g}B", "positive", evidence=witness
        ),
        rule=Rule(NAME_BAND_RULE, "1"),
        span=None,
        standing=Standing(Status.INTERPOLATED, Resolution.RESOLVED, witness),
        scope="this_model",
    )


def _has_count(
    quantities: tuple[Quantity, ...],
    statements: Mapping[str, Statement],
    model_id: str,
    role: str,
) -> bool:
    """Whether a count of this model in `role` already stands on a structural or stated source.

    A count whose every cited statement is inadmissible does not stand; a count citing none of the reading's
    statements (caller-supplied) does.
    """
    for q in quantities:
        if (
            q.property != "parameter_count"
            or q.role != role
            or q.subject not in {DISCLOSED, model_id}
        ):
            continue
        cited = [statements[e] for e in q.evidence if e in statements]
        if not cited or any(
            admission_code(s.standing, accepts_interpolated=True) == "accepted"
            for s in cited
        ):
            return True
    return False


def name_band_statements(
    model_id: str,
    config: dict,
    quantities: tuple[Quantity, ...],
    statements: Mapping[str, Statement],
) -> tuple[Statement, ...]:
    """The INTERPOLATED size statements a model name supplies where no structural count stands.

    The total is read from the name only when no total count of the model stands, the config declares no mixture
    of experts (an MoE total comes from the config or safetensors, never from a name) and the file is not an adapter;
    the name parse itself abstains on a mixture-of-experts notation. A name-labelled active figure (`A22B`) is
    supplied when no active count stands.
    """
    if not model_id:
        return ()
    out: list[Statement] = []
    if (
        not is_moe_config(config)
        and not config.get("peft_type")
        and not _has_count(quantities, statements, model_id, "total")
    ):
        size = name_size_billions(model_id)
        if size is not None:
            out.append(_name_band("name/model_id", "parameter_count", size))
    if not _has_count(quantities, statements, model_id, "active"):
        active = name_active_billions(model_id)
        if active is not None:
            out.append(_name_band("name/model_id#active", "active_parameters", active))
    return tuple(out)


def _config_fields(config: dict) -> list[Statement]:
    cfg = _extract_from_config(config)
    fields: list[Statement] = []
    architectures = config.get("architectures")
    if (
        isinstance(architectures, list)
        and architectures
        and isinstance(architectures[0], str)
    ):
        arch = architectures[0]
        if arch in _ARCH_MAP:
            for i, node in enumerate(_ARCH_MAP[arch][2]):
                fields.append(
                    _structured(
                        f"config/architectures/0#{i}", "architecture_type", node
                    )
                )
        else:
            fields.append(
                _structured("config/architectures/0", "architecture_class", arch)
            )
    if cfg.model_type:
        shape = _MODEL_TYPE_MAP.get(cfg.model_type)
        if shape:
            for i, node in enumerate(shape[2]):
                fields.append(
                    _structured(
                        f"config/model_type#{i}",
                        "architecture_type",
                        node,
                        EvidenceType.MODEL_TYPE,
                    )
                )
        else:
            fields.append(
                _structured(
                    "config/model_type",
                    "architecture",
                    cfg.model_type,
                    EvidenceType.MODEL_TYPE,
                )
            )
    if isinstance(config.get("model_family"), str) and config["model_family"].strip():
        fields.append(
            _structured(
                "config/model_family", "model_family", config["model_family"].strip()
            )
        )
    if cfg.uses_gqa:
        fields.append(
            _structured(
                "config/num_attention_heads+num_key_value_heads",
                "grouped_attention",
                "true",
            )
        )
    if cfg.rope_scaling_type:
        fields.append(
            _structured("config/rope_scaling", "rope_scaling", cfg.rope_scaling_type)
        )
    for key in ("num_experts", "num_local_experts"):
        if positive_count(config.get(key)) and config[key] > 1:
            fields.append(_structured(f"config/{key}", "multiple_experts", "true"))
    if cfg.quantization_config:
        fields.append(
            _structured(
                "config/quantization_config/quant_method",
                "quant_method",
                cfg.quantization_config,
            )
        )
    quant = config.get("quantization_config")
    if isinstance(quant, dict) and positive_count(quant.get("bits")):
        fields.append(
            _structured(
                "config/quantization_config/bits",
                "precision_bits",
                str(int(quant["bits"])),
            )
        )
    for key in (
        "max_position_embeddings",
        "max_seq_len",
        "n_positions",
        "max_sequence_length",
    ):
        if positive_count(config.get(key)):
            fields.append(
                _structured(f"config/{key}", "context_length", str(int(config[key])))
            )
    if positive_count(config.get("sliding_window")):
        fields.append(
            _structured(
                "config/sliding_window", "sliding_window", str(config["sliding_window"])
            )
        )
    for key, predicate in (
        ("num_parameters", "parameter_count"),
        ("total_parameters", "total_parameters"),
        ("num_active_parameters", "active_parameters"),
        ("active_parameters", "active_parameters"),
        ("trainable_parameters", "trainable_parameters"),
        ("num_trainable_parameters", "trainable_parameters"),
    ):
        if positive_count(config.get(key)):
            fields.append(
                _structured(f"config/{key}", predicate, str(int(config[key])))
            )
    for key in (
        "peft_type",
        "training_stage",
        "training_method",
        "programming_languages",
        "domains",
    ):
        values = config.get(key)
        for i, value in enumerate(values if isinstance(values, list) else [values]):
            if isinstance(value, str) and value.strip():
                fields.append(_structured(f"config/{key}/{i}", key, value.strip()))
    return fields


def _normalize(st: Statement) -> Statement:
    """Decode typed fields only. Free-form property operands never enter the config decoder."""
    body = st.body
    if not isinstance(body, Literal):
        return st
    if body.subject == "this_model":
        body = replace(body, subject=DISCLOSED)
    if body.predicate == "architecture" and st.rule.id in {
        "frontmatter",
        "structural_field",
    }:
        shape = _MODEL_TYPE_MAP.get(body.value)
        if shape:
            body = replace(body, predicate="architecture_type", value=shape[2][0])
    if body.predicate == "architecture_type" and body.value in {
        "mixture-of-experts",
        "ssm",
    }:
        body = replace(body, predicate="architecture_variant")
    if st.rule.id == "structural_field" and body.predicate == "rope_scaling":
        body = replace(body, value=f"rope-{body.value}")
    if st.rule.id == "structural_field" and body.predicate in {
        "training_stage",
        "training_method",
    }:
        body = replace(body, value=body.value.casefold())
    if body.predicate == "base_model" and st.rule.id == "frontmatter":
        body = replace(body, predicate="derived_from")
    return replace(st, body=body)


def collect_evidence(
    reading: CardReading,
    *,
    config: dict | None = None,
    safetensors_info: dict | None = None,
    base_model: str | list[str] | None = None,
    pipeline_tag: str = "",
    library_name: str = "",
    license_id: str = "",
    captured_at: str = "",
    quantities: tuple[Quantity, ...] = (),
    model_id: str = "",
) -> Evidence:
    """The caller owns the clock. Spans refer to the reader's BOM-stripped input.

    `model_id` enables the name-band fallback: where no structural count of the model stands, a size in the name
    becomes an INTERPOLATED statement (`name_band_statements`).
    """
    config = config if isinstance(config, dict) else {}
    fields = _config_fields(config)
    # The derivation reader retains the relation kind. Avoid double-counting
    # its parallel raw front-matter view, especially after a reader conflict.
    parsed = {
        s.body.value
        for s in reading.statements
        if isinstance(s.body, Literal)
        and s.body.predicate in LINEAGE_KINDS
        and s.rule.id != "frontmatter"
        and s.body.subject == DISCLOSED
    }
    originals = tuple(
        s
        for s in reading.statements
        if not (
            s.rule.id == "frontmatter"
            and isinstance(s.body, Literal)
            and s.body.predicate in LINEAGE_KINDS | {"base_model"}
            and s.body.value.strip() in parsed
        )
    )
    if not parsed and not any(
        isinstance(s.body, Literal)
        and s.body.subject in {DISCLOSED, "this_model"}
        and s.body.predicate in LINEAGE_KINDS | {"base_model"}
        for s in originals
    ):
        for i, parent in enumerate(
            base_model if isinstance(base_model, list) else [base_model]
        ):
            if isinstance(parent, str) and parent.strip():
                fields.append(
                    _structured(
                        f"hub/base_model/{i}",
                        "derived_from",
                        parent.strip(),
                        EvidenceType.BASE_MODEL,
                    )
                )
    if isinstance(safetensors_info, dict) and safetensors_info:
        info = safetensors_info
        totals = parameter_totals(info)
        # An adapter file enumerates its own trained weights, not the base model.
        predicate = (
            "trainable_parameters" if config.get("peft_type") else "parameter_count"
        )
        for key, total in totals.items():
            fields.append(
                _structured(
                    f"safetensors/{key}",
                    predicate,
                    str(int(total)),
                    EvidenceType.SAFETENSORS_METADATA,
                )
            )
        if totals:
            fields.append(
                _structured(
                    "safetensors",
                    "tensor_format",
                    "safetensors",
                    EvidenceType.SAFETENSORS_METADATA,
                )
            )
    for name, predicate, value, kind in (
        ("pipeline_tag", "task", pipeline_tag, EvidenceType.PIPELINE_TAG),
        ("library_name", "library", library_name, EvidenceType.LIBRARY_NAME),
        ("license", "license", license_id, EvidenceType.LICENSE),
    ):
        if isinstance(value, str) and value.strip():
            fields.append(_structured(f"hub/{name}", predicate, value.strip(), kind))
    for category in _license_anchors(license_id):
        fields.append(
            _structured(
                "hub/license", "license_category", category.label, EvidenceType.LICENSE
            )
        )
    statements = (*originals, *fields)
    sources: dict[str, str] = {}
    every: tuple[Statement | Relation | Residual, ...] = (
        *statements, *reading.relations, *reading.residuals,
    )
    for record in every:
        if record.span is not None and reading.source_text:
            sources[record.id] = reading.source_text[slice(*record.span)]
        elif isinstance(record, Statement) and isinstance(record.body, Literal):
            sources[record.id] = record.body.value
        else:
            sources[record.id] = getattr(record, "source", "")
    for st in fields:
        ref = st.source_ref
        if ref == "hub/license":
            sources[st.id] = license_id
        elif ref.startswith("config/"):
            keys = ref.split("/")[1].split("#")[0].split("+")
            original = {key: config[key] for key in keys if key in config}
            if original:
                sources[st.id] = json.dumps(
                    original, sort_keys=True, ensure_ascii=False
                )
        elif ref.startswith("safetensors/") and safetensors_info:
            sources[st.id] = json.dumps(
                safetensors_info[ref.split("/")[1]], sort_keys=True
            )
    augmented = replace(reading, statements=tuple(_normalize(s) for s in statements))
    augmented = with_kind(augmented, *kind_rules(config))
    for gap in augmented.residuals:
        if gap.family == "kind":
            sources[gap.id] = gap.source
    for stmt in augmented.statements:
        if stmt.rule.id == "kind_presumed" and isinstance(stmt.body, Literal):
            sources[stmt.id] = stmt.body.value
    extra = tuple(normalize_measurement(q) for q in quantities)
    measured = (*measurements(augmented), *extra)
    named = name_band_statements(
        model_id, config, measured, {s.id: s for s in augmented.statements}
    )
    if named:
        augmented = replace(augmented, statements=(*augmented.statements, *named))
        for st in named:
            sources[st.id] = model_id
        measured = (*measurements(augmented), *extra)
    return Evidence(augmented, measured, sources, captured_at, reading)

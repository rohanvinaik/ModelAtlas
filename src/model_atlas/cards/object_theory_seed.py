"""Thin structural concepts for the seven card-readable banks. See design §11."""

from __future__ import annotations

from ..contract import Bank
from .geometry import DEPTH_BOUND, EXACT, NODE_MEMBERSHIP
from .object_theory import (
    ConceptDef,
    FactRule,
    FunctionCondition,
    ObjectTheory,
    QuantityCondition,
    RestrictionRule,
    StatementCondition,
)

OBJECT_THEORY_VERSION = "seed:2"


def _identity(
    predicate: str,
    bank: Bank,
    axis: str,
    *,
    exact: bool = False,
    named: bool = False,
) -> ConceptDef:
    """The operand of this schema field is itself the identity of the node."""
    return ConceptDef(
        id=f"{axis}.{predicate}",
        constitutive=(StatementCondition(predicate),),
        restrictions=(
            RestrictionRule(
                bank,
                EXACT if exact else NODE_MEMBERSHIP,
                axis,
                value_from=predicate,
                named_only=named,
            ),
        ),
    )


def _membership(
    predicate: str,
    bank: Bank,
    axis: str,
    member: str,
    *,
    partial: bool = False,
) -> ConceptDef:
    return ConceptDef(
        id=f"{axis}.{predicate}",
        constitutive=(StatementCondition(predicate),),
        restrictions=(RestrictionRule(bank, NODE_MEMBERSHIP, axis, values=(member,)),),
        retain_operand=partial,
    )


PARAMETER_SCALE = ConceptDef(
    id="parameter-scale",
    constitutive=(
        QuantityCondition("parameter_count", unit="B", role="total", positive=True),
    ),
    facts=(FactRule("parameter_count", "parameter_count", unit="B"),),
    restrictions=(
        RestrictionRule(Bank.EFFICIENCY, EXACT, "size", point_from="parameter_count"),
    ),
)
QUANTIZED = ConceptDef(
    id="quantized",
    constitutive=(StatementCondition("quantized_from"),),
    restrictions=(
        RestrictionRule(
            Bank.EFFICIENCY, NODE_MEMBERSHIP, "quantization", values=("quantized",)
        ),
    ),
)
_EFFICIENCY = (
    PARAMETER_SCALE,
    QUANTIZED,
    _membership(
        "quant_method", Bank.EFFICIENCY, "quantization", "quantized", partial=True
    ),
    ConceptDef(
        "context-window",
        (QuantityCondition("context_length", unit="tokens", positive=True),),
        facts=(FactRule("context_length", "context_length", "tokens"),),
        restrictions=(
            RestrictionRule(
                Bank.EFFICIENCY, EXACT, "context", point_from="context_length"
            ),
        ),
    ),
    # No payload estimate from a quantizer setting. Effective precision and
    # the storage of auxiliary tensors remain unresolved.
    ConceptDef(
        "declared-bit-width",
        (QuantityCondition("precision_bits", unit="bits", positive=True),),
        facts=(FactRule("precision_bits", "precision_bits", "bits"),),
    ),
)

_ARCHITECTURE = (
    _identity("architecture_type", Bank.ARCHITECTURE, "backbone", exact=True),
    _identity("architecture_variant", Bank.ARCHITECTURE, "variants", named=True),
    _membership(
        "grouped_attention", Bank.ARCHITECTURE, "variants", "grouped-query-attention"
    ),
    _membership(
        "multiple_experts", Bank.ARCHITECTURE, "expert_structure", "mixture-of-experts"
    ),
    _identity("rope_scaling", Bank.ARCHITECTURE, "position_encoding", named=True),
)

_CAPABILITY = (
    _identity("task", Bank.CAPABILITY, "tasks", named=True),
    ConceptDef(
        "declared-support",
        (StatementCondition("supports"), FunctionCondition(frozenset({"CAPABILITY"}))),
        restrictions=(
            RestrictionRule(
                Bank.CAPABILITY,
                NODE_MEMBERSHIP,
                "support",
                values=("declared-support",),
            ),
        ),
        retain_operand=True,
    ),
)

_COMPATIBILITY = (
    _identity("library", Bank.COMPATIBILITY, "runtimes", named=True),
    _identity("tensor_format", Bank.COMPATIBILITY, "supplied_formats", named=True),
    _identity("quant_format", Bank.COMPATIBILITY, "declared_formats", named=True),
    _identity("license", Bank.COMPATIBILITY, "licenses"),
    _identity("license_category", Bank.COMPATIBILITY, "license_categories", named=True),
)

_DOMAIN = (
    _identity("language", Bank.DOMAIN, "languages"),
    _identity("programming_languages", Bank.DOMAIN, "code_languages"),
    _identity("domains", Bank.DOMAIN, "subjects"),
    # Dataset identifiers establish training provenance, never a subject inferred from their names.
    _identity("training_data", Bank.DOMAIN, "training_sources"),
)

_TRAINING = (
    _identity("training_stage", Bank.TRAINING, "stage", exact=True),
    _identity("training_method", Bank.TRAINING, "methods"),
    _identity("peft_type", Bank.TRAINING, "methods"),
    _membership("finetuned_from", Bank.TRAINING, "methods", "fine-tune"),
    _membership("training_data", Bank.TRAINING, "data", "dataset-disclosed"),
    _membership("trained_on", Bank.TRAINING, "data", "dataset-disclosed", partial=True),
    _membership(
        "trained_by", Bank.TRAINING, "methods", "procedure-disclosed", partial=True
    ),
)


def _lineage(kind: str) -> ConceptDef:
    return ConceptDef(
        id=f"descent.{kind}",
        constitutive=(StatementCondition(kind),),
        restrictions=(
            RestrictionRule(
                Bank.LINEAGE, NODE_MEMBERSHIP, "descent", relation=kind, value_from=kind
            ),
            RestrictionRule(Bank.LINEAGE, DEPTH_BOUND, "descent", lo=1),
        ),
    )


_LINEAGE = (
    *(
        _lineage(kind)
        for kind in ("derived_from", "finetuned_from", "quantized_from", "merged_from")
    ),
    _identity("model_family", Bank.LINEAGE, "family"),
)

SEED_THEORY = ObjectTheory(
    concepts=(
        *_EFFICIENCY,
        *_ARCHITECTURE,
        *_CAPABILITY,
        *_COMPATIBILITY,
        *_DOMAIN,
        *_TRAINING,
        *_LINEAGE,
    ),
    object_theory_version=OBJECT_THEORY_VERSION,
)

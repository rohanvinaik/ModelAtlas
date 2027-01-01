"""Kind presumptions and conflict reporting over the semantic reader (R42)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from ..contract import EvidenceType, Provenance
from ..kinds.rules import Censor, Presumption, apply_kind
from ..standing import Standing, Status
from .objects import DISCLOSED
from .relations import Residual as ReaderResidual
from .semantic_read import CardReading as SemanticReading
from .semantic_read import read_semantic_card
from .statement import Literal, Rule, Statement


def with_kind(
    reading: SemanticReading,
    presumptions: tuple[Presumption, ...],
    censors: tuple[Censor, ...],
) -> SemanticReading:
    """A stated predicate defeats its prior. Keep each stated fact even when the kind disagrees."""
    if not presumptions and not censors:
        return reading
    stated: dict[str, set[str]] = defaultdict(set)
    for s in reading.statements:
        body = s.body
        if (
            s.scope == "this_model"
            and isinstance(body, Literal)
            and body.subject == DISCLOSED
            and body.polarity == "positive"
            and body.modality == "asserted"
            and s.standing.status == Status.KNOWN
        ):
            stated[body.predicate].add(body.value)
    priors = [p for p in presumptions if p.predicate not in stated]
    result = apply_kind({}, priors, censors)
    statements = list(reading.statements)
    for predicate, fact in result.facts.items():
        ref = f"#kind/{predicate}"
        warrant = (
            Provenance(EvidenceType.CONFIG_JSON, "architectures/0", fact.provenance),
        )
        statements.append(
            Statement(
                id=f"presumed:{predicate}",
                source_ref=ref,
                body=Literal(
                    DISCLOSED, predicate, fact.value, "positive", evidence=warrant
                ),
                rule=Rule("kind_presumed", "1"),
                span=None,
                standing=Standing(fact.status, fact.resolution, warrant),
                scope="this_model",
            )
        )
    conflicts = {(c.predicate, c.value, c.censor_provenance) for c in result.conflicts}
    conflicts.update(
        (c.predicate, c.forbidden, c.provenance)
        for c in censors
        if c.forbidden in stated.get(c.predicate, set())
    )
    gaps = list(reading.residuals)
    for index, (predicate, value, provenance) in enumerate(sorted(conflicts)):
        gaps.append(
            ReaderResidual(
                id=f"res:kind:{index}",
                source_ref=f"#kind/{predicate}",
                family="kind",
                reason="CONFLICTING_DISCLOSURE",
                span=(0, 0),
                source=value,
                candidates=(predicate, value, provenance),
                evidence=(
                    Provenance(EvidenceType.CONFIG_JSON, "architectures/0", provenance),
                ),
            )
        )
    return replace(reading, statements=tuple(statements), residuals=tuple(gaps))


@dataclass(frozen=True)
class Residual:
    reason: str
    span: tuple[int, int] | None
    detail: str


@dataclass(frozen=True)
class CardReading:
    statements: tuple[Statement, ...]
    residuals: tuple[Residual, ...]
    reader_version: str


def read_card(
    card_text: str,
    *,
    presumptions: tuple[Presumption, ...] = (),
    censors: tuple[Censor, ...] = (),
) -> CardReading:
    """Compatibility view for statement-only callers. Ingest consumes the full semantic graph."""
    reading = with_kind(read_semantic_card(card_text), presumptions, censors)
    gaps = []
    for gap in reading.residuals:
        if gap.family == "kind":
            pred, value, provenance = gap.candidates
            gaps.append(
                Residual("conflict", None, f"{pred}={value} (censor: {provenance})")
            )
        else:
            gaps.append(Residual(gap.reason, gap.span, gap.source))
    return CardReading(reading.statements, tuple(gaps), reading.reader_version)

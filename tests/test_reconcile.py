"""Tests for the occurrence-level and cross-occurrence reconcilers of model_atlas.cards.reconcile (F5).

Hand-written from the spec and topology section 9: two readers' coincident readings of one occurrence merge; competing
associations are all kept, withheld and named, unless an explicit context settles them; a front-matter value and a
body statement that disagree are BOTH kept, the conflict is exposed as a named residual and the disputed position is
withheld; a front-matter value is not trusted over the body; overlap and different conditions are no conflict.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from model_atlas.contract import EvidenceType, Provenance
from model_atlas.standing import Resolution, Standing, Status
from model_atlas.cards.capability import read_capability
from model_atlas.cards.derivation import read_derivation
from model_atlas.cards.governed import read_compositional
from model_atlas.cards.operating import read_operating
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.reconcile import (
    FAMILY,
    LINEAGE_KINDS,
    reconcile_occurrences,
    reconcile_reads,
)
from model_atlas.cards.relations import (
    ARTIFACT_KINDS,
    RESIDUAL_REASONS,
    Operand,
    Relation,
    Residual,
    canonical,
    from_canonical,
    relation_status,
)
from model_atlas.cards.statement import Literal, Opaque, Rule, Statement, admission_code
from model_atlas.cards.statement import canonical as statement_canonical
from model_atlas.cards.statement import from_canonical as statement_from_canonical
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import Context, ContextReading, read_contexts

Read = dict[str, list[Any]]
FIXTURES = Path(__file__).parent / "fixtures" / "cards"


def _read(statements: list[Statement] | None = None, relations: list[Relation] | None = None,
          residuals: list[Residual] | None = None) -> Read:
    return {"statements": statements or [], "relations": relations or [], "residuals": residuals or []}


def _merged_reads(*reads: Read) -> Read:
    total: Read = _read()
    for item in reads:
        for key in total:
            total[key].extend(item[key])
    return total


class Card:
    """One card read to its structure, contexts and roster."""

    def __init__(self, text: str, model_id: str = "me/M") -> None:
        self.structure: CardStructure = read_structure(text)
        self.readings: ContextReading = read_contexts(self.structure, model_id)
        self.roster: Roster = read_participants(self.structure, self.readings, model_id)
        self.observations = self.structure.observations

    def reads_of(self, context: Context) -> list[tuple[str, Read]]:
        roster, obs = self.roster, self.observations
        return [
            ("derivation", read_derivation(context, roster=roster, observations=obs)),
            ("capability", read_capability(context, roster=roster, observations=obs)),
            ("operating", read_operating(context, roster=roster, observations=obs)),
            ("governed", read_compositional(context, roster=roster, observations=obs, readings=self.readings)),
        ]

    def whole(self) -> Read:
        """Every context reconciled in turn, the results gathered by id (the reader's later job, done here)."""
        gathered: dict[str, dict[str, Any]] = {"statements": {}, "relations": {}, "residuals": {}}
        for context in self.readings.contexts:
            one = reconcile_reads(
                context, self.reads_of(context), roster=self.roster, observations=self.observations
            )
            for key in gathered:
                for item in one[key]:
                    gathered[key].setdefault(item.id, item)
        return {key: list(value.values()) for key, value in gathered.items()}

    def cross(self) -> Read:
        return reconcile_occurrences(self.whole(), roster=self.roster, observations=self.observations)


def _literal(statement: Statement) -> Literal:
    assert isinstance(statement.body, Literal)
    return statement.body


def _provenance(span: tuple[int, int]) -> tuple[Provenance, ...]:
    return (Provenance(EvidenceType.MODEL_CARD, f"0:{span[0]}-{span[1]}", "test"),)


def _statement(
    ident: str = "s1",
    *,
    span: tuple[int, int] | None = (10, 20),
    subject: str = "artifact:0",
    predicate: str = "supports",
    value: str = "vision",
    polarity: str = "positive",
    modality: str = "asserted",
    attribution: str = "source",
    condition: str = "",
    scope: str = "this_model",
    status: Status = Status.KNOWN,
    resolution: Resolution = Resolution.RESOLVED,
    rule: str = "test.rule",
    premises: tuple[str, ...] = (),
    source_ref: str = "section:1",
) -> Statement:
    evidence = _provenance(span or (0, 0))
    return Statement(
        id=ident,
        source_ref=source_ref,
        body=Literal(
            subject=subject,
            predicate=predicate,
            value=value,
            polarity=polarity,
            evidence=evidence,
            modality=modality,
            attribution=attribution,
            condition=condition,
        ),
        rule=Rule(rule, "1", premises=premises),
        span=span,
        standing=Standing(status, resolution, warrant=evidence),
        scope=scope,
    )


def _relation(ident: str, statement_id: str, kind: str = "supports", extra: tuple[Operand, ...] = ()) -> Relation:
    operands = (Operand("STATEMENT", ref=statement_id, role="proposition"), *extra)
    return Relation(ident, "section:1", kind, operands, relation_status(operands))


# A context is a real one from a tiny card; its standing and functions are overridden per test.
_BASE = Card("# M\n\nThis model supports vision.\n")


def _context(*, standing: str = "EXPLICIT", functions: tuple[str, ...] = ("CAPABILITY",)) -> Context:
    base = _BASE.readings.contexts[0]
    return replace(base, standing=standing, functions=functions)


def _reconcile(reads: list[tuple[str, Read]], context: Context | None = None, **kwargs: Any) -> Read:
    return reconcile_reads(
        context or _context(), reads, roster=_BASE.roster, observations=_BASE.observations, **kwargs
    )


# ---------------------------------------------------------------------------------------------------
# Occurrence level: convergent merge
# ---------------------------------------------------------------------------------------------------


def test_the_module_declares_its_family_and_its_lineage_kinds() -> None:
    assert FAMILY == "reconcile"
    assert LINEAGE_KINDS == {"derived_from", "finetuned_from", "merged_from", "quantized_from"}
    assert LINEAGE_KINDS <= ARTIFACT_KINDS


def test_two_readings_of_one_occurrence_with_one_association_merge_into_one_statement() -> None:
    a = _statement("cap:1", rule="cap.rule", premises=("p1",))
    b = _statement("gov:1", rule="gov.rule", premises=("p2",), status=Status.INTERPOLATED)
    b = replace(b, body=replace(_literal(b), evidence=_provenance((10, 12))))
    out = _reconcile([("capability", _read([a])), ("governed", _read([b]))], _context(standing="SUPPORTED"))
    (merged,) = out["statements"]
    assert merged.id == "cap:1" and merged.standing.status is Status.KNOWN
    assert set(merged.rule.premises) == {"p1", "p2"}
    notes = [p for p in _literal(merged).evidence if p.extractor.startswith("reconcile.")]
    assert [p.extractor for p in notes] == ["reconcile.convergent-unit-reading:capability+governed"]
    assert set(_provenance((10, 20))) <= set(_literal(merged).evidence)
    assert set(_provenance((10, 12))) <= set(_literal(merged).evidence)
    assert out["residuals"] == []


def test_a_merged_duplicate_is_remapped_in_relations_and_in_premises() -> None:
    a = _statement("cap:1")
    b = _statement("gov:1")
    c = _statement("other", span=(30, 40), premises=("gov:1",))
    rel = _relation("rel:b", "gov:1")
    nested = Relation(
        "rel:n", "section:1", "CONDITION", (Operand("RELATION", ref="rel:b"),), "READ", rule=Rule("r", "1", premises=("gov:1",))
    )
    out = _reconcile([("capability", _read([a])), ("governed", _read([b, c], [rel, nested]))])
    assert [s.id for s in out["statements"]] == ["cap:1", "other"]
    assert "cap:1" in out["statements"][1].rule.premises and "gov:1" not in out["statements"][1].rule.premises
    by_id = {r.id: r for r in out["relations"]}
    assert by_id["rel:b"].operands[0].ref == "cap:1"
    assert by_id["rel:n"].rule.premises == ("cap:1",)


def test_the_same_reading_twice_is_one_statement_with_no_convergence_note() -> None:
    a = _statement("cap:1")
    out = _reconcile([("capability", _read([a])), ("capability", _read([a]))], _context(standing="SUPPORTED"))
    (merged,) = out["statements"]
    assert merged == a


def test_distinct_literals_stay_distinct() -> None:
    a = _statement("s1", value="vision")
    b = _statement("s2", value="audio")
    c = _statement("s3", predicate="requires", value="vision")
    d = _statement("s4", span=(30, 40), value="vision")
    out = _reconcile([("x", _read([a, b, c, d]))])
    assert [s.id for s in out["statements"]] == ["s1", "s2", "s3", "s4"]
    assert out["residuals"] == []


def test_the_strongest_standing_of_agreeing_readings_is_kept() -> None:
    weak = _statement("s1", status=Status.INTERPOLATED)
    strong = _statement("s2", status=Status.KNOWN)
    (merged,) = _reconcile([("a", _read([weak])), ("b", _read([strong]))])["statements"]
    assert merged.standing.status is Status.KNOWN and merged.id == "s1"


def test_an_opaque_statement_passes_through_and_residuals_are_deduplicated() -> None:
    opaque = Statement("o1", "section:1", Opaque("ref"), Rule("r", "1"), (1, 2), Standing(Status.PROPOSED, Resolution.UNRESOLVED), "general")
    held = Residual("res:1", "section:1", "x", "UNREAD_LITERAL", (1, 2), "text")
    out = _reconcile([("a", _read([opaque], residuals=[held])), ("b", _read([opaque], residuals=[held]))])
    assert out["statements"] == [opaque] and out["residuals"] == [held]


# ---------------------------------------------------------------------------------------------------
# Occurrence level: competing scope
# ---------------------------------------------------------------------------------------------------


def _competing() -> tuple[Statement, Statement]:
    return (
        _statement("this:1", subject="artifact:0", scope="this_model"),
        _statement("base:1", subject="artifact:1", scope="base"),
    )


def test_competing_associations_without_an_explicit_context_are_kept_withheld_and_named() -> None:
    mine, theirs = _competing()
    out = _reconcile(
        [("capability", _read([mine])), ("governed", _read([theirs]))],
        _context(standing="SUPPORTED"),
    )
    assert [s.id for s in out["statements"]] == ["this:1", "base:1"]
    for item in out["statements"]:
        assert item.standing.status is Status.PROPOSED and item.standing.resolution is Resolution.CONFLICTING
        assert admission_code(item.standing) == "proposed_refused"
    # The complete readings survive: their subjects and evidence are untouched.
    assert [_literal(s).subject for s in out["statements"]] == ["artifact:0", "artifact:1"]
    (residual,) = out["residuals"]
    assert residual.reason == "COMPETING_SCOPE" and residual.family == FAMILY
    assert set(residual.candidates) == {"this:1", "base:1"} and residual.span == (10, 20)
    assert set(_provenance((10, 20))) <= set(residual.evidence)
    assert residual.reason in RESIDUAL_REASONS


def test_a_competing_literal_keeps_its_relations() -> None:
    mine, theirs = _competing()
    out = _reconcile(
        [("a", _read([mine], [_relation("rel:1", "this:1")])), ("b", _read([theirs], [_relation("rel:2", "base:1")]))],
        _context(functions=("CAPABILITY", "USAGE")),
    )
    assert {r.id for r in out["relations"]} == {"rel:1", "rel:2"}


def test_a_context_with_several_functions_settles_nothing() -> None:
    mine, theirs = _competing()
    out = _reconcile([("a", _read([mine])), ("b", _read([theirs]))], _context(functions=("CAPABILITY", "USAGE")))
    assert [r.reason for r in out["residuals"]] == ["COMPETING_SCOPE"]


def test_disagreeing_polarity_or_condition_over_one_literal_competes() -> None:
    pos = _statement("s:pos")
    neg = _statement("s:neg", polarity="negative")
    cond = _statement("s:cond", condition="only with the projector")
    out = _reconcile([("a", _read([pos])), ("b", _read([neg])), ("c", _read([cond]))], _context(standing="SUPPORTED"))
    (residual,) = out["residuals"]
    assert set(residual.candidates) == {"s:pos", "s:neg", "s:cond"}
    assert all(s.standing.resolution is Resolution.CONFLICTING for s in out["statements"])


def test_an_explicit_context_selects_the_association_it_speaks_for() -> None:
    mine, theirs = _competing()
    rel_theirs = _relation("rel:theirs", "base:1")
    rel_mine = _relation("rel:mine", "this:1")
    out = _reconcile(
        [("capability", _read([mine], [rel_mine])), ("governed", _read([theirs], [rel_theirs]))]
    )
    (chosen,) = out["statements"]
    assert chosen.id == "this:1" and chosen.standing.status is Status.KNOWN
    note = [p for p in _literal(chosen).evidence if "source-scope-reconciliation" in p.extractor]
    assert [p.extractor for p in note] == ["reconcile.source-scope-reconciliation:base:1"]
    # The relation that stood on the losing reading is dropped, and the drop is named.
    assert [r.id for r in out["relations"]] == ["rel:mine"]
    (residual,) = out["residuals"]
    assert residual.reason == "COMPETING_SCOPE" and residual.relation == "rel:theirs"
    assert residual.candidates == ("base:1",)


def test_the_frame_names_the_subject_an_explicit_context_speaks_for() -> None:
    from model_atlas.cards.binding import Frame

    mine, theirs = _competing()
    out = _reconcile(
        [("a", _read([mine])), ("b", _read([theirs]))], frame=Frame("artifact:1", "section:1", "parent-heading")
    )
    assert [s.id for s in out["statements"]] == ["base:1"]


def test_an_explicit_context_does_not_settle_two_readings_about_its_own_subject() -> None:
    pos = _statement("s:pos")
    neg = _statement("s:neg", polarity="negative")
    out = _reconcile([("a", _read([pos])), ("b", _read([neg]))])
    assert [r.reason for r in out["residuals"]] == ["COMPETING_SCOPE"]
    assert all(s.standing.resolution is Resolution.CONFLICTING for s in out["statements"])


def test_an_explicit_context_that_matches_no_association_settles_nothing() -> None:
    one = _statement("a:1", subject="artifact:1", scope="base")
    two = _statement("a:2", subject="artifact:2", scope="sibling")
    out = _reconcile([("a", _read([one])), ("b", _read([two]))])
    assert [r.reason for r in out["residuals"]] == ["COMPETING_SCOPE"]
    assert len(out["statements"]) == 2


def test_a_contextual_literal_warrant_is_recorded_for_a_lone_reading_under_an_explicit_heading() -> None:
    card = Card("# M\n\n## Supported inputs\n\n- Text\n")
    section = next(c for c in card.readings.contexts if c.introducer and c.standing == "EXPLICIT")
    lone = _statement("s1")
    out = reconcile_reads(
        section, [("governed", _read([lone]))], roster=card.roster, observations=card.observations
    )
    (item,) = out["statements"]
    assert [p.extractor for p in _literal(item).evidence if "warrant" in p.extractor] == [
        f"reconcile.contextual-literal-warrant:{section.id}"
    ]
    assert section.id in item.rule.premises


# ---------------------------------------------------------------------------------------------------
# Occurrence level: unreadable literals
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("predicate", "value"),
    [("supports", "   "), ("supports", "the"), ("not_a_verb", "vision"), ("requires", "THIS")],
)
def test_an_unreadable_literal_is_dropped_with_an_unread_literal_residual(predicate: str, value: str) -> None:
    bad = _statement("bad:1", predicate=predicate, value=value)
    good = _statement("good:1", span=(30, 40))
    out = _reconcile([("a", _read([bad, good], [_relation("rel:bad", "bad:1"), _relation("rel:good", "good:1")]))])
    assert [s.id for s in out["statements"]] == ["good:1"]
    assert [r.id for r in out["relations"]] == ["rel:good"]
    reasons = sorted((r.reason, r.relation, r.candidates) for r in out["residuals"])
    assert reasons == [("UNREAD_LITERAL", "", ("bad:1",)), ("UNREAD_LITERAL", "rel:bad", ("bad:1",))]


def test_a_relation_on_a_dropped_relation_is_dropped_too() -> None:
    bad = _statement("bad:1", value="of")
    inner = _relation("rel:in", "bad:1")
    outer = Relation("rel:out", "section:1", "CONDITION", (Operand("RELATION", ref="rel:in"),), "READ")
    out = _reconcile([("a", _read([bad], [inner, outer]))])
    assert out["relations"] == [] and out["statements"] == []
    assert {r.relation for r in out["residuals"]} == {"", "rel:in", "rel:out"}


# ---------------------------------------------------------------------------------------------------
# Occurrence level: properties
# ---------------------------------------------------------------------------------------------------


def _bundle() -> list[tuple[str, Read]]:
    mine, theirs = _competing()
    other = _statement("o:1", span=(30, 40), value="audio")
    bad = _statement("bad:1", span=(50, 60), value="of")
    return [
        ("capability", _read([mine, other, bad], [_relation("rel:1", "this:1")])),
        ("governed", _read([theirs, _statement("dup:1", span=(30, 40), value="audio")], [_relation("rel:2", "dup:1")])),
    ]


def test_reconciling_does_not_mutate_its_input_and_is_deterministic() -> None:
    reads = _bundle()
    snapshot = [(n, {k: list(v) for k, v in r.items()}) for n, r in reads]
    context = _context(standing="SUPPORTED")
    first = _reconcile(reads, context)
    assert reads == snapshot
    assert _reconcile(_bundle(), context) == first
    assert canonical(first["statements"]) == canonical(_reconcile(_bundle(), context)["statements"])


@pytest.mark.parametrize("standing", ["EXPLICIT", "SUPPORTED"])
def test_reconciling_a_reconciled_read_changes_nothing(standing: str) -> None:
    context = _context(standing=standing)
    once = _reconcile(_bundle(), context)
    twice = _reconcile([("again", once)], context)
    assert twice == once


def test_the_withheld_statement_and_the_residual_round_trip_through_canonical_form() -> None:
    mine, theirs = _competing()
    out = _reconcile([("a", _read([mine])), ("b", _read([theirs]))], _context(standing="SUPPORTED"))
    for item in out["statements"]:
        assert statement_from_canonical(statement_canonical(item)) == item
    (residual,) = out["residuals"]
    assert from_canonical(canonical(residual)) == residual


# ---------------------------------------------------------------------------------------------------
# Cross-occurrence: front matter against body (the topology section 9 case)
# ---------------------------------------------------------------------------------------------------

FM_VS_BODY = """---
base_model: acme/Alpha-7B
---
# M

This is a fine-tuned version of Beta-7B.
"""


def _lineage(read: Read) -> list[Statement]:
    return [s for s in read["statements"] if _literal(s).predicate in LINEAGE_KINDS]


def test_a_front_matter_parent_contradicted_by_the_body_keeps_both_and_withholds_the_position() -> None:
    card = Card(FM_VS_BODY)
    whole = card.whole()
    # Nothing is withheld before the cross pass: the two sit at different spans, so reconcile_reads cannot see it.
    assert all(s.standing.resolution is Resolution.RESOLVED for s in _lineage(whole))
    out = card.cross()
    lineage = _lineage(out)
    assert {_literal(s).value for s in lineage} == {"acme/Alpha-7B", "Beta-7B"}
    assert {_literal(s).predicate for s in lineage} == {"derived_from", "finetuned_from"}
    assert {_literal(s).subject for s in lineage} == {"artifact:0"}
    for item in lineage:
        assert item.standing.status is Status.PROPOSED and item.standing.resolution is Resolution.CONFLICTING
        assert admission_code(item.standing) == "proposed_refused"
    (residual,) = [r for r in out["residuals"] if r.reason == "CONFLICTING_DISCLOSURE"]
    assert set(residual.candidates) == {s.id for s in lineage}
    assert residual.family == FAMILY and residual.reason in RESIDUAL_REASONS
    # Both occurrences' evidence is retained on the residual, and the first occurrence is quoted verbatim.
    assert {p.source_ref for s in lineage for p in _literal(s).evidence} <= {p.source_ref for p in residual.evidence}
    assert residual.source == "acme/Alpha-7B"
    # The relations of both statements are kept.
    assert {o.ref for r in out["relations"] for o in r.operands if o.kind == "STATEMENT"} >= {s.id for s in lineage}


def test_front_matter_is_not_trusted_over_the_body_and_the_body_is_not_trusted_over_front_matter() -> None:
    out = Card(FM_VS_BODY).cross()
    by_value = {_literal(s).value: s for s in _lineage(out)}
    assert by_value["acme/Alpha-7B"].standing == replace(
        by_value["Beta-7B"].standing, warrant=by_value["acme/Alpha-7B"].standing.warrant
    )


def test_only_parent_is_b_against_base_model_a_is_a_conflict_of_established_distinct_participants() -> None:
    card = Card(FM_VS_BODY)
    roster = card.roster
    alpha, beta = roster.find("Alpha-7B")[0], roster.find("Beta-7B")[0]
    assert alpha.id != beta.id
    front = _statement("fm", span=(16, 29), predicate="derived_from", value="acme/Alpha-7B")
    body = _statement("body", span=(60, 67), predicate="derived_from", value="Beta-7B", status=Status.INTERPOLATED)
    out = reconcile_occurrences(_read([front, body]), roster=roster, observations=card.observations)
    assert [s.standing.resolution for s in out["statements"]] == [Resolution.CONFLICTING] * 2
    assert [r.reason for r in out["residuals"]] == ["CONFLICTING_DISCLOSURE"]


def test_a_body_that_extends_the_front_matter_parents_is_no_conflict() -> None:
    card = Card("---\nbase_model: acme/Alpha-7B\n---\n# M\n\nThis is a merged version of Alpha-7B and Beta-7B.\n")
    out = card.cross()
    assert out["residuals"] == [] or all(r.reason != "CONFLICTING_DISCLOSURE" for r in out["residuals"])
    assert all(s.standing.resolution is Resolution.RESOLVED for s in out["statements"])
    assert {_literal(s).value for s in _lineage(out)} >= {"acme/Alpha-7B", "Alpha-7B", "Beta-7B"}


def test_a_body_that_repeats_the_front_matter_parent_is_corroboration() -> None:
    card = Card("---\nbase_model: acme/Alpha-7B\n---\n# M\n\nThis is a fine-tuned version of Alpha-7B.\n")
    out = card.cross()
    assert [r for r in out["residuals"] if r.reason == "CONFLICTING_DISCLOSURE"] == []
    assert all(s.standing.resolution is Resolution.RESOLVED for s in out["statements"])


def test_two_parents_within_one_occurrence_are_no_conflict() -> None:
    card = Card("# M\n\nThis is a merged version of Alpha-7B and Beta-7B.\n")
    out = card.cross()
    assert [r for r in out["residuals"] if r.reason == "CONFLICTING_DISCLOSURE"] == []


def test_a_parent_the_card_never_established_as_one_participant_is_not_compared() -> None:
    card = Card(FM_VS_BODY)
    front = _statement("fm", span=(16, 29), predicate="derived_from", value="acme/Alpha-7B")
    mystery = _statement("body", span=(60, 67), predicate="derived_from", value="Gamma-9B")
    out = reconcile_occurrences(_read([front, mystery]), roster=card.roster, observations=card.observations)
    assert out["residuals"] == [] and out["statements"] == [front, mystery]


def test_different_lineage_kinds_of_different_parents_are_not_comparable() -> None:
    card = Card("# M\n\nThis is a merged version of Alpha-7B and Beta-7B.\n")
    alpha, beta = card.roster.find("Alpha-7B")[0], card.roster.find("Beta-7B")[0]
    # Two occurrences: a merge of Alpha, and a quantization of Beta. The kinds are not comparable.
    merge = _statement("m", span=(10, 14), predicate="merged_from", value="Alpha-7B")
    quant = _statement("q", span=(30, 34), predicate="quantized_from", value="Beta-7B")
    assert alpha.id != beta.id
    out = reconcile_occurrences(_read([merge, quant]), roster=card.roster, observations=card.observations)
    assert out["residuals"] == []


# ---------------------------------------------------------------------------------------------------
# Cross-occurrence: polarity
# ---------------------------------------------------------------------------------------------------

DENIAL = "# M\n\nThis model supports vision.\n\nThis model does not support vision.\n"


def test_a_declared_capability_and_its_explicit_denial_are_a_conflict_with_both_kept() -> None:
    out = Card(DENIAL).cross()
    caps = [s for s in out["statements"] if _literal(s).predicate == "supports"]
    assert sorted(_literal(s).polarity for s in caps) == ["negative", "positive"]
    assert all(s.standing.resolution is Resolution.CONFLICTING for s in caps)
    (residual,) = [r for r in out["residuals"] if r.reason == "CONFLICTING_DISCLOSURE"]
    assert set(residual.candidates) == {s.id for s in caps}
    assert residual.source == "vision"


def test_a_condition_a_modality_an_attribution_or_a_subject_makes_the_claims_different() -> None:
    card = Card("# M\n\n---\n")
    roster = card.roster
    base = _statement("p", span=(10, 20))
    different = [
        _statement("n:cond", span=(30, 40), polarity="negative", condition="only with the projector"),
        _statement("n:mod", span=(30, 40), polarity="negative", modality="possible"),
        _statement("n:attr", span=(30, 40), polarity="negative", attribution="the authors"),
        _statement("n:val", span=(30, 40), polarity="negative", value="audio"),
        _statement("n:pred", span=(30, 40), polarity="negative", predicate="requires"),
    ]
    for other in different:
        out = reconcile_occurrences(_read([base, other]), roster=roster, observations=card.observations)
        assert out["residuals"] == [], other.id
    # Same claim, same everything but polarity: a conflict.
    same = _statement("n:same", span=(30, 40), polarity="negative")
    out = reconcile_occurrences(_read([base, same]), roster=roster, observations=card.observations)
    assert [r.reason for r in out["residuals"]] == ["CONFLICTING_DISCLOSURE"]


def test_the_same_capability_of_two_participants_is_no_conflict_a_quant_keeps_its_base_apart() -> None:
    card = Card(FM_VS_BODY)
    this_model = _statement("t", span=(10, 20), polarity="negative")
    base = _statement("b", span=(30, 40), subject="artifact:1", scope="base")
    out = reconcile_occurrences(_read([this_model, base]), roster=card.roster, observations=card.observations)
    assert out["residuals"] == []


def test_a_statement_that_is_unresolved_withheld_or_about_no_established_participant_is_not_compared() -> None:
    card = Card("# M\n\nbody\n")
    positive = _statement("p", span=(10, 20))
    skipped = [
        _statement("n:unresolved", span=(30, 40), polarity="negative", resolution=Resolution.UNRESOLVED),
        _statement("n:proposed", span=(30, 40), polarity="negative", status=Status.PROPOSED),
        _statement("n:nobody", span=(30, 40), polarity="negative", subject="artifact:9"),
        _statement("n:unsure", span=(30, 40), polarity="unresolved"),
    ]
    for other in skipped:
        out = reconcile_occurrences(_read([positive, other]), roster=card.roster, observations=card.observations)
        assert out["residuals"] == [], other.id


def test_the_cross_pass_never_mutates_its_input_and_is_idempotent() -> None:
    card = Card(FM_VS_BODY)
    whole = card.whole()
    snapshot = {k: list(v) for k, v in whole.items()}
    once = reconcile_occurrences(whole, roster=card.roster, observations=card.observations)
    assert whole == snapshot
    twice = reconcile_occurrences(once, roster=card.roster, observations=card.observations)
    assert twice == once
    assert canonical(card.cross()["residuals"]) == canonical(once["residuals"])


def test_a_conflict_residual_round_trips_and_the_withheld_statements_round_trip() -> None:
    out = Card(FM_VS_BODY).cross()
    for item in out["statements"]:
        assert statement_from_canonical(statement_canonical(item)) == item
    for residual in out["residuals"]:
        assert from_canonical(canonical(residual)) == residual


# ---------------------------------------------------------------------------------------------------
# The occurrence-level reconcile over real readers
# ---------------------------------------------------------------------------------------------------


def test_the_same_occurrence_read_in_two_contexts_reconciles_to_one_statement() -> None:
    card = Card("# M\n\nThis is an AWQ 4-bit quantized version of Alpha-7B.\n")
    contexts = [c for c in card.readings.contexts if read_derivation(c, roster=card.roster, observations=card.observations)["statements"]]
    assert len(contexts) >= 2
    reads: list[tuple[str, Read]] = []
    for context in contexts:
        reads.extend((f"derivation:{context.id}", r) for _, r in card.reads_of(context)[:1])
    out = reconcile_reads(contexts[0], reads, roster=card.roster, observations=card.observations)
    ids = [s.id for s in out["statements"]]
    assert len(ids) == len(set(ids)) and ids
    assert [r for r in out["residuals"] if r.reason == "COMPETING_SCOPE"] == []


# ---------------------------------------------------------------------------------------------------
# The real cards: nothing the readers establish consistently is reported as a conflict
# ---------------------------------------------------------------------------------------------------


def _titled(text: str, title: str = "Card") -> str:
    """A fixture card read under a title heading, so its body is one bounded context."""
    if text.startswith("---"):
        end = text.index("\n---", 3) + 4
        return f"{text[:end]}\n# {title}\n\n{text[end:].lstrip(chr(10))}"
    return f"# {title}\n\n{text}"


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.md")), ids=lambda p: p.stem)
def test_the_real_cards_reconcile_without_dropping_a_statement_for_no_reason(path: Path) -> None:
    card = Card(_titled(path.read_text(encoding="utf-8")), "me/" + path.stem)
    whole = card.whole()
    assert all(s.id for s in whole["statements"])
    unread = [r for r in whole["residuals"] if r.reason == "UNREAD_LITERAL" and r.family == FAMILY]
    assert unread == [], [(r.candidates, r.source) for r in unread]
    cross = reconcile_occurrences(whole, roster=card.roster, observations=card.observations)
    again = reconcile_occurrences(cross, roster=card.roster, observations=card.observations)
    assert again == cross
    # The conflicts the cross pass finds, if any, are named and withhold exactly their candidates.
    for residual in (r for r in cross["residuals"] if r.reason == "CONFLICTING_DISCLOSURE"):
        held = {s.id for s in cross["statements"] if s.standing.resolution is Resolution.CONFLICTING}
        assert set(residual.candidates) <= held

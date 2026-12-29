"""Card-reader acceptance — the §9 perturbation suite (lead-authored, Wave 5 / F7).

Holds literal material constant and varies the semantic relationship, asserting each §9 case of
`docs/internal/card-reader-topology.md` on `read_semantic_card` — scored per dimension (subject-binding,
relationship, polarity, modality, condition, held-content, residual), never an aggregate extraction count.
These test that the reader reads MEANING from grammar and structure, not that a token appeared.

Known coverage follow-ups (surfaced by this suite, tracked outside it, not failures of the thesis):
- the copular "the parent is X" lineage phrasing is not read (standard "merge of X and Y" / "quantized
  version of X" / front-matter `base_model` are);
- per-parent layer-range contributions ("layers 0-10 from P") are not structured (the parents bind);
- a CONDITION relation can be emitted twice (a dedup nit);
- a capability phrase in subject position ("Video support ...") can raise UNRESOLVED_SUBJECT.
"""

from __future__ import annotations

from model_atlas.cards.semantic_read import read_semantic_card
from model_atlas.cards.statement import Literal


def _stmts(reading):
    return [s for s in reading.statements if isinstance(s.body, Literal)]


def _by_pred(reading, predicate):
    return [s for s in _stmts(reading) if s.body.predicate == predicate]


def _rel_kinds(reading):
    return {r.kind for r in reading.relations}


def _residual_reasons(reading):
    return {r.reason for r in reading.residuals}


# ── subject-binding: a base model's capability stays on the base ──────────────
def test_subject_binding_quant_keeps_base_capability_off_the_quant():
    r = read_semantic_card(
        "---\nbase_model: acme/base-7b\n---\n# q\n"
        "AWQ 4-bit quantized version of acme/base-7b. The base model supports vision.\n",
        "acme/base-7b-AWQ",
    )
    quantized = _by_pred(r, "quantized_from")
    supports = _by_pred(r, "supports")
    assert quantized, "the quant records quantized_from"
    assert supports, "the base's capability is read"
    quant_subj = quantized[0].body.subject
    vision = [s for s in supports if s.body.value == "vision"]
    assert vision, "vision is read"
    # the capability's subject is a DIFFERENT participant than the quant itself (the base), never assumed.
    assert vision[0].body.subject != quant_subj, "base capability is not attributed to the quant"


# ── no inheritance: a bare base_model attaches no capability of the parent ─────
def test_no_inheritance_bare_base_model_adds_no_parent_capability():
    r = read_semantic_card("---\nbase_model: acme/base-7b\n---\n# m\nA fast model.\n", "x/m")
    assert _by_pred(r, "derived_from"), "lineage is read"
    assert not _by_pred(r, "supports"), "no capability is invented for the model from bare lineage"


# ── polarity/modality/condition are independent ───────────────────────────────
def test_conditional_capability_carries_its_condition():
    r = read_semantic_card("# m\nThis model supports vision only when the projector is loaded.\n", "x/m")
    vision = [s for s in _by_pred(r, "supports") if s.body.value == "vision"]
    assert vision and vision[0].body.polarity == "positive"
    assert "projector" in vision[0].body.condition, "the operating condition governs the capability"
    assert "CONDITION" in _rel_kinds(r)


def test_not_tested_reads_as_evaluation_status_not_a_negative_capability():
    r = read_semantic_card("# m\nVideo support has not been tested.\n", "x/m")
    # an evaluation-status claim (negative), NOT a negative `supports` position — the capability is unknown.
    assert not _by_pred(r, "supports"), "no capability position from an untested claim"
    evald = _by_pred(r, "evaluated_on")
    assert evald and evald[0].body.polarity == "negative"


# ── LIMITATIONS is communicative function, not auto-negative ──────────────────
def test_affirmative_limitation_stays_affirmative():
    r = read_semantic_card("# m\n## Limitations\n\n- Occasionally produces distorted hands.\n", "x/m")
    assert "limited_by" in _rel_kinds(r), "the limitation is recorded as a limitation"
    # the clause itself is an affirmative disclosure of an undesirable behavior, not inverted to a negation.
    pols = {s.body.polarity for s in _stmts(r) if "distorted" in s.body.value}
    assert pols == {"positive"}, f"affirmative limitation not inverted, got {pols}"


# ── reported behavior is held; table columns bind to their own models ─────────
def test_benchmark_columns_bind_to_distinct_subjects_and_set_no_capability():
    card = "# m\n## Evaluation\n\n| Benchmark | m | acme/Rival |\n|---|---|---|\n| MMLU | 80.1 | 75.2 |\n"
    r = read_semantic_card(card, "x/m")
    evald = _by_pred(r, "evaluated_on")
    subjects = {s.body.subject for s in evald}
    assert len(subjects) >= 2, "the model and the rival column are distinct subjects"
    assert not _by_pred(r, "supports"), "a benchmark sets no capability position"


# ── conflicting disclosures are surfaced, never resolved by fiat ──────────────
def test_front_matter_vs_body_lineage_conflict_is_surfaced():
    r = read_semantic_card(
        "---\nbase_model: acme/A\n---\n# m\nThis is a merge of acme/B and acme/C using mergekit.\n", "x/m"
    )
    assert "CONFLICTING_DISCLOSURE" in _residual_reasons(r), "the front-matter/body lineage conflict is surfaced"
    # both lineages are kept (nothing silently dropped).
    merged = {s.body.value for s in _by_pred(r, "merged_from")}
    assert {"acme/B", "acme/C"} <= merged


# ── the unread is a typed residual; an unknown capability is still read ───────
def test_unknown_capability_reads_with_its_literal_operand():
    r = read_semantic_card("# m\nThis model supports automatic chord transcription.\n", "x/m")
    vals = {s.body.value for s in _by_pred(r, "supports")}
    assert "automatic chord transcription" in vals, "the open operand is preserved verbatim"


def test_every_unread_body_unit_becomes_a_typed_residual():
    r = read_semantic_card("# m\nThis sentence discloses nothing the readers model.\n", "x/m")
    assert any(res.reason for res in r.residuals), "unread content is a typed residual, not dropped"


# ── deterministic, offline, bank-free ─────────────────────────────────────────
def test_reading_is_deterministic():
    card = "---\nbase_model: acme/base\n---\n# m\nIt supports reasoning. Quantized to GGUF.\n"
    a = read_semantic_card(card, "x/m")
    b = read_semantic_card(card, "x/m")
    assert [(_s.id, _s.body) for _s in a.statements] == [(_s.id, _s.body) for _s in b.statements]
    assert [r.id for r in a.relations] == [r.id for r in b.relations]
    assert [r.id for r in a.residuals] == [r.id for r in b.residuals]


def test_reader_needs_no_atlas_vocabulary():
    # read_semantic_card imports no DB / facet / anchor vocabulary; an unknown capability still reads.
    r = read_semantic_card("# m\nThis model supports widget synthesis.\n", "x/m")
    assert any(s.body.value == "widget synthesis" for s in _by_pred(r, "supports"))


# ── the genre, re-tested beyond the derivative-heavy sample ───────────────────
def test_genre_holds_on_varied_card_kinds():
    cards = {
        "independent base": "---\nlicense: apache-2.0\n---\n# Base\nA 7B dense transformer for text generation.\n",
        "adapter": "---\nbase_model: acme/base\n---\n# LoRA\nA LoRA adapter for acme/base, for summarization.\n",
        "sparse": "---\nlicense: mit\n---\n# m\n",
    }
    for name, card in cards.items():
        r = read_semantic_card(card, "x/m")
        assert isinstance(r.statements, tuple), f"{name} reads to a CardReading without crashing"

"""Read: the reader entry. `read_card` composes the card readers into one deterministic `CardReading`.

`read_card(card_text, *, presumptions, censors)` reads a card in this order:

1. Every leading byte order mark is dropped, so all the readers share one frame.
2. The blocks are split (`blocks.split_card`), and the front matter is read as KNOWN statements
   (`frontmatter.read_frontmatter`).
3. The contextual objects are read (`units.read_objects`).
4. The body, from `header_end` on, is read by the bounded constructions into claims and holes
   (`claims.read_claims`). `header_end` is the end of the front-matter block, or 0 when there is none.
5. The kind hook reads the stated facts against the kind's presumptions and censors (`kinds.rules.apply_kind`),
   and appends each presumed fact that no stated predicate defeats.

Residuals are body-only. An `unbound_atom` or an `unresolved_section` is collected only when its span or extent
starts at or after `header_end`. The front matter is already bound as KNOWN statements, so its atoms and its
leading object are never residuals. Holes come from the body text alone and need no such gate.

Conflicts become `conflict` residuals, last. First come the conflicts `apply_kind` reports. Then comes a censor that
forbids one of several stated values of a multi-valued predicate, which `apply_kind` never sees. Each conflict is
surfaced once.

The kind hook takes its stated facts from the KNOWN, non-facet statements. `facet` is multi-valued and outside the
hook: its kind presumptions and conflicts are skipped, and they wait for E4. Other multi-valued predicates get no
presumed statement until E4, and their censors are checked only against their stated values.

Zero model calls. This module is pure: no I/O, no model, no database and no network import, and no side effects.
It imports only the stdlib, `standing`, `kinds.rules` and the card modules `blocks`, `claims`, `frontmatter`,
`statement` and `units`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..kinds.rules import Censor, Presumption, apply_kind
from ..standing import Standing, Status
from .blocks import split_card
from .claims import read_claims
from .frontmatter import read_frontmatter
from .statement import Literal, Rule, Statement
from .units import read_objects


@dataclass(frozen=True)
class Residual:
    """One thing the reader could not settle, surfaced rather than guessed.

    `reason` is "unmodelled_facet" (a hole), "unbound_atom" (a body atom whose scope is not read),
    "unresolved_section" (a body section whose heading is UNKNOWN), or "conflict" (a censor that forbids a value the
    card states or presumes). `span` is the absolute span of the hole, the atom or the
    section extent, and None for a conflict. `detail` is the filler, the atom's mention, "" for a section, or
    "predicate=value (censor: provenance)" for a conflict.
    """

    reason: str
    span: tuple[int, int] | None
    detail: str


@dataclass(frozen=True)
class CardReading:
    """The reading of one card: its statements, its residuals, and the version of the reader that made them."""

    statements: tuple[Statement, ...]
    residuals: tuple[Residual, ...]
    reader_version: str


def read_card(
    card_text: str,
    *,
    presumptions: tuple[Presumption, ...] = (),
    censors: tuple[Censor, ...] = (),
) -> CardReading:
    """The reading of `card_text` under a kind's presumptions and censors. The same inputs give the same reading."""
    card_text = card_text.lstrip("\ufeff")
    blocks = split_card(card_text)
    fm = read_frontmatter(card_text)
    objects = read_objects(blocks)
    header_end = blocks[0].span[1] if blocks and blocks[0].kind == "HEADER" else 0
    claims, holes = read_claims(card_text[header_end:], offset=header_end)
    statements: list[Statement] = list(fm) + list(claims)
    known = [
        s.body
        for s in statements
        if isinstance(s.body, Literal) and s.body.predicate != "facet" and s.standing.status is Status.KNOWN
    ]
    occurrences = Counter(lit.predicate for lit in known)
    stated_all: dict[str, set[str]] = {}
    for lit in known:
        stated_all.setdefault(lit.predicate, set()).add(lit.value)
    # apply_kind takes one value per predicate, so it gets only the predicates that occur once; suppression uses every stated predicate, so stated wins for multi-valued ones too.
    stated_values = {lit.predicate: lit.value for lit in known if occurrences[lit.predicate] == 1}
    stated_predicates = set(occurrences)
    kr = apply_kind(stated_values, presumptions, censors)
    for pred, fact in kr.facts.items():
        # facet is multi-valued, so its kind presumptions are deferred to E4.
        if pred != "facet" and pred not in stated_predicates:
            statements.append(
                Statement(
                    id=f"presumed:{pred}",
                    source_ref=f"#kind/{pred}",
                    body=Literal(subject="this_model", predicate=pred, value=fact.value, polarity="positive"),
                    rule=Rule("kind_presumed", "1"),
                    span=None,
                    standing=Standing(fact.status, fact.resolution, warrant=()),
                    scope="this_model",
                )
            )
    residuals = [Residual("unmodelled_facet", h.span, h.filler) for h in holes]
    residuals.extend(
        Residual("unbound_atom", a.span, a.mention)
        for o in objects
        for a in o.atoms
        if a.span[0] >= header_end
    )
    residuals.extend(
        Residual("unresolved_section", o.extent, "")
        for o in objects
        if o.standing == "UNRESOLVED" and o.extent[0] >= header_end
    )
    # apply_kind's conflicts, without facet (deferred to E4), then a censor that forbids one of several stated values
    # of a multi-valued predicate, which apply_kind never sees. Each conflict is surfaced once.
    conflicts = [(c.predicate, c.value, c.censor_provenance) for c in kr.conflicts if c.predicate != "facet"]
    conflicts.extend(
        (c.predicate, c.forbidden, c.provenance)
        for c in censors
        if c.predicate in stated_all and c.predicate not in stated_values and c.forbidden in stated_all[c.predicate]
    )
    residuals.extend(
        Residual("conflict", None, f"{pred}={value} (censor: {provenance})")
        for pred, value, provenance in dict.fromkeys(conflicts)
    )
    return CardReading(tuple(statements), tuple(residuals), reader_version="card_reader:1")

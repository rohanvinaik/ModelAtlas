"""Frontmatter: the YAML front matter of a card, read as direct KNOWN statements.

`frontmatter_predicate(key, relation)` is the pure decision: a front-matter key, with the value of
`base_model_relation` for `base_model`, gives a predicate of the shared predicate vocabulary, or "" when the
key is not mapped. `_EVIDENCE` gives the evidence type of each mapped key, and `_TAG_PREDICATE` the predicate
of each tag concept that a tag may carry.

`read_frontmatter(card_text)` is the shell: it reads the YAML front matter of a card and emits one KNOWN,
RESOLVED statement per string value, with no prose engine. A card with no front matter gives no statements.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `yaml` and the modules
`contract`, `standing`, `atoms` and `statement`.
"""

from __future__ import annotations

import yaml

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .atoms import atom_form
from .statement import Literal, Rule, Statement

_EVIDENCE: dict[str, EvidenceType] = {
    "base_model": EvidenceType.BASE_MODEL,
    "pipeline_tag": EvidenceType.PIPELINE_TAG,
    "library_name": EvidenceType.LIBRARY_NAME,
    "license": EvidenceType.LICENSE,
    "language": EvidenceType.LANGUAGE,
    "datasets": EvidenceType.DATASETS,
    "model_type": EvidenceType.MODEL_TYPE,
}

_TAG_PREDICATE: dict[str, str] = {
    "size": "parameter_size",
    "quant": "quant_format",
    "task": "task",
    "license": "license",
}


def frontmatter_predicate(key: str, relation: str) -> str:
    """The predicate of a front-matter key, or "" when the key is not mapped.

    `relation` is the value of `base_model_relation` ("" when there is none). It changes the predicate
    of `base_model` only: "quantized" gives `quantized_from`, "merge" gives `merged_from`, and any other
    relation gives `base_model`.
    """
    if key == "base_model":
        if relation == "quantized":
            return "quantized_from"
        if relation == "merge":
            return "merged_from"
        return "base_model"
    if key == "pipeline_tag":
        return "task"
    if key == "library_name":
        return "library"
    if key == "license":
        return "license"
    if key == "language":
        return "language"
    if key == "datasets":
        return "training_data"
    if key == "model_type":
        return "architecture"
    return ""


# The scalar texts that are no value: empty, `null` and `~`, compared stripped and in lower case.
_EMPTY_VALUES: frozenset[str] = frozenset({"", "null", "~"})


def read_frontmatter(card_text: str) -> list[Statement]:
    """The statements of a card's YAML front matter, in key order, one per string value.

    One leading byte order mark is dropped. The front matter is the text between a first line `---` and the
    next line `---`; a line ends at LF or CRLF. Without a first `---` line, or without a closing one, the card
    has no front matter and gives []. The YAML is loaded with `yaml.BaseLoader`, which reads every scalar as its
    text: `no` stays "no", `null` stays "null", `7` stays "7". YAML that does not parse gives [], and so does a
    result that is not a mapping.

    The keys are read in this order: base_model, pipeline_tag, library_name, license, language, datasets,
    model_type, tags. A value is read as a list of items, or as one item when it is not a list. An item that is
    not a string (a mapping, or a list inside a list) gives nothing; so does an item whose text is empty, `null`
    or `~` once stripped and lower-cased. A `tags` item gives a statement only when `atom_form` recognises its
    concept as size, quant, task or license; any other tag gives nothing.
    """
    if card_text.startswith("\ufeff"):
        card_text = card_text[1:]
    lines = card_text.replace("\r\n", "\n").split("\n")
    if lines[0] != "---":
        return []
    close = None
    for index in range(1, len(lines)):
        if lines[index] == "---":
            close = index
            break
    if close is None:
        return []
    try:
        data = yaml.load("\n".join(lines[1:close]), Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return []
    if not isinstance(data, dict):
        return []
    statements: list[Statement] = []
    for key in (
        "base_model",
        "pipeline_tag",
        "library_name",
        "license",
        "language",
        "datasets",
        "model_type",
        "tags",
    ):
        value = data.get(key)
        items = value if isinstance(value, list) else [value]
        for item in items:
            if not isinstance(item, str):
                continue
            if item.strip().lower() in _EMPTY_VALUES:
                continue
            if key == "tags":
                predicate = _TAG_PREDICATE.get(atom_form(item), "")
                evidence = EvidenceType.TAG_STRING
            else:
                relation = str(data.get("base_model_relation") or "") if key == "base_model" else ""
                predicate = frontmatter_predicate(key, relation)
                evidence = _EVIDENCE[key]
            if predicate == "":
                continue
            source_ref = f"#/cardData/{key}"
            statements.append(
                Statement(
                    id=f"fm:{predicate}:{len(statements)}",
                    source_ref=source_ref,
                    body=Literal(
                        subject="this_model",
                        predicate=predicate,
                        value=item,
                        polarity="positive",
                    ),
                    rule=Rule("frontmatter", "1"),
                    span=None,
                    standing=Standing(
                        status=Status.KNOWN,
                        resolution=Resolution.RESOLVED,
                        warrant=(
                            Provenance(
                                source_type=evidence,
                                source_ref=source_ref,
                                extractor="frontmatter",
                            ),
                        ),
                    ),
                    scope="this_model",
                )
            )
    return statements

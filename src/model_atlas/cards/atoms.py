"""Atoms: the recognised mentions of a structural form in a card block.

An `Atom` is a span of block text that matches a structural form: a size (`7B`), a repo slug
(`owner/name`), a quant marker (`Q4_K_M`, `gguf`), a license id (`apache-2.0`) or a pipeline task
tag (`text-generation`). An atom records that the form was mentioned and nothing more. It never sets
polarity, subject or scope: the statement layer does that.

`atom_form(token)` is the pure decision: it classifies one candidate token as a concept in
`CONCEPTS`, or returns "" when no form matches, comparing in lower case. `read_atoms(block)` is the
shell: it tokenizes the block's text, strips surrounding punctuation from each run, and emits a
`parsed` atom for each mention that `atom_form` recognises, with spans absolute into the card text.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and `blocks`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .blocks import Block

ATOM_STATUSES: frozenset[str] = frozenset({"parsed", "ambiguous", "abstained"})
CONCEPTS: frozenset[str] = frozenset({"size", "model_ref", "quant", "license", "task"})

# The patterns are written in lower case: atom_form matches the lower-cased token.
_SIZE = re.compile(r"\d+(?:\.\d+)?[bm]")
_MODEL_REF = re.compile(r"[a-z0-9][\w.-]*/[\w.-]+")
_QUANT_LEVEL = re.compile(r"q\d(?:_[a-z0-9]+)*")
_QUANT_IQ = re.compile(r"iq\d[_a-z0-9]*")
_QUANT_WORDS: frozenset[str] = frozenset({"gguf", "gptq", "awq", "exl2", "mlx"})
_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "cc-by-nc-4.0",
        "gpl-3.0",
        "llama2",
        "llama3",
        "llama3.1",
        "gemma",
        "openrail",
        "bigscience-openrail-m",
    }
)
_TASKS: frozenset[str] = frozenset(
    {
        "text-generation",
        "text-classification",
        "image-to-text",
        "image-text-to-text",
        "text-to-image",
        "translation",
        "summarization",
        "feature-extraction",
        "automatic-speech-recognition",
        "sentence-similarity",
        "fill-mask",
        "question-answering",
        "token-classification",
    }
)
# A candidate run: a run of word characters (`_` is one of them), `/`, `.` or `-`.
_TOKEN = re.compile(r"[\w./-]+")
# Punctuation removed from both ends of a run. Characters inside a mention are never removed.
_SURROUNDING = ".,;:!?()[]{}\"'"


@dataclass(frozen=True)
class Atom:
    """One recognised mention. `span` is absolute into the card text; `mention` is the exact text.

    An atom has no polarity, subject or scope field: those belong to the statement layer.
    """

    span: tuple[int, int]
    concept: str
    mention: str
    rule_id: str
    status: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.status not in ATOM_STATUSES:
            raise ValueError("bad_status")


def atom_form(token: str) -> str:
    """The concept `token` is a form of, or "" when no form matches.

    The whole token must match, compared in lower case, so `Q4_K_M` and `q4_k_m` are both "quant".
    The forms are tried in this order, and the first that matches is returned: size, model_ref,
    quant, license, task.
    """
    folded = token.lower()
    if _SIZE.fullmatch(folded):
        return "size"
    if _MODEL_REF.fullmatch(folded):
        return "model_ref"
    if _QUANT_LEVEL.fullmatch(folded) or _QUANT_IQ.fullmatch(folded) or folded in _QUANT_WORDS:
        return "quant"
    if folded in _LICENSES:
        return "license"
    if folded in _TASKS:
        return "task"
    return ""


def read_atoms(block: Block) -> list[Atom]:
    """The `parsed` atoms of one block, in text order.

    Each run of the block's text has the punctuation in `_SURROUNDING` removed from its ends. Each
    mention that `atom_form` recognises gives one atom, with the concept `atom_form` returns, the
    rule id `form:<concept>`, and the span and text of the mention itself.
    """
    atoms: list[Atom] = []
    origin = block.span[0]
    for match in _TOKEN.finditer(block.text):
        run = match.group()
        mention = run.strip(_SURROUNDING)
        concept = atom_form(mention)
        if concept == "":
            continue
        lead = len(run) - len(run.lstrip(_SURROUNDING))
        start = origin + match.start() + lead
        atoms.append(
            Atom(
                span=(start, start + len(mention)),
                concept=concept,
                mention=mention,
                rule_id=f"form:{concept}",
                status="parsed",
            )
        )
    return atoms

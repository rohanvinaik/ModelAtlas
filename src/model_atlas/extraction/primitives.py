"""Shared extraction vocabulary: bank-position and anchor types, and parameter-count parsing.

Used by the sibling extractors and by cards.encode. It imports nothing from them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from ..standing import Resolution, Status


@dataclass
class BankPosition:
    """A position in one semantic bank."""

    sign: int = 0
    depth: int = 0
    nodes: list[str] = field(default_factory=list)
    confidence: float = 1.0
    """How much the underlying fact supports this position, in [0, 1].

    A bank emits a SIGNAL, not a bare coordinate — the same shape as
    TriageGeist's `BankSignal(esi_estimate, confidence, floor, ceiling,
    evidence)`. See docs/architecture-upgrade.md.

    `0.0` means the fact is missing and the position must not be written; see
    `known`. Values between are for extractors that place a position on weaker
    evidence than a measured number — a name pattern, a tag convention — so
    that a coherence layer can later tell a confident source from a guess
    without re-deriving where each came from."""
    evidence: str = ""
    """Which fact produced this position, e.g. `parameter_count_b=7.0`.

    Provenance is the half that makes over-attachment detectable: an anchor
    scraped from model-card boilerplate and one derived from `pipeline_tag`
    are indistinguishable once both are just a position."""
    status: Status = Status.KNOWN
    """Whether the position is measured or a heuristic placement.

    `KNOWN` is the default and the deterministic extractors keep it. The
    pattern extractors set `PROPOSED`: they match a blob of model ID, author and
    tags, so they cannot tell a stated tag from a name coincidence. See
    `standing.Status`."""
    resolution: Resolution = Resolution.RESOLVED
    """How fully the position is pinned down. Every extractor keeps `RESOLVED`
    for now. See `standing.Resolution`."""

    @property
    def known(self) -> bool:
        """Whether the underlying fact was available at all.

        An unknown position must NOT be written. The zero state is a claim —
        "we know this sits at the corpus mode" — while absence is the
        admission that we do not know. Writing `(0, 0)` for both makes every
        unmeasured model impersonate the single most-requested value.

        Measured on the v0.4.0 corpus: 32,697 models sat at EFFICIENCY
        `(0,0)`, and 23,352 of them — 71% — were there only because no
        parameter count was extracted. GLM-4.6 (~355B) is one, which is why it
        satisfies `efficiency=0` perfectly and survives every `max_depth`
        ceiling.

        An absent position is not silently favourable: `_nav_bank_alignment`
        applies `NAVIGATE_MISSING_BANK_PENALTY`. Unknown should cost
        something; it should not masquerade as a match.
        """
        return self.confidence > 0.0


class AnchorTag(NamedTuple):
    """An anchor with its bank and confidence score.

    NamedTuple is backward-compatible with a[0]/a[1] indexing,
    so existing code treating anchors as (label, bank) tuples
    continues to work.
    """

    label: str
    bank: str
    confidence: float | None = None
    # True when the fact this anchor names rests on an inferred basis (R36): the architecture pipeline_tag
    # fallback, the EFFICIENCY name parse, or popularity. Config-observed and author-stated anchors are not.
    inferred: bool = False


# model_type string -> (sign, depth, nodes) — fallback when architectures[0] not in _ARCH_MAP
_MODEL_TYPE_MAP: dict[str, tuple[int, int, list[str]]] = {
    "llama": (0, 0, ["decoder-only"]),
    "mistral": (0, 0, ["decoder-only"]),
    "gpt2": (0, 0, ["decoder-only"]),
    "gpt_neo": (0, 0, ["decoder-only"]),
    "gpt_neox": (0, 0, ["decoder-only"]),
    "qwen2": (0, 0, ["decoder-only"]),
    "phi": (0, 0, ["decoder-only"]),
    "phi3": (0, 0, ["decoder-only"]),
    "gemma": (0, 0, ["decoder-only"]),
    "gemma2": (0, 0, ["decoder-only"]),
    "falcon": (0, 0, ["decoder-only"]),
    "opt": (0, 0, ["decoder-only"]),
    "bloom": (0, 0, ["decoder-only"]),
    "t5": (-1, 1, ["encoder-decoder"]),
    "bart": (-1, 1, ["encoder-decoder"]),
    "bert": (-1, 1, ["encoder-only"]),
    "roberta": (-1, 1, ["encoder-only"]),
    "mamba": (1, 2, ["mamba", "ssm"]),
    "rwkv": (1, 2, ["rwkv"]),
    "mixtral": (1, 1, ["mixture-of-experts"]),
    "clip": (1, 1, ["vision-transformer"]),
    "vit": (1, 1, ["vision-transformer"]),
}


# Parameter count -> (sign, depth, anchor_label)
_PARAM_RANGES: list[tuple[float, float, int, int, str]] = [
    (0, 0.5, -1, 3, "sub-1B"),
    (0.5, 1.5, -1, 2, "1B-class"),
    (1.5, 5, -1, 1, "3B-class"),
    (5, 10, 0, 0, "7B-class"),
    (10, 20, 1, 1, "13B-class"),
    (20, 50, 1, 2, "30B-class"),
    (50, 100, 1, 3, "70B-class"),
    (100, float("inf"), 1, 4, "frontier-class"),
]


def _walk_number_backwards(text: str, end: int) -> str:
    """Walk backwards from position `end` to find the start of a number.

    Returns the numeric substring (may include one dot).
    """
    start = end
    has_dot = text[start] == "."
    while start > 0:
        prev = text[start - 1]
        if prev.isdigit():
            start -= 1
        elif prev == "." and not has_dot:
            has_dot = True
            start -= 1
        else:
            break
    return text[start:end]


def _validate_param_value(num_str: str) -> float | None:
    """Parse and validate a parameter count string. Returns billions or None."""
    if not num_str or num_str == ".":
        return None
    try:
        val = float(num_str)
    except ValueError:
        return None
    if 0.1 <= val <= 1000:
        return val
    return None


def _parse_param_from_text(text: str) -> float | None:
    """Extract parameter count from a string like '7B' or '1.5b' without regex."""
    for i, ch in enumerate(text):
        if ch in "bB" and i > 0 and (text[i - 1].isdigit() or text[i - 1] == "."):
            num_str = _walk_number_backwards(text, i)
            result = _validate_param_value(num_str)
            if result is not None:
                return result
    return None

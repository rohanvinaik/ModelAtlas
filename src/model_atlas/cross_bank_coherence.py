"""Cross-bank coherence (T-C1/T-C2, R10/R19/R20/R21). This is the cross-BANK configuration — a
model's eight banks read together — and is distinct from `bank_coherence.py` (cross-SOURCE agreement
within one bank). T-C1 is the per-model decomposition below; the coherence MEASURE is T-C2.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field

from .cell import NEG, POS, SILENT, ZERO, is_residual
from .contract import Bank
from .db_queries import (
    batch_get_anchor_sets,
    batch_get_position_cells,
    batch_get_position_signals,
    is_trusted,
)
from .graph import ModelGraph

CONFIDENCE_FLOOR = 0.05


def presence_state(
    has_trusted_position: bool, mask: int, low_confidence: bool, layer: str
) -> str:
    """A bank's presence state for the decomposition. Pure bool, int, bool, str -> str (R10/R21).

    'absent' — no trusted position (missing coverage, or a legacy row the trust fence excludes).
    'no_opinion' — a present row at/under the confidence floor; carries no implication.
    'conflict' — the empty mask (no state remains), or any unexpected mask that is no recognised
    state. 'unsettled' — a residual cell (>1 state open).
    'silent' — the bank does not apply. 'zero' — a warranted explicit neutral. A decided POS/NEG cell
    is 'known' (layer 'known') or 'interpolated' (otherwise) — the spec's KNOWN-present vs
    INTERPOLATED distinction. Never conflates missing coverage ('absent') with 'zero'/'silent'."""
    if not has_trusted_position:
        return "absent"
    if low_confidence:
        return "no_opinion"
    if mask == 0:
        return "conflict"
    if is_residual(mask):
        return "unsettled"
    if mask == SILENT:
        return "silent"
    if mask == ZERO:
        return "zero"
    if mask in (POS, NEG):
        return "known" if layer == "known" else "interpolated"
    return "conflict"


def _sign_to_mask(sign: int) -> int:
    """Fallback mask from a position's path_sign when the position has no cell row: +1->POS,
    -1->NEG, 0->ZERO."""
    if sign == 1:
        return POS
    if sign == -1:
        return NEG
    return ZERO


@dataclass(frozen=True)
class BankCell:
    bank: str
    presence: str
    sign: int
    depth: int
    confidence: float
    layer: str          # 'known' | 'interpolated' | '' when absent
    anchors: tuple[str, ...]
    warrant: str


@dataclass(frozen=True)
class BankDecomposition:
    model_id: str
    cells: dict[str, BankCell] = field(default_factory=dict)   # one per Bank, all eight present


def decompose(conn: sqlite3.Connection, model_id: str) -> BankDecomposition:
    """A model's eight-bank configuration, trust-gated (T-A3, R36). A position whose reader_version is not
    trusted (legacy NULL) or is superseded (T-Enc2) reads 'absent' — so on the all-legacy corpus the
    decomposition is empty until the re-read. Its cell is read only under a trusted position, so a
    superseded position's cell is absent too. Every Bank still gets a BankCell (absent, never dropped)."""
    signals = batch_get_position_signals(conn, [model_id]).get(model_id, {})
    cells_raw = batch_get_position_cells(conn, [model_id]).get(model_id, {})
    anchors = tuple(sorted(a for a in batch_get_anchor_sets(conn, [model_id]).get(model_id, set()) if a))
    out: dict[str, BankCell] = {}
    for bank in (b.value for b in Bank):
        sig = signals.get(bank)
        # sig = (sign, depth, confidence, status, reader_version): the composite gate reads both.
        trusted = sig is not None and is_trusted(sig[4], sig[3])
        cell = cells_raw.get(bank)
        if sig is not None and trusted:
            sign, depth, confidence = sig[0], sig[1], sig[2]
            mask = cell[0] if cell is not None else _sign_to_mask(sign)
            layer = cell[1] if cell is not None else sig[3]  # fall back to the row's status
            warrant = cell[2] if cell is not None else ""
        else:
            sign = depth = 0
            confidence = 0.0
            mask = 0
            layer = ""
            warrant = ""
        low_conf = trusted and confidence <= CONFIDENCE_FLOOR
        out[bank] = BankCell(
            bank=bank,
            presence=presence_state(trusted, mask, low_conf, layer),
            sign=sign,
            depth=depth,
            confidence=confidence,
            layer=layer,
            anchors=anchors,
            warrant=warrant,
        )
    return BankDecomposition(model_id=model_id, cells=out)


PRESENT_STATES = frozenset({"known", "interpolated"})


def present_by_bank(decompositions: dict[str, BankDecomposition]) -> dict[str, set[str]]:
    """{bank: {model_ids present (known/interpolated) in that bank}} — the spread seeds per bank.
    Only a decided present position seeds; zero/silent/absent/unsettled/no_opinion do not."""
    out: dict[str, set[str]] = {}
    for model_id, decomp in decompositions.items():
        for bank, cell in decomp.cells.items():
            if cell.presence in PRESENT_STATES:
                out.setdefault(bank, set()).add(model_id)
    return out


def presence_pattern(decomp: BankDecomposition) -> tuple[bool, ...]:
    """The model's 8-bank present/absent pattern, banks in `Bank` order — the config_surprise key.
    'present' here is a decided position (known/interpolated); every other state is not-present."""
    return tuple(
        decomp.cells[b.value].presence in PRESENT_STATES for b in Bank
    )


def corpus_patterns(
    decompositions: dict[str, BankDecomposition],
) -> tuple[dict[tuple[bool, ...], int], int]:
    """Corpus frequencies of the presence pattern: ({pattern: count}, total). Computed once (§13)."""
    counts: dict[tuple[bool, ...], int] = {}
    for decomp in decompositions.values():
        pat = presence_pattern(decomp)
        counts[pat] = counts.get(pat, 0) + 1
    return counts, len(decompositions)


def config_surprise(
    pattern: tuple[bool, ...], counts: dict[tuple[bool, ...], int], total: int
) -> float:
    """−log P(pattern | corpus). 0.0 for an unseen pattern or an empty corpus (no claim). A rarer
    pattern is more surprising (larger)."""
    count = counts.get(pattern, 0)
    if count == 0 or total == 0:
        return 0.0
    return -math.log(count / total)


def spread_expected(
    graph: ModelGraph,
    seeds_by_bank: dict[str, set[str]],
    decay: float = 0.7,
    threshold: float = 0.15,
    max_depth: int = 3,
) -> dict[str, dict[str, float]]:
    """Per bank, the SELF-EXCLUDED neighbourhood field via a source-tracking spread (R22).

    Each activation carries the seed it originated from. Best-first per (node, origin), with the same
    decay / threshold / max_depth shape as `spread_from_core` (which stays unchanged — this is the
    coherence variant). A model's expected-B is the best activation that reaches it from an origin
    OTHER than itself, so its own seed (and the reflections of its own seed, which carry its origin)
    never corroborate its own position — the bounce-back is excluded exactly. Only 'model' nodes get
    an expected entry (org/anchor nodes are the bipartite path between models, not subjects).
    Returns {model_id: {bank: expected}}."""
    import heapq

    adj = graph.adjacency
    w_max = max((w for outs in adj.values() for w in outs.values()), default=1.0) or 1.0
    expected: dict[str, dict[str, float]] = {}
    for bank, seed in seeds_by_bank.items():
        if not seed:
            continue
        best: dict[tuple[str, str], float] = {}
        heap: list[tuple[float, int, str, str]] = []
        for s in seed:
            best[(s, s)] = 1.0
            heapq.heappush(heap, (-1.0, 0, s, s))
        while heap:
            neg_act, depth, node, origin = heapq.heappop(heap)
            act = -neg_act
            if act < best.get((node, origin), 0.0) or depth >= max_depth:
                continue
            for nbr, w in adj.get(node, {}).items():
                nxt = act * decay * (w / w_max)
                if nxt < threshold:
                    continue
                if nxt > best.get((nbr, origin), 0.0):
                    best[(nbr, origin)] = nxt
                    heapq.heappush(heap, (-nxt, depth + 1, nbr, origin))
        for (node, origin), act in best.items():
            if origin == node or graph.node_kind.get(node) != "model":
                continue
            cur = expected.setdefault(node, {})
            if act > cur.get(bank, 0.0):
                cur[bank] = act
    return expected


def known_signed_seeds(
    decompositions: dict[str, "BankDecomposition"],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Per bank, the KNOWN present seeds split by sign: (positive, negative). Only a 'known' present
    cell seeds the neighbourhood consensus — an interpolated position is too weak to defeat (R23)."""
    pos: dict[str, set[str]] = {}
    neg: dict[str, set[str]] = {}
    for model_id, decomp in decompositions.items():
        for bank, cell in decomp.cells.items():
            if cell.presence != "known":
                continue
            if cell.sign == 1:
                pos.setdefault(bank, set()).add(model_id)
            elif cell.sign == -1:
                neg.setdefault(bank, set()).add(model_id)
    return pos, neg


def coherence_relation(
    own_present: bool,
    own_positive: bool,
    nbr_pos: bool,
    nbr_neg: bool,
    own_known: bool,
) -> str:
    """A bank's relation to its known neighbourhood (R19/R23). Pure bool×5 -> str.

    'none' — the model does not assert this bank. 'additive' — the known neighbourhood is silent on it
    (a standout; the valuable disagreement). 'agree' — the neighbourhood's sign matches own
    (corroborated; exactly one of nbr_pos/nbr_neg is set here). A contradiction (opposite sign) is
    'overruled' when own is interpolated (the known neighbourhood defeats the weak claim), else
    'unsettled'. A neighbourhood split both ways is 'unsettled'."""
    if not own_present:
        return "none"
    if not nbr_pos and not nbr_neg:
        return "additive"
    if nbr_pos and nbr_neg:
        return "unsettled"
    if nbr_pos == own_positive:
        return "agree"
    if not own_known:
        return "overruled"
    return "unsettled"


@dataclass(frozen=True)
class CoherenceReading:
    model_id: str
    relations: dict[str, str]   # bank -> relation (agree/additive/overruled/unsettled/none)
    config_surprise: float


def coherence_reading(
    decomp: "BankDecomposition",
    expected_pos: dict[str, float],
    expected_neg: dict[str, float],
    surprise: float,
) -> CoherenceReading:
    """One model's coherence: each bank's relation to its known neighbourhood + the config surprise.
    `expected_pos`/`expected_neg` are this model's known-seeded signed spreads (self-excluded).
    A neighbourhood is 'present' in a bank when it passed any signed activation (> 0)."""
    relations: dict[str, str] = {}
    for bank, cell in decomp.cells.items():
        relations[bank] = coherence_relation(
            cell.presence in ("known", "interpolated"),
            cell.sign == 1,
            expected_pos.get(bank, 0.0) > 0.0,
            expected_neg.get(bank, 0.0) > 0.0,
            cell.presence == "known",
        )
    return CoherenceReading(
        model_id=decomp.model_id, relations=relations, config_surprise=surprise
    )


def coherence_readings(
    graph: ModelGraph, decompositions: dict[str, BankDecomposition]
) -> dict[str, CoherenceReading]:
    """The whole-corpus coherence: known-seeded signed spreads, config_surprise frequencies, then a
    reading per model. The primary cross-bank coherence value (R20/R23). Dormant until the re-read
    (no known positions -> every relation 'none'/'additive', surprise over the all-absent pattern)."""
    pos_seeds, neg_seeds = known_signed_seeds(decompositions)
    expected_pos = spread_expected(graph, pos_seeds)
    expected_neg = spread_expected(graph, neg_seeds)
    counts, total = corpus_patterns(decompositions)
    out: dict[str, CoherenceReading] = {}
    for model_id, decomp in decompositions.items():
        out[model_id] = coherence_reading(
            decomp,
            expected_pos.get(model_id, {}),
            expected_neg.get(model_id, {}),
            config_surprise(presence_pattern(decomp), counts, total),
        )
    return out

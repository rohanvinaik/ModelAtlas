"""Pure reachability measures over a model graph's adjacency (T-Q2a).

The measures take a plain adjacency, the ``{node: {neighbour: weight}}`` shape of
``ModelGraph.adjacency`` (``dict[str, dict[str, float]]``). ``reachable``, ``coverage`` and
``articulation_points`` take any ``Mapping[str, Collection[str]]``. The connectivity measures read
only the neighbour keys and ignore the edge weights; ``pagerank`` and ``spread_from_core`` read the
weights. There is no database and no I/O here. The measures do not import ``ModelGraph``; only the
graph-facing assembly at the end of this module (T-Q2b2) does.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from .graph import ModelGraph


def reachable(adj: Mapping[str, Collection[str]], start: str) -> set[str]:
    """Forward-reachable set of `start`, excluding `start` itself. Iterative, cycle-safe (the
    visit order is unspecified; the returned set is the same under any order)."""
    seen: set[str] = set()
    frontier = list(adj.get(start, {}))
    while frontier:
        node = frontier.pop()
        if node in seen:
            continue
        seen.add(node)
        frontier.extend(adj.get(node, {}))
    seen.discard(start)
    return seen


def _all_nodes(adj: Mapping[str, Collection[str]]) -> set[str]:
    return set(adj) | {t for outs in adj.values() for t in outs}


def coverage(adj: Mapping[str, Collection[str]]) -> dict[str, int]:
    """κ per node = size of its forward-reachable set."""
    return {n: len(reachable(adj, n)) for n in _all_nodes(adj)}


def marginal_coverage(adj: dict[str, dict[str, float]], node: str, selected: list[str]) -> int:
    """κ(v|S) = |reachable(v) \\ (⋃ reachable(s) ∪ S)|. selected empty → κ(v|∅) = |reachable(v)|."""
    covered: set[str] = set()
    for s in selected:
        covered |= reachable(adj, s)
        covered.add(s)
    return len(reachable(adj, node) - covered)


def components(adj: dict[str, dict[str, float]]) -> list[set[str]]:
    """Weakly-connected components (edges read undirected). Iterative, cycle-safe. The component
    SETS are canonical; their list ORDER is unspecified — consumers must not depend on it."""
    nodes = _all_nodes(adj)
    undirected: dict[str, set[str]] = {n: set() for n in nodes}
    for src, outs in adj.items():
        for dst in outs:
            undirected[src].add(dst)
            undirected[dst].add(src)
    seen: set[str] = set()
    out: list[set[str]] = []
    for n in nodes:
        if n in seen:
            continue
        comp: set[str] = set()
        frontier = [n]
        while frontier:
            cur = frontier.pop()
            if cur in comp:
                continue
            comp.add(cur)
            frontier.extend(undirected.get(cur, ()))
        seen |= comp
        out.append(comp)
    return out


def is_bridge(adj: dict[str, dict[str, float]], source: str, target: str) -> bool:
    """Whether `source` and `target` lie in different weakly-connected components."""
    comps = components(adj)
    home = {n: i for i, c in enumerate(comps) for n in c}
    a, b = home.get(source), home.get(target)
    return a is not None and b is not None and a != b


def pagerank(
    adj: dict[str, dict[str, float]],
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Weighted PageRank by power iteration. A node whose out-weights sum to 0 is dangling
    (its mass is redistributed uniformly), never a division by zero."""
    nodes = _all_nodes(adj)
    n = len(nodes)
    if n == 0:
        return {}
    out_w: dict[str, float] = {}
    for m, outs in adj.items():
        s = sum(outs.values())
        if s > 0:
            out_w[m] = s
    pr = {x: 1.0 / n for x in nodes}
    for _ in range(max_iter):
        new = {x: (1.0 - damping) / n for x in nodes}
        dangling = damping * sum(pr[m] for m in nodes if m not in out_w) / n
        for x in nodes:
            new[x] += dangling
        for m, outs in adj.items():
            if m in out_w:
                share = damping * pr[m] / out_w[m]
                for nbr, w in outs.items():
                    new[nbr] += share * w
        delta = sum(abs(new[x] - pr[x]) for x in nodes)
        pr = new
        if delta < tol:
            break
    return pr


def articulation_points(adj: Mapping[str, Collection[str]]) -> set[str]:
    """Cut vertices of `adj` read UNDIRECTED: a node whose removal disconnects part of its
    neighbourhood. Self-loops are not neighbours. A node with <2 neighbours is never a cut vertex.
    The verdict is independent of which neighbour the reach starts from, so the result is
    deterministic."""
    nodes = _all_nodes(adj)
    g: dict[str, set[str]] = {x: set() for x in nodes}
    for u, outs in adj.items():
        for v in outs:
            if v != u:  # a self-loop is not a neighbour
                g[u].add(v)
                g[v].add(u)

    def reach_without(start: str, removed: str) -> set[str]:
        seen = {start}
        stack = [start]
        while stack:
            x = stack.pop()
            for y in g[x]:
                if y != removed and y not in seen:
                    seen.add(y)
                    stack.append(y)
        return seen

    aps: set[str] = set()
    for node, nbrs in g.items():
        if len(nbrs) < 2:
            continue
        nbr_list = list(nbrs)
        reach0 = reach_without(nbr_list[0], node)
        if any(m not in reach0 for m in nbr_list[1:]):
            aps.add(node)
    return aps


def spread_from_core(
    adj: dict[str, dict[str, float]],
    seed: set[str],
    decay: float = 0.7,
    threshold: float = 0.15,
    max_depth: int = 3,
) -> dict[str, float]:
    """Best-first decayed spread from `seed` (each seeded at 1.0). The per-hop transfer is
    `current * decay * (edge_weight / w_max)`, where `w_max` is the largest edge weight in the
    graph — so the transfer multiplier is at most `decay < 1` and activation STRICTLY decays
    (a seed is never lifted above its 1.0). Keeps the MAX activation per node, cuts below
    `threshold`, stops a path at `max_depth` hops. `decay^hops`-style degrees-to-the-core."""
    import heapq

    w_max = max((w for outs in adj.values() for w in outs.values()), default=1.0)
    if w_max <= 0:
        w_max = 1.0
    activation: dict[str, float] = {}
    heap: list[tuple[float, int, str]] = []
    for s in seed:
        activation[s] = 1.0
        heapq.heappush(heap, (-1.0, 0, s))
    while heap:
        neg_act, depth, node = heapq.heappop(heap)
        act = -neg_act
        if act < activation.get(node, 0.0) or depth >= max_depth:
            continue
        for nbr, w in adj.get(node, {}).items():
            nxt = act * decay * (w / w_max)
            if nxt < threshold:
                continue
            if nxt > activation.get(nbr, 0.0):
                activation[nbr] = nxt
                heapq.heappush(heap, (-nxt, depth + 1, nbr))
    return activation


@dataclass(frozen=True)
class SignificanceChannels:
    reach: int          # κ (coverage, T-Q2a)
    lineage_reach: int  # κ, lineage edges read both ways; > 0 is the lineage corroboration (R13)
    activation: float   # core-proximity (spread_from_core)
    pagerank: float
    is_bridge: bool     # cut vertex of the lineage subgraph

@dataclass(frozen=True)
class GraphStats:
    kappa_lo: int        # 33rd pct of positive reach
    kappa_hi: int        # 67th pct of positive reach
    activation_top: float  # 75th pct of positive activation
    pagerank_top: float    # 75th pct of positive pagerank


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile of an already-sorted list; 0.0 for empty."""
    if not sorted_vals:
        return 0.0
    i = min(int(q * len(sorted_vals)), len(sorted_vals) - 1)
    return sorted_vals[i]


def lineage_subgraph(graph: ModelGraph) -> dict[str, set[str]]:
    """The model->model edges only (both endpoints are 'model' nodes — by T-Q1 exactly the
    lineage edges). Articulation points run over this, not the hub-collapsed full graph."""
    out: dict[str, set[str]] = {}
    for u, nbrs in graph.adjacency.items():
        if graph.node_kind.get(u) != "model":
            continue
        tgts = {v for v in nbrs if graph.node_kind.get(v) == "model"}
        if tgts:
            out[u] = tgts
    return out


def live_core_seed(graph: ModelGraph, percentile: float = 0.99) -> set[str]:
    """The 'model' and 'org' nodes whose degree is at/above the `percentile` of the degree
    distribution over those nodes (read off the graph, no hand-curation). Anchors are not seeds."""
    nodes = [n for n in graph.nodes if graph.node_kind.get(n) in ("model", "org")]
    if not nodes:
        return set()
    degs = sorted(len(graph.adjacency.get(n, {})) for n in nodes)
    cutoff = degs[min(int(percentile * len(degs)), len(degs) - 1)]
    return {n for n in nodes if len(graph.adjacency.get(n, {})) >= cutoff}


def reach_band_of(reach: int, kappa_lo: int, kappa_hi: int) -> str:
    """κ base band. reach 0 -> dead; else terciles."""
    if reach == 0:
        return "dead"
    if reach <= kappa_lo:
        return "low"
    if reach <= kappa_hi:
        return "mid"
    return "high"


def significance_band(
    reach_band: str,
    is_bridge: bool,
    is_seed: bool,
    activation_high: bool,
    pagerank_high: bool,
    has_lineage: bool,
) -> str:
    """The depth rule (R13), a pure decision over str + bools. Returns 'dead'|'low'|'mid'|'high'.

    κ sets the base band (`reach_band`); a label outside the four falls to the dead floor. A
    warranted bridge forces the top band. Activation raises one band by core-proximity, EXCEPT a
    seed's own activation never raises its own band (anti-double-count). PageRank raises one band
    ONLY with lineage corroboration (`has_lineage`: a lineage edge in either direction), so a
    publisher hub's PageRank, which has no lineage behind it, does not raise."""
    labels = ["dead", "low", "mid", "high"]
    rank = {"dead": 0, "low": 1, "mid": 2, "high": 3}
    if is_bridge:
        return "high"
    idx = rank.get(reach_band, 0)
    if activation_high and not is_seed:  # core-proximity (R9); the seed's own activation is excluded
        idx = min(idx + 1, 3)
    if pagerank_high and has_lineage:  # PageRank amplifies only real model-to-model structure (R13)
        idx = min(idx + 1, 3)
    return labels[idx]


def band_of(chan: SignificanceChannels, stats: GraphStats, is_seed: bool) -> str:
    """Shell: derive the str/bool inputs from the channels + stats, call the pure decision.
    A value of 0.0 is never high, whatever the cut."""
    activation_high = chan.activation > 0.0 and chan.activation >= stats.activation_top
    pagerank_high = chan.pagerank > 0.0 and chan.pagerank >= stats.pagerank_top
    return significance_band(
        reach_band_of(chan.reach, stats.kappa_lo, stats.kappa_hi),
        chan.is_bridge,
        is_seed,
        activation_high,
        pagerank_high,
        chan.lineage_reach > 0,
    )


def measure_significance(
    graph: ModelGraph,
) -> tuple[dict[str, SignificanceChannels], GraphStats, set[str]]:
    """Compute each whole-graph pass once, never per model: coverage over the full graph (reach)
    and over the undirected lineage graph (lineage_reach), pagerank, spread_from_core and
    articulation points. Assemble a SignificanceChannels per 'model' node; the GraphStats cuts are
    read off the positive measured values."""
    adj = graph.adjacency
    cov = coverage(adj)
    pr = pagerank(adj)
    seed = live_core_seed(graph)
    act = spread_from_core(adj, seed)
    lin_adj = lineage_subgraph(graph)
    # Lineage is read both ways: a base that only receives fine_tuned_from edges is real
    # model-to-model structure, so its reach counts the links that arrive at it too.
    undirected_lin: dict[str, set[str]] = {}
    for u, tgts in lin_adj.items():
        for v in tgts:
            undirected_lin.setdefault(u, set()).add(v)
            undirected_lin.setdefault(v, set()).add(u)
    lin_cov = coverage(undirected_lin)
    arts = articulation_points(lin_adj)
    channels: dict[str, SignificanceChannels] = {}
    for n in graph.nodes:
        if graph.node_kind.get(n) != "model":
            continue
        channels[n] = SignificanceChannels(
            reach=cov.get(n, 0),
            lineage_reach=lin_cov.get(n, 0),
            activation=act.get(n, 0.0),
            pagerank=pr.get(n, 0.0),
            is_bridge=n in arts,
        )
    pos_reach = sorted(float(c.reach) for c in channels.values() if c.reach > 0)
    pos_act = sorted(c.activation for c in channels.values() if c.activation > 0)
    pos_pr = sorted(c.pagerank for c in channels.values() if c.pagerank > 0)
    stats = GraphStats(
        kappa_lo=int(_percentile(pos_reach, 1 / 3)),
        kappa_hi=int(_percentile(pos_reach, 2 / 3)),
        activation_top=_percentile(pos_act, 0.75),
        pagerank_top=_percentile(pos_pr, 0.75),
    )
    return channels, stats, seed


SURPRISE_KEY = "surprise"
"""The model_metadata key under which the derive pass stores a model's surprise (a float)."""

SIGNIFICANCE_KEY = "significance"
"""The model_metadata key under which the derive pass stores a model's significance weight (a float): its
reach κ (`SignificanceChannels.reach`) as a float. navigate reads it as the κ_sem weight. A model with no
stored significance weighs 1.0 (absent is unknown); a stored zero weighs 0.0 (a known insignificant model)."""


def surprise(warranted_anchors: set[str], idf: dict[str, float]) -> float:
    """−log P of a model's warranted anchors under the corpus path law (SIGNIFICANCE_WEIGHTING §1).
    `idf(a) = log(N/df) = −log P(a)`, so under anchor-independence the surprise is the sum. Over
    WARRANTED anchors only (T-A3); 0.0 for a model with none (missing evidence is not a 'no')."""
    return float(sum(idf.get(a, 0.0) for a in warranted_anchors))

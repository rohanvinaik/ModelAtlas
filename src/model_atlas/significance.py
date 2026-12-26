"""Pure reachability measures over a model graph's adjacency (T-Q2a).

Each measure takes a plain ``adj: dict[str, dict[str, float]]``, the ``{node: {neighbour:
weight}}`` shape of ``ModelGraph.adjacency``. They iterate the neighbour keys and ignore
the edge weights. There is no database and no I/O here, and this module does not import
``ModelGraph``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping


def reachable(adj: dict[str, dict[str, float]], start: str) -> set[str]:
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


def coverage(adj: dict[str, dict[str, float]]) -> dict[str, int]:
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

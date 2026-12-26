"""Pure reachability measures over a model graph's adjacency (T-Q2a).

Each measure takes a plain ``adj: dict[str, dict[str, float]]``, the ``{node: {neighbour:
weight}}`` shape of ``ModelGraph.adjacency``. They iterate the neighbour keys and ignore
the edge weights. There is no database and no I/O here, and this module does not import
``ModelGraph``.
"""

from __future__ import annotations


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


def _all_nodes(adj: dict[str, dict[str, float]]) -> set[str]:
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

"""Read-only residual census over frozen observations. Export one JSON line per model."""

from __future__ import annotations

import argparse
import json
import zlib
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .acquisition.observation import Observation
from .acquisition.store import MANIFEST_NAME, latest_entries, read_entry
from .cards.residual import PlacementResidual
from .cards.semantic_read import READER_VERSION
from .config import OBSERVATION_STORE_DIR
from .extraction.pipeline import build_placement
from .sources.context import observation_context, observation_stamp


def _json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _shape(gap: PlacementResidual) -> dict[str, Any]:
    record = gap.structure.get("record") or {}
    body = record.get("body") or {}
    gov = gap.structure.get("governance") or {}
    return {
        "reason": gap.reason,
        "reader_reason": gap.structure.get("reader_reason"),
        "bank": gap.bank,
        "kind": record.get("kind") or record.get("class"),
        "predicate": body.get("predicate"),
        "polarity": body.get("polarity"),
        "modality": body.get("modality"),
        "scope": record.get("scope"),
        "roles": [op["role"] for op in record.get("operands", [])],
        "functions": gov.get("functions", []),
        "concepts": gap.structure["concepts"],
        "property": gap.fact.property if gap.fact else None,
        "measurement_role": gap.fact.role if gap.fact else None,
        "unit": gap.fact.unit if gap.fact else None,
        "exactness": gap.fact.exactness if gap.fact else None,
    }


def _families(
    parents: dict[str, set[str]],
) -> Iterator[tuple[str, list[str], list[str]]]:
    """Weak components include missing parents. Preserve every root of a merge and tolerate cycles."""
    adjacent: dict[str, set[str]] = defaultdict(set)
    for child, bases in parents.items():
        adjacent[child].update(bases)
        for base in bases:
            adjacent[base].add(child)
    seen: set[str] = set()
    families = []
    for start in sorted(adjacent):
        if start in seen:
            continue
        members: set[str] = set()
        todo = [start]
        while todo:
            node = todo.pop()
            if node not in members:
                members.add(node)
                todo.extend(adjacent[node] - members)
        seen.update(members)
        roots = sorted(m for m in members if not parents.get(m))
        families.append(
            (
                roots[0] if roots else min(members),
                roots,
                sorted(m for m in members if m in parents),
            )
        )
    yield from sorted(families)


def census(observations: Iterable[Observation]) -> Iterator[dict[str, Any]]:
    """Each model occurs once. Hold compressed reports until all connecting edges are known."""
    parents: dict[str, set[str]] = {}
    payloads: dict[str, bytes] = {}
    for observation in observations:
        ctx = observation_context(observation)
        model_id = ctx.model_input.model_id
        if model_id in parents:
            raise ValueError(f"duplicate observation for {model_id}")
        stamp = observation_stamp(observation)
        placement = build_placement(ctx, stamp)
        parents[model_id] = {
            i["key"]["target_id"]
            for i in placement.items
            if i["table"] == "model_links"
        }
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for gap in placement.residuals:
            grouped[_json(_shape(gap))].append(gap.data())
        payloads[model_id] = zlib.compress(
            _json(
                {
                    "schema": "model-atlas.residual-census/1",
                    "model_id": model_id,
                    "sha": observation.sha,
                    "captured_at": stamp,
                    "readme_present": "README.md" in observation.artifacts.files,
                    "geometry_version": placement.interpretations.geometry_version,
                    "theory_version": placement.interpretations.object_theory_version,
                    "parents": sorted(parents[model_id]),
                    "groups": [
                        {
                            "shape": json.loads(key),
                            "count": len(entries),
                            "records": entries,
                        }
                        for key, entries in sorted(grouped.items())
                    ],
                }
            ).encode(),
            level=1,
        )
    for family, roots, members in _families(parents):
        for model_id in members:
            report = json.loads(zlib.decompress(payloads.pop(model_id)))
            yield {"family": family, "observed_roots": roots, **report}


def write_census(
    observations: Iterable[Observation], root: Path, output: Path, *, generation: str | None = None
) -> int:
    """The only write is exclusive creation of the requested export outside the capture store."""
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("choose an export outside the capture store")
    count = 0
    with output.open("x", encoding="utf-8", newline="\n") as sink:
        for row in census(observations):
            if generation is not None:
                row.update(observation_generation=generation, reader_version=READER_VERSION)
            sink.write(_json(row) + "\n")
            count += 1
    return count


def export_census(root: Path, output: Path, *, limit: int | None = None) -> int:
    """Ad hoc store inspection. Release exports supply their own exact selection to write_census."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if not (root / MANIFEST_NAME).is_file():
        raise FileNotFoundError(root / MANIFEST_NAME)
    entries = [e for e in latest_entries(root) if e.sealed and e.sha][:limit]
    return write_census((read_entry(e, root=root) for e in entries), root, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=OBSERVATION_STORE_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    export_census(args.store, args.output, limit=args.limit)


if __name__ == "__main__":
    main()

"""Stream a discovery listing once. The membership file commits the listing for restarts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .discovery import DiscoveredModel, MembershipManifest, MembershipPolicy, resolve_membership


def inventory(
    directory: Path, rows: Iterator[DiscoveredModel], policy: MembershipPolicy, filters: dict[str, Any] | None
) -> tuple[list[str], MembershipManifest]:
    directory.mkdir(parents=True, exist_ok=True)
    boundary = directory / "membership.json"
    if boundary.exists():
        saved = json.loads(boundary.read_text(encoding="utf-8"))
        if saved["policy"] != asdict(policy) or saved["filters"] != (filters or {}):
            raise ValueError("membership policy or discovery filters changed within a generation")
        admitted = saved.pop("admitted")
        saved.update(policy=policy, time=datetime.fromisoformat(saved["time"]))
        return admitted, MembershipManifest(**saved)

    partial = directory / "inventory.partial"

    def recorded() -> Iterator[DiscoveredModel]:
        with partial.open("w", encoding="utf-8") as stream:
            for row in rows:
                if not row.model_id:
                    raise ValueError("discovery returned a repository without an id")
                data = asdict(row)
                data["discovered_at"] = datetime.now(timezone.utc).isoformat()
                stream.write(json.dumps(data, default=datetime.isoformat, ensure_ascii=False) + "\n")
                yield row

    admitted, manifest = resolve_membership(recorded(), policy, filters=filters)
    if len(set(admitted)) != len(admitted):
        raise ValueError("duplicate admitted model in discovery")
    partial.replace(directory / "inventory.jsonl")
    tmp = boundary.with_suffix(".partial")
    tmp.write_text(json.dumps({**manifest.to_dict(), "admitted": admitted}), encoding="utf-8")
    tmp.replace(boundary)
    return admitted, manifest

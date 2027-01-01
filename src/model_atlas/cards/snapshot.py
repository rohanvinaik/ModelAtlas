"""Versioned symbolic position snapshots stored as a single model_metadata value.

Every joint row is an alternative, every column a bank. Union reconstructs
marginals. Keep geometry once per bank so the snapshot remains interpretable
even after the seed changes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from ..cell import PositionCell
from ..contract import Bank
from .geometry import (
    BankGeometry,
    Box,
    Constituent,
    Graph,
    GraphPart,
    Magnitude,
    Mask,
    Membership,
    NavigationRule,
    Part,
    Path,
    PathNode,
    Region,
    SetPart,
)
from .project import Interpretations, ObjectJoint

SNAPSHOT_KEY = "card_position_cell"
SNAPSHOT_VERSION = 1


@dataclass(frozen=True)
class Snapshot:
    model_id: str
    captured_at: str
    reader_version: str
    object_theory_version: str
    geometry_version: str
    joints: tuple[ObjectJoint, ...]

    def joint(self, object_id: str) -> ObjectJoint | None:
        return next((j for j in self.joints if j.object == object_id), None)


def _json(data: object) -> str:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _geometry(g: BankGeometry) -> dict[str, Any]:
    return {
        "version": g.geometry_version,
        "bank": g.bank,
        "bipolar": g.bipolar,
        "navigation": asdict(g.navigation) if g.navigation else None,
        "axes": [{"type": type(c).__name__, **asdict(c)} for c in g.constituents],
    }


def _axis(data: dict[str, Any]) -> Constituent:
    key = data["id"]
    kind = data["type"]
    if kind == "Magnitude":
        return Magnitude(
            key,
            tuple(data["points"]),
            data["reference"],
            data["open_low"],
            data["open_high"],
            tuple(data["boundaries"]),
        )
    if kind == "Membership":
        return Membership(key, tuple(data["names"]), data["open"])
    if kind == "Path":
        return Path(key, tuple(PathNode(**n) for n in data["nodes"]), data["open"])
    if kind == "Graph":
        return Graph(key, tuple(data["relations"]), data["distance"])
    raise ValueError("unknown geometry constituent")


def _read_geometry(data: dict[str, Any]) -> BankGeometry:
    nav = data["navigation"]
    rule = (
        NavigationRule(nav["kind"], tuple(nav["targets"]), nav["reference"])
        if nav
        else None
    )
    return BankGeometry(
        data["version"],
        tuple(_axis(x) for x in data["axes"]),
        data["bipolar"],
        Bank(data["bank"]) if data["bank"] else None,
        rule,
    )


def _part(part: Part) -> dict[str, Any]:
    if isinstance(part, Mask):
        return {"points": sorted(part.points), "beyond": sorted(part.beyond)}
    if isinstance(part, SetPart):
        return {"required": sorted(part.required), "excluded": sorted(part.excluded)}
    return {
        "witnesses": sorted(part.witnesses),
        "excluded": sorted(part.excluded),
        "lo": part.lo,
        "hi": part.hi,
    }


def _read_part(axis: Constituent, data: dict[str, Any]) -> Part:
    if isinstance(axis, (Magnitude, Path)):
        return Mask(frozenset(data["points"]), frozenset(data["beyond"]))
    if isinstance(axis, Membership):
        return SetPart(frozenset(data["required"]), frozenset(data["excluded"]))
    return GraphPart(
        frozenset((r, v) for r, v in data["witnesses"]),
        frozenset((r, v) for r, v in data["excluded"]),
        data["lo"],
        data["hi"],
    )


def region_data(region: Region) -> list[dict[str, Any]]:
    return sorted(
        (
            {"silent": box.silent, "parts": [[k, _part(p)] for k, p in box.parts]}
            for box in region.boxes
        ),
        key=_json,
    )


def _read_cell(g: BankGeometry, boxes: list[dict[str, Any]]) -> PositionCell:
    decoded: set[Box] = set()
    for box in boxes:
        parts = tuple((k, _read_part(g.constituent(k), p)) for k, p in box["parts"])
        if tuple(k for k, _ in parts) != (
            () if box["silent"] else tuple(c.id for c in g.constituents)
        ):
            raise ValueError("incomplete cell")
        decoded.add(Box(parts, box["silent"]))
    return PositionCell(g, Region(g.geometry_version, frozenset(decoded)))


def encode_snapshot(
    model_id: str,
    captured_at: str,
    reader_version: str,
    result: Interpretations,
) -> str:
    geometry: dict[Bank, BankGeometry] = {}
    joints = []
    for j in result.joints:
        rows = []
        for row in j.rows:
            for bank, cell in zip(j.banks, row, strict=True):
                if geometry.setdefault(bank, cell.geometry) != cell.geometry:
                    raise ValueError("inconsistent bank geometry")
            rows.append([region_data(cell.region) for cell in row])
        joints.append({"object": j.object, "banks": j.banks, "rows": rows})
    return _json(
        {
            "version": SNAPSHOT_VERSION,
            "model_id": model_id,
            "captured_at": captured_at,
            "reader_version": reader_version,
            "object_theory_version": result.object_theory_version,
            "geometry_version": result.geometry_version,
            "geometry": {k: _geometry(g) for k, g in geometry.items()},
            "joints": joints,
        }
    )


def decode_snapshot(value: str) -> Snapshot:
    raw = json.loads(value)
    if raw["version"] != SNAPSHOT_VERSION:
        raise ValueError("unsupported card position snapshot")
    geometry = {Bank(k): _read_geometry(v) for k, v in raw["geometry"].items()}
    joints = []
    for j in raw["joints"]:
        banks = tuple(Bank(b) for b in j["banks"])
        rows = tuple(
            tuple(
                _read_cell(geometry[b], boxes)
                for b, boxes in zip(banks, row, strict=True)
            )
            for row in j["rows"]
        )
        joints.append(ObjectJoint(j["object"], banks, rows))
    return Snapshot(
        raw["model_id"],
        raw["captured_at"],
        raw["reader_version"],
        raw["object_theory_version"],
        raw["geometry_version"],
        tuple(joints),
    )

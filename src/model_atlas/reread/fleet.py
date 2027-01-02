"""Coordinator for SquishOS schedule jobs. A shard is one blocking clearinghouse submission."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import huggingface_hub

from ..acquisition import observation
from ..cards.semantic_read import READER_VERSION
from .acquisition import AcquireOutcome, persist
from .ledger import CorpusIncompleteError
from .nodes import _COST_SCHEMA


@dataclass(frozen=True)
class FleetDispatcher:
    """The scheduler stages the pinned checkout and venv. Workers never need the coordinator's filesystem."""

    store: Path
    history: Path
    checkout: Path
    commit: str
    node_path: str = "~/tools/infrastructure/ModelAtlas"

    def _job(self, operation: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        env = {"PYTHONPATH": "src", "HAMILTON_TELEMETRY_ENABLED": "false"}
        if operation == "interpret":
            env["HF_HUB_OFFLINE"] = "1"
        return {
            "schema": "fleet.schedule.job/1",
            "name": f"ModelAtlas-{operation}",
            "staging": {
                "schema": "fleet.stage/1",
                "repos": [
                    {
                        "name": "ModelAtlas",
                        "path": str(self.checkout.resolve()),
                        "commit": self.commit,
                        "node_path": self.node_path,
                        "venv": True,
                    }
                ],
            },
            "cwd": self.node_path,
            "env": env,
            "worker": {
                "kind": "batch",
                "argv": [
                    ".venv/bin/python",
                    "-m",
                    "model_atlas.reread.worker",
                    "--batch",
                    "{batch}",
                    "--out",
                    "{out}",
                ],
            },
            "params": {"operation": operation, "reader": READER_VERSION, "hub": huggingface_hub.__version__},
            "items": items,
        }

    def _submit(self, operation: str, items: list[dict[str, Any]]) -> Iterator[tuple[str, str | None, str]]:
        """Drain finished records even on a partial run. Payloads are transient, costs are durable."""
        if not items:
            return
        self.history.mkdir(parents=True, exist_ok=True)
        pending = {item["id"] for item in items}
        with TemporaryDirectory(dir=self.history) as work:
            job = Path(work) / "request.json"
            out = Path(work) / "result"
            job.write_text(json.dumps(self._job(operation, items)), encoding="utf-8")
            # schedule run submits to the clearinghouse and waits unless --detach is passed.
            process = subprocess.run(
                ["squishos-fleet", "schedule", "run", str(job), "--out", str(out)], check=False
            )
            with (self.history / f"{operation}.costs.jsonl").open("a", encoding="utf-8") as costs:
                for file in sorted((out / "records").glob("*.json")):
                    envelope = json.loads(file.read_text(encoding="utf-8"))
                    mid = envelope["id"]
                    if envelope["schema"] != _COST_SCHEMA or mid not in pending:
                        raise ValueError(f"unexpected fleet result for {mid}")
                    payload = envelope.pop("record")
                    cost = json.dumps(envelope)
                    print(cost, file=costs, flush=True)
                    if envelope["status"] == "done":
                        if not isinstance(payload, str) or json.loads(payload)["model_id"] != mid:
                            raise ValueError(f"wrong fleet payload for {mid}")
                        pending.remove(mid)
                        yield mid, payload, cost
                    else:
                        yield mid, None, cost
            if pending:
                raise CorpusIncompleteError(
                    f"fleet {operation} exited {process.returncode}, missing {len(pending)}: {sorted(pending)[:10]}"
                )
            process.check_returncode()

    def run(self, model_ids: list[str]) -> Iterator[AcquireOutcome]:
        items = [{"id": mid, "input": None, "size": 1} for mid in model_ids]
        for _, payload, _ in self._submit("acquire", items):
            if payload is not None:
                yield persist(observation.from_jsonl(payload), self.store)

    def interpret(self, observations: Iterable[observation.Observation]) -> Iterator[str]:
        items = []
        for obs in observations:
            line = observation.to_jsonl(obs)
            items.append({"id": obs.model_id, "input": line, "size": len(line)})
        for _, payload, cost in self._submit("interpret", items):
            yield cost
            if payload is not None:
                yield payload

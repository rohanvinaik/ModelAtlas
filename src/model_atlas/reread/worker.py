"""SquishOS batch worker. Its only output is one flushed fleet.schedule.line/1 per item."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import huggingface_hub

from .. import record
from ..acquisition import observation
from ..acquisition.acquire import acquire_one
from ..cards.semantic_read import READER_VERSION
from ..sources.huggingface import HuggingFaceAdapter
from .driver import interpret_one


def run_batch(batch: Path, out: Path) -> None:
    job = json.loads(batch.read_text(encoding="utf-8"))
    params = job["params"]
    if job["schema"] != "fleet.schedule.batch/1" or params["operation"] not in ("acquire", "interpret"):
        raise ValueError("unknown ModelAtlas batch")
    if params["reader"] != READER_VERSION or params["hub"] != huggingface_hub.__version__:
        raise ValueError("worker and coordinator versions differ")
    client = HuggingFaceAdapter() if params["operation"] == "acquire" else None
    with out.open("w", encoding="utf-8") as stream:
        for item in job["items"]:
            mid = item["id"]
            start = time.monotonic()
            if client is not None:
                payload = observation.to_jsonl(acquire_one(mid, client=client, root=None))
            else:
                obs = observation.from_jsonl(item["input"])
                if obs.model_id != mid:
                    raise ValueError(f"wrong observation for {mid}")
                payload = record.to_jsonl(interpret_one(obs))
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            line = {
                "schema": "fleet.schedule.line/1",
                "id": mid,
                "outcome": "done",
                "wall_s": time.monotonic() - start,
                "peak_rss_mb": rss / (1024**2 if sys.platform == "darwin" else 1024),
                "record": payload,
                "error": None,
            }
            print(json.dumps(line), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_batch(args.batch, args.out)

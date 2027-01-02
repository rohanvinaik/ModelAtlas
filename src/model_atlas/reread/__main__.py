"""Run ModelAtlas acquisition, interpretation, or both. Local interpretation needs only a frozen release."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from ..acquisition.discovery import MembershipPolicy
from ..sources.huggingface import HuggingFaceAdapter
from .fleet import FleetDispatcher
from .generation import Generation, local_records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("acquire", "interpret", "run", "census"):
        p = stages.add_parser(name)
        p.add_argument("--root", required=True, type=Path, help="product directory serving network.db")
        p.add_argument("--generation", required=True)
        if name == "census":
            p.add_argument("--output", type=Path, required=True)
            continue
        p.add_argument("--shard-size", type=int, required=True)
        if name in ("run", "acquire"):
            p.add_argument("--min-likes", type=int, required=True)
            p.add_argument("--halt-unreachable-rate", type=float, required=True)
            p.add_argument("--halt-min-n", type=int, default=50)
        if name in ("run", "interpret"):
            p.add_argument("--min-score", type=float, required=True)
            p.add_argument("--baseline", type=Path)
            p.add_argument("--explanation", help="reason for ranking changes versus baseline")
        if name == "interpret":
            p.add_argument("--local", action="store_true", help="disconnected rebuild without SquishOS")
    args = parser.parse_args(argv)
    generation = Generation(args.root.resolve(), args.generation)
    if args.stage == "census":
        generation.export_census(args.output)
        return
    if args.shard_size < 1 or not 0 <= getattr(args, "min_score", 0) <= 1:
        parser.error("shard size must be positive and minimum score between zero and one")
    dispatch = local_records
    if not getattr(args, "local", False):
        repo = Path(__file__).resolve().parents[3]
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        fleet = FleetDispatcher(generation.store, generation.directory, repo, commit)
        dispatch = fleet.interpret
        if args.stage in ("run", "acquire"):
            generation.acquire(
                HuggingFaceAdapter(),
                MembershipPolicy(min_likes=args.min_likes),
                fleet,
                shard_size=args.shard_size,
                halt_min_n=args.halt_min_n,
                halt_unreachable_rate=args.halt_unreachable_rate,
            )
            print(generation.directory / "release.json")
    if args.stage in ("run", "interpret"):
        generation.rebuild(
            shard_size=args.shard_size,
            min_score=args.min_score,
            dispatch=dispatch,
            baseline=args.baseline,
            explanation=args.explanation,
        )
        print(generation.network.resolve())


if __name__ == "__main__":
    main()

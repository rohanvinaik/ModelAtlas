"""acquire_one: fetch one model through the HF client, freeze it as an observation, and persist it (R45; audit-04 §C.1,
§C.2, §C.4, §C.5).

The remote acquisition unit. It makes one `fetch_model_info` call with FULL_EXPAND, then fetches each mandatory file
(config.json, README.md) and each companion the siblings list, all at the revision the metadata reported. It interprets
nothing: `fields` is the ModelInfo projection in JSON form, `metrics` holds the four counts with their windows, and every
probe records what HF answered. A reachability condition is recorded as data, never raised.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, overload

import huggingface_hub
from huggingface_hub import ModelInfo, constants
from huggingface_hub.repocard_data import ModelCardData

from model_atlas.acquisition.observation import (
    Artifact,
    ArtifactBlock,
    CallParams,
    MetadataBlock,
    Metric,
    Observation,
    Probe,
    Reachability,
    ReachabilityBlock,
    Window,
)
from model_atlas.acquisition.store import ManifestEntry, write_observation
from model_atlas.config import OBSERVATION_STORE_DIR
from model_atlas.sources.huggingface import FULL_EXPAND, ClientProbe, HuggingFaceAdapter

MANDATORY_FILES = ("config.json", "README.md")
COMPANION_FILES = (
    "adapter_config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)


def _json(value: Any) -> Any:
    """`value` in JSON form. A ModelCardData becomes its to_dict(). A dict keeps its items, which covers the library's
    dict-subclass sub-objects (SafeTensorsInfo, TransformersInfo, BlobLfsInfo). A list or tuple becomes a list. A datetime
    becomes its isoformat. Any other dataclass (RepoSibling, EvalResultEntry, InferenceProviderMapping) becomes its
    asdict(). A primitive, and any value of another type, passes unchanged: nothing is coerced, so a value with no JSON
    form fails at the write, in to_jsonl."""
    if isinstance(value, ModelCardData):
        return _json(value.to_dict())
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json(dataclasses.asdict(value))
    return value


def _fields(info: ModelInfo) -> dict[str, Any]:
    """The ModelInfo projection: every key the object holds, in JSON form. Every modelled attribute is present, its value
    or None when HF sent nothing or sent null. Each unmodelled key HF sent keeps its own name."""
    return {key: _json(value) for key, value in vars(info).items()}


def _metrics(info: ModelInfo) -> dict[str, Metric]:
    """The four counts, each with its window. A count HF did not supply is Metric(None, window), never 0."""
    return {
        "downloads": Metric(info.downloads, Window.ROLLING_30D),
        "downloads_all_time": Metric(info.downloads_all_time, Window.CUMULATIVE),
        "likes": Metric(info.likes, Window.CUMULATIVE),
        "trending_score": Metric(info.trending_score, Window.HF_COMPUTED),
    }


def _probe(probe: ClientProbe) -> Probe:
    """The record's Probe for one client probe. error_class is set only on the two failure states."""
    state = Reachability(probe.state)
    error_class: str | None = None
    if state in (Reachability.UNREACHABLE, Reachability.REPO_MISSING) and probe.exc is not None:
        error_class = type(probe.exc).__name__
    return Probe(state=state, error_class=error_class)


def _fetch(
    client: HuggingFaceAdapter,
    model_id: str,
    sha: str,
    names: list[str],
) -> tuple[dict[str, Artifact], dict[str, Probe]]:
    """Fetch each named file at the resolved revision. Returns the present files, by filename, and the probe of
    every file attempted, by filename."""
    files: dict[str, Artifact] = {}
    probes: dict[str, Probe] = {}
    for name in names:
        text, probe = client.fetch_artifact(model_id, name, revision=sha)
        probes[name] = _probe(probe)
        if text is not None:
            files[name] = Artifact(filename=name, revision=sha, text=text)
    return files, probes


def sealable(observation: Observation) -> bool:
    """A terminal access result, or a pinned model with an answer for both mandatory files."""
    metadata = observation.reachability.metadata.state
    files = observation.artifacts.files
    if metadata is Reachability.REPO_MISSING:
        return observation.sha is None and not files
    if metadata is not Reachability.PRESENT or not observation.sha:
        return False
    probes = observation.reachability.artifacts
    return all(
        name in probes
        and probes[name].state in (Reachability.PRESENT, Reachability.ABSENT)
        and (probes[name].state is Reachability.PRESENT) == (name in files)
        for name in MANDATORY_FILES
    ) and all(file.revision == observation.sha for file in files.values())


@overload
def acquire_one(model_id: str, *, client: HuggingFaceAdapter, root: None) -> Observation: ...


@overload
def acquire_one(
    model_id: str, *, client: HuggingFaceAdapter, root: Path = OBSERVATION_STORE_DIR
) -> ManifestEntry: ...


def acquire_one(
    model_id: str,
    *,
    client: HuggingFaceAdapter,
    root: Path | None = OBSERVATION_STORE_DIR,
) -> ManifestEntry | Observation:
    """Fetch and freeze one observation. With root=None return it to the owning writer (fleet transport).

    A reachability condition is recorded, never raised. When the metadata call returns no ModelInfo (repo-missing or
    unreachable), no file is fetched, the record's sha is None, and its metadata fields and metrics are empty.
    """
    info, mprobe = client.fetch_model_info(model_id, expand=FULL_EXPAND)
    metadata_probe = _probe(mprobe)
    sha: str | None
    files: dict[str, Artifact]
    probes: dict[str, Probe]
    if info is None:
        metadata = MetadataBlock(fields={}, metrics={})
        sha = None
        gated: bool | str | None = None
        private: bool | None = None
        disabled: bool | None = None
        files = {}
        probes = {}
    else:
        metadata = MetadataBlock(fields=_fields(info), metrics=_metrics(info))
        sha = info.sha if info.sha and info.sha.strip() else None
        gated, private, disabled = info.gated, info.private, info.disabled
        listed = {sibling.rfilename for sibling in info.siblings or []}
        names = [*MANDATORY_FILES, *(name for name in COMPANION_FILES if name in listed)]
        files, probes = _fetch(client, model_id, sha, names) if sha else ({}, {})
    observation = Observation(
        model_id=model_id,
        captured_at=datetime.now(timezone.utc),
        huggingface_hub_version=huggingface_hub.__version__,
        endpoint=constants.ENDPOINT,
        sha=sha,
        call_params=CallParams(expand=tuple(FULL_EXPAND), files_metadata=False, securityStatus=False),
        metadata=metadata,
        reachability=ReachabilityBlock(
            gated=gated,
            private=private,
            disabled=disabled,
            metadata=metadata_probe,
            artifacts=probes,
        ),
        artifacts=ArtifactBlock(files=files),
    )
    if root is None:
        return observation
    return write_observation(observation, root=root, sealed=sealable(observation))

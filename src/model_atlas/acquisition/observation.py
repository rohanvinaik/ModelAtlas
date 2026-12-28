"""The frozen HuggingFace observation, `model-atlas.hf-observation/1`: plain data, no I/O (R45, audit-04 §C.5).

An observation is what HuggingFace supplied for one model at one pinned revision, captured and not interpreted. It has
four blocks: the record-level provenance (the fields directly on `Observation`), `metadata` (the verbatim `model_info`
fields), `reachability` (what each attempted call returned) and `artifacts` (the text of each fetched file). Nothing
here is an engine reading: no anchors, positions or parsed counts.

Absence is never coerced to zero. A metric HuggingFace did not supply is `Metric(value=None, ...)`, distinct from a true
zero `value=0`. An artifact that was not present has `text=None`, distinct from an empty file `text=""`, and its
reachability says why, so a failed fetch can never be read as an empty card.

`to_jsonl` and `from_jsonl` are the serialisation, modelled on `record.py`: one JSON line with sorted keys, and the round
trip is exact. The `Any` fields hold HuggingFace's own values in JSON form (dict, list, str, int, float, bool or None);
a tuple inside one would come back as a list.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

OBSERVATION_SCHEMA = "model-atlas.hf-observation/1"


class Reachability(Enum):
    """What one attempted call returned.

    PRESENT: the call returned the item. ABSENT: the repository exists and the file is not listed. UNREACHABLE: gated
    without a token, a network error or a rate limit. REPO_MISSING: a 404, a private repository or a disabled one.
    """

    PRESENT = "present"
    ABSENT = "absent"
    UNREACHABLE = "unreachable"
    REPO_MISSING = "repo-missing"


class Window(Enum):
    """The window a metric's value covers. The label travels with the value, so a rolling count and a cumulative one are
    never read as the same series."""

    ROLLING_30D = "rolling-30d"
    CUMULATIVE = "cumulative"
    HF_COMPUTED = "hf-computed"


@dataclass(frozen=True)
class Metric:
    """One count or score HuggingFace reported, with the window it covers.

    value: the number, or None when HuggingFace supplied none. A true zero is 0. The two are never coerced into each
    other.
    """

    value: int | float | None
    window: Window


@dataclass(frozen=True)
class Probe:
    """One attempted call (the metadata call, or one file fetch) and its reachability.

    state: the Reachability. error_class: the error class, set only for the failure states (unreachable and
    repo-missing) and None for present and absent. The type does not enforce this rule; acquisition does.
    """

    state: Reachability
    error_class: str | None


@dataclass(frozen=True)
class Artifact:
    """One repository file as fetched: its name, the revision it was fetched at, and its text.

    text: the file's text, or None when the file was not present. An empty file is "".
    """

    filename: str
    revision: str
    text: str | None


@dataclass(frozen=True)
class CallParams:
    """The parameters the calls were made with.

    expand: the expand list passed to model_info, or None when none was passed. files_metadata and securityStatus: the
    flags passed to model_info, under the names audit-04 §C.5 uses.
    """

    expand: tuple[str, ...] | None
    files_metadata: bool
    securityStatus: bool


@dataclass(frozen=True)
class MetadataBlock:
    """The verbatim `model_info` fields (audit-04 §C.5), nothing derived.

    The four counts are `Metric`s, each with its window. The nested values are HuggingFace's own, in JSON form. The
    field names are the ones audit-04 §C.5 uses.
    """

    id: str
    author: str | None
    sha: str | None
    created_at: datetime | None
    last_modified: datetime | None
    private: bool | None
    disabled: bool | None
    gated: bool | str | None
    downloads: Metric
    downloads_all_time: Metric
    likes: Metric
    trending_score: Metric
    library_name: str | None
    pipeline_tag: str | None
    tags: tuple[str, ...] | None
    safetensors: Any
    spaces: Any
    usedStorage: int | None
    gguf: Any
    transformers_info: Any
    mask_token: str | None
    inference: Any
    inference_provider_mapping: Any
    baseModels: Any
    childrenModelCount: Any
    eval_results: Any
    model_index: Any
    card_data: Any
    config: Any
    siblings: Any
    security_repo_status: Any


@dataclass(frozen=True)
class ReachabilityBlock:
    """What each attempted call returned.

    gated, private, disabled: the flags the metadata call returned. audit-04 §C.5 lists them in this block and in
    `MetadataBlock`, so both carry them. metadata: the metadata call, which also records the repository's existence.
    config_json and readme_md: the two files always attempted. others: the other files attempted, keyed by name.
    """

    gated: bool | str | None
    private: bool | None
    disabled: bool | None
    metadata: Probe
    config_json: Probe
    readme_md: Probe
    others: dict[str, Probe]


@dataclass(frozen=True)
class ArtifactBlock:
    """The text of the fetched files.

    config_json and readme_md: always present in the block, with text None when the file was not present. others: the
    other files that were fetched, keyed by name.
    """

    config_json: Artifact
    readme_md: Artifact
    others: dict[str, Artifact]


@dataclass(frozen=True)
class Observation:
    """One model's frozen observation: the record-level provenance and the metadata, reachability and artifact blocks.

    model_id: the model's id. captured_at: when it was captured, in UTC. huggingface_hub_version: the library version
    that made the calls. endpoint: the endpoint that served them. sha: the revision every artifact was fetched at.
    call_params: the parameters used. schema: the format id. source: where the data came from, "huggingface".
    """

    model_id: str
    captured_at: datetime
    huggingface_hub_version: str
    endpoint: str
    sha: str
    call_params: CallParams
    metadata: MetadataBlock
    reachability: ReachabilityBlock
    artifacts: ArtifactBlock
    schema: str = OBSERVATION_SCHEMA
    source: str = "huggingface"


def to_jsonl(obs: Observation) -> str:
    """The observation as one JSON line. Keys are sorted, so the same observation always gives the same line."""
    payload: dict[str, Any] = {
        "schema": obs.schema,
        "model_id": obs.model_id,
        "source": obs.source,
        "captured_at": obs.captured_at.isoformat(),
        "huggingface_hub_version": obs.huggingface_hub_version,
        "endpoint": obs.endpoint,
        "sha": obs.sha,
        "call_params": _call_params_json(obs.call_params),
        "metadata": _metadata_json(obs.metadata),
        "reachability": _reachability_json(obs.reachability),
        "artifacts": _artifacts_json(obs.artifacts),
    }
    return json.dumps(payload, sort_keys=True)


def from_jsonl(line: str) -> Observation:
    """The observation that `to_jsonl` wrote as `line`. The round trip is exact: the result equals the original.

    Raises ValueError when the line has no schema, or a schema other than OBSERVATION_SCHEMA, so a line of another
    format fails here instead of parsing silently. A line that is not a JSON object has no schema.
    """
    payload = json.loads(line)
    schema = payload.get("schema") if isinstance(payload, dict) else None
    if schema != OBSERVATION_SCHEMA:
        raise ValueError(f"expected schema {OBSERVATION_SCHEMA!r}, got {schema!r}")
    return Observation(
        model_id=payload["model_id"],
        captured_at=datetime.fromisoformat(payload["captured_at"]),
        huggingface_hub_version=payload["huggingface_hub_version"],
        endpoint=payload["endpoint"],
        sha=payload["sha"],
        call_params=_call_params(payload["call_params"]),
        metadata=_metadata(payload["metadata"]),
        reachability=_reachability(payload["reachability"]),
        artifacts=_artifacts(payload["artifacts"]),
        schema=schema,
        source=payload["source"],
    )


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _from_iso(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _metric_json(metric: Metric) -> dict[str, Any]:
    return {"value": metric.value, "window": metric.window.value}


def _metric(payload: dict[str, Any]) -> Metric:
    return Metric(value=payload["value"], window=Window(payload["window"]))


def _probe_json(probe: Probe) -> dict[str, Any]:
    return {"state": probe.state.value, "error_class": probe.error_class}


def _probe(payload: dict[str, Any]) -> Probe:
    return Probe(state=Reachability(payload["state"]), error_class=payload["error_class"])


def _artifact_json(artifact: Artifact) -> dict[str, Any]:
    return {"filename": artifact.filename, "revision": artifact.revision, "text": artifact.text}


def _artifact(payload: dict[str, Any]) -> Artifact:
    return Artifact(filename=payload["filename"], revision=payload["revision"], text=payload["text"])


def _call_params_json(params: CallParams) -> dict[str, Any]:
    return {
        "expand": None if params.expand is None else list(params.expand),
        "files_metadata": params.files_metadata,
        "securityStatus": params.securityStatus,
    }


def _call_params(payload: dict[str, Any]) -> CallParams:
    return CallParams(
        expand=None if payload["expand"] is None else tuple(payload["expand"]),
        files_metadata=payload["files_metadata"],
        securityStatus=payload["securityStatus"],
    )


def _metadata_json(block: MetadataBlock) -> dict[str, Any]:
    return {
        "id": block.id,
        "author": block.author,
        "sha": block.sha,
        "created_at": _iso(block.created_at),
        "last_modified": _iso(block.last_modified),
        "private": block.private,
        "disabled": block.disabled,
        "gated": block.gated,
        "downloads": _metric_json(block.downloads),
        "downloads_all_time": _metric_json(block.downloads_all_time),
        "likes": _metric_json(block.likes),
        "trending_score": _metric_json(block.trending_score),
        "library_name": block.library_name,
        "pipeline_tag": block.pipeline_tag,
        "tags": None if block.tags is None else list(block.tags),
        "safetensors": block.safetensors,
        "spaces": block.spaces,
        "usedStorage": block.usedStorage,
        "gguf": block.gguf,
        "transformers_info": block.transformers_info,
        "mask_token": block.mask_token,
        "inference": block.inference,
        "inference_provider_mapping": block.inference_provider_mapping,
        "baseModels": block.baseModels,
        "childrenModelCount": block.childrenModelCount,
        "eval_results": block.eval_results,
        "model_index": block.model_index,
        "card_data": block.card_data,
        "config": block.config,
        "siblings": block.siblings,
        "security_repo_status": block.security_repo_status,
    }


def _metadata(payload: dict[str, Any]) -> MetadataBlock:
    return MetadataBlock(
        id=payload["id"],
        author=payload["author"],
        sha=payload["sha"],
        created_at=_from_iso(payload["created_at"]),
        last_modified=_from_iso(payload["last_modified"]),
        private=payload["private"],
        disabled=payload["disabled"],
        gated=payload["gated"],
        downloads=_metric(payload["downloads"]),
        downloads_all_time=_metric(payload["downloads_all_time"]),
        likes=_metric(payload["likes"]),
        trending_score=_metric(payload["trending_score"]),
        library_name=payload["library_name"],
        pipeline_tag=payload["pipeline_tag"],
        tags=None if payload["tags"] is None else tuple(payload["tags"]),
        safetensors=payload["safetensors"],
        spaces=payload["spaces"],
        usedStorage=payload["usedStorage"],
        gguf=payload["gguf"],
        transformers_info=payload["transformers_info"],
        mask_token=payload["mask_token"],
        inference=payload["inference"],
        inference_provider_mapping=payload["inference_provider_mapping"],
        baseModels=payload["baseModels"],
        childrenModelCount=payload["childrenModelCount"],
        eval_results=payload["eval_results"],
        model_index=payload["model_index"],
        card_data=payload["card_data"],
        config=payload["config"],
        siblings=payload["siblings"],
        security_repo_status=payload["security_repo_status"],
    )


def _reachability_json(block: ReachabilityBlock) -> dict[str, Any]:
    return {
        "gated": block.gated,
        "private": block.private,
        "disabled": block.disabled,
        "metadata": _probe_json(block.metadata),
        "config_json": _probe_json(block.config_json),
        "readme_md": _probe_json(block.readme_md),
        "others": {name: _probe_json(probe) for name, probe in block.others.items()},
    }


def _reachability(payload: dict[str, Any]) -> ReachabilityBlock:
    return ReachabilityBlock(
        gated=payload["gated"],
        private=payload["private"],
        disabled=payload["disabled"],
        metadata=_probe(payload["metadata"]),
        config_json=_probe(payload["config_json"]),
        readme_md=_probe(payload["readme_md"]),
        others={name: _probe(probe) for name, probe in payload["others"].items()},
    )


def _artifacts_json(block: ArtifactBlock) -> dict[str, Any]:
    return {
        "config_json": _artifact_json(block.config_json),
        "readme_md": _artifact_json(block.readme_md),
        "others": {name: _artifact_json(artifact) for name, artifact in block.others.items()},
    }


def _artifacts(payload: dict[str, Any]) -> ArtifactBlock:
    return ArtifactBlock(
        config_json=_artifact(payload["config_json"]),
        readme_md=_artifact(payload["readme_md"]),
        others={name: _artifact(artifact) for name, artifact in payload["others"].items()},
    )

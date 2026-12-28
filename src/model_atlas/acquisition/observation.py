"""The frozen HuggingFace observation, `model-atlas.hf-observation/1`: plain data, no I/O (R45, audit-04 §C.5).

An observation is what HuggingFace supplied for one model, captured and not interpreted. It has four blocks: the
record-level provenance (the fields directly on `Observation`), `metadata` (the verbatim `model_info` fields and the
window-labelled counts), `reachability` (what each attempted call returned, keyed by file) and `artifacts` (the text of
each file that was present, keyed by filename). Nothing here is an engine reading: no anchors, positions or parsed counts.

Absence is never coerced to zero or to empty text. A count HuggingFace did not supply is `Metric(value=None, ...)`,
distinct from a true zero `value=0`. A file that was not present has no entry in `artifacts.files`, and its reachability
entry says why, so a failed fetch can never be read as an empty card. A file that was present and empty has an entry
whose text is "".

`to_jsonl` and `from_jsonl` are the serialisation, modelled on `record.py`: one JSON line with sorted keys, and the round
trip is exact. The `fields` values hold HuggingFace's own values in JSON form (dict, list, str, int, float, bool or None);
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

    value: the count or score, or None when HuggingFace supplied none. A true zero is 0. The two are never coerced into
    each other. The type admits a float because a score such as trending_score need not be a whole number.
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

    text: the file's text. An empty file is "". A file that was not present has no Artifact at all: it has no key in
    `ArtifactBlock.files`.
    """

    filename: str
    revision: str
    text: str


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
    """What `model_info` returned, nothing derived.

    fields: every field HuggingFace returned, verbatim and in JSON form, including keys this module does not name. A field
    HuggingFace did not return is absent from the dict; a field it returned as null is None. metrics: the counts with
    their windows, keyed by name (`downloads`, `downloads_all_time`, `likes`, `trending_score`). A count HuggingFace did
    not supply is `Metric(None, ...)`. A repo-missing record has no model_info: its metrics are empty, and its fields are
    empty or minimal, as the producer sets them.
    """

    fields: dict[str, Any]
    metrics: dict[str, Metric]


@dataclass(frozen=True)
class ReachabilityBlock:
    """What each attempted call returned.

    gated, private, disabled: the flags the metadata call returned. audit-04 §C.5 lists them in this block and in the
    metadata fields, so both carry them. metadata: the metadata call, which also records the repository's existence.
    artifacts: one Probe for each file that was attempted, keyed by filename. A file that was never attempted has no key.
    """

    gated: bool | str | None
    private: bool | None
    disabled: bool | None
    metadata: Probe
    artifacts: dict[str, Probe]


@dataclass(frozen=True)
class ArtifactBlock:
    """The text of each file that was present, keyed by filename (`config.json`, `README.md`, and any companions).

    Each key is the filename of the Artifact stored under it; the store refuses a record where they differ. A file that
    was not present has no key here; its reachability entry says why.
    """

    files: dict[str, Artifact]


@dataclass(frozen=True)
class Observation:
    """One model's frozen observation: the record-level provenance and the metadata, reachability and artifact blocks.

    model_id: the model's id. captured_at: when it was captured, in UTC. huggingface_hub_version: the library version
    that made the calls. endpoint: the endpoint that served them. sha: the revision every artifact was fetched at, or
    None for a repo-missing record, where no revision exists. call_params: the parameters used. schema: the format id.
    source: where the data came from, "huggingface".
    """

    model_id: str
    captured_at: datetime
    huggingface_hub_version: str
    endpoint: str
    sha: str | None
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
        "fields": block.fields,
        "metrics": {name: _metric_json(metric) for name, metric in block.metrics.items()},
    }


def _metadata(payload: dict[str, Any]) -> MetadataBlock:
    return MetadataBlock(
        fields=payload["fields"],
        metrics={name: _metric(metric) for name, metric in payload["metrics"].items()},
    )


def _reachability_json(block: ReachabilityBlock) -> dict[str, Any]:
    return {
        "gated": block.gated,
        "private": block.private,
        "disabled": block.disabled,
        "metadata": _probe_json(block.metadata),
        "artifacts": {name: _probe_json(probe) for name, probe in block.artifacts.items()},
    }


def _reachability(payload: dict[str, Any]) -> ReachabilityBlock:
    return ReachabilityBlock(
        gated=payload["gated"],
        private=payload["private"],
        disabled=payload["disabled"],
        metadata=_probe(payload["metadata"]),
        artifacts={name: _probe(probe) for name, probe in payload["artifacts"].items()},
    )


def _artifacts_json(block: ArtifactBlock) -> dict[str, Any]:
    return {"files": {name: _artifact_json(artifact) for name, artifact in block.files.items()}}


def _artifacts(payload: dict[str, Any]) -> ArtifactBlock:
    return ArtifactBlock(files={name: _artifact(artifact) for name, artifact in payload["files"].items()})

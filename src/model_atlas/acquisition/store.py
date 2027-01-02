"""The frozen-observation store: plain sharded files, content-addressed artifacts and a manifest (R45, design D2).

A dumb persistence layer for `model_atlas.acquisition.observation.Observation` records. It persists what it is given, with
the `sealed` flag the caller passes, and enforces immutability. It computes neither seal nor reachability: that is W2.1's
rule. Layout under the store root:

- `blobs/{digest[:2]}/{digest}`: one file per artifact body, where digest = sha256 of the body's UTF-8 bytes. Identical
  bodies share one file.
- `records/{shard}/{name}.jsonl.gz`: one gzipped Observation JSON line, each artifact body replaced by its digest.
  shard = sha256(model_id)[:2]. name = sha256 of the key bytes, where the key is (model_id, sha, captured_at) and a
  repo-missing record's sha (None) is keyed as the empty string.
- `manifest.jsonl`: append-only, one ManifestEntry JSON per line. The current entry for a key is its last line.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path, PurePosixPath

from model_atlas.acquisition.observation import Artifact, ArtifactBlock, Observation, from_jsonl, to_jsonl
from model_atlas.config import OBSERVATION_STORE_DIR

MANIFEST_NAME = "manifest.jsonl"


class SealedRecordError(Exception):
    """A write whose record differs from the stored record of a sealed key."""


class StoreIntegrityError(Exception):
    """A stored blob's bytes do not hash to the digest it is stored under."""


@dataclass(frozen=True)
class ManifestEntry:
    """One manifest line. The key is (model_id, sha, captured_at), with a repo-missing sha (None) keyed as "".

    captured_at is `captured_at.isoformat()`. record_path is a POSIX path relative to the store root. artifact_digests maps
    each stored artifact's filename to its digest; a file with no entry in `files` has no key. sealed is the seal recorded
    on this line.
    """

    model_id: str
    sha: str | None
    captured_at: str
    record_path: str
    artifact_digests: dict[str, str]
    sealed: bool
    record_digest: str | None = None  # Older manifests only checksummed artifact bodies.


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _key_of(model_id: str, sha: str | None, captured_at: str) -> tuple[str, str, str]:
    """The record key. A repo-missing record has no revision, so its sha is keyed as the empty string."""
    return (model_id, sha or "", captured_at)


def _record_path(model_id: str, sha: str | None, captured_at: str) -> str:
    key_bytes = "\x00".join(_key_of(model_id, sha, captured_at)).encode("utf-8")
    name = hashlib.sha256(key_bytes).hexdigest()
    return PurePosixPath("records", _digest(model_id)[:2], f"{name}.jsonl.gz").as_posix()


def _blob_path(root: Path, digest: str) -> Path:
    return root / "blobs" / digest[:2] / digest


def _validate(obs: Observation) -> None:
    """Refuse malformed input. Called before anything is written."""
    filenames = [artifact.filename for artifact in obs.artifacts.files.values()]
    if len(set(filenames)) != len(filenames):
        raise ValueError(f"two artifacts share a filename: {filenames!r}")
    for name, artifact in obs.artifacts.files.items():
        if name != artifact.filename:
            raise ValueError(
                f"a files key must be its artifact's filename: key {name!r}, filename {artifact.filename!r}"
            )
    checked = [("model_id", obs.model_id), ("captured_at", obs.captured_at.isoformat())]
    if obs.sha is not None:
        checked.append(("sha", obs.sha))
    for label, value in checked:
        if "\x00" in value:
            raise ValueError(f"{label} contains a NUL character: {value!r}")


def _as_refs(obs: Observation) -> Observation:
    """The observation as it is stored: each artifact body replaced by its digest."""
    files = {
        name: dataclasses.replace(artifact, text=_digest(artifact.text))
        for name, artifact in obs.artifacts.files.items()
    }
    return dataclasses.replace(obs, artifacts=ArtifactBlock(files=files))


def _store_blob(root: Path, text: str) -> None:
    """Write a body once, under its digest. A blob that already exists is left as it is."""
    digest = _digest(text)
    path = _blob_path(root, digest)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def _write_record(root: Path, record_path: str, record_json: str) -> None:
    path = root / record_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress((record_json + "\n").encode("utf-8"), mtime=0))


def _read_record(root: Path, record_path: str) -> str:
    """The stored record's JSON line. Raises LookupError when the file is missing."""
    path = root / record_path
    if not path.exists():
        raise LookupError(f"record {record_path} is missing from the store")
    return gzip.decompress(path.read_bytes()).decode("utf-8").removesuffix("\n")


def _entry_from_line(line: str) -> ManifestEntry:
    payload = json.loads(line)
    return ManifestEntry(
        model_id=payload["model_id"],
        sha=payload["sha"],
        captured_at=payload["captured_at"],
        record_path=payload["record_path"],
        artifact_digests=dict(payload["artifact_digests"]),
        sealed=payload["sealed"],
        record_digest=payload.get("record_digest"),
    )


def _key(entry: ManifestEntry) -> tuple[str, str, str]:
    return _key_of(entry.model_id, entry.sha, entry.captured_at)


class _ManifestIndex:
    """Single writer. Follow the append-only file by byte offset, including appends by another run."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.identity: tuple[int, int] | None = None
        self.offset = 0
        self.current: dict[tuple[str, str, str], ManifestEntry] = {}
        self.latest: dict[str, ManifestEntry] = {}
        self.revisions: dict[tuple[str, str | None], ManifestEntry] = {}

    def add(self, entry: ManifestEntry) -> None:
        key = _key(entry)
        self.current.pop(key, None)  # iteration follows the last line for each key
        self.current[key] = entry
        mid = entry.model_id
        revision = (mid, entry.sha)
        if mid not in self.latest or _recency(entry) >= _recency(self.latest[mid]):
            self.latest[mid] = entry
        if revision not in self.revisions or _recency(entry) >= _recency(self.revisions[revision]):
            self.revisions[revision] = entry

    def refresh(self, path: Path) -> None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            if self.identity is not None:
                self.reset()
            return
        identity = (stat.st_dev, stat.st_ino)
        if self.identity != identity or stat.st_size < self.offset:
            self.reset()
            self.identity = identity
        if self.offset == stat.st_size:
            return
        with path.open("rb") as source:
            source.seek(self.offset)
            for line in source:
                self.add(_entry_from_line(line.decode("utf-8")))
                self.offset += len(line)


@lru_cache(maxsize=2)
def _cached_index(root: Path) -> _ManifestIndex:
    return _ManifestIndex()


def _index(root: Path) -> _ManifestIndex:
    index = _cached_index(root.absolute())
    index.refresh(root / MANIFEST_NAME)
    return index


def manifest_entry(model_id: str, sha: str | None, captured_at: str, *, root: Path) -> ManifestEntry:
    """Look up exactly one acquisition attempt, including its current seal."""
    return _index(root).current[_key_of(model_id, sha, captured_at)]


def _append_manifest(root: Path, entry: ManifestEntry) -> None:
    root.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dataclasses.asdict(entry), sort_keys=True)
    with (root / MANIFEST_NAME).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_observation(
    obs: Observation,
    *,
    root: Path = OBSERVATION_STORE_DIR,
    sealed: bool = False,
) -> ManifestEntry:
    """Persist `obs` under its key and return the manifest entry recorded for it.

    Malformed input raises ValueError before anything is written. For a key that is already stored:
    - the same serialized record is a no-op and returns the existing entry, except that `sealed=True` on an unsealed key
      first appends a line recording the seal;
    - a differing record under a sealed key raises SealedRecordError;
    - a differing record under an unsealed key overwrites the record and appends a line.
    Sealing is monotonic: `sealed=False` never clears a seal.
    """
    _validate(obs)
    captured_at = obs.captured_at.isoformat()
    key = _key_of(obs.model_id, obs.sha, captured_at)
    record_path = _record_path(obs.model_id, obs.sha, captured_at)
    record_json = to_jsonl(_as_refs(obs))
    existing = _index(root).current.get(key)
    if existing is not None:
        if _read_record(root, existing.record_path) == record_json:
            if sealed and not existing.sealed:
                entry = dataclasses.replace(existing, sealed=True)
                _append_manifest(root, entry)
                return entry
            return existing
        if existing.sealed:
            raise SealedRecordError(f"a differing write to the sealed key {key!r}")
    files = list(obs.artifacts.files.values())
    for artifact in files:
        _store_blob(root, artifact.text)
    _write_record(root, record_path, record_json)
    entry = ManifestEntry(
        model_id=obs.model_id,
        sha=obs.sha,
        captured_at=captured_at,
        record_path=record_path,
        artifact_digests={artifact.filename: _digest(artifact.text) for artifact in files},
        sealed=sealed,
        record_digest=_digest(record_json),
    )
    _append_manifest(root, entry)
    return entry


def _recency(entry: ManifestEntry) -> tuple[datetime, str, str]:
    """Ordering for 'latest': by captured_at as an instant, then by sha, so a tie goes to the larger sha (R6).

    A repo-missing sha is ordered as the empty string, the same as in its key.
    """
    return (datetime.fromisoformat(entry.captured_at), entry.sha or "", entry.captured_at)


def _resolve(root: Path, artifact: Artifact) -> Artifact:
    """The artifact with its digest replaced by the blob's text. Raises LookupError or StoreIntegrityError."""
    digest = artifact.text
    path = _blob_path(root, digest)
    if not path.exists():
        raise LookupError(f"blob {digest} is missing from the store")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise StoreIntegrityError(f"blob {digest} does not hash to its digest")
    return dataclasses.replace(artifact, text=data.decode("utf-8"))


def read_observation(
    model_id: str,
    *,
    revision: str | None = None,
    root: Path = OBSERVATION_STORE_DIR,
) -> Observation:
    """The stored observation for `model_id`: at `revision` (a sha) when given, else the latest by captured_at.

    Raises LookupError when no record matches, or when a record or blob it names is missing. Raises StoreIntegrityError
    when a blob does not hash to its digest.
    """
    index = _index(root)
    chosen = index.latest.get(model_id) if revision is None else index.revisions.get((model_id, revision))
    if chosen is None:
        raise LookupError(f"no observation stored for {model_id!r} at revision {revision!r}")
    return read_entry(chosen, root=root)


def latest_entries(root: Path = OBSERVATION_STORE_DIR) -> list[ManifestEntry]:
    """Latest attempt per model, with the same tie break as read_observation."""
    latest = _index(root).latest
    return [latest[mid] for mid in sorted(latest)]


def read_entry(chosen: ManifestEntry, *, root: Path = OBSERVATION_STORE_DIR) -> Observation:
    """Resolve a previously selected observation without rescanning the manifest."""
    if chosen.record_path != _record_path(chosen.model_id, chosen.sha, chosen.captured_at):
        raise StoreIntegrityError("record path does not match its manifest key")
    line = _read_record(root, chosen.record_path)
    if chosen.record_digest is not None and _digest(line) != chosen.record_digest:
        raise StoreIntegrityError("record does not hash to its manifest digest")
    stored = from_jsonl(line)
    if _key_of(stored.model_id, stored.sha, stored.captured_at.isoformat()) != _key(chosen):
        raise StoreIntegrityError("observation does not match its manifest entry")
    if {k: v.text for k, v in stored.artifacts.files.items()} != chosen.artifact_digests:
        raise StoreIntegrityError("artifact references changed since selection")
    files = {name: _resolve(root, artifact) for name, artifact in stored.artifacts.files.items()}
    return dataclasses.replace(stored, artifacts=ArtifactBlock(files=files))


def iter_manifest(root: Path = OBSERVATION_STORE_DIR) -> Iterator[ManifestEntry]:
    """Each stored key's current entry, once, in the file order of that entry's line."""
    yield from _index(root).current.values()


def list_models(root: Path = OBSERVATION_STORE_DIR) -> list[str]:
    """The distinct model ids with a stored record, sorted."""
    return sorted(_index(root).latest)

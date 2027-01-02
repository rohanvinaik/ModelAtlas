"""Unit tests for the frozen-observation store (`model_atlas.acquisition.store`).

Every test writes to a `tmp_path` root. There is no network, no database and no huggingface_hub. The observations are built
from the W1.2 types with JSON-native values, so a write followed by a read is exact unless a test says otherwise.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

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
from model_atlas.acquisition.store import (
    SealedRecordError,
    StoreIntegrityError,
    iter_manifest,
    list_models,
    read_observation,
    write_observation,
)

MODEL = "acme/Tiny-7B"
SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
CAPTURED = datetime(2026, 12, 28, 9, 30, 15, 123456, tzinfo=timezone.utc)
LATER = datetime(2026, 12, 29, 9, 30, 15, 123456, tzinfo=timezone.utc)
CONFIG = '{"model_type": "llama"}\n'
OTHER_CONFIG = '{"model_type": "mistral"}\n'
README = "# Card\n"


def _artifact(name: str, text: str, sha: str = SHA) -> Artifact:
    return Artifact(filename=name, revision=sha, text=text)


def _fields(model_id: str) -> dict[str, Any]:
    """The verbatim model_info fields, JSON-native."""
    return {
        "id": model_id,
        "author": "acme",
        "sha": SHA,
        "created_at": "2025-01-02T03:04:05+00:00",
        "last_modified": "2026-11-30T12:00:00+00:00",
        "private": False,
        "disabled": False,
        "gated": False,
        "downloads": 1234,
        "likes": 0,
        "trending_score": 3.5,
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "tags": ["license:apache-2.0", "en"],
        "safetensors": {"parameters": {"BF16": 7000000000}, "total": 7000000000},
        "card_data": {"license": "apache-2.0"},
        "config": {"model_type": "llama"},
        "siblings": [{"rfilename": "config.json", "size": 700, "blob_id": None, "lfs": None}],
    }


def _observation(
    model_id: str = MODEL,
    sha: str = SHA,
    captured_at: datetime = CAPTURED,
    config: str | None = CONFIG,
    readme: str | None = README,
    others: dict[str, Artifact] | None = None,
) -> Observation:
    """A complete observation: every block, a window on each metric, and the given artifact bodies.

    A body of None is a file that was not present: its probe is ABSENT and it has no entry in `files`. Each entry of
    `others` is a companion file, keyed by its filename.
    """
    companions = others or {}
    files: dict[str, Artifact] = {}
    probes: dict[str, Probe] = {}
    for name, text in (("config.json", config), ("README.md", readme)):
        if text is None:
            probes[name] = Probe(state=Reachability.ABSENT, error_class=None)
        else:
            files[name] = _artifact(name, text, sha)
            probes[name] = Probe(state=Reachability.PRESENT, error_class=None)
    for name, artifact in companions.items():
        files[name] = artifact
        probes[name] = Probe(state=Reachability.PRESENT, error_class=None)
    return Observation(
        model_id=model_id,
        captured_at=captured_at,
        huggingface_hub_version="1.4.1",
        endpoint="https://huggingface.co",
        sha=sha,
        call_params=CallParams(expand=("downloadsAllTime",), files_metadata=True, securityStatus=False),
        metadata=MetadataBlock(
            fields=_fields(model_id),
            metrics={
                "downloads": Metric(value=1234, window=Window.ROLLING_30D),
                "downloads_all_time": Metric(value=None, window=Window.CUMULATIVE),
                "likes": Metric(value=0, window=Window.CUMULATIVE),
                "trending_score": Metric(value=3.5, window=Window.HF_COMPUTED),
            },
        ),
        reachability=ReachabilityBlock(
            gated=False,
            private=False,
            disabled=False,
            metadata=Probe(state=Reachability.PRESENT, error_class=None),
            artifacts=probes,
        ),
        artifacts=ArtifactBlock(files=files),
    )


def _repo_missing(model_id: str = MODEL, captured_at: datetime = CAPTURED) -> Observation:
    """A repo-missing record: the metadata call found no repository, so there is no revision and sha is None."""
    return Observation(
        model_id=model_id,
        captured_at=captured_at,
        huggingface_hub_version="1.4.1",
        endpoint="https://huggingface.co",
        sha=None,
        call_params=CallParams(expand=None, files_metadata=False, securityStatus=False),
        metadata=MetadataBlock(fields={}, metrics={}),
        reachability=ReachabilityBlock(
            gated=None,
            private=None,
            disabled=None,
            metadata=Probe(state=Reachability.REPO_MISSING, error_class="RepositoryNotFoundError"),
            artifacts={},
        ),
        artifacts=ArtifactBlock(files={}),
    )


def _with_tuple(obs: Observation) -> Observation:
    """The same observation with a tuple in a field, as an SDK object might supply it."""
    fields = {**obs.metadata.fields, "safetensors": ("BF16", 7)}
    return dataclasses.replace(obs, metadata=dataclasses.replace(obs.metadata, fields=fields))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _blob(root: Path, text: str) -> Path:
    digest = _digest(text)
    return root / "blobs" / digest[:2] / digest


def _manifest_lines(root: Path) -> int:
    return len((root / "manifest.jsonl").read_text(encoding="utf-8").splitlines())


def test_round_trip_returns_an_equal_observation(tmp_path: Path) -> None:
    obs = _observation(
        config="",
        readme=None,
        others={"generation_config.json": _artifact("generation_config.json", "{}")},
    )
    write_observation(obs, root=tmp_path)
    assert read_observation(MODEL, root=tmp_path) == obs


def test_a_tuple_in_a_field_comes_back_a_list(tmp_path: Path) -> None:
    tupled = _with_tuple(_observation())
    write_observation(tupled, root=tmp_path)
    back = read_observation(MODEL, root=tmp_path)
    assert back.metadata.fields["safetensors"] == ["BF16", 7]
    assert back != tupled


def test_two_observations_sharing_an_artifact_body_store_one_blob(tmp_path: Path) -> None:
    write_observation(_observation(model_id="acme/A", readme="# A\n"), root=tmp_path)
    write_observation(_observation(model_id="acme/B", readme="# B\n"), root=tmp_path)
    blobs = [path for path in (tmp_path / "blobs").rglob("*") if path.is_file()]
    assert len(blobs) == 3  # CONFIG once, plus one README per model
    assert sum(1 for path in blobs if path.name == _digest(CONFIG)) == 1
    assert _blob(tmp_path, CONFIG).read_bytes() == CONFIG.encode("utf-8")


def test_two_files_of_one_observation_sharing_a_body_store_one_blob(tmp_path: Path) -> None:
    companion = _artifact("generation_config.json", CONFIG)
    obs = _observation(config=CONFIG, readme=None, others={"generation_config.json": companion})
    entry = write_observation(obs, root=tmp_path)
    blobs = [path for path in (tmp_path / "blobs").rglob("*") if path.is_file()]
    assert len(blobs) == 1
    assert entry.artifact_digests == {"config.json": _digest(CONFIG), "generation_config.json": _digest(CONFIG)}
    assert read_observation(MODEL, root=tmp_path) == obs


def test_the_manifest_lists_models_and_survives_a_reopen(tmp_path: Path) -> None:
    write_observation(_observation(model_id="acme/B"), root=tmp_path)
    write_observation(_observation(model_id="acme/A"), root=tmp_path)
    # The append-only manifest remains the source of truth.
    assert list_models(root=tmp_path) == ["acme/A", "acme/B"]
    assert [entry.model_id for entry in iter_manifest(root=tmp_path)] == ["acme/B", "acme/A"]


def test_a_repull_at_a_new_captured_at_adds_a_record_and_keeps_the_prior(tmp_path: Path) -> None:
    first = write_observation(_observation(captured_at=CAPTURED), root=tmp_path)
    second = write_observation(_observation(captured_at=LATER, config=OTHER_CONFIG), root=tmp_path)
    assert [entry.captured_at for entry in iter_manifest(root=tmp_path)] == [first.captured_at, second.captured_at]
    assert (tmp_path / first.record_path).is_file()
    assert read_observation(MODEL, root=tmp_path).captured_at == LATER


def test_read_by_revision_returns_that_sha(tmp_path: Path) -> None:
    old = _observation(sha=SHA, captured_at=CAPTURED)
    new = _observation(sha=OTHER_SHA, captured_at=LATER)
    write_observation(old, root=tmp_path)
    write_observation(new, root=tmp_path)
    assert read_observation(MODEL, revision=SHA, root=tmp_path) == old
    assert read_observation(MODEL, revision=OTHER_SHA, root=tmp_path) == new
    assert read_observation(MODEL, root=tmp_path) == new


def test_a_tie_on_captured_at_goes_to_the_largest_sha(tmp_path: Path) -> None:
    write_observation(_observation(sha=SHA, captured_at=CAPTURED), root=tmp_path)
    high = _observation(sha=OTHER_SHA, captured_at=CAPTURED)
    write_observation(high, root=tmp_path)
    assert read_observation(MODEL, root=tmp_path) == high


def test_a_tie_between_a_repo_missing_record_and_a_sha_goes_to_the_sha(tmp_path: Path) -> None:
    write_observation(_repo_missing(captured_at=CAPTURED), root=tmp_path)
    with_sha = _observation(sha=SHA, captured_at=CAPTURED)
    write_observation(with_sha, root=tmp_path)
    assert read_observation(MODEL, root=tmp_path) == with_sha


def test_a_repo_missing_record_is_stored_with_a_null_sha_and_reads_back_equal(tmp_path: Path) -> None:
    obs = _repo_missing()
    entry = write_observation(obs, root=tmp_path)
    assert entry.sha is None
    assert [current.sha for current in iter_manifest(root=tmp_path)] == [None]
    assert read_observation(MODEL, root=tmp_path) == obs
    assert list_models(root=tmp_path) == [MODEL]


def test_writing_an_identical_key_is_a_no_op(tmp_path: Path) -> None:
    obs = _observation()
    first = write_observation(obs, root=tmp_path)
    assert write_observation(obs, root=tmp_path) == first
    assert _manifest_lines(tmp_path) == 1


def test_a_replay_of_a_tuple_observation_is_a_no_op(tmp_path: Path) -> None:
    tupled = _with_tuple(_observation())
    first = write_observation(tupled, root=tmp_path)
    assert write_observation(tupled, root=tmp_path) == first
    assert _manifest_lines(tmp_path) == 1


def test_a_differing_write_to_a_sealed_key_raises(tmp_path: Path) -> None:
    write_observation(_observation(config=CONFIG), root=tmp_path, sealed=True)
    with pytest.raises(SealedRecordError):
        write_observation(_observation(config=OTHER_CONFIG), root=tmp_path)
    assert read_observation(MODEL, root=tmp_path) == _observation(config=CONFIG)
    assert _manifest_lines(tmp_path) == 1


def test_a_write_with_sealed_false_never_unseals(tmp_path: Path) -> None:
    obs = _observation()
    write_observation(obs, root=tmp_path, sealed=True)
    entry = write_observation(obs, root=tmp_path, sealed=False)
    assert entry.sealed is True
    assert _manifest_lines(tmp_path) == 1


def test_sealing_an_identical_unsealed_record_appends_a_line(tmp_path: Path) -> None:
    obs = _observation()
    write_observation(obs, root=tmp_path, sealed=False)
    entry = write_observation(obs, root=tmp_path, sealed=True)
    assert entry.sealed is True
    assert _manifest_lines(tmp_path) == 2
    assert [current.sealed for current in iter_manifest(root=tmp_path)] == [True]


def test_a_differing_write_to_an_unsealed_key_overwrites_and_appends(tmp_path: Path) -> None:
    write_observation(_observation(config=CONFIG), root=tmp_path)
    newer = _observation(config=OTHER_CONFIG)
    entry = write_observation(newer, root=tmp_path)
    assert read_observation(MODEL, root=tmp_path) == newer
    assert _manifest_lines(tmp_path) == 2
    assert list(iter_manifest(root=tmp_path)) == [entry]


def test_two_artifacts_that_carry_the_same_filename_are_refused_before_any_write(tmp_path: Path) -> None:
    obs = _observation(others={"alias.json": _artifact("config.json", OTHER_CONFIG)})
    with pytest.raises(ValueError, match="share a filename"):
        write_observation(obs, root=tmp_path)
    assert not any(tmp_path.iterdir())


def test_a_files_key_that_differs_from_its_artifact_filename_is_refused_before_any_write(tmp_path: Path) -> None:
    obs = _observation(config=None, readme=None, others={"alias.json": _artifact("config.json", CONFIG)})
    with pytest.raises(ValueError, match="must be its artifact's filename"):
        write_observation(obs, root=tmp_path)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "obs",
    [
        _observation(model_id="acme\x00Tiny-7B"),
        _observation(sha="0123\x0067"),
        _repo_missing(model_id="acme\x00Tiny-7B"),
    ],
    ids=["model_id", "sha", "repo-missing-model_id"],
)
def test_a_nul_in_the_key_is_refused_before_any_write(tmp_path: Path, obs: Observation) -> None:
    with pytest.raises(ValueError):
        write_observation(obs, root=tmp_path)
    assert not any(tmp_path.iterdir())


def test_the_entry_keys_digests_by_filename_and_omits_absent_artifacts(tmp_path: Path) -> None:
    entry = write_observation(_observation(config=CONFIG, readme=None), root=tmp_path)
    assert entry.model_id == MODEL
    assert entry.sha == SHA
    assert entry.captured_at == CAPTURED.isoformat()
    assert entry.sealed is False
    assert entry.artifact_digests == {"config.json": _digest(CONFIG)}
    assert entry.record_path.startswith("records/")
    assert not Path(entry.record_path).is_absolute()
    assert (tmp_path / entry.record_path).is_file()


def test_a_present_empty_file_is_stored_and_resolved_as_empty_text(tmp_path: Path) -> None:
    obs = _observation(config="", readme=None)
    entry = write_observation(obs, root=tmp_path)
    assert entry.artifact_digests == {"config.json": _digest("")}
    assert _blob(tmp_path, "").read_bytes() == b""
    back = read_observation(MODEL, root=tmp_path)
    assert back.artifacts.files["config.json"].text == ""
    assert "README.md" not in back.artifacts.files
    assert back == obs


def test_the_store_relocates_with_its_root(tmp_path: Path) -> None:
    root = tmp_path / "first"
    write_observation(_observation(), root=root)
    moved = tmp_path / "second"
    shutil.copytree(root, moved)
    assert read_observation(MODEL, root=moved) == _observation()


def test_the_record_manifest_and_blob_paths_follow_the_layout(tmp_path: Path) -> None:
    entry = write_observation(_observation(config=CONFIG, readme=None), root=tmp_path)
    shard = hashlib.sha256(MODEL.encode("utf-8")).hexdigest()[:2]
    key_bytes = "\x00".join([MODEL, SHA, CAPTURED.isoformat()]).encode("utf-8")
    name = hashlib.sha256(key_bytes).hexdigest()
    assert entry.record_path == f"records/{shard}/{name}.jsonl.gz"
    assert (tmp_path / "manifest.jsonl").is_file()
    assert _blob(tmp_path, CONFIG).is_file()


def test_a_repo_missing_record_is_keyed_with_an_empty_sha(tmp_path: Path) -> None:
    entry = write_observation(_repo_missing(), root=tmp_path)
    shard = hashlib.sha256(MODEL.encode("utf-8")).hexdigest()[:2]
    key_bytes = "\x00".join([MODEL, "", CAPTURED.isoformat()]).encode("utf-8")
    name = hashlib.sha256(key_bytes).hexdigest()
    assert entry.record_path == f"records/{shard}/{name}.jsonl.gz"
    assert (tmp_path / entry.record_path).is_file()


def test_no_matching_record_raises_lookup_error(tmp_path: Path) -> None:
    write_observation(_observation(), root=tmp_path)
    with pytest.raises(LookupError):
        read_observation("acme/missing", root=tmp_path)
    with pytest.raises(LookupError):
        read_observation(MODEL, revision=OTHER_SHA, root=tmp_path)
    with pytest.raises(LookupError):
        read_observation(MODEL, root=tmp_path / "empty")


def test_a_blob_that_does_not_hash_to_its_digest_raises_on_read(tmp_path: Path) -> None:
    write_observation(_observation(config=CONFIG), root=tmp_path)
    _blob(tmp_path, CONFIG).write_bytes(b"tampered")
    with pytest.raises(StoreIntegrityError):
        read_observation(MODEL, root=tmp_path)


def test_a_missing_blob_raises_lookup_error(tmp_path: Path) -> None:
    write_observation(_observation(config=CONFIG), root=tmp_path)
    _blob(tmp_path, CONFIG).unlink()
    with pytest.raises(LookupError):
        read_observation(MODEL, root=tmp_path)


def test_a_missing_record_raises_lookup_error(tmp_path: Path) -> None:
    entry = write_observation(_observation(), root=tmp_path)
    (tmp_path / entry.record_path).unlink()
    with pytest.raises(LookupError):
        read_observation(MODEL, root=tmp_path)


def test_iter_manifest_gives_each_key_once_in_the_file_order_of_its_last_line(tmp_path: Path) -> None:
    a = _observation(model_id="acme/A")
    write_observation(a, root=tmp_path)
    write_observation(_observation(model_id="acme/B"), root=tmp_path)
    write_observation(a, root=tmp_path, sealed=True)
    assert [(entry.model_id, entry.sealed) for entry in iter_manifest(root=tmp_path)] == [
        ("acme/B", False),
        ("acme/A", True),
    ]


def test_list_models_is_sorted_and_distinct(tmp_path: Path) -> None:
    write_observation(_observation(model_id="acme/B"), root=tmp_path)
    write_observation(_observation(model_id="acme/A"), root=tmp_path)
    write_observation(_observation(model_id="acme/B", captured_at=LATER), root=tmp_path)
    assert list_models(root=tmp_path) == ["acme/A", "acme/B"]


def test_a_malformed_manifest_line_propagates_its_json_error(tmp_path: Path) -> None:
    write_observation(_observation(), root=tmp_path)
    with (tmp_path / "manifest.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("not json\n")
    with pytest.raises(json.JSONDecodeError):
        list_models(root=tmp_path)


def test_manifest_decodes_only_new_lines_and_recovers_after_reopen(tmp_path, monkeypatch):
    from model_atlas.acquisition import store

    parsed = []
    decode = store._entry_from_line

    def count(line):
        parsed.append(line)
        return decode(line)

    monkeypatch.setattr(store, "_entry_from_line", count)
    for i in range(50):
        obs = _observation(model_id=f"acme/{i}")
        entry = write_observation(obs, root=tmp_path)
        assert read_observation(obs.model_id, root=tmp_path, revision=SHA) == obs
        assert store.read_entry(entry, root=tmp_path) == obs
    assert len(parsed) <= 50
    store._cached_index.cache_clear()
    parsed.clear()
    assert len(store.latest_entries(tmp_path)) == 50
    assert len(list(iter_manifest(tmp_path))) == 50
    assert len(parsed) == 50
    (tmp_path / "manifest.jsonl").write_text(parsed[0])
    assert list_models(tmp_path) == ["acme/0"]

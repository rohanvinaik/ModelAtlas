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


def _artifact(name: str, text: str | None, sha: str = SHA) -> Artifact:
    return Artifact(filename=name, revision=sha, text=text)


def _probe(text: str | None) -> Probe:
    state = Reachability.PRESENT if text is not None else Reachability.ABSENT
    return Probe(state=state, error_class=None)


def _observation(
    model_id: str = MODEL,
    sha: str = SHA,
    captured_at: datetime = CAPTURED,
    config: str | None = CONFIG,
    readme: str | None = README,
    others: dict[str, Artifact] | None = None,
) -> Observation:
    """A complete observation: every block, a window on each metric, and the given artifact bodies."""
    extra: dict[str, Artifact] = others or {}
    return Observation(
        model_id=model_id,
        captured_at=captured_at,
        huggingface_hub_version="1.4.1",
        endpoint="https://huggingface.co",
        sha=sha,
        call_params=CallParams(expand=("downloadsAllTime",), files_metadata=True, securityStatus=False),
        metadata=MetadataBlock(
            id=model_id,
            author="acme",
            sha=sha,
            created_at=datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            last_modified=datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc),
            private=False,
            disabled=False,
            gated=False,
            downloads=Metric(value=1234, window=Window.ROLLING_30D),
            downloads_all_time=Metric(value=None, window=Window.CUMULATIVE),
            likes=Metric(value=0, window=Window.CUMULATIVE),
            trending_score=Metric(value=3.5, window=Window.HF_COMPUTED),
            library_name="transformers",
            pipeline_tag="text-generation",
            tags=("license:apache-2.0", "en"),
            safetensors={"parameters": {"BF16": 7000000000}, "total": 7000000000},
            spaces=None,
            usedStorage=None,
            gguf=None,
            transformers_info=None,
            mask_token=None,
            inference=None,
            inference_provider_mapping=None,
            baseModels=None,
            childrenModelCount=None,
            eval_results=None,
            model_index=None,
            card_data={"license": "apache-2.0"},
            config={"model_type": "llama"},
            siblings=[{"rfilename": "config.json", "size": 700, "blob_id": None, "lfs": None}],
            security_repo_status=None,
        ),
        reachability=ReachabilityBlock(
            gated=False,
            private=False,
            disabled=False,
            metadata=Probe(state=Reachability.PRESENT, error_class=None),
            config_json=_probe(config),
            readme_md=_probe(readme),
            others={name: Probe(state=Reachability.PRESENT, error_class=None) for name in extra},
        ),
        artifacts=ArtifactBlock(
            config_json=_artifact("config.json", config, sha),
            readme_md=_artifact("README.md", readme, sha),
            others=extra,
        ),
    )


def _with_tuple(obs: Observation) -> Observation:
    """The same observation with a tuple in an Any field, as an SDK object might supply it."""
    return dataclasses.replace(obs, metadata=dataclasses.replace(obs.metadata, safetensors=("BF16", 7)))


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


def test_a_tuple_in_an_any_field_comes_back_a_list(tmp_path: Path) -> None:
    tupled = _with_tuple(_observation())
    write_observation(tupled, root=tmp_path)
    back = read_observation(MODEL, root=tmp_path)
    assert back.metadata.safetensors == ["BF16", 7]
    assert back != tupled


def test_two_observations_sharing_an_artifact_body_store_one_blob(tmp_path: Path) -> None:
    write_observation(_observation(model_id="acme/A", readme="# A\n"), root=tmp_path)
    write_observation(_observation(model_id="acme/B", readme="# B\n"), root=tmp_path)
    blobs = [path for path in (tmp_path / "blobs").rglob("*") if path.is_file()]
    assert len(blobs) == 3  # CONFIG once, plus one README per model
    assert sum(1 for path in blobs if path.name == _digest(CONFIG)) == 1
    assert _blob(tmp_path, CONFIG).read_bytes() == CONFIG.encode("utf-8")


def test_the_manifest_lists_models_and_survives_a_reopen(tmp_path: Path) -> None:
    write_observation(_observation(model_id="acme/B"), root=tmp_path)
    write_observation(_observation(model_id="acme/A"), root=tmp_path)
    # Each call re-reads the manifest file. The store keeps no state between calls.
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


def test_two_present_artifacts_sharing_a_filename_are_refused_before_any_write(tmp_path: Path) -> None:
    obs = _observation(others={"config.json": _artifact("config.json", OTHER_CONFIG)})
    with pytest.raises(ValueError):
        write_observation(obs, root=tmp_path)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "obs",
    [
        _observation(model_id="acme\x00Tiny-7B"),
        _observation(sha="0123\x0067"),
    ],
    ids=["model_id", "sha"],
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

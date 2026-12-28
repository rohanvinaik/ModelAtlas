"""Unit tests for discovery and membership (`model_atlas.acquisition.discovery`, R45, D6).

The client is a fake whose `list_inventory` yields rows built here. There is no network, no database and no huggingface_hub.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from model_atlas.acquisition.discovery import (
    DiscoveredModel,
    MembershipPolicy,
    discover,
    resolve_membership,
)


class FakeClient:
    """Stands in for the HF client. `list_inventory` yields the rows it was given and records the filters it was called with."""

    def __init__(self, rows: Iterable[Any]) -> None:
        self._rows = rows
        self.calls: list[dict[str, Any]] = []

    def list_inventory(self, **filters: Any) -> Iterator[Any]:
        self.calls.append(dict(filters))
        yield from self._rows


def _rows_then_fail(rows: list[Any]) -> Iterator[Any]:
    """A listing that yields `rows` and then fails partway, as a mid-listing network error would."""
    yield from rows
    raise ConnectionError("listing interrupted")


def _row(model_id: str | None, **fields: Any) -> SimpleNamespace:
    """A listing row: the id and the fields the test gives it, as HuggingFace's ModelInfo carries them."""
    return SimpleNamespace(id=model_id, **fields)


def _model(model_id: str, *, likes: int | None) -> DiscoveredModel:
    """A discovered model with only its likes set. Every other field is None."""
    return DiscoveredModel(
        model_id=model_id,
        author=None,
        created_at=None,
        downloads=None,
        likes=likes,
        tags=None,
        pipeline_tag=None,
        library_name=None,
        last_modified=None,
        sha=None,
    )


def test_discover_yields_one_model_per_row_with_the_light_fields() -> None:
    created = datetime(2024, 3, 1, tzinfo=timezone.utc)
    updated = datetime(2025, 6, 2, tzinfo=timezone.utc)
    row = _row(
        "acme/tiny-gpt",
        author="acme",
        created_at=created,
        downloads=1200,
        likes=10,
        tags=["text-generation", "gguf"],
        pipeline_tag="text-generation",
        library_name="transformers",
        last_modified=updated,
        sha="abc123",
    )
    (found,) = list(discover(FakeClient([row])))
    assert found == DiscoveredModel(
        model_id="acme/tiny-gpt",
        author="acme",
        created_at=created,
        downloads=1200,
        likes=10,
        tags=("text-generation", "gguf"),
        pipeline_tag="text-generation",
        library_name="transformers",
        last_modified=updated,
        sha="abc123",
    )


def test_discover_enumerates_ids_that_are_not_in_an_existing_set() -> None:
    existing = {"acme/tiny-gpt"}
    client = FakeClient([_row("acme/tiny-gpt"), _row("acme/new-one"), _row("other/fresh")])
    ids = [found.model_id for found in discover(client)]
    assert [model_id for model_id in ids if model_id not in existing] == ["acme/new-one", "other/fresh"]


def test_discover_reads_the_listing_one_row_at_a_time() -> None:
    pulled: list[str] = []

    def listing() -> Iterator[Any]:
        for model_id in ("acme/one", "acme/two", "acme/three"):
            pulled.append(model_id)
            yield _row(model_id)

    items = discover(FakeClient(listing()))
    assert pulled == []
    assert next(items).model_id == "acme/one"
    assert pulled == ["acme/one"]


def test_discover_yields_the_rows_before_a_mid_listing_failure_and_then_raises() -> None:
    client = FakeClient(_rows_then_fail([_row("acme/one"), _row("acme/two")]))
    items = discover(client)
    assert next(items).model_id == "acme/one"
    assert next(items).model_id == "acme/two"
    with pytest.raises(ConnectionError, match="listing interrupted"):
        next(items)


def test_discover_passes_filters_as_listing_keyword_arguments() -> None:
    client = FakeClient([])
    list(discover(client, filters={"author": "acme", "sort": "likes"}))
    assert client.calls == [{"author": "acme", "sort": "likes"}]


def test_discover_without_filters_lists_with_no_keyword_arguments() -> None:
    client = FakeClient([])
    list(discover(client))
    assert client.calls == [{}]


def test_discover_keeps_a_missing_count_as_none_not_zero() -> None:
    client = FakeClient([SimpleNamespace(id="acme/quiet", likes=None, downloads=None)])
    (found,) = list(discover(client))
    assert found.likes is None
    assert found.downloads is None
    assert found.author is None
    assert found.tags is None


def test_discover_reads_a_missing_id_as_an_empty_model_id() -> None:
    (found,) = list(discover(FakeClient([_row(None)])))
    assert found.model_id == ""


def test_min_likes_defaults_to_five() -> None:
    assert MembershipPolicy().min_likes == 5


def test_admits_a_ten_like_model_and_excludes_a_two_like_one() -> None:
    policy = MembershipPolicy(min_likes=5)
    assert policy.admits(_model("acme/ten", likes=10)) is True
    assert policy.admits(_model("acme/two", likes=2)) is False


def test_the_floor_is_inclusive() -> None:
    policy = MembershipPolicy(min_likes=5)
    assert policy.admits(_model("acme/five", likes=5)) is True
    assert policy.admits(_model("acme/four", likes=4)) is False


def test_unreported_likes_are_not_admitted() -> None:
    assert MembershipPolicy(min_likes=5).admits(_model("acme/unknown", likes=None)) is False


def test_resolve_membership_returns_the_admitted_ids_and_the_counts() -> None:
    discovered = [
        _model("acme/ten", likes=10),
        _model("acme/two", likes=2),
        _model("acme/unknown", likes=None),
        _model("acme/five", likes=5),
    ]
    admitted, manifest = resolve_membership(discovered, MembershipPolicy(min_likes=5))
    assert admitted == ["acme/ten", "acme/five"]
    assert manifest.n_discovered == 4
    assert manifest.n_admitted == 2
    assert manifest.policy == MembershipPolicy(min_likes=5)
    assert manifest.filters == {}


def test_resolve_membership_records_the_filters_without_applying_them_again() -> None:
    admitted, manifest = resolve_membership(
        [_model("acme/ten", likes=10)],
        MembershipPolicy(),
        filters={"author": "acme"},
    )
    assert admitted == ["acme/ten"]
    assert manifest.filters == {"author": "acme"}


def test_resolve_membership_on_an_empty_listing() -> None:
    admitted, manifest = resolve_membership([], MembershipPolicy())
    assert admitted == []
    assert (manifest.n_discovered, manifest.n_admitted) == (0, 0)


def test_resolve_membership_propagates_a_mid_listing_failure() -> None:
    client = FakeClient(_rows_then_fail([_row("acme/ten", likes=10)]))
    with pytest.raises(ConnectionError):
        resolve_membership(discover(client), MembershipPolicy())


def test_manifest_time_is_the_utc_time_the_membership_was_resolved() -> None:
    before = datetime.now(timezone.utc)
    _, manifest = resolve_membership([], MembershipPolicy())
    after = datetime.now(timezone.utc)
    assert manifest.time.utcoffset() == timedelta(0)
    assert before <= manifest.time <= after


def test_manifest_to_dict_is_json_ready_and_carries_the_boundary() -> None:
    _, manifest = resolve_membership(
        [_model("acme/ten", likes=10), _model("acme/two", likes=2)],
        MembershipPolicy(min_likes=5),
        filters={"sort": "likes"},
    )
    payload = manifest.to_dict()
    assert payload == {
        "policy": {"min_likes": 5},
        "filters": {"sort": "likes"},
        "n_discovered": 2,
        "n_admitted": 1,
        "time": manifest.time.isoformat(),
    }
    assert json.loads(json.dumps(payload)) == payload
    assert datetime.fromisoformat(payload["time"]) == manifest.time


def test_the_three_value_types_are_frozen() -> None:
    model = _model("acme/ten", likes=10)
    policy = MembershipPolicy()
    _, manifest = resolve_membership([model], policy)
    with pytest.raises(FrozenInstanceError):
        setattr(model, "likes", 3)
    with pytest.raises(FrozenInstanceError):
        setattr(policy, "min_likes", 3)
    with pytest.raises(FrozenInstanceError):
        setattr(manifest, "n_admitted", 0)

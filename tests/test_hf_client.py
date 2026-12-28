"""The HF fetch client: each low-level method, each probe state, and the shims' preserved output.

Nothing here reaches the network. huggingface_hub is mocked on the adapter's HfApi instance and on
`hf_hub_download`, the two points the client calls through.
"""

from __future__ import annotations

import logging
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from huggingface_hub.errors import (
    BadRequestError,
    DisabledRepoError,
    EntryNotFoundError,
    GatedRepoError,
    HFValidationError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from model_atlas import _formatting
from model_atlas.sources import huggingface
from model_atlas.sources.huggingface import (
    DEFAULT_EXPAND,
    DISCOVERY_EXPAND,
    ClientProbe,
    HuggingFaceAdapter,
    probe_code,
)


def _response(status):
    return httpx.Response(
        status, request=httpx.Request("GET", "https://huggingface.co/api/models/org/model")
    )


def _info(**overrides):
    fields = {
        "id": "org/model",
        "author": "org",
        "pipeline_tag": None,
        "tags": [],
        "library_name": None,
        "likes": 0,
        "downloads": 0,
        "created_at": None,
        "last_modified": None,
        "safetensors": None,
        "cardData": None,
        "sha": "abc123",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestDefaultsAndConstants:
    def test_default_expand_is_the_mandatory_set_plus_card_data(self):
        assert DEFAULT_EXPAND == [
            "author",
            "createdAt",
            "disabled",
            "downloads",
            "downloadsAllTime",
            "gated",
            "lastModified",
            "library_name",
            "likes",
            "pipeline_tag",
            "private",
            "safetensors",
            "sha",
            "siblings",
            "tags",
            "trendingScore",
            "cardData",
        ]

    def test_discovery_expand_is_the_lighter_listing_set(self):
        assert DISCOVERY_EXPAND == [
            "author",
            "createdAt",
            "downloads",
            "likes",
            "tags",
            "pipeline_tag",
            "library_name",
            "lastModified",
            "sha",
        ]


class TestProbeCode:
    @pytest.mark.parametrize(
        ("class_names", "code"),
        [
            (["HFValidationError", "ValueError", "Exception"], "raise"),
            (["GatedRepoError", "RepositoryNotFoundError", "HfHubHTTPError"], "unreachable"),
            (["RepositoryNotFoundError", "HfHubHTTPError"], "repo-missing"),
            (["DisabledRepoError", "HfHubHTTPError"], "repo-missing"),
            (["RevisionNotFoundError", "HfHubHTTPError"], "unreachable"),
            (["LocalEntryNotFoundError", "FileNotFoundError", "EntryNotFoundError"], "unreachable"),
            (["RemoteEntryNotFoundError", "HfHubHTTPError", "EntryNotFoundError"], "absent"),
            (["EntryNotFoundError"], "absent"),
            (["HfHubHTTPError"], "unreachable"),
            (["BadRequestError", "HfHubHTTPError", "ValueError"], "unreachable"),
            (["OfflineModeIsEnabled", "ConnectionError"], "unreachable"),
            (["ConnectError", "NetworkError", "TransportError"], "unreachable"),
            (["RuntimeError"], "unreachable"),
            ([], "unreachable"),
        ],
    )
    def test_the_error_to_state_map(self, class_names, code):
        assert probe_code(class_names) == code


class TestProbeForRealExceptions:
    @pytest.mark.parametrize(
        ("exc", "state"),
        [
            (GatedRepoError("gated", response=_response(401)), "unreachable"),
            (RepositoryNotFoundError("missing", response=_response(404)), "repo-missing"),
            (DisabledRepoError("disabled", response=_response(403)), "repo-missing"),
            (RevisionNotFoundError("no revision", response=_response(404)), "unreachable"),
            (LocalEntryNotFoundError("not cached"), "unreachable"),
            (RemoteEntryNotFoundError("no file", response=_response(404)), "absent"),
            (EntryNotFoundError("no entry"), "absent"),
            (HfHubHTTPError("server error", response=_response(503)), "unreachable"),
            (BadRequestError("bad request", response=_response(400)), "unreachable"),
            (OfflineModeIsEnabled("offline"), "unreachable"),
            (httpx.ConnectError("refused"), "unreachable"),
            (RuntimeError("boom"), "unreachable"),
        ],
    )
    def test_state_and_exc_for_each_class(self, exc, state):
        probe = huggingface._probe_for(exc)
        assert probe.state == state
        if state in ("unreachable", "repo-missing"):
            assert probe.exc is exc
        else:
            assert probe.exc is None

    def test_hf_validation_error_is_raised_not_probed(self):
        with pytest.raises(HFValidationError):
            huggingface._probe_for(HFValidationError("bad repo id"))


class TestFetchModelInfo:
    def test_present_returns_the_info_and_a_present_probe(self):
        adapter = HuggingFaceAdapter()
        info = _info()
        with patch.object(adapter._api, "model_info", return_value=info) as model_info:
            result, probe = adapter.fetch_model_info("org/model")
        assert result is info
        assert probe == ClientProbe("present", None)
        model_info.assert_called_once_with("org/model", expand=DEFAULT_EXPAND)

    def test_a_caller_expand_overrides_the_default(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "model_info", return_value=_info()) as model_info:
            adapter.fetch_model_info("org/model", expand=["sha"])
        model_info.assert_called_once_with("org/model", expand=["sha"])

    def test_a_server_error_is_unreachable_with_the_exception_and_no_retry(self):
        adapter = HuggingFaceAdapter()
        exc = HfHubHTTPError("503 Service Unavailable", response=_response(503))
        with patch.object(adapter._api, "model_info", side_effect=exc) as model_info:
            result, probe = adapter.fetch_model_info("org/model")
        assert result is None
        assert probe.state == "unreachable"
        assert probe.exc is exc
        assert model_info.call_count == 1

    def test_a_network_error_is_unreachable_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = httpx.ConnectError("refused")
        with patch.object(adapter._api, "model_info", side_effect=exc):
            result, probe = adapter.fetch_model_info("org/model")
        assert result is None
        assert probe == ClientProbe("unreachable", exc)

    def test_a_missing_or_private_repo_is_repo_missing_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = RepositoryNotFoundError("Repository Not Found", response=_response(404))
        with patch.object(adapter._api, "model_info", side_effect=exc):
            result, probe = adapter.fetch_model_info("org/model")
        assert result is None
        assert probe == ClientProbe("repo-missing", exc)

    def test_a_disabled_repo_is_repo_missing_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = DisabledRepoError("disabled", response=_response(403))
        with patch.object(adapter._api, "model_info", side_effect=exc):
            result, probe = adapter.fetch_model_info("org/model")
        assert result is None
        assert probe == ClientProbe("repo-missing", exc)

    def test_a_gated_repo_is_unreachable_not_repo_missing(self):
        adapter = HuggingFaceAdapter()
        exc = GatedRepoError("gated", response=_response(401))
        with patch.object(adapter._api, "model_info", side_effect=exc):
            result, probe = adapter.fetch_model_info("org/model")
        assert result is None
        assert probe == ClientProbe("unreachable", exc)

    def test_an_unexpected_exception_is_unreachable_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = RuntimeError("unexpected")
        with patch.object(adapter._api, "model_info", side_effect=exc):
            result, probe = adapter.fetch_model_info("org/model")
        assert result is None
        assert probe == ClientProbe("unreachable", exc)

    def test_a_malformed_repo_id_raises(self):
        adapter = HuggingFaceAdapter()
        with patch.object(
            adapter._api, "model_info", side_effect=HFValidationError("Repo id must be valid")
        ):
            with pytest.raises(HFValidationError):
                adapter.fetch_model_info("not a valid id")


class TestFetchArtifact:
    def test_present_returns_utf8_text_and_passes_no_revision_by_default(self, tmp_path):
        path = tmp_path / "README.md"
        path.write_text("café ✓\n", encoding="utf-8")
        adapter = HuggingFaceAdapter()
        with patch.object(huggingface, "hf_hub_download", return_value=str(path)) as download:
            text, probe = adapter.fetch_artifact("org/model", "README.md")
        assert text == "café ✓\n"
        assert probe == ClientProbe("present", None)
        download.assert_called_once_with(
            "org/model", "README.md", cache_dir=tempfile.gettempdir()
        )

    def test_a_given_revision_is_passed_through(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text('{"model_type": "llama"}', encoding="utf-8")
        adapter = HuggingFaceAdapter()
        with patch.object(huggingface, "hf_hub_download", return_value=str(path)) as download:
            text, probe = adapter.fetch_artifact("org/model", "config.json", revision="abc123")
        assert text == '{"model_type": "llama"}'
        assert probe == ClientProbe("present", None)
        download.assert_called_once_with(
            "org/model",
            "config.json",
            cache_dir=tempfile.gettempdir(),
            revision="abc123",
        )

    def test_a_missing_file_is_absent_with_no_exception(self):
        adapter = HuggingFaceAdapter()
        exc = RemoteEntryNotFoundError("no config.json", response=_response(404))
        with patch.object(huggingface, "hf_hub_download", side_effect=exc):
            text, probe = adapter.fetch_artifact("org/model", "config.json")
        assert text is None
        assert probe == ClientProbe("absent", None)

    def test_a_gated_artifact_is_unreachable_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = GatedRepoError("gated", response=_response(401))
        with patch.object(huggingface, "hf_hub_download", side_effect=exc):
            text, probe = adapter.fetch_artifact("org/model", "README.md")
        assert text is None
        assert probe == ClientProbe("unreachable", exc)

    def test_a_missing_repo_is_repo_missing_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = RepositoryNotFoundError("Repository Not Found", response=_response(404))
        with patch.object(huggingface, "hf_hub_download", side_effect=exc):
            text, probe = adapter.fetch_artifact("org/model", "README.md")
        assert text is None
        assert probe == ClientProbe("repo-missing", exc)

    def test_a_revision_not_found_is_unreachable_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = RevisionNotFoundError("no such revision", response=_response(404))
        with patch.object(huggingface, "hf_hub_download", side_effect=exc):
            text, probe = adapter.fetch_artifact("org/model", "README.md", revision="deadbeef")
        assert text is None
        assert probe == ClientProbe("unreachable", exc)

    def test_a_local_cache_miss_is_unreachable_not_absent(self):
        adapter = HuggingFaceAdapter()
        exc = LocalEntryNotFoundError("not cached and offline")
        with patch.object(huggingface, "hf_hub_download", side_effect=exc):
            text, probe = adapter.fetch_artifact("org/model", "README.md")
        assert text is None
        assert probe == ClientProbe("unreachable", exc)

    def test_a_network_error_is_unreachable_with_the_exception(self):
        adapter = HuggingFaceAdapter()
        exc = httpx.ConnectError("refused")
        with patch.object(huggingface, "hf_hub_download", side_effect=exc):
            text, probe = adapter.fetch_artifact("org/model", "README.md")
        assert text is None
        assert probe == ClientProbe("unreachable", exc)

    def test_an_undecodable_file_is_unreachable_with_its_decode_error(self, tmp_path):
        path = tmp_path / "README.md"
        path.write_bytes(b"\xff\xfe\xfa")
        adapter = HuggingFaceAdapter()
        with patch.object(huggingface, "hf_hub_download", return_value=str(path)):
            text, probe = adapter.fetch_artifact("org/model", "README.md")
        assert text is None
        assert probe.state == "unreachable"
        assert isinstance(probe.exc, UnicodeDecodeError)

    def test_a_malformed_repo_id_raises(self):
        adapter = HuggingFaceAdapter()
        with patch.object(
            huggingface,
            "hf_hub_download",
            side_effect=HFValidationError("Repo id must be valid"),
        ):
            with pytest.raises(HFValidationError):
                adapter.fetch_artifact("not a valid id", "README.md")


class TestListInventory:
    def test_is_lazy_until_iterated(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", return_value=[]) as list_models:
            rows = adapter.list_inventory(filter="library:gguf")
            list_models.assert_not_called()
            assert list(rows) == []
        list_models.assert_called_once_with(filter="library:gguf", expand=DISCOVERY_EXPAND)

    def test_full_suppresses_the_discovery_expand(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", return_value=[]) as list_models:
            list(adapter.list_inventory(search="q", full=True))
        list_models.assert_called_once_with(search="q", full=True)

    def test_a_caller_expand_is_passed_through(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", return_value=[]) as list_models:
            list(adapter.list_inventory(expand=["sha"]))
        list_models.assert_called_once_with(expand=["sha"])

    def test_a_mid_listing_failure_raises_after_the_rows_already_yielded(self):
        adapter = HuggingFaceAdapter()

        def pages():
            yield _info(id="org/one")
            raise RuntimeError("page 2 failed")

        with patch.object(adapter._api, "list_models", return_value=pages()):
            rows = adapter.list_inventory()
            assert next(rows).id == "org/one"
            with pytest.raises(RuntimeError, match="page 2 failed"):
                next(rows)


class TestGetDetailShim:
    def test_a_failed_model_info_raises_the_same_exception(self):
        adapter = HuggingFaceAdapter()
        exc = RepositoryNotFoundError("Repository Not Found", response=_response(404))
        with patch.object(adapter._api, "model_info", side_effect=exc):
            with pytest.raises(RepositoryNotFoundError) as caught:
                adapter.get_detail("org/model")
        assert caught.value is exc

    def test_a_failed_config_and_card_are_none_and_empty(self):
        adapter = HuggingFaceAdapter()

        def every_file_absent(repo_id, filename, cache_dir=None):
            raise RemoteEntryNotFoundError("missing", response=_response(404))

        with patch.object(adapter._api, "model_info", return_value=_info()):
            with patch.object(huggingface, "hf_hub_download", side_effect=every_file_absent):
                ctx = adapter.get_detail("org/model")
        assert ctx.model_input.config is None
        assert ctx.card_text == ""
        assert ctx.base_model is None
        assert ctx.model_input.model_id == "org/model"


class TestSearchShim:
    def test_a_listing_error_is_logged_and_gives_an_empty_list(self, caplog):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", side_effect=RuntimeError("down")):
            with caplog.at_level(logging.ERROR):
                assert adapter.search("q") == []
        assert "HuggingFace search error: down" in caplog.text

    def test_search_keeps_full_true_and_sends_no_discovery_expand(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", return_value=[]) as list_models:
            adapter.search("q", limit=5, filters={"author": "org", "task": "text-generation"})
        list_models.assert_called_once_with(
            search="q",
            author="org",
            pipeline_tag="text-generation",
            sort="likes",
            limit=5,
            full=True,
        )

    def test_library_language_and_tags_become_filter_tokens(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", return_value=[]) as list_models:
            adapter.search(
                "q",
                limit=5,
                filters={"library": "gguf", "language": "en", "tags": ["pytorch", "text-generation"]},
            )
        list_models.assert_called_once_with(
            search="q",
            author=None,
            pipeline_tag=None,
            sort="likes",
            limit=5,
            full=True,
            filter=["library:gguf", "language:en", "pytorch", "text-generation"],
        )

    def test_sort_is_forwarded_and_direction_is_sent_only_when_set(self):
        adapter = HuggingFaceAdapter()
        with patch.object(adapter._api, "list_models", return_value=[]) as list_models:
            adapter.search("q", limit=5, filters={"sort": "downloads", "direction": -1})
        list_models.assert_called_once_with(
            search="q",
            author=None,
            pipeline_tag=None,
            sort="downloads",
            limit=5,
            full=True,
            direction=-1,
        )


class TestLiveDetailFormat:
    def test_a_present_probe_is_a_live_observation_of_the_model_info(self):
        info = _info(
            id="org/model",
            author="org",
            likes=7,
            downloads=9,
            pipeline_tag="text-generation",
            tags=["a", "b"],
            library_name="transformers",
        )
        reply = _formatting.format_live_detail("org/model", info, ClientProbe("present", None))
        assert reply == {
            "source": "live",
            "model_id": "org/model",
            "reachability": "present",
            "error_class": None,
            "author": "org",
            "likes": 7,
            "downloads": 9,
            "pipeline_tag": "text-generation",
            "tags": ["a", "b"],
            "library_name": "transformers",
            "license": None,
            "hint": "Live external observation from the HuggingFace Hub, not a frozen-atlas profile.",
        }

    def test_a_repo_missing_probe_is_the_marked_error_shape_with_its_exception_class(self):
        exc = RepositoryNotFoundError("Repository Not Found", response=_response(404))
        reply = _formatting.format_live_detail("org/model", None, ClientProbe("repo-missing", exc))
        assert reply == {
            "source": "live",
            "model_id": "org/model",
            "reachability": "repo-missing",
            "error_class": "RepositoryNotFoundError",
        }

    def test_an_unreachable_probe_names_its_exception_class(self):
        exc = httpx.ConnectError("refused")
        reply = _formatting.format_live_detail("org/model", None, ClientProbe("unreachable", exc))
        assert reply == {
            "source": "live",
            "model_id": "org/model",
            "reachability": "unreachable",
            "error_class": "ConnectError",
        }

    def test_an_absent_probe_has_no_exception_class(self):
        reply = _formatting.format_live_detail("org/model", None, ClientProbe("absent", None))
        assert reply == {
            "source": "live",
            "model_id": "org/model",
            "reachability": "absent",
            "error_class": None,
        }

    def test_a_non_present_reply_carries_no_profile_fields(self):
        exc = RepositoryNotFoundError("Repository Not Found", response=_response(404))
        reply = _formatting.format_live_detail("org/model", None, ClientProbe("repo-missing", exc))
        assert set(reply) == {"source", "model_id", "reachability", "error_class"}

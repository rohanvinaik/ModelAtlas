"""Hand tests for the trusted ingest entry and the basis tags it reads (R34, R35, R36).

Every test drives `ingest_model` through a stub `SourceAdapter` that returns one crafted `ModelContext`, so no network
call is made. The card reader, `encode`, the extractors, the certifier and the reconciler all run for real.
"""

from __future__ import annotations

import sqlite3

import pytest

import model_atlas.ingest_model as im
from model_atlas.db_queries import is_trusted
from model_atlas.extraction.deterministic import ModelInput, extract
from model_atlas.extraction.patterns import extract as extract_patterns
from model_atlas.extraction.pipeline import _build_canonical_items
from model_atlas.ingest_model import IngestReport, ingest_model
from model_atlas.sources.base import SourceAdapter, SourceSearchResult
from model_atlas.sources.context import ModelContext
from model_atlas.standing import Status

CARD = """---
base_model: org/card-base
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
---
# Tiny

A card body.
"""

CARD_LIST_BASES = """---
base_model:
- org/base-a
- org/base-b
---
# Merged

A merged card.
"""

TINY = "acme/Tiny-Model-7B-Instruct-code-GGUF-Q4_K_M"
TINY_INPUT = ModelInput(
    model_id=TINY,
    author="acme",
    pipeline_tag="text-generation",
    tags=["base_model:org/pattern-base", "gguf", "code", "en", "license:mit", "chat"],
    library_name="gguf",
    likes=5,
    downloads=40,
    created_at="2020-01-01T00:00:00Z",
    license_str="mit",
)

OBSERVED = "acme/Observed-Model"
OBSERVED_INPUT = ModelInput(
    model_id=OBSERVED,
    author="acme",
    pipeline_tag="text-generation",
    config={"architectures": ["LlamaForCausalLM"]},
    safetensors_info={"parameters": {"BF16": 7_000_000_000}},
)

POPULAR = "acme/Popular-Model"
POPULAR_INPUT = ModelInput(
    model_id=POPULAR,
    author="acme",
    pipeline_tag="text-generation",
    config={"architectures": ["LlamaForCausalLM"]},
    likes=5000,
    downloads=2_000_000,
    created_at="2020-01-01T00:00:00Z",
)

FACET = "acme/Facet-Model"
FACET_INPUT = ModelInput(model_id=FACET)


class _StubSource(SourceAdapter):
    """A source that returns one crafted ModelContext and records each fetch. It never searches."""

    def __init__(self, ctx: ModelContext) -> None:
        self._ctx = ctx
        self.fetched: list[str] = []
        self.searches = 0

    @property
    def name(self) -> str:
        return "stub"

    def search(
        self, query: str, *, limit: int = 20, filters: dict | None = None
    ) -> list[SourceSearchResult]:
        self.searches += 1
        return []

    def get_detail(self, model_id: str) -> ModelContext:
        self.fetched.append(model_id)
        return self._ctx


def _ctx(model_input: ModelInput, card: str = "", last_modified: str | None = None) -> ModelContext:
    return ModelContext(
        model_input=model_input, card_text=card, base_model=None, last_modified=last_modified
    )


def _ingest(
    conn: sqlite3.Connection,
    model_input: ModelInput,
    card: str = "",
    last_modified: str | None = None,
) -> IngestReport:
    return ingest_model(
        conn, model_input.model_id, source=_StubSource(_ctx(model_input, card, last_modified))
    )


def _positions(conn: sqlite3.Connection, mid: str) -> dict[str, tuple[int, int, str, str | None]]:
    rows = conn.execute(
        "SELECT bank, path_sign, path_depth, status, reader_version "
        "FROM model_positions WHERE model_id = ?",
        (mid,),
    ).fetchall()
    return {bank: (sign, depth, status, rv) for bank, sign, depth, status, rv in rows}


def _anchors(conn: sqlite3.Connection, mid: str) -> dict[str, tuple[str, float, str | None]]:
    rows = conn.execute(
        "SELECT a.label, a.bank, ma.weight, ma.reader_version FROM model_anchors ma "
        "JOIN anchors a USING (anchor_id) WHERE ma.model_id = ?",
        (mid,),
    ).fetchall()
    return {label: (bank, weight, rv) for label, bank, weight, rv in rows}


def _links(conn: sqlite3.Connection, mid: str) -> list[tuple[str, str, str, str | None]]:
    rows = conn.execute(
        "SELECT source_id, target_id, relation, reader_version FROM model_links "
        "WHERE source_id = ? ORDER BY target_id",
        (mid,),
    ).fetchall()
    return [(source, target, relation, rv) for source, target, relation, rv in rows]


def _metadata(conn: sqlite3.Connection, mid: str) -> dict[str, tuple[str, str]]:
    rows = conn.execute(
        "SELECT key, value, value_type FROM model_metadata WHERE model_id = ?", (mid,)
    ).fetchall()
    return {key: (value, value_type) for key, value, value_type in rows}


# --- Fetch and the trust stamp on positions -------------------------------------------------------------------


def test_fetches_once_and_never_searches(conn: sqlite3.Connection) -> None:
    source = _StubSource(_ctx(OBSERVED_INPUT))
    ingest_model(conn, OBSERVED, source=source)
    assert source.fetched == [OBSERVED]
    assert source.searches == 0


def test_observed_architecture_and_efficiency_are_trusted(conn: sqlite3.Connection) -> None:
    _ingest(conn, OBSERVED_INPUT)
    pos = _positions(conn, OBSERVED)
    assert pos["ARCHITECTURE"][2] == "known"
    assert pos["ARCHITECTURE"][3] == "deterministic:1"
    assert pos["EFFICIENCY"][2] == "known"
    assert pos["EFFICIENCY"][3] == "deterministic:1"
    assert is_trusted(pos["EFFICIENCY"][3]) is True


def test_inferred_positions_are_written_untrusted(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT, CARD)
    pos = _positions(conn, TINY)
    # The name parse ("7B") and the pipeline_tag fallback to ARCHITECTURE are both INTERPOLATED, so both are unstamped.
    assert pos["EFFICIENCY"][2:] == ("interpolated", None)
    assert pos["ARCHITECTURE"][2:] == ("interpolated", None)
    assert is_trusted(pos["EFFICIENCY"][3]) is False


def test_pattern_positions_are_untrusted_and_the_card_overrides_them(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT, CARD)
    pos = _positions(conn, TINY)
    # DOMAIN and TRAINING come only from the pattern extractor: written, unstamped, PROPOSED.
    assert pos["DOMAIN"][2:] == ("proposed", None)
    assert pos["TRAINING"][2:] == ("proposed", None)
    # CAPABILITY and COMPATIBILITY are stated by the card too. The card is written after the pattern and wins.
    assert pos["CAPABILITY"][3] == "frontmatter:1"
    assert pos["COMPATIBILITY"][3] == "frontmatter:1"


def test_quality_is_not_written_and_neither_are_its_anchors(conn: sqlite3.Connection) -> None:
    # extract() does emit QUALITY and its popularity anchors for this model, so the test checks that first.
    det = extract(POPULAR_INPUT)
    assert det.quality.known is True
    popularity = {"high-downloads", "community-favorite"}
    assert popularity <= {a.label for a in det.anchors if a.bank == "QUALITY"}
    _ingest(conn, POPULAR_INPUT)
    assert "QUALITY" not in _positions(conn, POPULAR)
    assert not popularity & set(_anchors(conn, POPULAR))


# --- Lineage --------------------------------------------------------------------------------------------------


def test_lineage_comes_only_from_the_card(conn: sqlite3.Connection) -> None:
    report = _ingest(conn, TINY_INPUT, CARD)
    # The tag-derived base (org/pattern-base) is not a link. The card's base_model is the only one.
    assert _links(conn, TINY) == [(TINY, "org/card-base", "fine_tuned_from", "frontmatter:1")]
    assert _positions(conn, TINY)["LINEAGE"] == (1, 1, "known", "frontmatter:1")
    assert report.links == 1


def test_a_list_of_base_models_gives_one_link_per_base(conn: sqlite3.Connection) -> None:
    merged = "acme/Merged-Model"
    _ingest(conn, ModelInput(model_id=merged), CARD_LIST_BASES)
    links = _links(conn, merged)
    assert [target for _, target, _, _ in links] == ["org/base-a", "org/base-b"]
    assert all(rv == "frontmatter:1" for *_, rv in links)


def test_the_trusted_path_writes_no_tag_lineage_and_no_relationships(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _not_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("the trusted path must not run this step")

    monkeypatch.setattr("model_atlas.extraction.pipeline.infer_relationships", _not_called)
    monkeypatch.setattr("model_atlas.extraction.pipeline.extract_vibe_summary", _not_called)
    _ingest(conn, TINY_INPUT)  # no card: the tag-derived base must not become a link
    assert _links(conn, TINY) == []


# --- Anchors and their stamps ---------------------------------------------------------------------------------


def test_anchor_stamps_follow_the_basis(conn: sqlite3.Connection) -> None:
    _ingest(conn, OBSERVED_INPUT)
    observed = _anchors(conn, OBSERVED)
    assert observed["decoder-only"][2] == "deterministic:1"  # config architecture
    assert observed["7B-class"][2] == "deterministic:1"  # safetensors count
    assert observed["safetensors"][2] == "certifier:1"  # auto-added by a rule

    _ingest(conn, TINY_INPUT, CARD)
    tiny = _anchors(conn, TINY)
    assert tiny["7B-class"][2] is None  # name-parse EFFICIENCY: inferred
    assert tiny["decoder-only"][2] is None  # pipeline_tag fallback ARCHITECTURE: inferred
    assert tiny["commercial-use-allowed"][2] == "deterministic:1"  # the author's license tag
    assert tiny["llama-cpp-compatible"][2] == "certifier:1"  # auto-added by a rule
    assert tiny["code-generation"][2] is None  # pattern
    assert tiny["chat"][2] is None  # pattern


def test_card_facet_anchor_keeps_the_card_stamp(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    facet = {
        "op": "upsert",
        "table": "model_anchors",
        "key": {"model_id": FACET, "anchor_label": "multilingual", "bank": "DOMAIN"},
        "row": {
            "weight": -1.0,
            "status": "known",
            "resolution": "resolved",
            "warrant": None,
            "reader_version": "facet_rule:1",
        },
        "host": "card_encode",
        "captured_at": "T",
    }
    # Facet statements come from the card reader, which this hand test stubs to a single facet item.
    monkeypatch.setattr(im, "encode", lambda model_id, statements, captured_at="": [facet])
    report = _ingest(conn, FACET_INPUT, "stubbed card")
    assert _anchors(conn, FACET)["multilingual"] == ("DOMAIN", -1.0, "facet_rule:1")
    # The pattern extractor also writes an anchor for this bare model id, so the count is the rows written.
    assert report.anchors == len(_anchors(conn, FACET))


# --- Metadata, held content and counts ------------------------------------------------------------------------


def test_held_license_is_written_after_the_deterministic_license(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT, CARD)
    assert _metadata(conn, TINY)["license"] == ("apache-2.0", "held_content")


def test_card_held_benchmark_lands_as_held_metadata_not_a_position(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = {
        "op": "upsert",
        "table": "model_metadata",
        "key": {"model_id": FACET, "key": "benchmark"},
        "row": {"value": "MMLU 71.2", "value_type": "held_content"},
        "host": "card_encode",
        "captured_at": "T",
    }
    # Held content is the card reader's HELD channel, which this hand test stubs to a single held benchmark item.
    monkeypatch.setattr(im, "encode", lambda model_id, statements, captured_at="": [held])
    report = _ingest(conn, FACET_INPUT, "stubbed card")
    assert _metadata(conn, FACET)["benchmark"] == ("MMLU 71.2", "held_content")
    assert report.held == 1
    # The benchmark derives no bank position: only the pattern positions of this bare model are written, unstamped.
    positions = _positions(conn, FACET)
    assert set(positions) == {"CAPABILITY", "COMPATIBILITY", "DOMAIN", "TRAINING"}
    assert all(value[3] is None for value in positions.values())


def test_metadata_keys_and_exclusions(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT, CARD, last_modified="2026-12-01T00:00:00+00:00")
    meta = _metadata(conn, TINY)
    assert meta["created_at"] == ("2020-01-01T00:00:00Z", "datetime")
    assert meta["likes"] == ("5", "int")
    assert meta["quantization_level"] == ("GGUF", "str")  # pattern metadata
    assert meta["supported_languages"] == ('["en"]', "json")  # pattern metadata
    assert meta["inference_hardware_req"] == ("mid-range-GPU", "str")
    assert meta["last_modified"] == ("2026-12-01T00:00:00+00:00", "str")
    assert "vibe_summary" not in meta
    assert not [key for key in meta if key.startswith("benchmark") or key == "card_quality"]


def test_last_modified_is_absent_when_the_source_has_none(conn: sqlite3.Connection) -> None:
    _ingest(conn, OBSERVED_INPUT, last_modified=None)
    assert "last_modified" not in _metadata(conn, OBSERVED)


def test_counts_are_as_submitted_and_match_the_rows_when_only_the_kind_presumption_overlaps(
    conn: sqlite3.Connection,
) -> None:
    report = _ingest(conn, OBSERVED_INPUT)
    # The LlamaForCausalLM kind presumes text-generation on this empty card: one interpolated CAPABILITY position and
    # its cell are the designed addition over the pre-kind counts (positions 6, cells 0). The presumed position takes
    # the CAPABILITY key that the deterministic placeholder already holds, so the rows number one fewer than submitted.
    assert report == IngestReport(
        model_id=OBSERVED, positions=7, links=0, anchors=4, cells=1, metadata=5, held=0
    )
    assert len(_positions(conn, OBSERVED)) == report.positions - 1
    assert len(_anchors(conn, OBSERVED)) == report.anchors
    assert len(_metadata(conn, OBSERVED)) == report.metadata


def test_counts_for_a_card_that_overlaps_the_extractors(conn: sqlite3.Connection) -> None:
    report = _ingest(conn, TINY_INPUT, CARD, last_modified="2026-12-01T00:00:00+00:00")
    # Nine position items are submitted: ARCHITECTURE, EFFICIENCY, four pattern positions and three card positions.
    # CAPABILITY and COMPATIBILITY are submitted twice, so the rows number seven.
    assert report == IngestReport(
        model_id=TINY, positions=9, links=1, anchors=10, cells=3, metadata=12, held=1
    )
    assert len(_positions(conn, TINY)) == 7


# --- The legacy default, and the basis tags the trusted path reads --------------------------------------------


def test_legacy_default_keeps_quality_and_lineage_unstamped() -> None:
    inp = TINY_INPUT
    pat = extract_patterns(
        model_id=inp.model_id,
        author=inp.author,
        tags=inp.tags,
        library_name=inp.library_name,
        pipeline_tag=inp.pipeline_tag,
    )
    items = _build_canonical_items(inp, extract(inp), pat, "T")
    banks = {item["key"]["bank"] for item in items if item["table"] == "model_positions"}
    assert {"QUALITY", "LINEAGE"} <= banks
    assert all("reader_version" not in item["row"] for item in items)


def test_pipeline_tag_architecture_is_inferred_and_config_architecture_is_observed() -> None:
    fallback = extract(ModelInput(model_id="test/x", pipeline_tag="text-generation"))
    assert fallback.architecture.status is Status.INTERPOLATED
    assert extract(OBSERVED_INPUT).architecture.status is Status.KNOWN


def test_name_parse_efficiency_is_inferred_and_safetensors_efficiency_is_observed() -> None:
    assert extract(TINY_INPUT).efficiency.status is Status.INTERPOLATED
    assert extract(OBSERVED_INPUT).efficiency.status is Status.KNOWN


def test_anchor_inferred_flags_follow_their_basis() -> None:
    tiny = {a.label: a.inferred for a in extract(TINY_INPUT).anchors}
    assert tiny["7B-class"] is True  # name-parse EFFICIENCY
    assert tiny["decoder-only"] is True  # pipeline_tag fallback ARCHITECTURE
    assert tiny["commercial-use-allowed"] is False  # the author's license tag
    observed = {a.label: a.inferred for a in extract(OBSERVED_INPUT).anchors}
    assert observed["decoder-only"] is False  # config architecture
    assert observed["7B-class"] is False  # safetensors count
    popular = {a.label: a.inferred for a in extract(POPULAR_INPUT).anchors}
    assert popular["high-downloads"] is True  # popularity

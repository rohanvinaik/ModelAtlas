"""Hand tests for the trusted ingest entry and the basis tags it reads (R34, R35, R36).

Every test drives `ingest_model` through a stub `SourceAdapter` that returns one crafted `ModelContext`, so no network
call is made. The semantic card reader, `place`, the extractors and the reconciler all run for real.
"""

from __future__ import annotations

import sqlite3

from model_atlas.db_queries import is_trusted
from model_atlas.extraction.deterministic import ModelInput, extract
from model_atlas.extraction.pipeline import _build_canonical_items, build_placement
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
    assert pos["ARCHITECTURE"][3] == "card_place:1"
    assert pos["EFFICIENCY"][2] == "known"
    assert pos["EFFICIENCY"][3] == "card_place:1"
    assert is_trusted(pos["EFFICIENCY"][3]) is True


def test_quality_is_not_written_and_neither_are_its_anchors(conn: sqlite3.Connection) -> None:
    # QUALITY is derive-only (R35): extract() carries no QUALITY position or anchor, and the ingest writes neither.
    assert not [a for a in extract(POPULAR_INPUT).anchors if a.bank == "QUALITY"]
    _ingest(conn, POPULAR_INPUT)
    assert "QUALITY" not in _positions(conn, POPULAR)
    assert not {"high-downloads", "community-favorite"} & set(_anchors(conn, POPULAR))


# --- Lineage --------------------------------------------------------------------------------------------------


def test_lineage_comes_only_from_the_card(conn: sqlite3.Connection) -> None:
    report = _ingest(conn, TINY_INPUT, CARD)
    # The tag-derived base (org/pattern-base) is not a link. The card's base_model is the only one, and a bare
    # base_model states descent without saying how, so the relation is derived_from (not fine_tuned_from).
    assert _links(conn, TINY) == [(TINY, "org/card-base", "derived_from", "card_place:1")]
    assert _positions(conn, TINY)["LINEAGE"] == (1, 1, "known", "card_place:1")
    assert report.links == 1


def test_a_list_of_base_models_gives_one_link_per_base(conn: sqlite3.Connection) -> None:
    merged = "acme/Merged-Model"
    _ingest(conn, ModelInput(model_id=merged), CARD_LIST_BASES)
    links = _links(conn, merged)
    assert [target for _, target, _, _ in links] == ["org/base-a", "org/base-b"]
    assert all(rv == "card_place:1" for *_, rv in links)


def test_the_trusted_path_writes_no_tag_lineage_and_no_relationships(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT)  # no card: the tag-derived base must not become a link
    assert _links(conn, TINY) == []


# --- Anchors and their stamps ---------------------------------------------------------------------------------


def test_anchor_stamps_follow_the_basis(conn: sqlite3.Connection) -> None:
    _ingest(conn, OBSERVED_INPUT)
    observed = _anchors(conn, OBSERVED)
    assert observed["decoder-only"][2] == "card_place:1"  # config architecture
    assert observed["7B-class"][2] == "card_place:1"  # safetensors count
    assert observed["safetensors"][2] == "card_place:1"  # the supplied format

    _ingest(conn, TINY_INPUT, CARD)
    tiny = _anchors(conn, TINY)
    assert tiny["commercial-use-allowed"][2] == "card_place:1"  # the author's license tag


# --- Metadata, held content and counts ------------------------------------------------------------------------


def test_held_license_is_written_after_the_deterministic_license(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT, CARD)
    assert _metadata(conn, TINY)["license"] == ("apache-2.0", "held_content")


def test_metadata_keys_and_exclusions(conn: sqlite3.Connection) -> None:
    _ingest(conn, TINY_INPUT, CARD, last_modified="2026-12-01T00:00:00+00:00")
    meta = _metadata(conn, TINY)
    assert meta["created_at"] == ("2020-01-01T00:00:00Z", "datetime")
    assert meta["likes"] == ("5", "int")
    assert meta["last_modified"] == ("2026-12-01T00:00:00+00:00", "str")
    assert "vibe_summary" not in meta
    assert not [key for key in meta if key.startswith("benchmark") or key == "card_quality"]
    # A 7B model's hardware estimate comes from its observed parameter total.
    _ingest(conn, OBSERVED_INPUT)
    observed = _metadata(conn, OBSERVED)
    assert observed["parameter_count_b"] == ("7.0", "float")
    assert observed["inference_hardware_req"] == ("mid-range-GPU", "str")


def test_last_modified_is_absent_when_the_source_has_none(conn: sqlite3.Connection) -> None:
    _ingest(conn, OBSERVED_INPUT, last_modified=None)
    assert "last_modified" not in _metadata(conn, OBSERVED)


def test_counts_are_as_submitted_and_match_the_rows(conn: sqlite3.Connection) -> None:
    report = _ingest(conn, OBSERVED_INPUT)
    assert report == IngestReport(
        model_id=OBSERVED, positions=3, links=0, anchors=3, cells=4, metadata=6, held=0
    )
    assert len(_positions(conn, OBSERVED)) == report.positions
    assert len(_anchors(conn, OBSERVED)) == report.anchors
    assert len(_metadata(conn, OBSERVED)) == report.metadata


def test_counts_for_a_card_are_as_submitted_and_match_the_rows(conn: sqlite3.Connection) -> None:
    report = _ingest(conn, TINY_INPUT, CARD, last_modified="2026-12-01T00:00:00+00:00")
    assert report.links == 1
    assert report.held == 1
    assert report.positions == len(_positions(conn, TINY))
    assert report.anchors == len(_anchors(conn, TINY))
    assert report.cells == conn.execute(
        "SELECT COUNT(*) FROM model_position_cells WHERE model_id = ?", (TINY,)
    ).fetchone()[0]
    # The deterministic license and the card's held license share a key: submitted twice, one row.
    assert report.metadata + report.held == len(_metadata(conn, TINY)) + 1


# --- The basis tags the trusted path reads --------------------------------------------------------------------


def test_trusted_items_write_no_quality_or_lineage_position_and_stamp_every_position() -> None:
    # The canonical-items helper writes only the model entity: every position comes through placement.
    assert [item["table"] for item in _build_canonical_items(TINY_INPUT, "T")] == ["models"]
    items = build_placement(_ctx(OBSERVED_INPUT), "T").items
    position_rows = [item["row"] for item in items if item["table"] == "model_positions"]
    banks = {item["key"]["bank"] for item in items if item["table"] == "model_positions"}
    # QUALITY is derive-only (R35) and the card is the only lineage source (R34): neither position is written here.
    assert "QUALITY" not in banks
    assert "LINEAGE" not in banks
    assert "ARCHITECTURE" in banks
    # Every position carries a reader stamp.
    assert all(row["reader_version"] for row in position_rows)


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

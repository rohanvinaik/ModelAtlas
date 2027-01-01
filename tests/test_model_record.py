"""Hand tests for the factored trusted ingest: build_model_record, apply_record and the ModelRecord JSON line (P3a, R38).

The build side holds no connection, so the build test makes every write call raise. The apply side runs against an
in-memory database. The semantic card reader, `place`, the extractors and the reconciler run for real, except
where a test stubs `build_placement` to a crafted card output, as the existing suite does.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import replace
from typing import Any

import pytest

import model_atlas.db as db
import model_atlas.ingest_model as im
from model_atlas.extraction.deterministic import ModelInput
from model_atlas.ingest_model import IngestReport, apply_record, build_model_record, ingest_model
from model_atlas.record import from_jsonl, to_jsonl
from model_atlas.sources.base import SourceAdapter, SourceSearchResult
from model_atlas.sources.context import ModelContext

CARD = """---
base_model: org/card-base
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
---
# Tiny

A card body.
"""

# The same card with its base_model removed: the lineage link and its LINEAGE position are no longer stated.
CARD_WITHOUT_BASE = """---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
---
# Tiny

A card body.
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
LAST_MODIFIED = "2026-12-01T00:00:00+00:00"

OBSERVED = "acme/Observed-Model"
OBSERVED_INPUT = ModelInput(
    model_id=OBSERVED,
    author="acme",
    pipeline_tag="text-generation",
    config={"architectures": ["LlamaForCausalLM"]},
    safetensors_info={"parameters": {"BF16": 7_000_000_000}},
)

FACET = "acme/Facet-Model"
FACET_INPUT = ModelInput(model_id=FACET)


class _StubSource(SourceAdapter):
    """Returns one crafted ModelContext for any model id. It never searches."""

    def __init__(self, ctx: ModelContext) -> None:
        self._ctx = ctx

    @property
    def name(self) -> str:
        return "stub"

    def search(
        self, query: str, *, limit: int = 20, filters: dict | None = None
    ) -> list[SourceSearchResult]:
        return []

    def get_detail(self, model_id: str) -> ModelContext:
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


def _fresh_conn() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    db.init_db(connection)
    return connection


def _dump(conn: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of the tables an ingest writes, in a stable order. Equal dumps mean the same rows."""
    tables = (
        "models",
        "model_positions",
        "model_position_cells",
        "model_links",
        "model_metadata",
        "anchors",
        "model_anchors",
        "model_metric_history",
    )
    return {
        table: sorted((tuple(row) for row in conn.execute(f"SELECT * FROM {table}")), key=repr)
        for table in tables
    }


def _positions(conn: sqlite3.Connection, mid: str) -> dict[str, tuple[int, int, str, str | None]]:
    rows = conn.execute(
        "SELECT bank, path_sign, path_depth, status, reader_version "
        "FROM model_positions WHERE model_id = ?",
        (mid,),
    ).fetchall()
    return {bank: (sign, depth, status, rv) for bank, sign, depth, status, rv in rows}


def _anchors(conn: sqlite3.Connection, mid: str) -> dict[str, tuple[str, float, float, str, str | None]]:
    """label -> (bank, weight, confidence, status, reader_version)."""
    rows = conn.execute(
        "SELECT a.label, a.bank, ma.weight, ma.confidence, ma.status, ma.reader_version "
        "FROM model_anchors ma JOIN anchors a USING (anchor_id) WHERE ma.model_id = ?",
        (mid,),
    ).fetchall()
    return {label: (bank, weight, conf, status, rv) for label, bank, weight, conf, status, rv in rows}


def _links(conn: sqlite3.Connection, mid: str) -> list[tuple[str, str, str | None, str]]:
    """(target_id, relation, reader_version, status) for the links the model is the source of."""
    rows = conn.execute(
        "SELECT target_id, relation, reader_version, status FROM model_links "
        "WHERE source_id = ? ORDER BY target_id",
        (mid,),
    ).fetchall()
    return [(target, relation, rv, status) for target, relation, rv, status in rows]


def _metadata(conn: sqlite3.Connection, mid: str) -> dict[str, tuple[str, str]]:
    rows = conn.execute(
        "SELECT key, value, value_type FROM model_metadata WHERE model_id = ?", (mid,)
    ).fetchall()
    return {key: (value, value_type) for key, value, value_type in rows}


def _card_facet(label: str, bank: str) -> dict[str, Any]:
    """One card facet item, as encode emits it, stamped by a card rule family (so a retraction can see it)."""
    return {
        "op": "upsert",
        "table": "model_anchors",
        "key": {"model_id": FACET, "anchor_label": label, "bank": bank},
        "row": {
            "weight": 1.0,
            "status": "known",
            "resolution": "resolved",
            "warrant": "null",
            "reader_version": "frontmatter:1",
        },
        "host": "card_encode",
        "captured_at": "T",
    }


# --- The build side: extraction only ---------------------------------------------------------------------------


def test_build_model_record_states_the_record_and_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_write(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("build_model_record must not write")

    monkeypatch.setattr(im, "reconcile_items", no_write)
    monkeypatch.setattr(im, "ensure_anchor", no_write)
    monkeypatch.setattr(im, "retract_absent_card_rows", no_write)
    monkeypatch.setattr(db, "link_anchor", no_write)
    monkeypatch.setattr(db, "set_metadata", no_write)

    record = build_model_record(_ctx(TINY_INPUT, CARD, last_modified=LAST_MODIFIED))

    assert record.model_id == TINY

    # Canonical items are trust-stamped by the one placement path: the card's LINEAGE is stated and known. No position
    # comes from the tags (no ARCHITECTURE: config and safetensors are absent). The only size is the name's `7B`: an
    # INTERPOLATED EFFICIENCY (find-only, not evidence; R60), never a known one.
    positions = {
        item["key"]["bank"]: item["row"] for item in record.canonical_items if item["table"] == "model_positions"
    }
    assert positions["LINEAGE"]["reader_version"] == "card_place:1"
    assert positions["LINEAGE"]["status"] == "known"
    assert "ARCHITECTURE" not in positions
    assert positions["EFFICIENCY"]["status"] == "interpolated"
    assert positions["EFFICIENCY"]["path_nodes"] == '["7B-class"]'
    assert "QUALITY" not in positions
    assert any(
        item["table"] == "models" and item["key"]["model_id"] == "org/card-base"
        for item in record.canonical_items
    )

    # The certifier is retired: the record carries no certified specs; the card's license-derived anchor is a
    # placement output, stamped card_place:1, in the card's own output.
    assert record.certified_anchors == ()
    anchor_items = {
        item["key"]["anchor_label"]: item["row"]
        for item in record.card_encode_output
        if item["table"] == "model_anchors"
    }
    assert anchor_items["commercial-use-allowed"]["reader_version"] == "card_place:1"
    assert "llama-cpp-compatible" not in anchor_items  # no name-pattern/certifier anchor from "GGUF" in the name

    # Metadata is in write order: the structural license, then the card's stated license, then the snapshot and
    # last_modified.
    licenses = [row for row in record.metadata if row["key"] == "license"]
    assert [row["value_type"] for row in licenses] == ["str", "held_content"]
    assert licenses[1]["value"] == "apache-2.0"
    assert record.metadata[-1] == {"key": "last_modified", "value": LAST_MODIFIED, "value_type": "str"}

    # placement's full output is kept for the retraction, including the link to the card's base model: a bare
    # base_model states descent without saying how, so the relation is derived_from.
    assert any(
        item["table"] == "model_links"
        and item["key"]["target_id"] == "org/card-base"
        and item["key"]["relation"] == "derived_from"
        for item in record.card_encode_output
    )
    # Every call emits the symbolic cell snapshot.
    assert any(item["table"] == "model_metadata" and item["key"]["key"] == "card_position_cell"
               for item in record.card_encode_output)


# The quantization rules are triggered by the structural config quant_method. The model name is never a trusted source.

QUANT_ID = "acme/tiny-llm"
QUANT_LABELS = {"quantized", "GPTQ-available", "AWQ-available", "gptq-quantized", "awq-quantized"}


def _facet_labels(record: Any) -> dict[str, dict[str, Any]]:
    """label -> row for every anchor the card placement emitted."""
    return {
        item["key"]["anchor_label"]: item["row"]
        for item in record.card_encode_output
        if item["table"] == "model_anchors"
    }


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_config_quant_method_places_a_known_quantized_anchor_and_leaves_the_method_a_residual(method: str) -> None:
    record = build_model_record(
        _ctx(ModelInput(model_id=QUANT_ID, config={"quantization_config": {"quant_method": method}}))
    )
    # The certifier rules (GPTQ-available, gptq-quantized, ...) are retired. The config's quant_method is structural
    # evidence for the EFFICIENCY quantization axis, so `quantized` is a known, card_place-stamped anchor, and
    # the specific method the seed does not project is kept as a named residual (not silently dropped).
    assert record.certified_anchors == ()
    labels = _facet_labels(record)
    assert set(labels) & QUANT_LABELS == {"quantized"}
    assert (labels["quantized"]["status"], labels["quantized"]["reader_version"]) == ("known", "card_place:1")
    assert [r for r in record.residuals if r["reason"] == "established_fact_unprojected"
            and r["record"] == "field:config/quantization_config/quant_method:quant_method"]


def test_no_quantization_config_means_no_quant_anchor() -> None:
    record = build_model_record(_ctx(ModelInput(model_id=QUANT_ID)))
    assert not {spec["label"] for spec in record.certified_anchors} & QUANT_LABELS
    assert not set(_facet_labels(record)) & QUANT_LABELS


def test_a_gguf_name_does_not_testify_to_quantization() -> None:
    record = build_model_record(_ctx(ModelInput(model_id="acme/tiny-llm-GGUF")))
    # No name pattern proposes anything (GGUF-available is gone) and nothing trusts quantized from the name.
    assert record.certified_anchors == ()
    assert _facet_labels(record) == {}
    assert not [item for item in record.canonical_items if item["table"] in {"model_positions", "model_anchors"}]


# --- The apply side: the local write --------------------------------------------------------------------------


def test_apply_record_writes_the_trusted_rows_the_record_states() -> None:
    conn = _fresh_conn()
    report = apply_record(conn, build_model_record(_ctx(OBSERVED_INPUT)))

    # Placement writes the positions the evidence states (ARCHITECTURE from the config, EFFICIENCY from the
    # safetensors count, CAPABILITY from the pipeline_tag), the cells for those and for COMPATIBILITY, and the
    # card_position_cell snapshot among the metadata.
    assert report == IngestReport(
        model_id=OBSERVED, positions=3, links=0, anchors=3, cells=4, metadata=6, held=0
    )
    assert _positions(conn, OBSERVED)["ARCHITECTURE"][2:] == ("known", "card_place:1")
    assert _positions(conn, OBSERVED)["EFFICIENCY"][2:] == ("known", "card_place:1")
    anchors = _anchors(conn, OBSERVED)
    assert anchors["decoder-only"][3:] == ("known", "card_place:1")
    assert anchors["7B-class"][:1] == ("EFFICIENCY",)
    assert anchors["safetensors"][3:] == ("known", "card_place:1")
    assert anchors["safetensors"][2] == 1.0  # written as confidence
    assert len(anchors) == report.anchors
    assert len(_metadata(conn, OBSERVED)) == report.metadata
    assert "card_position_cell" in _metadata(conn, OBSERVED)
    assert "QUALITY" not in _positions(conn, OBSERVED)


# --- The metric snapshot: the dynamism input, written at every ingest (R40) -----------------------------------------


def test_each_ingest_writes_a_timestamped_snapshot_of_the_nonzero_counts() -> None:
    record = build_model_record(_ctx(TINY_INPUT, CARD, last_modified=LAST_MODIFIED))
    assert record.metric_snapshot["metrics"] == {
        "likes": {"value": 5.0, "window": "cumulative"},
        "downloads": {"value": 40.0, "window": "rolling-30d"},
    }

    conn = _fresh_conn()
    _ingest(conn, TINY_INPUT, CARD)

    downloads = db.fetch_metric_history(conn, TINY, "downloads")
    likes = db.fetch_metric_history(conn, TINY, "likes")
    assert [value for _, value, _ in downloads] == [40.0]
    assert [window for _, _, window in downloads] == ["rolling-30d"]
    assert [value for _, value, _ in likes] == [5.0]
    assert [window for _, _, window in likes] == ["cumulative"]
    stamp = downloads[0][0]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", stamp)
    assert likes[0][0] == stamp


def test_a_zero_or_missing_count_writes_no_metric_row() -> None:
    conn = _fresh_conn()
    _ingest(conn, ModelInput(model_id="acme/Quiet-Model", likes=0, downloads=7))
    _ingest(conn, ModelInput(model_id="acme/Unseen-Model"))

    assert db.fetch_metric_history(conn, "acme/Quiet-Model", "likes") == []
    assert [value for _, value, _ in db.fetch_metric_history(conn, "acme/Quiet-Model", "downloads")] == [7.0]
    assert db.fetch_metric_history(conn, "acme/Unseen-Model", "downloads") == []
    assert db.fetch_metric_history(conn, "acme/Unseen-Model", "likes") == []


# --- The JSON line and the compose -----------------------------------------------------------------------------


def test_the_jsonl_line_round_trips_exactly_and_applies_identically() -> None:
    record = build_model_record(_ctx(TINY_INPUT, CARD, last_modified=LAST_MODIFIED))
    line = to_jsonl(record)

    assert "\n" not in line
    restored = from_jsonl(line)
    assert restored == record
    assert to_jsonl(restored) == line

    original_conn = _fresh_conn()
    restored_conn = _fresh_conn()
    original_report = apply_record(original_conn, record)
    restored_report = apply_record(restored_conn, restored)
    assert restored_report == original_report
    assert _dump(restored_conn) == _dump(original_conn)


def test_ingest_model_is_build_then_apply() -> None:
    ctx = _ctx(TINY_INPUT, CARD, last_modified=LAST_MODIFIED)
    composed = _fresh_conn()
    stepped = _fresh_conn()

    report = ingest_model(composed, TINY, source=_StubSource(ctx))

    assert report == apply_record(stepped, build_model_record(ctx))
    assert _dump(composed) == _dump(stepped)


# --- The retraction, fired by apply_record (T-Enc2, R36) -------------------------------------------------------


def test_a_re_read_card_that_drops_its_lineage_retracts_the_stale_link_and_position() -> None:
    conn = _fresh_conn()
    first = _ingest(conn, TINY_INPUT, CARD)
    assert first.retractions == 0
    assert _links(conn, TINY) == [("org/card-base", "derived_from", "card_place:1", "known")]
    assert _positions(conn, TINY)["LINEAGE"][2:] == ("known", "card_place:1")

    second = _ingest(conn, TINY_INPUT, CARD_WITHOUT_BASE)

    # The LINEAGE position, its symbolic cell and the link are retracted: each is card-sourced and no longer stated.
    assert second.retractions == 3
    cell = conn.execute(
        "SELECT mask, reader_version FROM model_position_cells WHERE model_id = ? AND bank = 'LINEAGE'", (TINY,)
    ).fetchone()
    assert (cell["mask"], cell["reader_version"]) == (None, "superseded:card")
    assert _links(conn, TINY) == [("org/card-base", "derived_from", "card_place:1", "superseded")]
    assert _positions(conn, TINY)["LINEAGE"][2:] == ("superseded", "card_place:1")
    # The license is still stated by the re-read card, so it is not retracted and it is still the card's.
    assert _metadata(conn, TINY)["license"] == ("apache-2.0", "held_content")


def test_a_restated_facet_survives_a_re_read_that_drops_another(monkeypatch: pytest.MonkeyPatch) -> None:
    # The first read states two facets. The re-read states only the first, so the second is retracted. The first
    # is written again by the same card, and it stays live, because the retraction is given the full card output.
    reads = [
        [_card_facet("multilingual", "DOMAIN"), _card_facet("long-context", "CAPABILITY")],
        [_card_facet("multilingual", "DOMAIN")],
    ]
    real_placement = im.build_placement

    def crafted(ctx: ModelContext, captured_at: str) -> Any:
        # The real placement path, with its item output replaced by the crafted card output for this read.
        return replace(real_placement(ctx, captured_at), items=tuple(reads.pop(0)))

    monkeypatch.setattr(im, "build_placement", crafted)
    conn = _fresh_conn()

    first = _ingest(conn, FACET_INPUT, "stubbed card")
    second = _ingest(conn, FACET_INPUT, "stubbed card")

    assert first.retractions == 0
    assert second.retractions == 1
    anchors = _anchors(conn, FACET)
    assert anchors["multilingual"][3:] == ("known", "frontmatter:1")
    assert anchors["long-context"][3:] == ("superseded", "frontmatter:1")


def test_re_reading_the_same_card_retracts_nothing() -> None:
    conn = _fresh_conn()
    _ingest(conn, TINY_INPUT, CARD)

    again = _ingest(conn, TINY_INPUT, CARD)

    assert again.retractions == 0
    assert _links(conn, TINY) == [("org/card-base", "derived_from", "card_place:1", "known")]

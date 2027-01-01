"""R60: a size from the model name is an INTERPOLATED fallback; MoE totals are structural; active params are metadata.

Three commitments, each tested where it lives:

- the name parse (`extraction.primitives`): a number bounded by `B`/`M`, abstaining on every mixture-of-experts
  notation (`8x7B`, `-A22B`, `-16E`) and on ambiguity;
- the evidence bridge (`cards.evidence`) and placement: a name-only model gets an INTERPOLATED EFFICIENCY (find-only,
  never trusted); a structural count (config, safetensors, card) is never overridden; an MoE's size comes from its
  true total, never its name;
- the metadata path: an MoE's ACTIVE count is the searchable `active_parameters_b` row, and a name-guessed size never
  becomes the cached `parameter_count_b` fact.
"""

from __future__ import annotations

import sqlite3

import pytest

from model_atlas.cards.evidence import NAME_BAND_PREFIX, collect_evidence
from model_atlas.cards.geometry_seed import SEED_GEOMETRY
from model_atlas.cards.object_theory_seed import SEED_THEORY
from model_atlas.cards.place import Placement, place
from model_atlas.cards.semantic_read import read_semantic_card
from model_atlas.db_queries import is_trusted
from model_atlas.extraction.deterministic import ModelInput
from model_atlas.extraction.primitives import (
    has_moe_name_notation,
    is_moe_config,
    name_active_billions,
    name_size_billions,
)
from model_atlas.ingest_model import ingest_model
from model_atlas.sources.base import SourceAdapter, SourceSearchResult
from model_atlas.sources.context import ModelContext

# --- the name parse ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "billions"),
    [
        ("org/Model-7B", 7.0),
        ("org/Llama-2-7b-hf", 7.0),
        ("org/opt-6.7b", 6.7),
        ("org/Qwen2.5-0.5B-Instruct", 0.5),
        ("org/Qwen2.5-7B-Instruct-1M", 7.0),  # a billions token outranks a millions one
        ("org/pythia-70m", 0.07),
        ("org/bloom-560M", 0.56),
        ("org/Llama-3.2-3B", 3.0),
    ],
)
def test_the_name_parse_reads_a_bounded_number_and_unit(model_id: str, billions: float) -> None:
    assert name_size_billions(model_id) == pytest.approx(billions)


@pytest.mark.parametrize(
    "model_id",
    [
        "org/Mixtral-8x7B",  # NxM: an expert shape, not a size
        "org/Mixtral-8x22B-Instruct-v0.1",
        "org/Qwen3-235B-A22B",  # the -A<n>B active suffix: the whole name abstains
        "org/Qwen3-30B-A3B",
        "org/Llama-4-Scout-17B-16E-Instruct",  # an expert count beside a per-expert figure
        "org/gpt2",  # no size
        "org/model-4bit",  # `4b` followed by a letter is a bit width, not a size
        "org/bloom-7b1",  # `7b1` is not a bounded token
        "org/merge-7B-13B",  # two different sizes: ambiguous, abstain
        "org/model-0.01B",  # outside the plausible range
        "Model7B",  # a number glued to a word is not a size token
    ],
)
def test_the_name_parse_abstains(model_id: str) -> None:
    assert name_size_billions(model_id) is None


def test_the_author_part_of_the_id_is_not_parsed() -> None:
    assert name_size_billions("7B-labs/Model") is None


@pytest.mark.parametrize(
    ("model_id", "moe"),
    [
        ("org/Mixtral-8x7B", True),
        ("org/Qwen3-235B-A22B", True),
        ("org/Llama-4-Maverick-17B-128E", True),
        ("org/Model-7B", False),
        ("org/Phi-3-mini-4k-instruct", False),
    ],
)
def test_moe_name_notation(model_id: str, moe: bool) -> None:
    assert has_moe_name_notation(model_id) is moe


@pytest.mark.parametrize(
    ("model_id", "active"),
    [
        ("org/Qwen3-235B-A22B", 22.0),
        ("org/Qwen3-30B-A3B", 3.0),
        ("org/Model-7B", None),
        ("org/Mixtral-8x7B", None),
    ],
)
def test_only_a_labelled_active_figure_is_an_active_count(model_id: str, active: float | None) -> None:
    assert name_active_billions(model_id) == active


@pytest.mark.parametrize(
    ("config", "moe"),
    [
        ({"num_experts": 128}, True),
        ({"num_local_experts": 8}, True),
        ({"n_routed_experts": 256}, True),
        ({"text_config": {"num_experts": 64}}, True),
        ({"architectures": ["MixtralForCausalLM"]}, True),
        ({"model_type": "mixtral"}, True),
        ({"num_experts": 1}, False),
        ({"architectures": ["LlamaForCausalLM"]}, False),
        ({}, False),
        (None, False),
    ],
)
def test_moe_config_detection(config: dict | None, moe: bool) -> None:
    assert is_moe_config(config) is moe


# --- placement: the standing of a name-derived size ---------------------------------------------------------------


def _place(model_id: str, card: str = "# m\n", **evidence_kwargs: object) -> Placement:
    reading = read_semantic_card(card, model_id)
    evidence = collect_evidence(reading, model_id=model_id, **evidence_kwargs)  # type: ignore[arg-type]
    return place(reading, model_id, SEED_GEOMETRY, SEED_THEORY, evidence=evidence)


def _efficiency(pl: Placement) -> dict | None:
    rows = [
        i["row"] for i in pl.items if i["table"] == "model_positions" and i["key"]["bank"] == "EFFICIENCY"
    ]
    return rows[0] if rows else None


def _metadata(pl: Placement) -> dict[str, tuple[str, str]]:
    return {
        i["key"]["key"]: (i["row"]["value"], i["row"]["value_type"])
        for i in pl.items
        if i["table"] == "model_metadata" and i["key"]["key"] != "card_position_cell"
    }


def test_a_name_only_model_gets_an_interpolated_size_that_is_not_evidence() -> None:
    row = _efficiency(_place("org/Model-7B"))
    assert row is not None
    assert row["path_nodes"] == '["7B-class"]'
    assert row["status"] == "interpolated"
    assert not is_trusted(row["reader_version"], row["status"])


def test_a_small_name_lands_in_its_own_band_and_is_still_interpolated() -> None:
    row = _efficiency(_place("org/pythia-70m"))
    assert row is not None
    assert (row["path_nodes"], row["status"]) == ('["sub-1B"]', "interpolated")


@pytest.mark.parametrize("model_id", ["org/Qwen3-235B-A22B", "org/Mixtral-8x7B"])
def test_a_moe_named_model_is_not_sized_from_its_name(model_id: str) -> None:
    assert _efficiency(_place(model_id)) is None


def test_a_silent_model_is_unsized() -> None:
    assert _efficiency(_place("org/Model")) is None


def test_the_name_band_never_overrides_a_structural_count() -> None:
    pl = _place("org/Model-7B", safetensors_info={"total": 70_000_000_000})
    row = _efficiency(pl)
    assert row is not None
    assert (row["path_nodes"], row["status"]) == ('["70B-class"]', "known")
    assert is_trusted(row["reader_version"], row["status"])
    evidence = collect_evidence(
        read_semantic_card("# m\n", "org/Model-7B"),
        model_id="org/Model-7B",
        safetensors_info={"total": 70_000_000_000},
    )
    assert not [e for q in evidence.quantities for e in q.evidence if e.startswith(NAME_BAND_PREFIX)]


def test_the_name_band_never_overrides_a_config_count() -> None:
    row = _efficiency(_place("org/Model-7B", config={"num_parameters": 13_000_000_000}))
    assert row is not None
    assert (row["path_nodes"], row["status"]) == ('["13B-class"]', "known")


def test_the_name_band_never_overrides_a_card_stated_count() -> None:
    row = _efficiency(_place("org/Model-7B", card="# m\nThis model has 70 billion parameters.\n"))
    assert row is not None
    assert row["path_nodes"] == '["70B-class"]'
    assert row["status"] == "known"


def test_an_adapter_is_not_sized_from_its_base_model_name() -> None:
    assert _efficiency(_place("org/Llama-7B-lora", config={"peft_type": "LORA"})) is None


# --- MoE: the true total is the size, the active count is metadata ---------------------------------------------------


def test_a_moe_size_is_its_true_total_and_its_active_count_is_metadata() -> None:
    pl = _place(
        "org/Qwen3-30B-A3B",
        config={"num_experts": 128, "num_active_parameters": 3_000_000_000},
        safetensors_info={"total": 30_000_000_000},
    )
    row = _efficiency(pl)
    assert row is not None
    assert (row["path_nodes"], row["status"]) == ('["30B-class"]', "known")  # the total, not the name's 3B
    assert is_trusted(row["reader_version"], row["status"])
    assert _metadata(pl)["active_parameters_b"] == ("3.0", "float")


def test_a_moe_without_a_structural_total_is_not_sized_from_its_name() -> None:
    # The config declares experts: the name's figure could be active or total, so it never sizes the model.
    assert _efficiency(_place("org/Foo-14B", config={"num_local_experts": 8})) is None


def test_a_name_labelled_active_figure_is_recorded_as_metadata_without_sizing_the_model() -> None:
    pl = _place("org/Qwen3-235B-A22B")
    assert _efficiency(pl) is None
    assert _metadata(pl)["active_parameters_b"] == ("22.0", "float")


def test_a_structural_active_count_outranks_the_name_label() -> None:
    pl = _place(
        "org/Qwen3-30B-A3B",
        config={"num_experts": 128, "num_active_parameters": 3_300_000_000},
        safetensors_info={"total": 30_000_000_000},
    )
    assert _metadata(pl)["active_parameters_b"] == ("3.3", "float")


def test_a_dense_model_records_no_active_count() -> None:
    assert "active_parameters_b" not in _metadata(_place("org/Model-7B", safetensors_info={"total": 7_000_000_000}))


def test_active_params_never_become_an_efficiency_magnitude() -> None:
    # An active count alone (no total) places nothing on the size axis.
    assert _efficiency(_place("org/Model", config={"num_experts": 8, "num_active_parameters": 3_000_000_000})) is None


# --- ingest: what reaches the database ---------------------------------------------------------------------------------


class _Stub(SourceAdapter):
    def __init__(self, ctx: ModelContext) -> None:
        self._ctx = ctx

    @property
    def name(self) -> str:
        return "stub"

    def search(self, query: str, *, limit: int = 20, filters: dict | None = None) -> list[SourceSearchResult]:
        return []

    def get_detail(self, model_id: str) -> ModelContext:
        return self._ctx


def _ingest(conn: sqlite3.Connection, inp: ModelInput) -> dict[str, tuple[str, str]]:
    ingest_model(conn, inp.model_id, source=_Stub(ModelContext(inp, "", None, None)))
    return {
        key: (value, value_type)
        for key, value, value_type in conn.execute(
            "SELECT key, value, value_type FROM model_metadata WHERE model_id = ?", (inp.model_id,)
        )
    }


def test_a_name_guessed_size_is_findable_but_never_the_cached_parameter_count(conn: sqlite3.Connection) -> None:
    meta = _ingest(conn, ModelInput(model_id="acme/Model-7B", author="acme"))
    status = conn.execute(
        "SELECT status FROM model_positions WHERE model_id = ? AND bank = 'EFFICIENCY'", ("acme/Model-7B",)
    ).fetchone()
    assert status is not None and status[0] == "interpolated"
    assert "parameter_count_b" not in meta
    assert "inference_hardware_req" not in meta


def test_a_structural_count_is_still_the_cached_parameter_count(conn: sqlite3.Connection) -> None:
    meta = _ingest(
        conn,
        ModelInput(model_id="acme/Model-7B", author="acme", safetensors_info={"parameters": {"BF16": 7_000_000_000}}),
    )
    assert meta["parameter_count_b"] == ("7.0", "float")


def test_a_moe_ingest_writes_the_total_as_size_and_the_active_count_as_its_own_row(conn: sqlite3.Connection) -> None:
    mid = "acme/Qwen3-30B-A3B"
    meta = _ingest(
        conn,
        ModelInput(
            model_id=mid,
            author="acme",
            config={"num_experts": 128, "num_active_parameters": 3_000_000_000},
            safetensors_info={"total": 30_000_000_000},
        ),
    )
    assert meta["parameter_count_b"] == ("30.0", "float")
    assert meta["active_parameters_b"] == ("3.0", "float")
    status = conn.execute(
        "SELECT status, path_nodes FROM model_positions WHERE model_id = ? AND bank = 'EFFICIENCY'", (mid,)
    ).fetchone()
    assert tuple(status) == ("known", '["30B-class"]')


def test_a_re_ingest_that_no_longer_states_an_active_count_retires_the_row(conn: sqlite3.Connection) -> None:
    mid = "acme/Moe"
    moe = {"num_experts": 8}
    first = _ingest(conn, ModelInput(model_id=mid, author="acme", config={**moe, "num_active_parameters": 2_000_000_000}))
    assert first["active_parameters_b"] == ("2.0", "float")
    meta = _ingest(conn, ModelInput(model_id=mid, author="acme", config=moe))
    assert "active_parameters_b" not in meta

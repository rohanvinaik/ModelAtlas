"""Census verification (design §9 Census, task 12.1).

The residual census runs the pure placement mechanism over frozen observations and exports, per
model, the residual shapes grouped by genealogy — read-only, never opening the canonical store for
writing. This exercises acquire -> frozen store -> census and asserts the export shape and that an
unrecognized disclosure surfaces as a recorded residual (the census is how the thin seed's gaps
become visible over the corpus; R52/R53).
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from huggingface_hub import ModelInfo

from model_atlas.acquisition.acquire import acquire_one
from model_atlas.census import export_census
from model_atlas.sources.huggingface import ClientProbe, HuggingFaceAdapter

_SHA = "0123456789abcdef0123456789abcdef01234567"
_PRESENT = ClientProbe("present", None)
_CONFIG = '{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}'
_BASE = "acme/base-7b"
_FT = "acme/ft-7b"


def _client() -> MagicMock:
    infos = {
        _BASE: ModelInfo(
            id=_BASE, author="acme", sha=_SHA, pipeline_tag="text-generation",
            tags=["7B"], library_name="transformers", downloads=1000, likes=100,
            cardData={"license": "apache-2.0"},
            siblings=[{"rfilename": "config.json"}, {"rfilename": "README.md"}],
        ),
        _FT: ModelInfo(
            id=_FT, author="acme", sha=_SHA, pipeline_tag="text-generation",
            tags=["7B"], library_name="transformers", downloads=50, likes=5,
            cardData={"license": "apache-2.0", "base_model": _BASE, "base_model_relation": "finetune"},
            siblings=[{"rfilename": "config.json"}, {"rfilename": "README.md"}],
        ),
    }
    arts = {
        _BASE: {
            "config.json": (_CONFIG, _PRESENT),
            "README.md": ("# base\nIt has 7 billion parameters. It supports automatic chord transcription.\n", _PRESENT),
        },
        _FT: {
            "config.json": (_CONFIG, _PRESENT),
            "README.md": ("# ft\nFine-tuned from acme/base-7b.\n", _PRESENT),
        },
    }
    c = MagicMock(spec=HuggingFaceAdapter)
    c.fetch_model_info.side_effect = lambda mid, *, expand=None: (infos[mid], _PRESENT)
    c.fetch_artifact.side_effect = lambda mid, filename, *, revision=None: arts[mid][filename]
    return c


def test_census_exports_grouped_residuals_and_opens_no_canonical_store(tmp_path) -> None:
    store = tmp_path / "observations"
    client = _client()
    for mid in (_BASE, _FT):
        entry = acquire_one(mid, client=client, root=store)
        assert entry.sealed

    out = tmp_path / "census.jsonl"
    n = export_census(store, out, limit=None)
    assert n == 2

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert {d["model_id"] for d in lines} == {_BASE, _FT}
    for d in lines:
        assert d["schema"] == "model-atlas.residual-census/1"
        assert "groups" in d and isinstance(d["groups"], list)

    # the base card discloses an unrecognized capability the thin seed cannot place: it surfaces as
    # a recorded residual group (not assimilated, not dropped) — the census's whole purpose.
    base = next(d for d in lines if d["model_id"] == _BASE)
    assert base["groups"], "an unfamiliar capability must surface as a residual the census records"

    # read-only: the census created only its output file; it opened no canonical network.db anywhere
    # under the temp root (it reads the frozen store and runs the pure placement, nothing else).
    assert out.exists()
    assert not list(tmp_path.rglob("network.db"))

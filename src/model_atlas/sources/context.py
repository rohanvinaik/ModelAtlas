"""The fetch result for one model: its structural facts plus its card."""

from __future__ import annotations

from dataclasses import dataclass

from ..extraction.deterministic import ModelInput


@dataclass(frozen=True)
class ModelContext:
    """One model, fetched once: the structural ModelInput and the card.

    `card_text` is the full README.md text, front matter included; "" when the
    model has no card. `base_model` is the card's stated lineage
    (cardData.base_model); a single parent id, a list of ids for a merged model,
    or None when absent. `last_modified` is str() of the hub's last_modified;
    None when absent.
    """

    model_input: ModelInput
    card_text: str
    base_model: str | list[str] | None
    last_modified: str | None

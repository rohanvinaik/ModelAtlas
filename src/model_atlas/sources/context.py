"""The fetch result for one model: its structural facts plus its card."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from dataclasses import dataclass

from ..acquisition.observation import Observation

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


def observation_context(observation: Observation) -> ModelContext:
    """Rebuild the live input shape without a network client, database or clock."""
    fields = observation.metadata.fields
    metrics = observation.metadata.metrics
    config_file = observation.artifacts.files.get("config.json")
    readme_file = observation.artifacts.files.get("README.md")
    config: dict | None = None
    if config_file is not None:
        try:
            config = json.loads(config_file.text)
            if not isinstance(config, dict):
                config = None
        except (ValueError, TypeError):
            # fetch_config reads an unparseable config.json as absent, so it is None here too.
            config = None
    likes = metrics["likes"].value if "likes" in metrics else None
    downloads = metrics["downloads"].value if "downloads" in metrics else None
    created_at = fields.get("created_at")
    last_modified = fields.get("last_modified")
    card_data = fields.get("card_data")
    model_input = ModelInput(
        model_id=fields.get("id") or observation.model_id,
        author=fields.get("author") or "",
        pipeline_tag=fields.get("pipeline_tag") or "",
        tags=list(fields.get("tags") or []),
        library_name=fields.get("library_name") or "",
        likes=int(likes or 0),
        downloads=int(downloads or 0),
        created_at=str(datetime.fromisoformat(created_at)) if created_at else None,
        # get_detail's getattr(info, "license", "") is always "": ModelInfo has no license attribute.
        license_str="",
        safetensors_info=fields.get("safetensors"),
        config=config,
        source="huggingface",
    )
    return ModelContext(
        model_input=model_input,
        card_text="" if readme_file is None else readme_file.text,
        base_model=card_data.get("base_model") if isinstance(card_data, dict) else None,
        last_modified=str(datetime.fromisoformat(last_modified)) if last_modified else None,
    )


def observation_stamp(observation: Observation) -> str:
    """Keep subsecond precision. Two distinct observations must not share a metric-history key."""
    return observation.captured_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

"""Response formatting helpers for the MCP server."""

from __future__ import annotations

import json


def fetch_from_hf_api(model_id: str) -> str:  # pragma: no cover — calls HfApi
    """Fetch model details directly from HuggingFace API."""
    from .sources.huggingface import HuggingFaceAdapter

    api = HuggingFaceAdapter()
    try:
        info, probe = api.fetch_model_info(model_id)
    except Exception as e:
        return json.dumps({"error": f"Failed to fetch model info: {e}"})
    if info is None:
        return json.dumps({"error": f"Failed to fetch model info: {probe.exc}"})

    return json.dumps(
        {
            "source": "huggingface_api",
            "model_id": info.id,
            "author": info.author,
            "likes": info.likes,
            "downloads": info.downloads,
            "pipeline_tag": info.pipeline_tag,
            "tags": list(info.tags or []),
            "library_name": info.library_name,
            "license": getattr(info, "license", None),
            "hint": "This model is not in the semantic network.",
        },
        indent=2,
        default=str,
    )

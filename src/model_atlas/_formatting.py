"""Response formatting helpers for the MCP server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from huggingface_hub import ModelInfo

    from .sources.huggingface import ClientProbe

_LIVE_HINT = "Live external observation from the HuggingFace Hub, not a frozen-atlas profile."


def format_live_detail(model_id: str, info: ModelInfo | None, probe: ClientProbe) -> dict[str, Any]:
    """The live read's reply, from one `fetch_model_info` result.

    Marked `"source": "live"`, so it is never taken for the frozen network's `"source": "network"` profile.
    A non-present probe gets no profile: the reachability state and the caught exception's class (null when
    the probe carries no exception) stand in for it.
    """
    if probe.state != "present" or info is None:
        return {
            "source": "live",
            "model_id": model_id,
            "reachability": probe.state,
            "error_class": None if probe.exc is None else type(probe.exc).__name__,
        }
    return {
        "source": "live",
        "model_id": info.id,
        "reachability": "present",
        "error_class": None,
        "author": info.author,
        "likes": info.likes,
        "downloads": info.downloads,
        "pipeline_tag": info.pipeline_tag,
        "tags": list(info.tags or []),
        "library_name": info.library_name,
        "license": getattr(info, "license", None),
        "hint": _LIVE_HINT,
    }

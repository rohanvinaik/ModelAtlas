"""HuggingFace Hub source adapter, and the one HF fetch client it sits on.

The client's low-level methods (`fetch_model_info`, `fetch_artifact`, `list_inventory`) return each result
paired with a `ClientProbe`: the reachability state of that call and, on a failure state, the caught exception
itself. The client never swallows a failure into an empty value. The two existing callers (`get_detail` and
`search`) are output-preserving shims over these methods; the live read (`server.hf_get_model_detail`) calls
`fetch_model_info` directly.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from huggingface_hub import HfApi, ModelInfo, hf_hub_download
from huggingface_hub.hf_api import ExpandModelProperty_T

from ..extraction.deterministic import ModelInput
from .base import SourceAdapter, SourceSearchResult
from .context import ModelContext

logger = logging.getLogger(__name__)


def probe_code(class_names: list[str]) -> str:
    """The named probe code for a caught exception, from its class names in MRO order.

    This is the error -> state map of the HF client, checked in order; the first match wins. A subclass
    row precedes the parent it subclasses: GatedRepoError (a RepositoryNotFoundError) is "unreachable";
    LocalEntryNotFoundError (an EntryNotFoundError) is "unreachable"; DisabledRepoError is "repo-missing"
    ahead of the generic HfHubHTTPError. Codes:
    "raise" for HFValidationError (a caller bug, never a probe);
    "absent" for EntryNotFoundError (the file is not in the repo);
    "repo-missing" for RepositoryNotFoundError and DisabledRepoError;
    "unreachable" for everything else: gated artifacts, revisions, offline and local-cache misses,
    httpx transport errors, every HfHubHTTPError status, and any other exception.
    """
    if "HFValidationError" in class_names:
        return "raise"
    if "GatedRepoError" in class_names:
        return "unreachable"
    if "RepositoryNotFoundError" in class_names:
        return "repo-missing"
    if "DisabledRepoError" in class_names:
        return "repo-missing"
    if "RevisionNotFoundError" in class_names:
        return "unreachable"
    if "LocalEntryNotFoundError" in class_names:
        return "unreachable"
    if "EntryNotFoundError" in class_names:
        return "absent"
    return "unreachable"


# The mandatory M1-M15 set plus cardData: base_model and the card header (audit-04 section C.2).
DEFAULT_EXPAND: list[ExpandModelProperty_T] = [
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

# The acquisition expand: every property HF 1.4.1 offers for `model_info(expand=...)`, so a frozen observation
# captures the whole model_info surface (R45, audit-04 section C.2). It is never sent together with files_metadata or
# securityStatus: the library raises ValueError for that combination, so siblings come back names-only from this call.
FULL_EXPAND: list[ExpandModelProperty_T] = [
    "author",
    "baseModels",
    "cardData",
    "childrenModelCount",
    "config",
    "createdAt",
    "disabled",
    "downloads",
    "downloadsAllTime",
    "evalResults",
    "gated",
    "gguf",
    "inference",
    "inferenceProviderMapping",
    "lastModified",
    "library_name",
    "likes",
    "mask_token",
    "model-index",
    "pipeline_tag",
    "private",
    "resourceGroup",
    "safetensors",
    "sha",
    "siblings",
    "spaces",
    "tags",
    "transformersInfo",
    "trendingScore",
    "usedStorage",
    "widgetData",
]

# The discovery listing's lighter set. Never sent together with `full=`: the library forbids the pair.
DISCOVERY_EXPAND: list[ExpandModelProperty_T] = [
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


@dataclass(frozen=True)
class ClientProbe:
    """One HF call's reachability. `exc` is the caught exception on "unreachable" and "repo-missing", else None."""

    state: Literal["present", "absent", "unreachable", "repo-missing"]
    exc: Exception | None


def _probe_for(exc: Exception) -> ClientProbe:
    """The probe for a caught exception. HFValidationError is re-raised: a caller bug, never a probe."""
    code = probe_code([cls.__name__ for cls in type(exc).__mro__])
    if code == "raise":
        raise exc
    if code == "absent":
        return ClientProbe("absent", None)
    if code == "repo-missing":
        return ClientProbe("repo-missing", exc)
    return ClientProbe("unreachable", exc)


class HuggingFaceAdapter(SourceAdapter):
    """Source adapter for the HuggingFace Hub, and the one HF fetch client."""

    def __init__(self) -> None:
        self._api = HfApi()

    @property
    def name(self) -> str:
        return "huggingface"

    def fetch_model_info(
        self,
        model_id: str,
        *,
        expand: list[ExpandModelProperty_T] = DEFAULT_EXPAND,
    ) -> tuple[ModelInfo | None, ClientProbe]:
        """`model_info` for one repo, with its probe.

        No retry here: a transient failure is an "unreachable" probe, and the pull's completion ledger
        re-runs that item.
        """
        try:
            info = self._api.model_info(model_id, expand=expand)
        except Exception as exc:
            return None, _probe_for(exc)
        return info, ClientProbe("present", None)

    def fetch_artifact(
        self,
        model_id: str,
        filename: str,
        *,
        revision: str | None = None,
    ) -> tuple[str | None, ClientProbe]:
        """One repo file as utf-8 text, at `revision` (None: the default branch).

        hf_hub_download keeps its own built-in backoff.
        """
        try:
            # `revision` is passed only when given: None is the default branch, the call as it was before.
            if revision is None:
                path = hf_hub_download(
                    model_id,
                    filename,
                    cache_dir=tempfile.gettempdir(),
                )
            else:
                path = hf_hub_download(
                    model_id,
                    filename,
                    cache_dir=tempfile.gettempdir(),
                    revision=revision,
                )
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except Exception as exc:
            return None, _probe_for(exc)
        return text, ClientProbe("present", None)

    def list_inventory(self, **filters: Any) -> Iterator[ModelInfo]:
        """The lazy paginated `list_models` listing.

        DISCOVERY_EXPAND is sent only when neither `full` nor `expand` is passed. A mid-listing failure
        raises, so discovery can resume: nothing is silently truncated.
        """
        if "full" not in filters and "expand" not in filters:
            filters["expand"] = DISCOVERY_EXPAND
        yield from self._api.list_models(**filters)

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        filters: dict | None = None,
    ) -> list[SourceSearchResult]:
        """Search HuggingFace Hub models. A listing error is logged, and the result is an empty list.

        `filters` keys: `author`, `task` (the pipeline tag), `sort` (default "likes", always sent), `direction`
        (sent only when set), `library`, `language` and `tags`. The listing takes library, language and tags as
        tokens of its `filter` argument ("library:<name>", "language:<code>", a bare tag), so they are folded
        into `filter`, which is sent only when one of them is set.
        """
        filters = filters or {}
        listing: dict[str, Any] = {
            "search": query,
            "author": filters.get("author"),
            "pipeline_tag": filters.get("task"),
            "sort": filters.get("sort", "likes"),
            "limit": limit,
            "full": True,
        }
        tokens: list[str] = []
        if filters.get("library"):
            tokens.append(f"library:{filters['library']}")
        if filters.get("language"):
            tokens.append(f"language:{filters['language']}")
        tokens.extend(filters.get("tags") or [])
        if tokens:
            listing["filter"] = tokens
        if filters.get("direction") is not None:
            listing["direction"] = filters["direction"]
        try:
            models = list(self.list_inventory(**listing))
        except Exception as e:
            logger.error("HuggingFace search error: %s", e)
            return []

        results = []
        for model in models:
            results.append(
                SourceSearchResult(
                    model_id=model.id or "",
                    author=model.author or "",
                    source="huggingface",
                    display_name=(model.id or "").split("/")[-1],
                    description="",
                    downloads=model.downloads or 0,
                    likes=model.likes or 0,
                    tags=list(model.tags or []),
                    last_modified=(
                        str(model.last_modified) if model.last_modified else None
                    ),
                    raw={"id": model.id, "sha": model.sha},
                )
            )
        return results

    def get_detail(self, model_id: str) -> ModelContext:
        """Get full model details from HuggingFace: model_info, config and card.

        A failed model_info call raises its own exception. A failed config or card is None or "".
        """
        info, probe = self.fetch_model_info(model_id)
        if probe.exc is not None:
            raise probe.exc
        assert info is not None
        config = self.fetch_config(model_id)
        return ModelContext(
            model_input=ModelInput(
                model_id=info.id or model_id,
                author=info.author or "",
                pipeline_tag=info.pipeline_tag or "",
                tags=list(info.tags or []),
                library_name=info.library_name or "",
                likes=info.likes or 0,
                downloads=info.downloads or 0,
                created_at=str(info.created_at) if info.created_at else None,
                license_str=getattr(info, "license", "") or "",
                safetensors_info=(
                    info.safetensors if hasattr(info, "safetensors") else None
                ),
                config=config,
            ),
            card_text=self.fetch_card(model_id),
            base_model=getattr(info.cardData, "base_model", None),
            last_modified=str(info.last_modified) if info.last_modified else None,
        )

    def fetch_config(self, model_id: str) -> dict | None:
        """Download and parse config.json: the parsed JSON, or None when it is absent, unreachable or unparseable."""
        try:
            text, _ = self.fetch_artifact(model_id, "config.json")
        except Exception:
            text = None
        if text is None:
            logger.debug("No config.json for %s", model_id)
            return None
        try:
            return json.loads(text)
        except Exception:
            logger.debug("No config.json for %s", model_id)
            return None

    def fetch_card(self, model_id: str) -> str:
        """Download README.md: the full card text, "" when absent, unreachable or not fetched."""
        try:
            text, _ = self.fetch_artifact(model_id, "README.md")
        except Exception:
            text = None
        if text is None:
            logger.debug("No README.md for %s", model_id)
            return ""
        return text

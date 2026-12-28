"""Full-inventory discovery and the explicit membership policy (OpenSpec frozen-observation-repull, R45, D6).

`discover` enumerates the HuggingFace listing through a client's `list_inventory`, lazily: one `DiscoveredModel` per row,
carrying the light fields of DISCOVERY_EXPAND. It does not materialise the listing, and a failure raised mid-listing
propagates to the caller. It does no network I/O itself; the client does.

`MembershipPolicy` is the declared predicate that selects the full-acquisition set. Its one parameter, `min_likes`, is the
active-slice floor (the README's "fewer than 5 likes are not indexed"). A model whose likes HuggingFace did not report is
not admitted: absent evidence does not clear the floor.

`resolve_membership` applies a policy to a discovered stream and returns the admitted model ids with a
`MembershipManifest`, the recorded corpus boundary: the policy's parameters, the discovery filters, the counts and the UTC
time the membership was resolved. The admitted id list is returned to the caller. It is not inlined in the manifest.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Protocol


class InventoryClient(Protocol):
    """The one method discovery calls: the lazy listing of the HuggingFace client (`list_inventory`, in sources/huggingface.py).

    A Protocol, not the SourceAdapter ABC, because the ABC does not declare `list_inventory`. No concrete source is imported
    here, so this module does not import huggingface_hub.
    """

    def list_inventory(self, **filters: Any) -> Iterator[Any]: ...


@dataclass(frozen=True)
class DiscoveredModel:
    """One row of the discovery listing: the model id and the light fields DISCOVERY_EXPAND asks for.

    Every field after `model_id` is None when the row does not carry it. A count is never coerced to 0: `likes` and
    `downloads` keep None distinct from a true zero.
    """

    model_id: str
    author: str | None
    created_at: datetime | None
    downloads: int | None
    likes: int | None
    tags: tuple[str, ...] | None
    pipeline_tag: str | None
    library_name: str | None
    last_modified: datetime | None
    sha: str | None


def discover(
    client: InventoryClient,
    *,
    filters: dict[str, Any] | None = None,
) -> Iterator[DiscoveredModel]:
    """Yield one `DiscoveredModel` per row of `client.list_inventory(**filters)`, one row at a time.

    This is a generator. The listing is not read until the first item is requested, and each row is converted as it is
    yielded, so the inventory is never held in memory. Reads are null-safe. A row with no id gives model_id "", as
    `HuggingFaceAdapter.search` does.
    """
    for row in client.list_inventory(**(filters or {})):
        tags = getattr(row, "tags", None)
        yield DiscoveredModel(
            model_id=getattr(row, "id", None) or "",
            author=getattr(row, "author", None),
            created_at=getattr(row, "created_at", None),
            downloads=getattr(row, "downloads", None),
            likes=getattr(row, "likes", None),
            tags=None if tags is None else tuple(tags),
            pipeline_tag=getattr(row, "pipeline_tag", None),
            library_name=getattr(row, "library_name", None),
            last_modified=getattr(row, "last_modified", None),
            sha=getattr(row, "sha", None),
        )


@dataclass(frozen=True)
class MembershipPolicy:
    """The declared predicate parameters. `min_likes` is the active-slice floor, default 5.

    The production value is set at the launch review (D6). Other thresholds are added here when they are decided.
    """

    min_likes: int = 5

    def admits(self, d: DiscoveredModel) -> bool:
        """True when the model's reported likes are at least `min_likes`. Unreported likes (None) are not admitted."""
        return d.likes is not None and d.likes >= self.min_likes


@dataclass(frozen=True)
class MembershipManifest:
    """The recorded corpus boundary for one discovery run.

    policy: the policy the membership was resolved under. filters: the discovery filters, as recorded; `resolve_membership`
    does not apply them again. n_discovered: the models the stream yielded. n_admitted: the models the policy admitted.
    time: when the membership was resolved, in UTC.
    """

    policy: MembershipPolicy
    filters: dict[str, Any]
    n_discovered: int
    n_admitted: int
    time: datetime

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready dict: the policy as its parameters, the filters, the counts, and the time in ISO 8601."""
        return {
            "policy": asdict(self.policy),
            "filters": dict(self.filters),
            "n_discovered": self.n_discovered,
            "n_admitted": self.n_admitted,
            "time": self.time.isoformat(),
        }


def resolve_membership(
    discovered: Iterable[DiscoveredModel],
    policy: MembershipPolicy,
    *,
    filters: dict[str, Any] | None = None,
) -> tuple[list[str], MembershipManifest]:
    """Apply `policy` to every discovered model: the admitted model ids, in stream order, and the manifest.

    `filters` is recorded in the manifest only; the listing already applied them. The stream is consumed in full, so a
    failure raised by the listing propagates from here.
    """
    n_discovered = 0
    admitted: list[str] = []
    for d in discovered:
        n_discovered += 1
        if policy.admits(d):
            admitted.append(d.model_id)
    manifest = MembershipManifest(
        policy=policy,
        filters=dict(filters or {}),
        n_discovered=n_discovered,
        n_admitted=len(admitted),
        time=datetime.now(timezone.utc),
    )
    return admitted, manifest

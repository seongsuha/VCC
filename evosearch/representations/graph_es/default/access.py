"""Exact access to nodes in the Event–Player graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from evosearch.tools.base import Backend, ToolError

#: Public Event metadata, including the original source clock interval.
EVENT_METADATA = ("season", "date", "game_id", "teams", "period", "game_clock")


def metadata_fields(sport: str) -> tuple[str, ...]:
    """Return the public Event fields for the attached sport."""
    if sport == "basketball":
        return EVENT_METADATA
    if sport == "soccer":
        return ("league", *EVENT_METADATA)
    raise ValueError(f"unsupported Default Graph sport {sport!r}")


@dataclass(frozen=True, slots=True)
class Event:
    """An Event's caption and agent-facing metadata."""

    event_id: str
    text: str
    metadata: dict


@dataclass(frozen=True, slots=True)
class EventLookup:
    """Requested Events, absent IDs, and IDs of Player nodes."""

    found: dict[str, Event]
    missing: tuple[str, ...]
    invalid: tuple[str, ...]


def fetch_nodes(backend: Backend, node_ids: Iterable[str], fields: list[str]) -> dict[str, dict]:
    """Fetch one response per exact node ID in request order."""
    if backend.client is None:
        raise ToolError("no index is attached — attach() has not run, or it failed")
    requested = list(dict.fromkeys(node_ids))
    if not requested:
        return {}
    response = backend.client.mget(index=backend.index("graph"), ids=requested, _source=fields)
    returned: dict[str, dict] = {}
    for doc in response.get("docs", []):
        node_id = doc.get("_id")
        if node_id not in requested or node_id in returned:
            raise RuntimeError(f"the graph returned an unexpected or repeated node ID {node_id!r}")
        if "error" in doc:
            raise RuntimeError(str(doc["error"]))
        if not isinstance(doc.get("found"), bool):
            raise RuntimeError(f"{node_id}: graph lookup has no found status")
        returned[node_id] = doc
    absent = [node_id for node_id in requested if node_id not in returned]
    if absent:
        raise RuntimeError(f"the graph returned no multi-get result for {absent}")
    return {node_id: returned[node_id] for node_id in requested}


def lookup_events(backend: Backend, event_ids: Iterable[str]) -> EventLookup:
    """Fetch Events in request order and classify missing and Player IDs."""
    fields = ["content", "metadata.node_type",
              *(f"metadata.{field}" for field in metadata_fields(backend.sport))]
    return _classify_events(fetch_nodes(backend, event_ids, fields), sport=backend.sport)


def _classify_events(docs: dict[str, dict], *, sport: str) -> EventLookup:
    """Project Event captions and classify absent and Player records."""
    found: dict[str, Event] = {}
    missing: list[str] = []
    invalid: list[str] = []
    for event_id, doc in docs.items():
        if not doc.get("found"):
            missing.append(event_id)
            continue
        data = doc.get("_source")
        if not isinstance(data, dict) or not isinstance(data.get("metadata"), dict):
            raise RuntimeError(f"{event_id}: graph record has no metadata")
        metadata = data["metadata"]
        if metadata.get("node_type") == "player":
            invalid.append(event_id)
            continue
        shown = project_event_metadata(event_id, metadata, sport=sport)
        if not isinstance(data.get("content"), str):
            raise RuntimeError(f"{event_id}: Event content is not text")
        found[event_id] = Event(event_id, data["content"], shown)
    return EventLookup(found, tuple(missing), tuple(invalid))


def project_event_metadata(event_id: str, metadata: dict, *, sport: str) -> dict:
    """Return the agent-facing metadata of a stored Event."""
    if metadata.get("node_type") != "event":
        raise RuntimeError(f"{event_id}: graph record has an invalid node type")
    fields = metadata_fields(sport)
    absent = [field for field in fields if field not in metadata]
    if absent:
        raise RuntimeError(f"{event_id}: Event metadata has no {absent}")
    return {field: metadata[field] for field in fields}


def lookup_warnings(result: EventLookup) -> list[str]:
    """Return the agent-facing diagnostics for absent and non-Event IDs."""
    warnings = [f"no such id: {list(result.missing)}"] if result.missing else []
    if result.invalid:
        warnings.append(f"These IDs refer to graph nodes, not Events: {list(result.invalid)}")
    return warnings


#: The most Events accepted by one read or QA call.
MAX_EVENTS = 25


def validate_event_ids(event_ids: object, action: str) -> list[str]:
    """Validate a read or QA batch and return its Event IDs."""
    if not isinstance(event_ids, list):
        raise ToolError("event_ids must be an array.")
    if not event_ids:
        raise ToolError("give at least one id")
    if len(event_ids) > MAX_EVENTS:
        raise ToolError(f"{action} at most {MAX_EVENTS} at a time, not {len(event_ids)}.")
    if any(not isinstance(event_id, str) or not event_id for event_id in event_ids):
        raise ToolError("event_ids must contain non-empty strings.")
    return event_ids

"""Getting a record's own text out of an index, by the id a search handed over.

Four tools want this and want it identically: the two that ask a model about a source, and the two
that hand the source back unread. What differs between them is what they do with the text, not how
they find it.

**The id a search hands out has to be an id these accept.** A document arrives as chunks and is
found by its parent; a clip and a summary are found by their own id. So every lookup matches on the
record's own id as well as on whatever field its kind is normally grouped by, and the caller never
has to know which kind it asked for.

**A clip that is not in the index may still be a clip.** A Default corpus keeps the windows its
captioner could not caption and leaves them out of the index, and the build records each one. So a
clip lookup that misses the index asks that record before saying the id does not exist.
"""

from __future__ import annotations

from typing import Any, NamedTuple

__all__ = ["document_text", "video_text", "window_text", "WindowTexts", "MAX_CHARS"]

#: The most of one source a tool will hand over or send to a reader. A longer source is cut here.
MAX_CHARS = 32_000


def document_text(client: Any, index: str, ids: list[str]) -> dict[str, str]:
    """`{id: text}` for the documents behind those ids, chunks stitched back together in order.
    Raises `ToolError` when they are more chunks than one search returns, rather than stitching
    documents with pieces missing."""
    from evosearch.tools.base import ToolError
    from evosearch.tools.search import MAX_CANDIDATES

    body = {"query": {"bool": {"should": [
                {"terms": {"metadata.parent_doc_id.keyword": ids}},
                {"ids": {"values": ids}}], "minimum_should_match": 1}},
            "size": MAX_CANDIDATES, "track_total_hits": True, "_source": ["content", "metadata"]}
    response = _response(client, index, body)
    hits = response["hits"]["hits"]
    if response["hits"]["total"]["value"] > len(hits):
        raise ToolError(f"these {len(ids)} documents are more than one read returns; ask about "
                        f"fewer at a time")

    pieces: dict[str, list[tuple[int, str]]] = {}
    for hit in hits:
        source = hit.get("_source", {})
        meta = source.get("metadata", {})
        parent = meta.get("parent_doc_id", hit["_id"])
        pieces.setdefault(parent, []).append((meta.get("chunk_index", 0), source.get("content", "")))
    return {parent: "\n".join(text for _, text in sorted(chunks))
            for parent, chunks in pieces.items()}


def video_text(client: Any, index: str, ids: list[str]) -> dict[str, str]:
    """`{id: text}` for the records of the video index behind those ids — a clip's text, or a
    summary's."""
    body = {"query": {"bool": {"should": [
                {"terms": {"metadata.clip_id.keyword": ids}},
                {"ids": {"values": ids}}], "minimum_should_match": 1}},
            "size": max(len(ids) * 2, 10), "_source": ["content", "metadata"]}

    found = {}
    for hit in _hits(client, index, body):
        source = hit["_source"]
        meta = source.get("metadata", {})
        found[meta.get("clip_id", hit["_id"])] = source["content"]
    return found


class WindowTexts(NamedTuple):
    """What a clip lookup found: text for the indexed ids, a reason for the known clips with no text,
    and the ids that are neither."""

    found: dict[str, str]
    unavailable: dict[str, str]
    unknown: list[str]


def window_text(backend: Any, ids: list[str]) -> WindowTexts:
    """The text of each clip in `ids`, from the video index and then the build's coverage record."""
    from evosearch.tools.base import ToolError

    if backend.coverage is None:
        raise ToolError("no clip coverage record is attached, so a clip with no text cannot be told "
                        "apart from one that does not exist")
    found = video_text(backend.client, backend.index("video"), ids)
    unavailable, unknown = {}, []
    for clip_id in ids:
        if clip_id in found:
            continue
        if clip_id in backend.coverage.unavailable:
            # The reason the corpus gives, as it gives it.
            unavailable[clip_id] = backend.coverage.unavailable[clip_id]["reason"]
        else:
            unknown.append(clip_id)
    return WindowTexts(found, unavailable, unknown)


def _hits(client: Any, index: str, body: dict) -> list[dict]:
    return _response(client, index, body).get("hits", {}).get("hits", [])


def _response(client: Any, index: str, body: dict) -> dict:
    from evosearch.tools.base import ToolError

    if client is None:
        raise ToolError("no index is attached — attach() has not run, or it failed")
    return client.search(index=index, body=body)

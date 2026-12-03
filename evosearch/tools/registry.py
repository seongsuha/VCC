"""Assembling a toolset, without a global.

A decorator that writes into a process-global dictionary — `@register_tool("search_documents")` —
lets the second of two tools with one name replace the first as soon as both are imported into one
process, and every toolset then silently gets the second one. With several representations carrying
different toolsets, and candidates subclassing them, two tools of one name in a process is the
ordinary case.

So there is no registry object here at all in the mutable sense. `build_toolset` takes the classes
a representation asked for and returns instances wired to its backend. Two representations in one
process cannot see each other's tools, because there is nowhere for them to meet.
"""

from __future__ import annotations

from typing import Iterable, Type

from evosearch.tools.base import Backend, Tool

__all__ = ["CATALOGUE", "build_toolset", "describe"]


def _catalogue() -> dict[str, Type[Tool]]:
    """The tool classes that exist. Imported lazily so one broken tool cannot break the import."""
    from evosearch.tools.document_qa import DocumentQATool
    from evosearch.tools.read_source import ReadDocumentTool, ReadVideoTool
    from evosearch.tools.search_documents import SearchDocumentsTool
    from evosearch.tools.search_videos import SearchVideosTool
    from evosearch.tools.shell import ShellTool
    from evosearch.tools.video_qa import VideoQATool

    return {t.name: t for t in (SearchDocumentsTool, DocumentQATool, ReadDocumentTool,
                                SearchVideosTool, VideoQATool, ReadVideoTool, ShellTool)}


class _Catalogue:
    """The parts bin, resolved on first use."""

    def __init__(self) -> None:
        self._classes: dict[str, Type[Tool]] | None = None

    def _load(self) -> dict[str, Type[Tool]]:
        if self._classes is None:
            self._classes = _catalogue()
        return self._classes

    def __getitem__(self, name: str) -> Type[Tool]:
        classes = self._load()
        if name not in classes:
            raise KeyError(f"no tool named {name!r}. Known: {sorted(classes)}")
        return classes[name]

    def __contains__(self, name: str) -> bool:
        return name in self._load()

    def __iter__(self):
        return iter(self._load())

    def names(self) -> list[str]:
        return sorted(self._load())


CATALOGUE = _Catalogue()


def build_toolset(names: Iterable[str | Type[Tool]], backend: Backend,
                  settings: dict | None = None) -> list[Tool]:
    """Configured tool instances for one representation.

    Accepts names from the catalogue or classes directly, so a candidate can pass a subclass it
    wrote in its own file without registering it anywhere.
    """
    settings = settings or {}
    tools: list[Tool] = []
    seen: set[str] = set()

    for wanted in names:
        cls = CATALOGUE[wanted] if isinstance(wanted, str) else wanted
        if not issubclass(cls, Tool):
            raise TypeError(f"{cls!r} is not a Tool")
        if cls.name in seen:
            raise ValueError(
                f"two tools are both called {cls.name!r}. The agent addresses tools by name, so "
                f"it could not tell them apart — rename one.")
        seen.add(cls.name)
        tools.append(cls(backend=backend, **settings.get(cls.name, {})))

    return tools


def describe(tools: list[Tool]) -> str:
    """A one-line-per-tool summary, for a build log or a run manifest."""
    return "\n".join(f"{t.name}: {t.description.splitlines()[0] if t.description else ''}"
                     for t in tools)

"""What a tool is, and what it is given.

A tool is the only way the agent touches the corpus. It has a name, a description and a parameter
schema — all three are sent to the server as the tool's schema, which the model's chat template
renders into what the model reads, so they are the agent's entire understanding of what it can do —
and a `call()` that takes the model's arguments and returns text.

`Backend` is what a tool is handed when a representation builds its toolset: an Elasticsearch
client, which indices to read, and the canonical names to resolve against. Tools do not go looking
for any of that: a tool that cannot be constructed without a working cluster cannot be unit-tested
at all.

No agent framework is imported here. The agent loop adapts these to whatever the model family wants.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

__all__ = ["Tool", "Backend", "ToolError", "IndexDefect", "read_each", "READER_WORKERS"]

#: How many reader requests are in flight at once. The reader is one small model on one GPU, so
#: beyond a handful the requests queue inside the server instead of on our side and nothing is
#: gained by asking for more.
READER_WORKERS = 8


class ToolError(Exception):
    """Raised for a bad call. The loop turns it into a message the model can act on."""


class IndexDefect(RuntimeError):
    """Raised when an index breaks a rule its own build guarantees. A defect of the build, never of
    the call, so it is not shown to the model: the tool, the agent and the worker let it through,
    and the run stops."""


def read_each(reader: Callable[..., Any], calls: dict[str, dict[str, Any]],
              workers: int = READER_WORKERS) -> dict[str, Any]:
    """Send one call per source, all at once. `{source_id: whatever the reader returned}`.

    Every tool that reads rather than searches wants exactly this, so it lives here once. Asking
    per source is what makes the answers attributable: one answer drawn from five documents at once
    cannot say which document it came from, and the model has to choose between them silently.

    `calls` maps each source id to the arguments for its call, so a reader taking more than a prompt
    needs no loop of its own.

    Threads rather than asyncio. The reader is a plain blocking callable, and making it awaitable
    would mean every tool holding one becomes async too. A thread per request over an HTTP call
    gives the same concurrency for none of that.

    **A source that fails does not take the others with it.** Its entry records the failure, so a
    call about five clips where one times out returns four answers and one explanation, rather than
    an exception that loses all five.
    """
    from concurrent.futures import ThreadPoolExecutor

    def one(item: tuple[str, dict[str, Any]]) -> tuple[str, Any]:
        source_id, arguments = item
        try:
            return source_id, reader(**arguments)
        except Exception as failure:                            # noqa: BLE001
            return source_id, {"answer": "", "evidence": "",
                               "error": f"{type(failure).__name__}: {failure}"}

    ordered = sorted(calls.items())
    if len(ordered) == 1:
        return dict([one(ordered[0])])
    with ThreadPoolExecutor(max_workers=min(workers, len(ordered))) as pool:
        return dict(pool.map(one, ordered))


@dataclass
class Backend:
    """Everything a tool needs to reach the corpus, handed to it at attach time."""

    client: Any = None                                  # an Elasticsearch client, or a fake
    indices: dict[str, str] = field(default_factory=dict)
    entities: dict[str, set[str]] = field(default_factory=dict)
    embed_query: Callable[[str], list[float]] | None = None
    corpus_root: Any = None
    settings: dict[str, Any] = field(default_factory=dict)

    #: The sport whose corpus the attached build indexes. Empty for tools built without a corpus.
    sport: str = ""

    #: The build's `ingest.video_sources.VideoCoverage`: which clips are in the corpus and left out
    #: of the index, and why. `None` for a build with no clips.
    coverage: Any = None

    #: What a clip's text is in the attached build — see `corpus.VIDEO_MODES`. Empty for a build with
    #: no clips.
    video_mode: str = ""

    #: The seasons the attached build covers, so a tool can name the ones its `season` filter takes.
    #: Empty until a representation's `attach()` fills it.
    seasons: tuple[str, ...] = ()

    #: What the tools' own model has spent, across every call any tool has made. A running total for
    #: the life of the worker; `predict()` takes the difference either side of a question.
    tool_tokens: dict[str, int] = field(default_factory=dict)

    #: The ranked searches of the current search session, each a fixed ordered list of ids, keyed by
    #: what was searched. Every page of a search is a slice of the one list made the first time it
    #: was asked for, so asking for the next page never reorders what came before. A session is one
    #: question; `end_search_session()` starts the next.
    rankings: dict[Any, list[tuple[str, float]]] = field(default_factory=dict)

    #: Searches of this session whose list was dropped to bound memory. Asked for again, one of these
    #: is refused rather than ranked afresh, since a fresh ranking is not the one its earlier pages
    #: came from.
    dropped_rankings: set = field(default_factory=set)

    def end_search_session(self) -> None:
        """Forget the current session's rankings, before the next question."""
        self.rankings.clear()
        self.dropped_rankings.clear()

    def ranking(self, key: Any, page: int, make: Callable[[], list[tuple[str, float]]],
                hold: int) -> list[tuple[str, float]]:
        """This session's ranking for `key`, made by `make` the first time it is asked for.

        At most `hold` rankings are held; the oldest is dropped to make room. Raises `ToolError`
        when a ranking that was dropped is asked for past its first page.
        """
        if key in self.rankings:
            return self.rankings[key]
        if key in self.dropped_rankings and page > 1:
            raise ToolError("this search's ranking is no longer held, so its later pages cannot be "
                            "served in the same order; run it again from page 1")
        while len(self.rankings) >= hold:
            oldest = next(iter(self.rankings))
            del self.rankings[oldest]
            self.dropped_rankings.add(oldest)
        self.dropped_rankings.discard(key)
        self.rankings[key] = make()
        return self.rankings[key]

    def index(self, role: str) -> str:
        """The index playing a role — `documents`, `video`. Fails loudly if it was never wired."""
        if role not in self.indices:
            raise ToolError(f"no {role!r} index is attached; this representation wired "
                            f"{sorted(self.indices) or 'nothing'}")
        return self.indices[role]

    def resolve(self, kind: str, wanted: list[str]) -> tuple[list[str], list[str]]:
        """Match names against the canonical set, tolerating case and light misspelling.

        Returns what was found and what was not. The caller decides what to do with the misses;
        they are never silently dropped, and never silently rewritten into the query.

        **Spelling only.** `Charlote Hornets` resolves, `Hornets` does not. What a caller does with a
        name that fails here is its own rule, and it is never to drop it. `_closest` says why the
        match stays this strict.
        """
        known = self.entities.get(kind) or set()
        if not known:
            raise ToolError(
                f"no canonical {kind} are loaded, so names cannot be resolved. The build's "
                f"entities/ file is missing or empty, and searching on unresolvable names would "
                f"return nothing with no explanation.")

        found, missing = [], []
        lowered = {name.lower(): name for name in known}
        for name in wanted:
            exact = lowered.get(str(name).lower())
            if exact:
                found.append(exact)
                continue
            close = _closest(str(name), known)
            (found if close else missing).append(close or name)
        return found, missing


def _closest(name: str, known: set[str], threshold: float = 0.86) -> str | None:
    """The nearest canonical name, if one is near enough to be the same thing.

    `difflib` scores matching characters as a fraction of combined length, so this catches a typo and
    cannot catch a missing word. The threshold is high on purpose: lowering it does not catch any more
    typos, and it starts resolving one surname to a different player's full name silently.
    """
    import difflib

    matches = difflib.get_close_matches(name, list(known), n=1, cutoff=threshold)
    return matches[0] if matches else None


class Tool:
    """The interface every tool implements.

    Subclasses set `name`, `description` and `parameters`, and implement `run()`. The description
    and the schema are what the model reads, so they are part of the experiment, not documentation
    — changing a description changes the agent.
    """

    name: str = ""
    description: str = ""
    parameters: list[dict[str, Any]] = []

    #: A worked input and output, appended to the description at construction. A filled-in call and
    #: its reply says more about a result shape than a paragraph describing one.
    example: str = ""

    #: Placeholders in `description` filled from `settings` at construction, so a description
    #: cannot state a cap the tool is not using. `{top_k}` is the one the search tools use. Falling
    #: back to the class default keeps the two in step when nothing overrides it.
    DESCRIBED_SETTINGS: tuple[str, ...] = ()

    def __init__(self, backend: Backend | None = None, **settings: Any) -> None:
        self.backend = backend or Backend()
        self.settings = settings
        self.description = self._describe()
        self.parameters = self._parameters()

    def _parameters(self) -> list[dict[str, Any]]:
        """The parameters as the model will read them. A description holding `{seasons}` names the
        attached build's seasons there, so it cannot name seasons the build does not have; with no
        seasons attached it raises rather than naming none."""
        filled = []
        for parameter in type(self).parameters:
            description = parameter.get("description", "")
            if "{seasons}" in description:
                if not self.backend.seasons:
                    raise ValueError(f"{self.name}'s {parameter['name']} names the build's seasons, "
                                     f"and none are attached")
                from evosearch.corpus import season_span

                parameter = {**parameter, "description": description.replace(
                    "{seasons}", season_span(self.backend.seasons, quote='"'))}
            filled.append(parameter)
        return filled

    def _describe(self) -> str:
        """The description as the model will read it: placeholders filled, example appended."""
        text = self._description()
        for key in self.DESCRIBED_SETTINGS:
            value = self.settings.get(key, getattr(type(self), key.upper(), None))
            if value is not None:
                text = text.replace("{" + key + "}", str(value))
        example = self._example()
        if example:
            text = f"{text}\n\nExample:\n{example}"
        return text

    def _description(self) -> str:
        """The description before settings and the worked example are inserted."""
        return type(self).description

    def _example(self) -> str:
        """The worked example for this tool. A tool whose example depends on what the index holds
        overrides this."""
        return self.example

    def _mode_example(self, examples: dict[str, str]) -> str:
        """The example for the attached build's video mode. Raises for a mode it has none for."""
        mode = self.backend.video_mode
        if mode not in examples:
            raise ValueError(f"{self.name} has no example for video mode {mode!r}; it has "
                             f"{sorted(examples)}")
        return examples[mode]

    def run(self, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} must implement run()")

    def call(self, params: str | dict, **_: Any) -> str:
        """What the loop invokes. Returns a string for every failure of the call; an `IndexDefect`
        is raised, since it is not the call's.

        A tool that raises kills the turn; a tool that returns an explanation lets the model try
        something else, which against a fixed turn budget is worth a great deal.
        """
        try:
            arguments = self._parse(params)
            return self._render(self.run(**arguments))
        except ToolError as failure:
            return json.dumps({"error": str(failure)})
        except IndexDefect:
            raise
        except TypeError as failure:                    # wrong or missing arguments
            return json.dumps({"error": f"bad arguments for {self.name}: {failure}",
                               "expected": [p["name"] for p in self.parameters]})
        except Exception as failure:                    # noqa: BLE001 — the loop must survive
            return json.dumps({"error": f"{self.name} failed: {type(failure).__name__}: {failure}"})

    @staticmethod
    def _parse(params: str | dict) -> dict:
        if isinstance(params, dict):
            return params
        try:
            import json5
            parsed = json5.loads(params)
        except Exception:
            raise ToolError(f"arguments were not valid JSON: {params[:200]!r}")
        if not isinstance(parsed, dict):
            raise ToolError(f"arguments must be an object, got {type(parsed).__name__}")
        return parsed

    @staticmethod
    def _render(result: Any) -> str:
        return result if isinstance(result, str) else json.dumps(result, indent=2, default=str)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"

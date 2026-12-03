"""What one candidate's build needs from the shared node, read from the candidate's declarations.

Every iteration posts one build request, and its profile is what the coordinator orders the BUILD
phase by and which service modes it enters:

    NO_BUILD         the proposal does not rebuild; the candidate attaches to an existing build
    CPU_BUILD        it rebuilds, calls no model and writes no index
    GPU_MODEL_BUILD  its derive pass calls the build-time model        `build_calls_model`
    GPU_EMBED_BUILD  its index pass embeds into the indices it declares `indices()`

A build may need the model and the embedder both. The derive pass then runs before the index pass,
as in every build.

**Read from declarations, never from a name.** The proposal says whether to rebuild, and the
candidate's representation says whether it calls a model and which indices it writes. Nothing here
looks at the seed, the representation's name or the experiment, so one rule covers every candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["Profile", "classify", "NO_BUILD"]


@dataclass(frozen=True)
class Profile:
    """What a build request needs: whether it builds, calls the model, and embeds."""

    rebuild: bool
    model: bool
    embed: bool

    def __post_init__(self) -> None:
        if not self.rebuild and (self.model or self.embed):
            raise ValueError("a request that does not rebuild needs neither the model nor the "
                             "embedder")

    @property
    def name(self) -> str:
        """The profile's name, as `timing.jsonl` and the status report print it."""
        if not self.rebuild:
            return "NO_BUILD"
        if not (self.model or self.embed):
            return "CPU_BUILD"
        return "GPU_" + "_".join(part for part, needed in (("MODEL", self.model),
                                                           ("EMBED", self.embed)) if needed) \
            + "_BUILD"

    def record(self) -> dict:
        """The profile as written to the timing log."""
        return {"profile": self.name, "rebuild": self.rebuild, "model": self.model,
                "embed": self.embed}

    def stages(self) -> list[tuple[str, str | None]]:
        """The build stages this request runs, in order, each with the node mode it needs.

        None is no mode requirement: a build that calls no model and writes no index runs on the
        node's CPUs in whatever mode the node is in. A build needing both runs its derive with the
        model servers up and its index with the cards free, which are two modes and so two stages.
        """
        from evosearch import node

        if not self.rebuild:
            return []
        if self.model and self.embed:
            return [("derive", node.MODEL), ("index", node.EMBED)]
        if self.model:
            return [("all", node.MODEL)]
        if self.embed:
            return [("all", node.EMBED)]
        return [("all", None)]


NO_BUILD = Profile(rebuild=False, model=False, embed=False)


def classify(proposal: dict, candidate: Path | str) -> Profile:
    """The profile of this candidate's build request.

    Raises `ValueError` when the proposal's `rebuild` or the representation's `build_calls_model` is
    not a bool, and whatever importing the candidate or asking its representation raises. The caller
    has already passed the node-free gates, so either is a gate failure for this candidate.
    """
    from evosearch.loop.gates import import_candidate, find_candidate_class
    from evosearch.loop.rebuild import representation_of

    rebuild = proposal.get("rebuild")
    if not isinstance(rebuild, bool):
        raise ValueError(f"the proposal's `rebuild` is {rebuild!r}, not true or false")
    if not rebuild:
        return NO_BUILD

    found = find_candidate_class(import_candidate(Path(candidate)))
    if isinstance(found, str):
        raise ValueError(found)
    representation = representation_of(found)
    calls_model = representation.build_calls_model
    if not isinstance(calls_model, bool):
        raise ValueError(f"{type(representation).__name__}.build_calls_model is "
                         f"{calls_model!r}, not True or False")
    representation.bind_probe()
    return Profile(rebuild=True, model=calls_model, embed=bool(representation.indices()))

"""The representations, and the name each is known by.

`REGISTRY` maps the name an experiment writes down to the class that implements it. It lives here
rather than in `cli.py` because two places need it: the command line builds an index from a name,
and the evaluator turns `representation: flat_es` in an experiment file into the class the seed
agent searches with.

Imported lazily, by string, so that listing what exists does not import Elasticsearch and a model.
"""

from evosearch.representations.base import EMBED_ALL, EmbedPolicy, Representation

__all__ = ["Representation", "EmbedPolicy", "EMBED_ALL", "REGISTRY", "load", "names"]

#: name → "module:Class", or {video mode: "module:Class"} for an arm with one class per mode.
REGISTRY = {
    "flat_es": "evosearch.representations.flat_es:FlatES",
    "graph_es": {"oracle": "evosearch.representations.graph_es.oracle:GraphES",
                 "default": "evosearch.representations.graph_es.default:GraphDefaultES"},
    "hierarchy_es": "evosearch.representations.hierarchy_es:HierarchyES",
    "raw_files": "evosearch.representations.raw_files:RawFiles",
}


def names() -> list[str]:
    return sorted(REGISTRY)


def load(name: str, video_mode: str | None = None) -> type:
    """The class a name stands for, in `video_mode` when the arm has one class per mode."""
    if name not in REGISTRY:
        raise KeyError(f"unknown representation {name!r}. Known: {', '.join(names())}")
    entry = REGISTRY[name]
    if isinstance(entry, dict):
        if video_mode not in entry:
            raise KeyError(f"{name} needs a video mode, one of {', '.join(sorted(entry))}")
        entry = entry[video_mode]
    module, _, attribute = entry.partition(":")
    return getattr(__import__(module, fromlist=[attribute]), attribute)

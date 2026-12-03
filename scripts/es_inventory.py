"""What is on the Elasticsearch server, and who owns it. Reports, and changes nothing.

    python scripts/es_inventory.py

**Ownership is read from the index.** Every index a build execution writes records its owner —
build, execution and role — in its own mapping, and this lists each such index under the execution
it names. Removing one execution's indices is `evo cleanup --build <ref>`, which also checks that
nothing in any checkout still names it.

Two other kinds of index are listed apart, and neither is anything this project's tools will remove:
an index named the way this project names indices but carrying no owner, whose owner cannot be
established from the server; and everything else, which belongs to something other than this
project, such as other indices kept on the same server.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
REPRESENTATIONS = PROJECT / "evosearch" / "representations"

#: A lower bound on the parts of an index name in this project's shape: the representation, the
#: sport, the scope and at least one more (names carry the role and a hash).
PARTS = 4


def client():
    sys.path.insert(0, str(PROJECT))
    from elasticsearch import Elasticsearch

    from evosearch import services

    return Elasticsearch(services.es_url()), services.es_url()


def representation_names() -> set[str]:
    """Every representation in the tree."""
    return {p.name for p in REPRESENTATIONS.iterdir()
            if p.is_dir() and not p.name.startswith("__")}


def named_like_ours(name: str, prefixes: set[str]) -> bool:
    """Whether a name has the shape this project's index names have: at least `PARTS` parts
    joined by `__`, one of them a representation."""
    parts = name.split("__")
    return len(parts) >= PARTS and bool(set(parts) & prefixes)


def classify(mappings: dict, prefixes: set[str]) -> dict[str, list[str]]:
    """Each index under the execution its mapping names, or as unowned or not ours."""
    owned: dict[str, list[str]] = {}
    unowned, not_ours = [], []
    for name, body in sorted(mappings.items()):
        if name.startswith("."):
            continue
        meta = (body.get("mappings") or {}).get("_meta") or {}
        if meta.get("build_id") and meta.get("build_exec_id"):
            owner = f"{meta['build_id']}/{meta['build_exec_id']}"
            owned.setdefault(owner, []).append(f"{name}  ({meta['role']})")
        elif named_like_ours(name, prefixes):
            unowned.append(name)
        else:
            not_ours.append(name)
    return {**{f"OWNED by {owner}": names for owner, names in owned.items()},
            "UNOWNED — named like ours, with no recorded owner": unowned,
            "NOT OURS": not_ours}


def main() -> None:
    es, url = client()
    buckets = classify(es.indices.get_mapping(index="*").body, representation_names())
    print(f"server   {url}\n")
    for title, names in buckets.items():
        print(f"{title}  ({len(names)})")
        for name in names:
            print(f"    {name}")
        print()


if __name__ == "__main__":
    main()

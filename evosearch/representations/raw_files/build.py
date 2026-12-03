"""raw_files — no index at all. The agent gets a shell and the corpus tree.

The other representations answer "how should this corpus be organised for search?". This
one declines the question: the files are already organised, in directories, and `grep` is a
retrieval system.

The seed therefore has nothing to produce. It runs the common lifecycle with every stage empty —
nothing enters, nothing is derived, nothing is embedded and nothing is indexed — and what stands in
for a build is `verify_build()` checking the tree is where it says it is. That is enough for
`evo doctor` to treat it like any other build, and for a run to refer to it by id.

**A candidate does have something to build: the tree itself.** In every other arm the structural
lever is what goes into the index; here there is no index, so the lever is the layout — a directory
of games by date, one file per player, a large JSON split into skimmable pieces. `derive()` is where
that is written, and a candidate that writes `<build>/corpus/` gives the shell somewhere else to run
while the corpus itself stays untouched. Such a candidate need yield no records to have done its
build, and the time it spends is `derive`'s like any other representation's.

It also exists to keep the contract honest. If `Representation` assumed every representation
writes an Elasticsearch index, this one could not be expressed, and the abstraction would be
Elasticsearch's rather than the corpus's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from evosearch.corpus import CorpusSpec, in_project, recorded_root
from evosearch.ingest import identity
from evosearch.ingest.es import IndexSpec
from evosearch.ingest.records import Record
from evosearch.representations.base import EmbedPolicy, Representation


#: Where a build puts a tree of its own, if it writes one. One name, used by the build that writes it
#: and by the attach that finds it, so the two cannot drift apart.
TREE = "corpus"


def tree_in(build: Path) -> Path:
    """Which directory the agent's shell runs in: this build's own tree, or the corpus.

    **This is the whole of what lets a candidate change the layout.** The shell runs with
    `cwd = backend.corpus_root`, and this decides what that is. If it always named the corpus, a
    candidate could write a better tree and the agent would never see it.

    Absence is the signal, and deliberately so. The seed writes nothing, so it gets the corpus with
    nothing to configure. A build that wrote `<build>/corpus/` gets that instead, because it is
    there. Nothing has to be declared, and a candidate cannot half-declare it.

    The corpus is the one the build execution was created for, read from its own record.
    """
    written = build / TREE
    return written if written.is_dir() else pinned_corpus(build)


def pinned_corpus(build: Path) -> Path:
    """The corpus root the build execution in `build` was created for."""
    return in_project(identity.execution_in(build).corpus_root)


def usable(root: Path) -> list[str]:
    """Whether the agent's shell can work in this tree — not whether the tree holds what we expect.

    **Coverage is not the test.** A candidate may lay out its own tree, and the point of letting it
    is that it may hold fewer files, or differently shaped ones, and still be a better thing to
    search. Counting game directories would fail exactly the candidates worth having.

    What can be asserted is that the arm functions: the tree is there, it is not empty, the tool the
    agent is given runs in it, and something in it can actually be read. Each of these fails hours
    into a run as an unexplained empty result, so each is worth a second at build time.

    **One readable file of any kind is the whole of what the third check needs**, so `-quit` stops
    the walk at the first one. Listing every file in a corpus this size takes longer than the
    shell's own timeout, so the check would fail on how big the tree is rather than on anything
    about it.
    """
    from evosearch.tools.base import Backend
    from evosearch.tools.shell import ShellTool

    if not root.is_dir():
        return [f"corpus root does not exist: {root}"]
    if not any(root.iterdir()):
        return [f"corpus root is empty: {root}"]

    shell = ShellTool(Backend(corpus_root=root))
    problems = []
    listing = shell.run("ls")
    if not (listing.get("output") or "").strip():
        problems.append("the shell ran but listed nothing — the agent would have no way in")
    found = shell.run("find . -type f -print -quit")
    first = (found.get("output") or "").strip().splitlines()
    if not first:
        problems.append("no file anywhere in the tree")
    elif not (shell.run(f"head -c 200 {first[0]}").get("output") or "").strip():
        problems.append(f"a file was found but reading it returned nothing: {first[0]}")
    return problems


class RawFilesBuild(Representation):
    """The common lifecycle with all four of its stages empty.

    `sources` yields nothing because nothing is ingested, and `derive` is left at the identity it
    inherits — which is the seam a candidate overrides to lay out a tree. With no records there is
    nothing to embed and nothing to route, so `embed` and `index` cost what they are given, which is
    nothing. The zeros in the phase grid are measurements of an empty pipeline rather than an
    unmeasured one.
    """

    name = "raw_files"

    #: Both modes' corpora have the same tree, and the agent reads whichever one the build execution
    #: was created for. Only what the agent is told about the tree differs — see `env_description`.
    video_modes = ("oracle", "default")

    #: Nothing here is ever embedded, and a dimension would claim a vector size for records that do
    #: not exist. A descendant that starts emitting records declares its own.
    embed_policy = EmbedPolicy(model=None, dim=0)

    def indices(self) -> list[IndexSpec]:
        """None. A representation with no index is a coherent thing to be."""
        return []

    def doc_types(self) -> list[str]:
        return []

    def sources(self, corpus: CorpusSpec) -> Iterator[Record]:
        """Nothing is ingested — the agent reads the files directly."""
        return iter(())

    def embed(self, records: Iterable[Record]) -> Iterator[Record]:
        return iter(records)

    def verify_build(self, out: Path) -> list[str]:
        """Whether the agent's shell can work in the tree this build leaves behind.

        The check is not ceremony. A shell tool pointed at a path that does not exist fails on the
        agent's first command, several hours into a run, and looks like the agent's mistake.

        **What it checks is `tree_in(out)`, not the corpus.** A candidate that lays out its own tree
        writes it while deriving, and it is that tree the agent gets — so checking the corpus would
        pass a build whose own tree is empty or unreadable, which is the case the check exists for.
        The seed writes nothing, so the two are the same directory.

        Records the tree on the way, because which directory the agent ends up in is the closest
        thing this arm has to an index and is known only here. The notes name it the way a corpus
        root is recorded; a tree the build wrote is also one of its artifacts.
        """
        tree = tree_in(out)
        own = tree != pinned_corpus(out)
        self.notes["corpus_root"] = recorded_root(tree)
        self.notes["own_tree"] = own
        self.notes["top_level_entries"] = len(list(tree.iterdir())) if tree.is_dir() else 0
        if own and TREE not in self.artifacts:
            self.artifacts.append(TREE)
        return usable(tree)

"""raw_files — reaching the corpus, which is just a directory.

There is no index, so `attach()` only checks the tree is where it says it is and `toolset()` is a
shell and nothing else.
"""

from __future__ import annotations

from typing import Any

from evosearch.representations.raw_files.build import RawFilesBuild


class RawFiles(RawFilesBuild):
    """The whole representation: no build, no index, a shell."""

    def attach(self, build_ref: str, **_: Any) -> None:
        """Point the shell at the tree this build gave the agent. There is no index to connect to.

        `build_ref` is `<build_id>/<build_exec_id>`. Which tree comes from `tree_in`: a build that
        laid out its own, or the corpus the execution was created for when it did not. So a
        candidate changes the layout by writing one at build time, and nothing here has to know
        that it did.
        """
        from evosearch.representations.base import attach_execution
        from evosearch.representations.raw_files.build import tree_in
        from evosearch.tools.base import Backend

        build, _manifest = attach_execution(self, build_ref)
        root = tree_in(build)
        if not root.is_dir():
            raise FileNotFoundError(
                f"there is no tree at {root}. A shell tool pointed at a path that does not exist "
                f"fails on the agent's first command, hours into a run, and looks like the agent's "
                f"mistake.")
        self.backend = Backend(corpus_root=root, sport=self.sport, video_mode=self.video_mode)

    def toolset(self) -> list[Any]:
        """A shell, and nothing else. There is no index, so there is nothing to search."""
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell"], self.backend)

    def env_description(self) -> str:
        """The tree, in the detail the other arms describe their indices in — read from the corpus
        itself (`descriptions/raw_files.txt`), so its layout, seasons, game count and sizes are
        always the corpus this build was made on. Raises when the corpus has no description.

        For every other representation the index is the interface and the corpus is input. Here the
        layout **is** the interface, so describing it thinly is the same mistake as handing an agent
        a search tool and not saying what is in the index.
        """
        return self.corpus_description("raw_files")

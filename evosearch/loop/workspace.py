"""The proposer's workspace: source code at one commit and the material it may read.

Two jobs, and they pull in the same direction.

**The code cannot change under a running experiment.** The read surface is extracted from a git
commit rather than pointed at the live tree, so editing `tools/search_documents.py` on day two of a
three-day run cannot reach that run. Runs sharing one mutable copy of the tree cannot afterwards say
what code they executed.

**The workspace names the material the proposer may read.** Source code is extracted and the
optional source corpus is linked; the workspace boundary is an instruction, not a sandbox.

    extracted, at the run's commit    harness/ tools/ representations/ ingest/ corpus.py
    copied in                         SKILL.md, REFERENCE.md, questions.json, and in
                                      `corpus_examples/` the build manifest minus timing
    copied in when named, read-only   a corpus's descriptions and examples under a name of their
                                      own, and `references/<run>/`, what the source run's proposer
                                      read (System Porting)
    written as the run goes            candidates/iter_NNN/, feedback.md
    linked when requested              corpus/, the seed's source corpus
    absent                            the test set, every answer file

**Code is extracted rather than symlinked.** A workspace holds only the source paths named for the
run, and edits to the checkout cannot change what the proposer reads. The separately linked corpus
is the source evidence, not the project checkout.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

__all__ = ["Workspace", "READ_SURFACE", "read_surface", "extract_tree", "visible_manifest",
           "VISIBLE_IN_MANIFEST", "VISIBLE_NOTES", "PROJECT", "EXAMPLES",
           "REFERENCE",
           "BUILD_VIEW", "REFERENCES", "corpus_descriptions",
           "copy_corpus_descriptions", "copy_history", "link_corpus", "corpus_view"]

PROJECT = Path(__file__).resolve().parent.parent.parent

#: What a candidate may read and subclass, apart from the representations. Named individually rather
#: than as `evosearch/` — the rest of the package is the loop that judges it, and it has no business
#: there.
#:
#: `corpus.py` is here because it defines `CorpusSpec`, `Game` and `Entity` — the corpus-side types
#: every representation's `sources()` and `build()` take — and much of the surface imports it.
#: Without it a proposer writing a representation reads code importing something it cannot see.
READ_SURFACE = ("evosearch/harness", "evosearch/tools", "evosearch/ingest", "evosearch/corpus.py")

#: The representation contract, which every arm implements and every workspace needs.
REPRESENTATION_BASE = ("evosearch/representations/base.py", "evosearch/representations/__init__.py")

#: Where a build's manifest goes in the workspace: an excerpt for reading, not a build. Builds
#: themselves live at the project root, outside the workspace, and this name says which of the two a
#: candidate is looking at. SKILL.md names this directory to the proposer, so the two have to say the
#: same word.
EXAMPLES = "corpus_examples"

#: What the proposer can change, and what the system already provides. Beside SKILL.md in the
#: experiment directory, and copied in with it — `SKILL.md` names it, so the two are one prompt.
REFERENCE = "REFERENCE.md"

#: Where a candidate's own build is described, inside its directory in the workspace. The build
#: itself is written at the project root and stays there; this holds the reading of its manifest that
#: the proposer is meant to have, and it is this path that `feedback.md` names.
BUILD_VIEW = "build"

#: Where an earlier run is copied for a coding agent to read, named for it: the run a System Porting
#: deployment ports from.
REFERENCES = "references"

#: Text files are scanned for leaks; anything larger than this is assumed to be data and skipped, so
#: the check cannot become the slow part of a run once trajectories accumulate.
LEAK_SCAN_MAX_BYTES = 5_000_000


def read_surface(representation: str | Iterable[str] | None = None) -> tuple[str, ...]:
    """What one experiment's workspace holds: the shared code, the contract, and its substrates.

    **A run's own substrates come across; the arms it did not start from do not.** A run that begins
    from several has them all, because a proposer choosing between them cannot choose from material it
    cannot read. An arm the run never started from is a finished answer to the question being asked,
    and stays outside where the rule about not reading outside the workspace already covers it.

    With nothing named the whole directory comes across, which is what a check over every arm's code
    needs.
    """
    if representation is None:
        return (*READ_SURFACE, "evosearch/representations")
    wanted = [representation] if isinstance(representation, str) else list(representation)
    return (*READ_SURFACE, *REPRESENTATION_BASE,
            *(f"evosearch/representations/{name}" for name in wanted))


def extract_tree(commit: str, into: Path, paths: Iterable[str] | None = None,
                 project: Path | None = None) -> Path:
    """Extract `paths` at `commit` into `into`. Reads the commit, so a dirty tree cannot leak in.

    Idempotent by overwrite: extracting twice at the same commit gives the same files, which is what a
    resumed run needs. **A resumed run must pass the commit from its own manifest, not HEAD** — else
    resuming quietly becomes a different experiment.
    """
    into.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "archive", commit, *(paths or read_surface())],
                             cwd=project or PROJECT, capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(into)], input=archive.stdout, check=True)
    return into


#: What a build manifest may say to the proposer: what the build declared, what it produced, and
#: what went wrong. **Named rather than excluded**, for the same reason `ALLOWED_FIELDS` is — a field
#: added to a manifest does not become readable until somebody decides it should.
#:
#: What this keeps out is the cost of the build. **Timing is an experiment axis, not background
#: information**, and the manifest is the easiest way around that: several fields are the build time
#: outright and several more give it away by subtraction. Build time becomes visible deliberately, as
#: a declared objective in a column of `feedback.md`, when an experiment decides to optimise it.
VISIBLE_IN_MANIFEST = ("build_id", "representation", "sport", "scope", "namespace",
                       "declared", "indices", "records", "embedding", "artifacts", "problems",
                       "shard", "shards_merged")

#: The only notes that travel. `notes` is where a build writes whatever it thought worth recording,
#: so it is the one field that cannot be judged by its name — and what sits in it is mostly the
#: machine time of each pass.
#:
#: These two are facts about the records rather than about the run: what the longest record was, and
#: how many arrived at the embedder too long to be embedded whole. A candidate reorganising the
#: corpus needs both, and neither says what anything cost.
VISIBLE_NOTES = ("longest_embedded_record", "records_past_the_embedder")


def visible_manifest(manifest: dict, build_dir: Path | str) -> dict:
    """The build manifest as the proposer may read it. See `VISIBLE_IN_MANIFEST`.

    `artifacts` is named relative to `build_dir`, the build's own directory. An artifact outside it
    is not what the build produced, and its path would only say where things sit on this machine, so
    it is left out.
    """
    visible = {k: v for k, v in manifest.items() if k in VISIBLE_IN_MANIFEST}
    if "artifacts" in visible:
        visible["artifacts"] = _within(visible["artifacts"], Path(build_dir))
    notes = {k: v for k, v in (manifest.get("notes") or {}).items() if k in VISIBLE_NOTES}
    return {**visible, "notes": notes} if notes else visible


def _within(artifacts: list[str], build_dir: Path) -> list[str]:
    """Each artifact relative to the build directory, and none that lies outside it."""
    root = build_dir.resolve()
    shown = []
    for artifact in artifacts:
        path = Path(artifact)
        if not path.is_absolute():
            shown.append(artifact)
            continue
        try:
            shown.append(path.resolve().relative_to(root).as_posix())
        except ValueError:
            continue
    return shown


def corpus_descriptions(root: Path | str) -> Path:
    """A corpus's `<root>.descriptions/`: what the research agent is told about it. Raises when it
    is missing."""
    from evosearch.corpus import descriptions_root

    source = descriptions_root(root)
    if not source.is_dir():
        raise FileNotFoundError(f"no {source}. A corpus's descriptions are written by "
                                f"scripts/write_corpus_descriptions.py and "
                                f"scripts/write_*_description.py")
    return source


def copy_corpus_descriptions(root: Path | str, into: Path | str) -> None:
    """A corpus's `corpus_descriptions`, under `into`, read-only."""
    from evosearch.corpus import DESCRIPTIONS

    source = corpus_descriptions(root)
    into = Path(into)
    if into.exists():
        shutil.rmtree(into)
    _copy_read_only(source, into / DESCRIPTIONS)


def copy_history(run_dir: Path | str, into: Path | str, contents: Iterable[str]) -> None:
    """The parts of an earlier run's workspace named in `contents`, under `into`, read-only.

    Raises when the run lacks any of them. Replaces what `into` held, so a resumed run, whose
    workspace is laid out again, holds the same copy. Only the workspace is read: what the run
    measured outside it, its held-out scores among them, is never copied.
    """
    contents = tuple(contents)
    workspace = Path(run_dir) / "workspace"
    for name in contents:
        if not (workspace / name).exists():
            raise FileNotFoundError(f"no {workspace / name}, so {Path(run_dir).name} has no history "
                                    f"to copy")
    into = Path(into)
    if into.exists():
        shutil.rmtree(into)
    for name in contents:
        _copy_read_only(workspace / name, into / name)


def _copy_read_only(source: Path, target: Path) -> None:
    """`source`, a file or a tree, at `target`, every file read-only and every directory not.

    Directories stay writable so the workspace can be laid out again on a resume; the files are
    what the proposer must not change.
    """
    if source.is_file():
        files = [source]
    else:
        target.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in source.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for path in files:
        copied = target if path == source else target / path.relative_to(source)
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copied)
        copied.chmod(0o444)


def corpus_view(source: Path, descriptions: Iterable[str]) -> dict[str, Path]:
    """The links a corpus view holds, as {path inside `corpus/`: what it points to}.

    Every top-level entry of the corpus is linked as it is, and `descriptions/` holds links to the
    named descriptions from `<root>.descriptions/` only. The others describe other systems and are
    kept out of the proposer's way.
    """
    from evosearch.corpus import descriptions_root

    names = list(descriptions)
    view: dict[str, Path] = {entry.name: entry for entry in sorted(source.iterdir())}
    for name in names:
        path = descriptions_root(source) / f"{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"the corpus has no description {name!r} at {path}")
        view[f"descriptions/{name}.txt"] = path
    return view


def link_corpus(root: Path, source: Path, descriptions: Iterable[str] | None = None) -> None:
    """Link a workspace to its source corpus, preserving any existing matching link.

    With `descriptions`, `corpus/` is a view rather than one link: see `corpus_view`. A resumed
    run's view is checked against the same listing, entry by entry.
    """
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(f"source corpus is not a directory: {source}")
    target = root / "corpus"
    if descriptions is not None:
        view = corpus_view(source, descriptions)
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise FileExistsError(f"{target} is not a corpus view")
        if target.is_dir():
            present = {str(p.relative_to(target)): p for p in target.rglob("*") if p.is_symlink()}
            if set(present) != set(view) or any(present[k].resolve(strict=True) != v.resolve(strict=True)
                                                for k, v in view.items()):
                raise ValueError(f"{target} does not hold the recorded corpus view of {source}")
            return
        for relative, points_to in view.items():
            link = target / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(points_to, target_is_directory=points_to.is_dir())
        return
    if target.is_symlink():
        if target.resolve(strict=True) != source:
            raise ValueError(f"{target} does not link to the recorded corpus {source}")
    elif target.exists():
        raise FileExistsError(f"workspace corpus path already exists: {target}")
    else:
        target.symlink_to(source, target_is_directory=True)


class Workspace:
    """One directory, and the small number of things that may be read out of it."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    # ── building it ───────────────────────────────────────────────────────────

    @classmethod
    def create(cls, run_dir: Path | str, commit: str, skill: Path | str,
               questions: Path | str | None,
               build: Path | str | Iterable[Path | str] | None = None,
               project: Path | None = None,
               representation: str | Iterable[str] | None = None,
               reference_paths: dict | None = None,
               corpora: dict[str, Path | str] | None = None,
               source_corpus: Path | None = None,
               corpus_descriptions: Iterable[str] | None = None,
               sport: str | None = None) -> "Workspace":
        """Lay out the tree. Everything it needs is named; nothing is guessed at.

        `skill` is required and is not written here. The proposer's prompt is the experiment's
        design, so a missing SKILL.md fails loudly rather than being invented by this code.

        `sport` fills each `{sport}` in it, so one SKILL.md serves every sport.

        `REFERENCE.md` beside it comes across with it: SKILL.md names it, so the two are one prompt,
        and an experiment that borrows another's SKILL.md borrows its reference with it.

        `representation` is which arm's directory comes across; unnamed, all of them do. See
        `read_surface`.

        `questions` is None for a workspace whose proposer is asked no questions, which is System
        Porting's: it writes no `benchmarks/`. `corpora` names a directory for each corpus root whose
        descriptions are copied in (see `copy_corpus_descriptions`), `source_corpus` is the evidence
        corpus to link (the seed corpus in evolution or the target in deploy; as a view holding only
        `corpus_descriptions`, when that is given).
        """
        run_dir = Path(run_dir)
        root = run_dir / "workspace"
        root.mkdir(parents=True, exist_ok=True)
        if source_corpus is not None:
            link_corpus(root, source_corpus, corpus_descriptions)

        skill = Path(skill)
        if not skill.is_file():
            raise FileNotFoundError(
                f"no SKILL.md at {skill}. The proposer's prompt is the experiment's design, so it "
                f"has to exist before a run starts — it is not something to generate a default for.")
        text = skill.read_text()
        if sport is not None:
            text = text.replace("{sport}", sport)
        (root / "SKILL.md").write_text(text)

        # A prompt that names a file the proposer does not have costs an iteration to discover.
        references = dict(reference_paths or {})
        if not references and (skill.parent / REFERENCE).is_file():
            references = {None: skill.parent / REFERENCE}
        if not references and REFERENCE in skill.read_text():
            raise FileNotFoundError(
                f"{skill} refers to {REFERENCE}, and none was given for this run. Either write one "
                f"or stop naming it — the proposer cannot read what was not copied in.")

        # The package's own layout, minus the `evosearch/` it lives under — so `harness/`, `tools/`
        # and `representations/<arm>/` sit at the workspace root and import each other as they do in
        # the tree. Rebuilt from scratch each time, since a resumed run may name a different arm than
        # whatever is lying there.
        extract_tree(commit, root / "_tree", paths=read_surface(representation), project=project)
        extracted = root / "_tree" / "evosearch"
        for source in extracted.iterdir():
            target = root / source.name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
        shutil.rmtree(root / "_tree", ignore_errors=True)

        # **Beside the substrate it describes**, so which reference belongs to which is the directory
        # it is in rather than something the prompt has to keep saying. A run with one substrate is
        # the same arrangement with one directory in it.
        for name, path in references.items():
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"no {REFERENCE} at {path}" + (f" for substrate {name!r}" if name else "") +
                    f". The proposer cannot read what was not copied in.")
            into = root / "representations" / name if name else root
            into.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, into / REFERENCE)

        if questions is not None:
            benchmarks = root / "benchmarks"
            benchmarks.mkdir(exist_ok=True)
            shutil.copy2(Path(questions), benchmarks / "questions.json")

        for name, corpus_root in (corpora or {}).items():
            copy_corpus_descriptions(corpus_root, root / name)


        # One excerpt per build the run starts from, each under its own name, so a run beginning
        # from several says what each of them holds and a run beginning from one has one excerpt.
        builds = [] if build is None else \
            [build] if isinstance(build, (str, Path)) else list(build)
        # Each is an execution directory, `<build_id>/<build_exec_id>`, shown under its build's name.
        names = [Path(build).parent.name for build in builds]
        if len(set(names)) != len(names):
            raise ValueError(f"two builds this run starts from share a build id: {names}")
        for build, name in zip(builds, names):
            # An excerpt of the build the questions run against: its manifest.
            # A candidate that makes its own build gets the same reading of it, written beside its
            # code by `show_build` — the build itself goes to the project root either way.
            target = root / EXAMPLES / name
            target.mkdir(parents=True, exist_ok=True)

            manifest = Path(build) / "build_manifest.json"
            if manifest.is_file():
                (target / "build_manifest.json").write_text(
                    json.dumps(visible_manifest(json.loads(manifest.read_text()), build),
                               indent=1) + "\n")

        (root / "candidates").mkdir(exist_ok=True)
        return cls(root)

    def show_build(self, candidate: str, build_dir: Path | str | None) -> str | None:
        """Put the readable part of a candidate's own build beside its code, and return where.

        **A path printed to the proposer is an interface.** The build is written at the project root
        with everything the run measured in it, so naming that directory would hand over the whole
        manifest — the cost of the build included — on the strength of one line of prose. What the
        proposer is given instead is the projection, inside the workspace, and the path it is told
        about is this one.

        The path is relative to the workspace root, which is where the proposer is working. None when
        the candidate built nothing, or when the build wrote no manifest to read.
        """
        manifest = Path(build_dir) / "build_manifest.json" if build_dir else None
        if manifest is None or not manifest.is_file():
            return None

        target = self.root / "candidates" / candidate / BUILD_VIEW
        target.mkdir(parents=True, exist_ok=True)
        (target / "build_manifest.json").write_text(
            json.dumps(visible_manifest(json.loads(manifest.read_text()), build_dir), indent=1)
            + "\n")
        return f"candidates/{candidate}/{BUILD_VIEW}"

    def write_questions(self, questions: Path | str) -> None:
        """Replace the copy the proposer reads.

        A drawn train batch rotates between iterations, so what the proposer is asked to improve is
        not fixed for the life of a run and cannot be copied once at the start. **Replaced rather
        than added to**: a proposer able to see every batch so far could reconstruct the whole train
        pool, which is what rotating it exists to prevent.
        """
        shutil.copy2(Path(questions), self.root / "benchmarks" / "questions.json")

    # ── reading it back ───────────────────────────────────────────────────────

    def iteration_dir(self, iteration: int, make: bool = False) -> Path:
        path = self.root / "candidates" / f"iter_{iteration:03d}"
        if make:
            (path / "eval").mkdir(parents=True, exist_ok=True)
        return path

    def read_proposal(self, iteration: int) -> dict | None:
        """What the proposer wrote, or None if it wrote nothing.

        None rather than an exception: "the proposer produced nothing" is an outcome the loop records,
        not an error that should take the run down.
        """
        directory = self.iteration_dir(iteration)
        candidate = directory / "candidate.py"
        if not candidate.is_file():
            return None

        proposal: dict = {}
        path = directory / "proposal.json"
        if path.is_file():
            try:
                loaded = json.loads(path.read_text())
                proposal = loaded if isinstance(loaded, dict) else {}
            except ValueError:
                proposal = {}                        # gate_proposal will reject it, with a reason
        return {"candidate": candidate, "proposal": proposal, "dir": directory}

    # ── the barrier, as a check rather than a promise ─────────────────────────

    def leaks(self, forbidden: Iterable[str]) -> list[tuple[str, str]]:
        """Every place a forbidden string appears under the workspace. Empty is the only passing answer.

        Runs over the files rather than trusting the code that wrote them: "the runtime reads a file
        that is not what setup thought it wrote" is the failure this exists to catch. Cheap on a
        fresh workspace, and bounded afterwards by the size cap.
        """
        needles = [n for n in forbidden if n and len(n) > 2]
        found: list[tuple[str, str]] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.stat().st_size > LEAK_SCAN_MAX_BYTES:
                continue
            try:
                text = path.read_text(errors="ignore")
            except OSError:
                continue
            for needle in needles:
                if needle in text:
                    found.append((str(path.relative_to(self.root)), needle))
        return found

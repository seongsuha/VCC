"""Reading an experiment off disk.

`experiments/<id>/experiment.yaml` is the whole design of one run, and this is what reads it. A loop
taking a dictionary instead makes the file documentation, and documentation drifts from the numbers
actually in force with nothing noticing.

Things in that dictionary that are paths rather than values are resolved here:

    _dir          experiments/<id>/            what `loop.skill` is relative to
    _<split>      a Split, one per name under `splits:` — the names are the experiment's own
    _roles        which of those splits is trained on, validated on, and held out
    _questions    the file the workspace shows the proposer
    _key          every answer the loop may score against, the test split excluded
    _judge        a JudgeConfig
    _build        builds/<build_id>/<build_exec_id>/, one per seed
    _corpus       the sport, video mode, corpus root and fingerprint every seed was built from

**An experiment names its question sets as splits, and says what each is for under `roles:`.** A
train split may be drawn from afresh each iteration and a validation split is fixed for the run, so
which split a question came from decides what it is for.

**Every one fails loudly rather than defaulting.** A missing answer key that quietly became `{}` would
produce a run where every question scored zero, and the run would look like a catastrophic candidate
rather than a setup mistake. A missing build would surface at turn one of the first question, hours in.

**The proposer's contract is named, and there is no experiment-local default.** A file must declare
`loop.skill` or it does not load: a skill found by looking beside the experiment file is one nobody
chose, and a superseded one left in that directory would become the prompt again with nothing saying
so. It is also the single setting a resumed run re-reads from the file rather than taking from its
manifest, so a prompt can be corrected part way through a run without any other part of the design
moving with it — see `loop/settings.py`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["load", "resolve_split", "Split", "ROLES", "TRAIN", "VALIDATION", "TEST",
           "splits_for", "evaluated", "declared", "train_sizes", "roles_of",
           "set_files", "file_sha256", "SETS", "ANSWERS",
           "PROJECT", "EXPERIMENTS", "Seed", "seeds_of", "evaluation_settings",
           "proposer_settings"]

PROJECT = Path(__file__).resolve().parent.parent
EXPERIMENTS = PROJECT / "experiments"

#: Where question sets live, relative to a project: one folder per set, and one answer file per set
#: in a folder of its own. See `set_files`.
SETS = Path("benchmarks") / "sets"
ANSWERS = Path("benchmarks") / "answers"


def load(experiment_id: str, project: Path | None = None) -> dict[str, Any]:
    """The experiment as the loop wants it: the file's own keys, plus the resolved ones above."""
    project = project or PROJECT
    directory = project / "experiments" / experiment_id
    path = directory / "experiment.yaml"
    if not path.is_file():
        known = sorted(p.name for p in (project / "experiments").glob("*")
                       if (p / "experiment.yaml").is_file())
        raise FileNotFoundError(
            f"no experiment at {path}." + (f" Known: {', '.join(known)}" if known else ""))

    import yaml

    experiment = yaml.safe_load(path.read_text()) or {}
    if not isinstance(experiment, dict):
        raise ValueError(f"{path} should hold a mapping, got {type(experiment).__name__}")

    experiment["id"] = experiment_id
    experiment["_dir"] = directory
    evaluation_settings(experiment, path)
    proposer_settings(experiment, path)
    _resolve_splits(project, experiment, path)
    experiment["_build"] = _build(project, experiment, path)
    experiment["_judge"] = judge_config(experiment)

    _check_skill(experiment, path)
    _check_objectives(experiment, path)
    return experiment


def proposer_settings(experiment: dict, path: Path | str = "experiment") -> dict:
    """`loop.proposer`, checked. Returns it.

    `loop.proposer_corpus_descriptions` names the corpus descriptions the proposer's corpus view
    keeps.
    """
    loop = experiment.get("loop") or {}
    proposer = loop.get("proposer") or {}
    descriptions = loop.get("proposer_corpus_descriptions")
    if descriptions is not None:
        if not isinstance(descriptions, list) or not all(isinstance(d, str) and d for d in descriptions):
            raise ValueError(f"{path}: loop.proposer_corpus_descriptions must be a list of names")
    return proposer


def evaluation_settings(experiment: dict, path: Path | str = "experiment") -> dict[str, int]:
    """The required policy for running one question."""
    from evosearch.harness.deadline import validate_timeout

    block = experiment.get("evaluation")
    if not isinstance(block, dict):
        raise ValueError(f"{path} declares no `evaluation` block")
    unknown = sorted(set(block) - {"question_timeout_s"})
    if unknown:
        raise ValueError(f"{path}: unknown evaluation setting(s) {', '.join(unknown)}")
    if "question_timeout_s" not in block:
        raise ValueError(f"{path}: `evaluation` says nothing of question_timeout_s")
    return {"question_timeout_s": validate_timeout(block["question_timeout_s"])}


# ── the splits ────────────────────────────────────────────────────────────────

#: The three things a split can be for. **A split's role is declared, not read off its name.** The
#: loop has to know which questions are drawn per iteration, which are held whole so that two
#: candidates are comparable, and which are never touched until the end — and that is a property of
#: the experiment rather than of a string. One set playing two roles, or four validation splits,
#: is then the same code path as any other arrangement.
TRAIN, VALIDATION, TEST = "train", "validation", "test"
ROLES = (TRAIN, VALIDATION, TEST)


@dataclass(frozen=True)
class Split:
    """One named question set: the questions, the answers, and the checksum of each file.

    `sha256` is `{"questions": ..., "answers": ...}`, taken from the files this split was read from,
    so a run's manifest can say exactly which questions and answers it used.
    """

    name: str
    questions: Path
    key: dict[str, str]
    sha256: dict[str, str]

    def __len__(self) -> int:
        return len(self.key)


def _resolve_splits(project: Path, experiment: dict, path: Path) -> None:
    """Resolve every declared split, and derive `_questions` and `_key` from them."""
    declared = experiment.get("splits")
    if not isinstance(declared, dict) or not declared:
        raise ValueError(f"{path} declares no `splits`. It needs at least one to train on and "
                         f"one to validate on.")

    # **A split's name is the experiment's to choose.** What a split is for is `roles:`.
    for split, name in declared.items():
        if not name:
            raise ValueError(f"{path}: `splits.{split}` is declared with no set name")
        experiment[f"_{split}"] = resolve_split(project, str(split), str(name), path)

    resolve_roles(experiment, declared, path)
    _check_disjoint(experiment, path)

    # The proposer is shown the first train split. Which one that is follows from `roles`, so
    # nothing here has to know any split's name.
    first_train = splits_for(experiment, TRAIN)[0]
    experiment["_questions"] = experiment[f"_{first_train}"].questions
    experiment["_key"] = _merged_key(experiment)


# ── what each split is for ────────────────────────────────────────────────────

def resolve_roles(experiment: dict, declared_splits: dict, path: Path) -> None:
    """Work out which declared split plays which role, and store it as `_roles`.

    Public because an experiment is not always read from a file — a test builds the same dictionary
    directly — and a second way of working out a role is a second answer to what a split is for.

    An experiment says so itself under `roles:`, and one that does not is refused: a split's name
    says nothing about what it is for.

    Stored resolved rather than re-derived, because every consumer would otherwise repeat the
    translation and they would drift.
    """
    block = experiment.get("roles")
    if block is None:
        raise ValueError(f"{path} declares no `roles:` block. Name the splits trained on, with how "
                         f"many questions an iteration draws from each, the splits validated on, "
                         f"and any held out.")
    if not isinstance(block, dict):
        raise ValueError(f"{path}: `roles` should be a mapping of {', '.join(ROLES)}")
    unknown = sorted(set(block) - set(ROLES))
    if unknown:
        raise ValueError(f"{path}: unknown role(s) {', '.join(unknown)}. "
                         f"Known: {', '.join(ROLES)}")
    train = block.get(TRAIN) or {}
    if not isinstance(train, dict):
        raise ValueError(f"{path}: `roles.train` maps each train split to how many questions an "
                         f"iteration draws from it; 0 means the whole split")
    for name, size in train.items():
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"{path}: `roles.train.{name}` is {size!r}; it is a whole number of "
                             f"questions an iteration draws, 0 being the whole split")
    for role in (VALIDATION, TEST):
        if not isinstance(block.get(role) or [], list):
            raise ValueError(f"{path}: `roles.{role}` is a list of split names")
    roles = {TRAIN: {str(k): v for k, v in train.items()},
             VALIDATION: [str(n) for n in (block.get(VALIDATION) or [])],
             TEST: [str(n) for n in (block.get(TEST) or [])]}

    # A split named in a role has to be one the experiment declares. A train split asked for 0 is
    # no exception: 0 is the whole split, every iteration.
    for role in ROLES:
        for name in roles[role]:
            if name not in declared_splits:
                raise ValueError(
                    f"{path}: `roles.{role}` names {name!r}, which is not in `splits:`. "
                    f"Declared: {', '.join(sorted(declared_splits)) or 'none'}")
    if not roles[TRAIN]:
        raise ValueError(f"{path}: `roles.train` names no split, so there is nothing to evolve on")
    if not roles[VALIDATION]:
        raise ValueError(f"{path}: `roles.validation` names no split, so nothing ranks a candidate")
    # A split playing both roles is evaluated once, so a train draw would narrow its validation too
    # and `quality` would be taken on a rotating sample.
    drawn = [name for name in roles[VALIDATION] if roles[TRAIN].get(name)]
    if drawn:
        raise ValueError(
            f"{path}: {', '.join(drawn)} is validated on and also drawn from under `roles.train`. "
            f"A validation split is evaluated whole every iteration, so a split playing both roles "
            f"has to be asked for 0, the whole split.")
    experiment["_roles"] = roles


def splits_for(experiment: dict, role: str) -> tuple[str, ...]:
    """The splits playing one role, in the order the experiment declared them.

    Train includes a split asked for 0 questions: the split is still the experiment's, and 0 means
    drawing the whole of it.
    """
    roles = experiment.get("_roles") or {}
    found = roles.get(role) or ()
    return tuple(found)


def roles_of(manifest: dict) -> dict:
    """A manifest's recorded roles, in the shape a resolved experiment carries them.

    The train sizes come from the manifest's own `train` block rather than from `roles`, which
    records the names alone — so there is one place a run says how much it drew, and it is the same
    place a resume reads.

    Raises for a manifest that records no roles: which split played which part is not something a
    split's name can say.
    """
    from evosearch.loop.sampling import Sizes

    recorded = manifest.get("roles")
    if not recorded:
        raise ValueError(f"the manifest of {manifest.get('run_id')!r} records no `roles`, so which "
                         f"split was trained on and which validated on cannot be read from it.")
    train = manifest.get("train")
    return {"_roles": {TRAIN: Sizes.from_manifest(train).per_split if train else
                              {name: 0 for name in (recorded.get(TRAIN) or ())},
                       VALIDATION: list(recorded.get(VALIDATION) or []),
                       TEST: list(recorded.get(TEST) or [])}}


def evaluated(experiment: dict) -> tuple[str, ...]:
    """Every split the loop scores a candidate on, once each. The held-out ones are never here.

    **A split may play more than one role, and is still one split.** An experiment whose train split
    is both what the proposer is shown and what quality is taken on names it under both, and the
    evaluation has to see it once — twice would put every one of its questions into the combined file
    two times over, which `combined.build` refuses as two splits claiming one id.
    """
    return tuple(dict.fromkeys(splits_for(experiment, TRAIN) + splits_for(experiment, VALIDATION)))


def declared(experiment: dict) -> tuple[str, ...]:
    """Every split this experiment resolved, whatever its role."""
    return tuple(dict.fromkeys(splits_for(experiment, TRAIN)
                               + splits_for(experiment, VALIDATION)
                               + splits_for(experiment, TEST)))


def train_sizes(experiment: dict) -> dict[str, int]:
    """`{train split: how many questions an iteration draws}`. 0 means the whole split."""
    return dict((experiment.get("_roles") or {}).get(TRAIN) or {})


def set_files(project: Path, name: str) -> dict[str, Path]:
    """Where set `name` lives in `project`: its questions and its answers.

    The questions are one tracked folder per set. The answers are one file per set in a folder kept
    out of git and out of every workspace, which is what keeps them from the proposer.
    """
    return {"questions": project / SETS / name / "questions.json",
            "answers": project / ANSWERS / f"{name}.json"}


def file_sha256(path: Path) -> str:
    """The SHA-256 of one file's bytes, as a run's manifest records it for each set."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_split(project: Path, split: str, name: str, path: Path) -> Split:
    """One split, every part of it, each failing loudly rather than defaulting.

    **The key is not defaulted to `{}` when absent.** An empty key scores every question wrong, and
    the run reads as a candidate that failed at everything rather than as a missing file.

    The files' checksums are taken here and recorded in a run's manifest, so a resumed run and its
    held-out scoring can tell when a set has changed since the run started.
    """
    from evosearch.eval.report import load_key

    files = set_files(project, name)
    if not files["questions"].is_file():
        available = sorted(p.parent.name for p in (project / SETS).glob("*/questions.json"))
        raise FileNotFoundError(
            f"{path} names splits.{split} {name!r}, but there is no {files['questions']}." +
            (f" Available: {', '.join(available)}" if available else ""))

    if not files["answers"].is_file():
        raise FileNotFoundError(
            f"no answers at {files['answers']}, for splits.{split} {name!r}. Without them every "
            f"question scores wrong and the run looks like a broken candidate rather than a "
            f"missing file.")

    key = load_key(files["answers"])
    if not key:
        raise ValueError(f"{files['answers']} is empty")

    sha256 = {"questions": file_sha256(files["questions"]),
              "answers": file_sha256(files["answers"])}
    return Split(name=name, questions=files["questions"], key=key, sha256=sha256)


def _check_disjoint(experiment: dict, path: Path) -> None:
    """No question id may appear in two splits.

    The split constraint is a property of the sets, and this is the one place it can be enforced
    mechanically. An id in both train and validation makes the validation number a memorised one,
    and nothing downstream could tell.
    """
    seen: dict[str, str] = {}
    for split in declared(experiment):
        resolved = experiment.get(f"_{split}")
        if resolved is None:
            continue
        for question_id in resolved.key:
            if question_id in seen:
                raise ValueError(
                    f"{path}: question {question_id!r} is in both splits.{seen[question_id]} and "
                    f"splits.{split}. Splits have to be disjoint — an id on both sides makes the "
                    f"validation number a memorised one and nothing downstream can see it.")
            seen[question_id] = split


def _merged_key(experiment: dict) -> dict[str, str]:
    """Every answer the loop may score against. **The test splits are excluded on purpose.**

    `evo select` and `evo test` load their keys themselves. Keeping them out of here means no path
    the loop takes can reach a held-out answer, whatever it is handed.
    """
    merged: dict[str, str] = {}
    for split in evaluated(experiment):
        resolved = experiment.get(f"_{split}")
        if resolved is not None:
            merged.update(resolved.key)
    return merged


def _build(project: Path, experiment: dict, path: Path) -> list[Path]:
    """Every build execution this run starts from, one per seed, each checked to be there.

    A list because a run may start from several substrates, and each brings its own; a run starting
    from one has a list of one rather than a different shape.

    **Each seed names an execution, `<build_id>/<build_exec_id>`, never a build.** A build made again
    is a new execution, so a run pinned to one keeps the indices it started with. Every seed must
    have been built for the experiment's sport and video mode, and all of them from one corpus over
    one scope; that corpus is recorded as `_corpus`, and a rebuild during the run is pinned to it
    rather than to whatever the corpus configuration names at the time.
    """
    import json

    from evosearch.corpus import VIDEO_MODES
    from evosearch.ingest import identity

    mode = experiment.get("video_mode")
    if mode not in VIDEO_MODES:
        raise ValueError(f"{path} declares video_mode {mode!r}; it must be one of {VIDEO_MODES}")
    sport = (experiment.get("corpus") or {}).get("sport")
    if not isinstance(sport, str) or not sport.strip():
        raise ValueError(f"{path} declares no `corpus.sport`")
    builds, corpora = [], set()
    for seed in seeds_of(experiment):
        if not seed.build_id or seed.build_id == "None":
            raise ValueError(f"{path} declares no `build_id` for substrate {seed.substrate!r}")
        try:
            build_id, build_exec_id = identity.split_reference(seed.build_id)
        except ValueError:
            raise ValueError(f"{path} names build_id {seed.build_id!r} for substrate "
                             f"{seed.substrate!r}. A seed is pinned to one build execution, "
                             f"<build_id>/<build_exec_id>.") from None
        build = project / "builds" / build_id / build_exec_id
        manifest = build / "build_manifest.json"
        if not manifest.is_file():
            available = sorted(f"{p.parent.parent.name}/{p.parent.name}"
                               for p in (project / "builds").glob("*/*/build_manifest.json"))
            raise FileNotFoundError(
                f"{path} names build execution {seed.build_id!r}, but {build} has no "
                f"build_manifest.json." +
                (f" Built: {', '.join(available)}" if available else " Nothing is built."))
        recorded = json.loads(manifest.read_text())
        if recorded["video_mode"] != mode:
            raise ValueError(f"{path} runs in video mode {mode!r}, and seed {seed.build_id} was "
                             f"built in {recorded['video_mode']!r}")
        recorded_sport = recorded.get("sport")
        if not isinstance(recorded_sport, str) or not recorded_sport.strip():
            raise ValueError(f"seed {seed.build_id} records no sport")
        if recorded_sport != sport:
            raise ValueError(f"{path} runs on sport {sport!r}, and seed {seed.build_id} was built "
                             f"for {recorded_sport!r}")
        corpora.add((recorded_sport, recorded["corpus_root"],
                     recorded["corpus_fingerprint"], recorded["scope"]))
        builds.append(build)
    if len(corpora) != 1:
        raise ValueError(f"{path}'s seeds were built from different corpora: {sorted(corpora)}")
    [(sport, root, fingerprint, scope)] = corpora
    experiment["_corpus"] = {"sport": sport, "video_mode": mode, "corpus_root": root,
                             "corpus_fingerprint": fingerprint, "scope": scope}
    return builds


def judge_config(experiment: dict) -> Any:
    """The judge the experiment's `judge` block names.

    Raises if the block names no model.
    """
    from evosearch.eval.judge import JudgeConfig

    block = dict(experiment.get("judge") or {})
    if not block.get("model"):
        raise ValueError("judge.model is required")
    return JudgeConfig(
        model=str(block.pop("model")),
        sport=experiment["_corpus"]["sport"],
        **{k: v for k, v in block.items()
           if k in ("api_key", "temperature", "seed", "max_output_tokens", "timeout_s")})


# ── things that are cheap to check now and expensive to discover later ────────

def _check_skill(experiment: dict, path: Path) -> None:
    """Raise unless the experiment names a skill and the file it names is there.

    **Named, never found.** A skill picked up from beside the experiment file is one nobody chose,
    and a stray or superseded file in that directory would become the proposer's prompt without
    anything saying so.
    """
    named = (experiment.get("loop") or {}).get("skill")
    if not named:
        raise ValueError(
            f"{path} declares no `loop.skill`. The proposer's prompt is the experiment's design and "
            f"has to be named — searching this experiment's directory for a likely file is how one "
            f"nobody chose becomes the contract.")

    skill = Path(experiment["_dir"]) / named
    if not skill.is_file():
        raise FileNotFoundError(
            f"no skill at {skill}, named by {path}. The proposer's prompt is the experiment's "
            f"design, so it has to exist before a run starts — it is not something to generate a "
            f"default for.")


def _check_objectives(experiment: dict, path: Path) -> None:
    """Objectives are data, so a malformed one is a data error and belongs here.

    A run with no objectives puts every candidate on the frontier, which is not an error the frontier
    code can detect — it is what "no axes" correctly means.
    """
    objectives = experiment.get("objectives") or []
    if not objectives:
        raise ValueError(f"{path} declares no `objectives`. With none, every candidate is on the "
                         f"frontier and nothing is being optimised.")
    for objective in objectives:
        if not isinstance(objective, dict) or not objective.get("name"):
            raise ValueError(f"{path}: every objective needs a `name`, got {objective!r}")
        direction = objective.get("direction", "max")
        if direction not in ("max", "min"):
            raise ValueError(f"{path}: objective {objective['name']!r} has direction "
                             f"{direction!r}; it must be 'max' or 'min'")


# ── seeds ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Seed:
    """One starting substrate: what a lineage begins from, and where its reference lives.

    `substrate` names the arm and is what a descendant's lineage is traced back to; `representation`
    is what iteration 0 runs, and a descendant may declare its own without changing which substrate
    it came from.
    """

    substrate: str
    representation: str
    build_id: str
    agent_class: str | None = None


def seeds_of(experiment: dict) -> list[Seed]:
    """Every substrate this run starts from, in the order their rows are written.

    **One seed and several take the same path.** A file naming a substrate the singular way is one
    entry here, so nothing downstream asks how many there are in order to behave differently.
    """
    declared = experiment.get("seeds")
    if declared is None:
        return [Seed(substrate=str(experiment.get("representation")),
                     representation=str(experiment.get("representation")),
                     build_id=str(experiment.get("build_id")),
                     agent_class=(experiment.get("agent") or {}).get("class"))]

    if not isinstance(declared, list) or not declared:
        raise ValueError(f"{experiment.get('id')!r} declares `seeds` that is not a non-empty list. "
                         f"A run starts from at least one substrate.")

    seeds = []
    for entry in declared:
        representation = entry.get("representation")
        if not representation or not entry.get("build_id"):
            raise ValueError(
                f"{experiment.get('id')!r} declares a seed without a representation and a build_id: "
                f"{entry!r}. A starting substrate is not defined without both.")
        seeds.append(Seed(substrate=str(entry.get("substrate") or representation),
                          representation=str(representation),
                          build_id=str(entry["build_id"]),
                          agent_class=entry.get("class")))

    names = [s.substrate for s in seeds]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(
            f"{experiment.get('id')!r} declares the substrate name(s) {', '.join(repeated)} more "
            f"than once. A substrate names one directory in the workspace, so two seeds sharing a "
            f"name would share a reference and the second would overwrite the first.")
    return seeds

"""`evo` — the command line.

A handful of commands, not a dozen. Convenience commands get added when something has been done by
hand three times, which is also the point at which it is clear what they should do.

    evo build       make an index from the corpus
    evo cleanup     remove one build execution's indices, if nothing uses it
    evo doctor      check everything a run needs before it starts
    evo run         a comparison or an evolution run
    evo run-group   several runs on the shared node, under one coordinator
    evo results     the generated table
    evo summary     a finished run, read back in full
    evo test        a finished run against the held-out sets
    evo select      choose a finished run's compiled version on the validation sets
    evo deploy      System Porting: what a run evolved, ported onto another corpus's baseline

`results` and `summary` are deliberately two. One prints the ledger and nothing else, which is what
makes it quick and safe to point at a run still going; the other opens everything a run wrote and is
for reading a finished one.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent

def _load(name: str, video_mode: str | None):
    """A representation class by name. The registry lives in `representations/`, where the evaluator
    can reach it too."""
    from evosearch import representations

    try:
        return representations.load(name, video_mode)
    except KeyError as unknown:
        raise SystemExit(str(unknown)) from None


def _representation(args: argparse.Namespace):
    """The representation this build is for: a registered name, or one out of a candidate file.

    **A candidate's representation is not in the registry and cannot be.** It lives in the file the
    proposer wrote, so a rebuild has to be able to name that file — without this, `rebuild: true` can
    never do anything, whatever else is in place.
    """
    if args.candidate:
        from evosearch.eval.runner import class_from_file
        from evosearch.loop.rebuild import representation_of

        return representation_of(class_from_file(Path(args.candidate)))
    if not args.representation:
        raise SystemExit("name a representation, or point at a candidate file with --candidate")
    video_mode = args.video_mode
    if args.execution:
        from evosearch.ingest import identity
        from evosearch.representations.base import BUILD_ROOT

        video_mode = identity.load_execution(BUILD_ROOT, args.execution).video_mode
    return _load(args.representation, video_mode)()


def _representation_names() -> list[str]:
    from evosearch import representations

    return representations.names()


def build(args: argparse.Namespace) -> int:
    """Make an index. One process, one shard, one GPU — scripts/build.sh runs the rest as steps in
    the node's allocation.

    **Every build is an execution, created first.** `--new-execution` records what the execution is
    pinned to — representation, sport, scope, namespace, video mode, corpus root and fingerprint —
    prints its reference, `<build_id>/<build_exec_id>`, and stops. Every other step takes that
    reference with `--execution` and reads all of it back, so no two steps of one build can be
    given different corpora:

        evo build flat_es --new-execution --sport basketball --video-mode oracle \
                          --game-set 18-19_to_22-23                once; prints REF
        evo build flat_es --execution REF --prepare                once, creates the indices
        evo build flat_es --execution REF --derive --shards n      once, the whole corpus
        evo build flat_es --execution REF --shard i/n              ×n, in parallel
        evo build flat_es --execution REF --merge                  once, after all of them

    An index belongs to one execution and records it, so creating one never deletes anything: an
    existing index with the same owner is reused — a resumed shard writes the same ids again — and
    one with any other owner raises. `--derive` exists because the slice sits after `derive()`, so a
    shard that derived its own records would derive all of them and keep an nth. `--merge` exists
    because each shard knows only its own slice.

    With `--execution` and neither `--derive` nor `--shard` this runs both passes in one process,
    over one slice, which is the plain unsharded build.

    A representation that reads another's finished build instead of indexing its own evidence names
    that build when its execution is created, `--new-execution ... --evidence REF`, and the pin is
    checked there and again by every step after.
    """
    from evosearch.ingest import identity
    from evosearch.ingest import manifest as manifest_module
    from evosearch.ingest.es import ElasticsearchWriter
    from evosearch.ingest.log import BuildLog
    from evosearch.representations.base import BUILD_ROOT

    representation = _representation(args)
    if args.new_execution:
        return _new_execution(args, representation)
    if not args.execution:
        raise SystemExit("name the build execution with --execution <build_id>/<build_exec_id>, "
                         "or create one with --new-execution")
    pinned = [flag for flag, value in (("--scope", args.scope), ("--namespace", args.namespace),
                                       ("--sport", args.sport),
                                       ("--video-mode", args.video_mode),
                                       ("--game-set", args.game_set),
                                       ("--build-id", args.build_id),
                                       ("--evidence", args.evidence)) if value]
    if pinned:
        raise SystemExit(f"{', '.join(pinned)} are fixed when an execution is created; "
                         f"{args.execution} reads them from its own record")
    execution = identity.load_execution(BUILD_ROOT, args.execution)
    out = execution.directory(BUILD_ROOT)

    # The script times each stage itself, because no process here is alive for the whole build.
    if args.reset_stages:
        manifest_module.reset_stages(out)
        return 0
    if args.record_stage:
        stage, seconds = args.record_stage
        manifest_module.record_stage(out, stage, float(seconds))
        return 0
    if args.stamp_wall_s:
        total = manifest_module.record_wall_s(out)
        print(f"{execution.reference} took {total:,.0f} s over its stages, recorded in "
              f"{out / manifest_module.MANIFEST_FILE}")
        return 0

    if args.merge:
        from evosearch import services
        from evosearch.ingest import meter as meter_module
        from evosearch.ingest.merge import merge_build

        # The writer is what makes `bytes_stored` true: measured here, once, with the index
        # complete and refreshed, rather than eight times mid-flight.
        report, metrics = merge_build(out, ElasticsearchWriter(args.es_url or services.es_url()))
        print(f"merged {report.shards_merged} shard(s) into {out / manifest_module.MANIFEST_FILE}")
        print(f"  records     {sum(report.records.values()):,}")
        print(f"  slowest     {report.index_time_s:,.0f} s   "
              f"total {report.notes.get('index_time_s_sum', 0):,.0f} s")
        for entry in report.indices:
            print(f"  {entry['index']:40} {entry['written']:,}")

        if metrics is None:
            print("  (no shard metrics — written by something that skips the meter)")
        else:
            print(f"  metrics     {out / meter_module.METRICS_FILE}")
            print(f"  stored      {metrics['notes'].get('bytes_stored', 0) / 1e6:,.1f} MB")
            for phase in meter_module.PHASES:
                block = metrics["phases"][phase]
                print(f"    {phase:9} {block['wall_s_longest']:9,.1f} s slowest   "
                      f"{block['wall_s_sum']:9,.1f} s total   "
                      f"{int(block['records_out']):>10,} records")

        for problem in report.problems:
            print(f"  PROBLEM {problem}")
        return 0 if report.ok else 1

    corpus = _pinned_corpus(execution)
    representation.bind_execution(execution)

    if args.dry_run:
        representation.corpus = corpus          # bound as a build binds it: types may depend on it
        print(f"would build {execution.reference}")
        print(f"  video mode  {execution.video_mode}")
        print(f"  corpus      {corpus.root}")
        print(f"  games       {len(corpus.scoped_game_ids):,}")
        print(f"  declares    {', '.join(f'{s.name} ({s.dim}d)' for s in representation.indices())}")
        print(f"  calls model {'yes' if representation.build_calls_model else 'no'}")
        print(f"  types       {', '.join(representation.doc_types())}")
        print(f"  out         {out}")
        return 0

    from evosearch import services

    # A representation that declares no index writes nothing to Elasticsearch, and needs no address.
    writer = (ElasticsearchWriter(args.es_url or services.es_url())
              if representation.indices() else None)

    if args.prepare:
        for spec, owner in representation.owned_specs():
            writer.create(spec, owner)
            print(f"  ready      {spec.name}")
        return 0

    # Only the deriving pass calls a model, and only for a representation that declares one.
    llm_api_base = llm_model = None
    if representation.build_calls_model and not args.shard:
        llm_api_base = args.llm_api_base or services.build_url()
        llm_model = args.llm_model or services.build_model(llm_api_base)
    elif args.llm_api_base or args.llm_model:
        raise SystemExit(
            f"--llm-api-base and --llm-model are for the deriving pass of a representation that "
            f"declares build_calls_model, and this is not one.")

    log = BuildLog(out, shard=args.shard)
    try:
        report = representation.build(corpus, writer, execution, shard=args.shard, log=log,
                                      llm_api_base=llm_api_base, llm_model=llm_model,
                                      derive_only=args.derive, shards=args.shards)
    except Exception as failure:                          # noqa: BLE001
        log.failed(f"{type(failure).__name__}: {failure}")
        raise

    if args.derive:
        print(f"derived {report.notes.get('derived_records', 0):,} records into "
              f"{args.shards} slice(s) in {report.index_time_s:,.1f}s. "
              f"Run `--shard i/{args.shards}` for each, then `--merge`.")
        return 0
    if args.shard:
        print(f"shard {args.shard} wrote manifest.shard{args.shard.partition('/')[0]}.json. "
              f"Run `--merge` once every shard has finished.")
        return 0
    return 0 if report.ok else 1


def _new_execution(args: argparse.Namespace, representation: Any) -> int:
    """Create a build execution and print its reference, alone, as the last line."""
    from evosearch.corpus import VIDEO_MODES, CorpusSpec, recorded_root, resolve_root
    from evosearch.ingest import identity
    from evosearch.representations.base import BUILD_ROOT

    if not args.video_mode:
        raise SystemExit(f"--new-execution needs --video-mode, one of {', '.join(VIDEO_MODES)}")
    if not args.game_set:
        raise SystemExit("--new-execution needs --game-set, one that configs/corpora.yaml names for "
                         "this mode and sport, e.g. 18-19_to_22-23")
    if not args.sport:
        raise SystemExit("--new-execution needs --sport, one that configs/corpora.yaml names, "
                         "e.g. basketball")
    if args.execution:
        raise SystemExit("--new-execution creates an execution; it cannot also be given one")
    root = resolve_root(args.video_mode, args.sport, args.game_set)
    corpus = CorpusSpec(args.sport, args.video_mode, root, scope=args.scope)
    scope = args.scope or "all"
    build_id = args.build_id or f"{representation.name}__{scope}"
    fingerprint = corpus.fingerprint()
    if representation.evidence_representation and not args.evidence:
        raise SystemExit(f"{representation.name} reads the evidence of a finished "
                         f"{representation.evidence_representation} build; name it with "
                         f"--evidence <build_id>/<build_exec_id>")
    if args.evidence and not representation.evidence_representation:
        raise SystemExit(f"{representation.name} indexes its own evidence; --evidence is for a "
                         f"representation that reads another's")
    if args.evidence:
        from evosearch.ingest import evidence

        evidence.check_evidence(args.evidence, representation.evidence_representation,
                                {"sport": args.sport, "scope": scope,
                                 "video_mode": args.video_mode, "corpus_root": recorded_root(root),
                                 "corpus_fingerprint": fingerprint}, BUILD_ROOT)
    if args.dry_run:
        print(f"would create an execution of {build_id}")
        print(f"  video mode  {args.video_mode}")
        print(f"  corpus      {root}")
        print(f"  games       {len(corpus.scoped_game_ids):,}")
        if args.evidence:
            print(f"  evidence    {args.evidence}")
        return 0
    execution = identity.new_execution(
        BUILD_ROOT, build_id, representation=representation.name, sport=args.sport, scope=scope,
        namespace=args.namespace or "", video_mode=args.video_mode, corpus_root=recorded_root(root),
        corpus_fingerprint=fingerprint, evidence_execution=args.evidence or "")
    print(f"created {execution.directory(BUILD_ROOT)}")
    print(execution.reference)
    return 0


def _pinned_corpus(execution: Any) -> Any:
    """The corpus an execution was created for, read from its own record."""
    from evosearch.corpus import CorpusSpec

    return CorpusSpec(execution.sport, execution.video_mode, Path(execution.corpus_root),
                      scope=None if execution.scope == "all" else execution.scope)


def cleanup(args: argparse.Namespace) -> int:
    """Remove one build execution's indices, when nothing anywhere still names it.

    Without `--delete` this reports what would go and every reason it may not, and changes nothing.
    """
    from elasticsearch import Elasticsearch

    from evosearch import services
    from evosearch.loop import cleanup as cleanup_module
    from evosearch.representations.base import BUILD_ROOT

    es = Elasticsearch(args.es_url or services.es_url(), request_timeout=60)
    result = cleanup_module.plan(es, BUILD_ROOT, args.build, PROJECT)
    print(f"execution  {result.reference}")
    print(f"indices    {', '.join(result.indices) or 'none'}")
    for refusal in result.refusals:
        print(f"  REFUSED  {refusal}")
    if not result.allowed:
        return 1
    if not args.delete:
        print("Nothing changed. Pass --delete to remove these indices.")
        return 0
    state = cleanup_module.delete(es, BUILD_ROOT, result, PROJECT / "scratch")
    print(f"removed {len(result.indices)} index(es); their state is in {state}")
    return 0


def doctor(args: argparse.Namespace) -> int:
    """Check what a run needs, before it spends six hours finding out."""
    import json

    from evosearch.representations.base import BUILD_ROOT, read_entities

    problems: list[str] = []
    build_dir = BUILD_ROOT / args.build_id if args.build_id else None

    if build_dir:
        if not (build_dir / "build_manifest.json").is_file():
            problems.append(f"no build at {build_dir}")
        else:
            recorded = json.loads((build_dir / "build_manifest.json").read_text())
            # A build with no index resolves no names, so it writes no entity file to check.
            if not recorded.get("indices") and not (recorded.get("declared") or {}).get("indices"):
                print("  entities   none: the build declares no index")
            else:
                try:
                    names = read_entities(build_dir)
                    print(f"  entities   {len(names['teams'])} teams, "
                          f"{len(names['players'])} players")
                except Exception as failure:
                    problems.append(str(failure))

    problems += _tool_schema_problems()
    problems += _experiment_problems(args.experiment) if getattr(args, "experiment", None) else []

    for name, gpus in _gpu_claims().items():
        duplicated = {g for g in gpus if gpus.count(g) > 1}
        if duplicated:
            problems.append(f"{name}: GPU {sorted(duplicated)} is claimed twice")
        else:
            print(f"  gpus       {name}: {gpus}")

    for problem in problems:
        print(f"  PROBLEM    {problem}")
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


def _experiment_problems(experiment_id: str) -> list[str]:
    """Load the experiment the way a run would, and report what it could not resolve.

    Several of its keys are paths and every one fails loudly, so this turns "the run died in its first
    second" into "doctor said the answer key is missing". Cheap, and the only way the file's own
    correctness is checkable without spending a run.
    """
    from evosearch import experiment as experiments
    from evosearch.loop import sampling

    try:
        loaded = experiments.load(experiment_id)
    except Exception as failure:                              # noqa: BLE001
        return [f"experiment {experiment_id!r}: {failure}"]

    from evosearch.experiment import seeds_of

    print(f"  experiment {loaded['id']}: judge {loaded['_judge'].model}")
    for seed in seeds_of(loaded):
        named = f" ({seed.agent_class.rpartition(':')[2]})" if seed.agent_class else ""
        print(f"  seed       {seed.substrate}: {seed.representation}{named} on {seed.build_id}")
    for line in _split_lines(loaded):
        print(f"  {line}")
    sizes = sampling.Sizes.from_experiment(loaded)
    drawn = ", ".join(f"{n} from {split}" for split, n in sizes.per_split.items() if n)
    print(f"  train      {drawn or 'the whole split'}, every iteration")

    return (_solver_problems(loaded) + _seed_agent_problems(loaded) + _objective_problems(loaded)
            + _quality_problems(loaded) + _build_cost_problems(loaded)
            + _baseline_problems(loaded))


def _solver_problems(experiment: dict) -> list[str]:
    """Check the solver settings without contacting its endpoint."""
    from evosearch.harness.react import FAMILIES
    from evosearch.loop.evaluate import agent_settings

    try:
        settings = agent_settings(experiment.get("agent") or {})
        family = settings["model_family"]
        if family is None:
            return []
        if family not in FAMILIES:
            return [f"unknown agent.model_family {family!r}"]
        if family == "gpt5_responses":
            if not os.environ.get("OPENAI_API_KEY"):
                return ["OPENAI_API_KEY is required for a hosted GPT solver"]
            FAMILIES[family](model=settings["model"], client=object(), tools=[],
                             generate=settings["generate"], max_turns=settings["max_turns"])
            print(f"  solver     {settings['model']} at {settings['api_base']}")
    except (TypeError, ValueError) as failure:
        return [str(failure)]
    return []


def _seed_agent_problems(loaded: dict) -> list[str]:
    """Check the named agent belongs to its declared arm and matches its resolved builds."""
    named = (loaded.get("agent") or {}).get("class")
    if not named:
        return []

    from evosearch.eval.runner import resolve_agent_class
    from evosearch.harness.agent import VideoResearchAgent

    try:
        agent_class = resolve_agent_class(named)
    except Exception as failure:                              # noqa: BLE001
        return [f"agent.class {named!r} does not load: {type(failure).__name__}: {failure}. "
                f"Use a candidate file path, optionally followed by :ClassName, "
                f"or `module.path:ClassName`."]

    if not (isinstance(agent_class, type) and issubclass(agent_class, VideoResearchAgent)):
        return [f"agent.class {named!r} is not a VideoResearchAgent subclass, so the loop cannot "
                f"run it"]

    import json

    from evosearch import representations

    declared = str(loaded.get("representation") or "")
    actual = getattr(agent_class, "representation", None)
    searches = getattr(actual, "name", None)
    print(f"  seed agent {agent_class.__name__} over {searches} (arm {declared})")
    try:
        arm = representations.load(declared, loaded.get("video_mode"))
    except KeyError as failure:
        return [str(failure)]
    if not (isinstance(actual, type) and issubclass(actual, arm)):
        return [f"agent.class {named!r} searches {searches!r}, which is not a subclass of "
                f"the declared representation {declared!r}."]

    problems = []
    for build in loaded.get("_build", []):
        path = Path(build) / "build_manifest.json"
        try:
            recorded = json.loads(path.read_text())
            if not isinstance(recorded, dict):
                raise ValueError("expected a build manifest object")
        except (OSError, ValueError) as failure:
            problems.append(f"cannot read {path}: {failure}")
            continue
        if recorded.get("representation") != searches:
            problems.append(
                f"agent.class {named!r} searches {searches!r}, but {path} records "
                f"representation {recorded.get('representation')!r}.")
    return problems


def _split_lines(loaded: dict) -> list[str]:
    """One line per declared split, for whichever command is about to print it.

    Each named with its size rather than summed into one number: what goes wrong is two splits
    pointing at the same set, and a total cannot show that.
    """
    from evosearch import experiment as experiments

    return [f"{name:<11} {split.name}  ({len(split)} questions)"
            for name in experiments.declared(loaded)
            if (split := loaded.get(f"_{name}")) is not None]


def _objective_problems(loaded: dict) -> list[str]:
    """An objective the evaluation does not produce, which is worse than it sounds.

    `frontier.dominates` skips an axis either side lacks, so a name nothing produces drops out of
    every comparison: the run optimises the other axes while claiming to optimise this one, and no
    error is raised at any point. Declaring the objective and forgetting the metric is one file edit
    away, which is why this refuses rather than warns.
    """
    from evosearch.loop.evaluate import METRIC_NAMES

    declared = [str(o.get("name")) for o in (loaded.get("objectives") or [])]
    if not declared:
        return ["no objectives declared, so nothing decides which candidates are kept"]

    print(f"  objectives {', '.join(declared)}")
    missing = [name for name in declared if name not in METRIC_NAMES]
    if not missing:
        return []
    return [f"objective(s) {missing} are declared but never measured — a candidate's row carries "
            f"{list(METRIC_NAMES)}. Add the name to evosearch/loop/evaluate.py::METRIC_NAMES "
            f"(it must be a key of the evaluation summary), or drop it from the experiment file. "
            f"Left as is, the frontier would ignore it and select on the other objectives alone."]


def _quality_problems(loaded: dict) -> list[str]:
    """A run that selects on quality has to measure every validation split.

    Quality is the mean of them, so an experiment declaring only one would put a number on the
    frontier that is not the number every other candidate there carries — and nothing later could
    tell the two apart, because they are written under the same name.

    Refused here rather than at the first evaluation, because it is a fact about the experiment file
    and is answerable before a run has spent anything.
    """
    from evosearch import experiment as experiments

    declared = [str(o.get("name")) for o in (loaded.get("objectives") or [])]
    if "quality" not in declared:
        return []

    validation = experiments.splits_for(loaded, experiments.VALIDATION)
    missing = [split for split in validation if loaded.get(f"_{split}") is None]
    if not missing:
        return []
    return [f"objective `quality` is the mean of {' and '.join(validation)}, and this experiment "
            f"declares {', '.join(f'no splits.{s}' for s in missing)}. Declare every validation "
            f"split, or select on something that does not need them all."]


def _build_cost_problems(loaded: dict) -> list[str]:
    """A run that selects on build cost needs the build it starts from to have recorded one.

    Every candidate that does not rebuild carries the cost of the substrate it attached to, and for
    most of them that is this build. Unmeasured, the axis drops out of every comparison they take
    part in — the same silent failure as declaring an objective nothing produces, arriving by a
    different route.
    """
    from evosearch.experiment import seeds_of
    from evosearch.ingest import manifest as manifest_module
    from evosearch.representations.base import BUILD_ROOT

    declared = [str(o.get("name")) for o in (loaded.get("objectives") or [])]
    if "build_wall_s" not in declared:
        return []

    # Every substrate the run starts from, because a lineage whose own build was never measured is
    # incomparable on that axis however well the others were.
    return [f"objective `build_wall_s` is declared and {seed.build_id} has no recorded build time, "
            f"so every candidate of substrate {seed.substrate!r} that does not rebuild would be "
            f"incomparable on that axis. Build it with scripts/build.sh, which records what it took."
            for seed in seeds_of(loaded)
            if manifest_module.build_wall_s(BUILD_ROOT / str(seed.build_id)) is None]


def _baseline_problems(loaded: dict) -> list[str]:
    """Whether the baseline this experiment names can still be reused.

    Asked through the same function the run itself uses, so the two cannot disagree — a check that
    answers differently depending on which command asked is worse than no check. It reports rather
    than warns for the same reason the run refuses: a stale baseline produces a number that looks
    exactly like a current one, and every candidate is read against it.
    """
    from evosearch.loop import baseline

    named = loaded.get("baseline_from")
    if not named:
        return []

    # What a run created now would record, which is what the baseline has to match.
    from evosearch.loop.run import manifest_for

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT,
                          capture_output=True, text=True).stdout.strip()
    problems = baseline.problems_with(loaded, manifest_for("doctor", loaded, head),
                                      runs=PROJECT / "runs")
    if not problems:
        print(f"  baseline   iteration 0 reused from {named}")
    return problems


def _tool_schema_problems() -> list[str]:
    """Every tool's schema has to survive the trip to the server as JSON.

    The schemas go to the server as `tools=[...]`, so a malformed one makes it reject the whole
    request — at turn one of a six-hour run, for every question. A candidate is free to add tools,
    so this is exactly the mistake to catch before anything is spent.

    Every tool in the catalogue is checked rather than one representation's toolset, because a schema
    is built from class attributes and needs no index, no cluster and no build to validate. Each is
    built once per video mode, since a tool's description can differ between them.
    """
    import json

    from evosearch.corpus import VIDEO_MODES
    from evosearch.harness.parsing import tool_to_openai_schema
    from evosearch.tools.base import Backend
    from evosearch.tools.registry import CATALOGUE

    problems: list[str] = []
    checked: list[str] = []
    for name in CATALOGUE:
        try:
            # A schema needs a season to name; which one does not change whether the API takes it.
            schemas = [tool_to_openai_schema(CATALOGUE[name](Backend(sport="basketball",
                                                                   video_mode=mode,
                                                                   seasons=("18-19",))))
                       for mode in VIDEO_MODES]
            for schema in schemas:
                json.loads(json.dumps(schema))
        except Exception as failure:                          # noqa: BLE001
            problems.append(f"{name!r} has a schema the API will reject: {failure}")
            continue
        for mode, schema in zip(VIDEO_MODES, schemas):
            function = schema.get("function", {})
            if not function.get("name"):
                problems.append(f"{name!r} has no name in {mode} mode, so it cannot be called")
            if not function.get("description"):
                # The description is the whole of what the model knows about a tool, so an
                # undescribed one is a silent accuracy cost rather than a cosmetic problem.
                problems.append(f"{name!r} has no description in {mode} mode")
            for parameter, spec in function.get("parameters", {}).get("properties", {}).items():
                if not spec.get("description"):
                    problems.append(f"{name}.{parameter} has no description in {mode} mode; the "
                                    f"schema is the only thing telling the model how to fill it")
        checked.append(name)

    if checked:
        print(f"  tools      {len(checked)} schemas valid: {', '.join(sorted(checked))}")
    return problems


def _gpu_claims() -> dict[str, list[int]]:
    """Every GPU each mode of the shared node claims, so a double booking within a mode is visible."""
    from evosearch import node

    block = node.config()
    # The eval mode's claims include the workers' embedder, which is no service but takes devices.
    eval_gpus = [g for entry in block[node.EVAL].values()
                 if isinstance(entry, dict) and entry.get("enabled", True)
                 for g in entry.get("gpus", []) if isinstance(g, int)]
    model_gpus = [g for service in node.services(node.MODEL) for g in service.gpus]
    return {node.EVAL: eval_gpus, node.MODEL: model_gpus}



# ── run ───────────────────────────────────────────────────────────────────────

def run_experiment(args: argparse.Namespace) -> int:
    """Start a run, or continue one.

    Nothing here decides anything. The experiment file says what to do, `loop.run` does it, and this
    resolves the run directory and prints where it went. A command that made choices would be a second
    place the design lived.
    """
    from evosearch import experiment as experiments
    from evosearch.experiment import seeds_of
    from evosearch.loop import run as loop

    runs = PROJECT / "runs"

    if args.resume:
        if args.prepare_only:
            raise SystemExit("--prepare-only cannot be combined with --resume")
        run_dir = runs / args.resume
        if not (run_dir / loop.MANIFEST).is_file():
            raise SystemExit(f"no run to resume at {run_dir}")
        import json

        manifest = json.loads((run_dir / loop.MANIFEST).read_text())
        loaded = experiments.load(manifest.get("experiment") or args.experiment)
        print(f"resuming {run_dir.name}  (commit {manifest.get('git_commit', '?')[:12]})")
        print(f"  iterations  {args.iterations or manifest.get('loop', {}).get('iterations', 0)}")
        return loop.resume(run_dir, loaded, iterations=args.iterations)

    if not args.experiment:
        raise SystemExit("--experiment is required unless --resume names a run")

    loaded = experiments.load(args.experiment)
    run_id = args.run_id or f"{loaded['id']}_{time.strftime('%Y%m%d_%H%M')}"
    run_dir = runs / run_id
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists. Pass --run-id, or --resume {run_id}.")

    iterations = args.iterations
    if iterations is None:
        iterations = loaded.get("loop", {}).get("iterations", 0)

    print(f"{loaded['id']}  ->  runs/{run_id}")
    for line in _split_lines(loaded):
        print(f"  {line}")
    for seed in seeds_of(loaded):
        print(f"  seed        {seed.substrate}: {seed.representation} on {seed.build_id}")
    print(f"  judge       {loaded['_judge'].model}")
    print(f"  iterations  {iterations}" + ("   (a baseline)" if iterations == 0 else ""))
    print(f"  objectives  " + ", ".join(
        f"{o['name']} {'↑' if o.get('direction', 'max') == 'max' else '↓'}"
        for o in loaded["objectives"]))
    print()

    if args.prepare_only:
        loop.prepare(loaded, run_dir, iterations=iterations)
        return 0
    return loop.run(loaded, run_dir, iterations=iterations)


def run_group_command(args: argparse.Namespace) -> int:
    """Start a run group, continue one, or say where it is. See `evosearch/run_group.py`."""
    from evosearch import run_group

    if args.status:
        print(run_group.status(args.group))
        return 0
    config = run_group.load_config(args.group)
    print(f"group {config.id}: {len(config.runs)} run(s), at most "
          f"{config.max_concurrent_evaluations} evaluating at once")
    run_group.run_group(args.group)
    print(run_group.status(args.group))
    return 0


# ── results ───────────────────────────────────────────────────────────────────

def results(args: argparse.Namespace) -> int:
    """What a run did, read from the ledger and nothing else.

    **The word "winner" appears nowhere, on purpose.** The frontier here is a ranking on the
    validation sets. A run's test number is measured separately, afterwards, once — so a line saying
    "on test: not measured" is printed even when empty, because leaving it out lets the val frontier
    read as the answer.
    """
    import json

    from evosearch.loop import run as loop

    run_dir = PROJECT / "runs" / args.run
    if not (run_dir / loop.MANIFEST).is_file():
        available = sorted(p.name for p in (PROJECT / "runs").glob("*")
                           if (p / loop.MANIFEST).is_file())
        raise SystemExit(f"no run at {run_dir}." +
                         (f" Known: {', '.join(available)}" if available else ""))

    from evosearch.loop import frontier as front

    manifest = json.loads((run_dir / loop.MANIFEST).read_text())
    rows = loop.read_ledger(run_dir)
    objectives = manifest.get("objectives", [])
    # Recomputed, never read off a row. A stored flag is stale the moment a later candidate dominates.
    on_frontier = set(front.pareto(rows, objectives))
    names = [o["name"] for o in objectives]
    evaluated = [r for r in rows if r.get("status") == "evaluated"]

    print(f"{manifest.get('experiment', '?')}   run {run_dir.name}   "
          f"commit {str(manifest.get('git_commit', ''))[:7]}   "
          f"{len(rows)} iteration(s), {len(evaluated)} evaluated")
    print()
    header = f"{'iter':>4}  {'status':<10}" + "".join(f"{n:>11}" for n in names) \
        + f"{'attempts':>10}{'wall':>8}"
    print(header)

    for row in rows:
        cells = "".join(
            f"{_number((row.get('metrics') or {}).get(n)):>11}" for n in names)
        wall = row.get("wall_s")
        marks = []
        if row.get("candidate") in on_frontier:
            marks.append("frontier")
        if row.get("rebuild"):
            marks.append("rebuilt")
        if row.get("shards_missing"):
            marks.append(f"shard {', '.join(str(s) for s in row['shards_missing'])} empty")
        print(f"{row.get('iter', '?'):>4}  {row.get('status', '?'):<10}{cells}"
              f"{row.get('attempts', '—'):>10}{_hours(wall):>8}"
              + ("   " + "   ".join(marks) if marks else ""))
        for line in _wrapped(row):
            print(f"      {line}")
        print()

    _footer(rows, evaluated, objectives)
    return 0


def _number(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—" if value is None else str(value)


def _hours(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)):
        return "—"
    return f"{seconds / 3600:.1f}h" if seconds >= 360 else f"{seconds:.0f}s"


def _wrapped(row: dict) -> list[str]:
    """The theme, or the gate's own sentence for a rejected row.

    Printed in full and wrapped rather than truncated into a column. A run where three iterations
    deepen one idea reads completely differently from one where each tries something unrelated, and
    that difference is invisible at thirty characters.
    """
    import textwrap

    if row.get("status") == "rejected":
        reason = row.get("gate_reason") or "no reason was recorded"
        return textwrap.wrap(str(reason), width=88) or [""]
    theme = row.get("theme") or "no theme was recorded"
    return textwrap.wrap(str(theme), width=88)


def _footer(rows: list[dict], evaluated: list[dict], objectives: list[dict]) -> None:
    import json

    from evosearch.loop import frontier as front

    movement = front.axis_movement(rows, objectives)
    for name, stats in movement.items():
        low, high = stats.get("min"), stats.get("max")
        span = f"{_number(low)} – {_number(high)}" if low is not None else "—"
        print(f"{name:<14}n={stats['n']}   distinct={stats['distinct']}   {span}   "
              f"moved: {'yes' if stats['moved'] else 'NO'}")
    if movement:
        print()

    on_val = front.pareto(rows, objectives)
    print(f"{'frontier on val':<18}{', '.join(on_val) if on_val else '—'}")
    # Printed even though it is always empty here. The test number is measured separately and once;
    # omitting the line lets the val frontier read as the answer.
    print(f"{'on test':<18}not measured")

    rejected = [r for r in rows if r.get("status") != "evaluated"]
    if rejected:
        print(f"\n{len(rejected)} of {len(rows)} iterations produced no result.")
    partial = [r for r in evaluated if r.get("shards_missing")]
    for row in partial:
        print(f"iteration {row['iter']} was incomplete: shard "
              f"{', '.join(str(s) for s in row['shards_missing'])} wrote nothing.")


def summary(args: argparse.Namespace) -> int:
    """Read a finished run back: what it learned, what it cost, and what it never got to run.

    `evo results` prints the ledger and stays small. This reads everything else a run wrote —
    the gate records, the skill snapshots — and says nothing the run did not.
    """
    import json

    from evosearch.loop import run as loop
    from evosearch.loop import summary as run_summary

    run_dir = PROJECT / "runs" / args.run
    if not (run_dir / loop.MANIFEST).is_file():
        available = sorted(p.name for p in (PROJECT / "runs").glob("*")
                           if (p / loop.MANIFEST).is_file())
        raise SystemExit(f"no run at {run_dir}." +
                         (f" Known: {', '.join(available)}" if available else ""))

    record = run_summary.summarise(run_dir)
    print(json.dumps(record, indent=1) if args.json else run_summary.render(record))
    return 0


def test_held_out(args: argparse.Namespace) -> int:
    """Score named candidates on the held-out sets, or print the frontier and score nothing.

    `evo select` is what chooses the compiled version; this scores the candidates it is given.
    """
    from evosearch import experiment as experiments
    from evosearch.loop import held_out
    from evosearch.loop import run as loop

    run_dir = PROJECT / "runs" / args.run
    if not (run_dir / loop.MANIFEST).is_file():
        raise SystemExit(f"no run at {run_dir}")

    import json

    manifest = json.loads((run_dir / loop.MANIFEST).read_text())
    loaded = experiments.load(manifest["experiment"])

    if not args.candidate:
        print(f"{args.run}: on the frontier —")
        for candidate in held_out.frontier_of(run_dir, manifest.get("objectives", [])):
            print(f"  {candidate}")
        print("\nName one or more with --candidate to score it on the held-out sets, or run "
              "`evo select` to choose the compiled version.")
        return 0

    question_set = (experiments.resolve_split(PROJECT, args.name, args.question_set,
                                             Path("--set"))
                    if args.question_set is not None else None)
    for candidate in args.candidate:
        problems = held_out.problems_with(run_dir, loaded, candidate, question_set=question_set)
        if problems:
            for problem in problems:
                print(f"  PROBLEM    {problem}")
            return 1

    for candidate in args.candidate:
        print(f"  {candidate} ->  {run_dir / args.name / candidate}")
        row = held_out.score(run_dir, loaded, candidate, name=args.name, question_set=question_set)
        print(f"  {candidate}  " + "  ".join(
            f"{name} {value}" for name, value in sorted(row["metrics"].items())
            if name.endswith("accuracy")))
    return 0


def select(args: argparse.Namespace) -> int:
    """Choose a finished run's compiled version and score it. See `held_out.select`."""
    import json

    from evosearch import experiment as experiments
    from evosearch.loop import held_out
    from evosearch.loop import run as loop

    run_dir = PROJECT / "runs" / args.run
    if not (run_dir / loop.MANIFEST).is_file():
        raise SystemExit(f"no run at {run_dir}")
    manifest = json.loads((run_dir / loop.MANIFEST).read_text())
    chosen, metrics = held_out.select(run_dir, experiments.load(manifest["experiment"]))
    for candidate, measured in metrics.items():
        print(f"  {candidate}  validation accuracy {measured['accuracy']}  "
              f"tokens/question {measured['tokens_mean']}  turns/question {measured['turns_mean']}")
    print(f"compiled version: {chosen}, scored on the test set under {run_dir / 'test' / chosen}")
    return 0


def deploy_command(args: argparse.Namespace) -> int:
    """Port a system, or evaluate a finalized deployment. See `evosearch/loop/deploy.py`."""
    import json

    from evosearch import run_group
    from evosearch.loop import deploy

    if args.deploy_command == "run":
        spec = deploy.load_spec(args.spec)
        run_dir = PROJECT / deploy.DEPLOY_RUNS / spec["deploy_id"]
        driver = deploy.prepare(spec, run_dir)
        print(f"{spec['deploy_id']}  ->  {run_dir}")
        run_group.run_alone(driver)
        record = json.loads((run_dir / deploy.RECORD).read_text())
        print(f"  {record['status']}" + (
            f": {record['reason']}" if record["status"] != "finalized" else
            f", {'built' if record['build']['rebuilt'] else 'on the baseline'} "
            f"{record['build']['execution']}"))
        return 0 if record["status"] == "finalized" else 1

    # Every held-out set the deployment was started with, each under evaluations/<set>/.
    run_dir = PROJECT / deploy.DEPLOY_RUNS / args.deployment
    for set_name in json.loads((run_dir / deploy.MANIFEST).read_text())["held_out_sets"]:
        result = deploy.evaluate_deployment(run_dir, set_name, set_name)
        print(f"  {args.deployment} / {set_name}  " + "  ".join(
            f"{name} {value}" for name, value in sorted(result.metrics.items())
            if name.endswith("accuracy")))
    return 0


def main(argv: list[str] | None = None) -> int:
    # The endpoints go into the environment before anything else runs. `tools/` is inside the
    # proposer's read surface and does not import `services`, so it reads them from there instead.
    from evosearch import services
    from evosearch.corpus import VIDEO_MODES

    services.export()

    parser = argparse.ArgumentParser(prog="evo", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="make an index from the corpus")
    p.add_argument("representation", nargs="?", choices=_representation_names(),
                   help="a registered representation. Omit when using --candidate")
    p.add_argument("--candidate", default=None,
                   help="a candidate file whose representation to build. Its class is not in\n"
                        "the registry and cannot be — this is how a rebuild reaches it")
    p.add_argument("--scope", default=None, help="a manifest name, e.g. smoke20")
    p.add_argument("--namespace", default="",
                   help="who the build belongs to. Part of every index name it declares, so a run\n"
                        "and a candidate cannot take a name another build is using")
    p.add_argument("--sport", default=None,
                   help="with --new-execution, the sport whose corpus configs/corpora.yaml names,\n"
                        "e.g. basketball or soccer")
    p.add_argument("--build-id", default=None,
                   help="with --new-execution, the build this is an execution of. Defaults to\n"
                        "<representation>__<scope>")
    p.add_argument("--new-execution", action="store_true",
                   help="create a build execution, print its reference <build_id>/<build_exec_id>\n"
                        "as the last line, and stop. Every other step takes that reference")
    p.add_argument("--execution", default=None, metavar="REF",
                   help="the build execution this step belongs to, <build_id>/<build_exec_id>")
    p.add_argument("--video-mode", default=None, choices=VIDEO_MODES,
                   help="with --new-execution, what a clip's text is: its recorded event captions\n"
                        "(oracle) or its generated caption (default)")
    p.add_argument("--game-set", default=None,
                   help="with --new-execution, the seasons the corpus holds, as configs/corpora.yaml\n"
                        "names them, e.g. 18-19_to_22-23")
    p.add_argument("--evidence", default=None, metavar="REF",
                   help="with --new-execution, for a representation that reads another's finished\n"
                        "build instead of indexing its own evidence: that build execution,\n"
                        "<build_id>/<build_exec_id>")
    p.add_argument("--shard", default=None, help="i/n — index slice i of the derived records")
    p.add_argument("--derive", action="store_true",
                   help="run sources and derive over the whole corpus and write the records to "
                        "disk. Once, before any shard")
    p.add_argument("--shards", type=int, default=1,
                   help="with --derive, how many slices to write. Must match the n the shards use")
    p.add_argument("--prepare", action="store_true",
                   help="create the execution's indices and stop. Run once before a sharded build.\n"
                        "An index this execution already owns is reused; one owned by anything\n"
                        "else raises")
    p.add_argument("--merge", action="store_true",
                   help="add the shard manifests up into build_manifest.json and verify the sum. "
                        "Run once after every shard has finished")
    p.add_argument("--es-url", default=None, help="defaults to VCC_ES_URL in services.env")
    p.add_argument("--llm-api-base", default=None,
                   help="the model a derive() declaring build_calls_model calls. Defaults to "
                        "the held node's build-model servers")
    p.add_argument("--llm-model", default=None,
                   help="the served model name at --llm-api-base. Defaults to whatever that "
                        "endpoint reports serving")
    p.add_argument("--reset-stages", action="store_true",
                   help="forget the stages recorded for this build, before it starts again")
    p.add_argument("--record-stage", nargs=2, metavar=("STAGE", "SECONDS"), default=None,
                   help="record how long one stage of this build took, and stop.\n"
                        "scripts/build.sh calls this after each stage it runs")
    p.add_argument("--stamp-wall-s", action="store_true",
                   help="write the sum of the recorded stages onto the manifest, and stop.\n"
                        "scripts/build.sh calls this when the build is complete")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(handler=build)

    p = sub.add_parser("cleanup", help="remove one build execution's indices, if nothing uses it")
    p.add_argument("--build", required=True, metavar="REF",
                   help="the build execution, <build_id>/<build_exec_id>")
    p.add_argument("--delete", action="store_true",
                   help="remove them. Without it, report what would be removed and change nothing")
    p.add_argument("--es-url", default=None, help="defaults to services.env")
    p.set_defaults(handler=cleanup)

    p = sub.add_parser("doctor", help="check what a run needs before it starts")
    p.add_argument("--build-id", default=None)
    p.add_argument("--experiment", default=None, help="also check this experiment loads")
    p.set_defaults(handler=doctor)

    p = sub.add_parser("run", help="start a run, or continue one")
    p.add_argument("--experiment", default=None, help="an id under experiments/")
    p.add_argument("--iterations", type=int, default=None,
                   help="overrides the experiment file. 0 makes a baseline")
    p.add_argument("--run-id", default=None, help="defaults to <experiment>_<date>_<time>")
    p.add_argument("--resume", default=None, metavar="RUN_ID",
                   help="continue a run that stopped, on its own recorded commit")
    p.add_argument("--prepare-only", action="store_true",
                   help="prepare a run without evaluating its starting systems")
    p.set_defaults(handler=run_experiment)

    p = sub.add_parser("run-group", help="several runs on the shared node, under one coordinator")
    p.add_argument("group", help="a group under configs/run_groups/")
    p.add_argument("--status", action="store_true",
                   help="membership, the node's mode, each run's step and the last timings")
    p.set_defaults(handler=run_group_command)

    p = sub.add_parser("results", help="what a run did, from its ledger")
    p.add_argument("run", help="a run id under runs/")
    p.set_defaults(handler=results)

    p = sub.add_parser("summary", help="everything a finished run left behind, read back")
    p.add_argument("run", help="a run id under runs/")
    p.add_argument("--json", action="store_true", help="the record itself, rather than the page")
    p.set_defaults(handler=summary)

    p = sub.add_parser("test", help="score selected candidates against the held-out sets")
    p.add_argument("--run", required=True, metavar="RUN_ID", help="a run id under runs/")
    p.add_argument("--candidate", action="append", default=[], metavar="ITER_NNN",
                   help="which candidate to score. Repeatable. With none, the frontier is "
                        "printed and nothing is scored")
    p.add_argument("--name", required=True,
                   help="the evaluation's directory, combined set and ledger name")
    p.add_argument("--set", dest="question_set", metavar="SET",
                   help="score this benchmark set instead of the experiment's held-out sets; "
                        "does not change the experiment or run manifest")
    p.set_defaults(handler=test_held_out)

    p = sub.add_parser("select", help="choose a finished run's compiled version on the validation "
                                      "set, and score it on the test set")
    p.add_argument("--run", required=True, metavar="RUN_ID", help="a run id under runs/")
    p.set_defaults(handler=select)

    p = sub.add_parser("deploy", help="System Porting: port what a run evolved onto a baseline build")
    deploy_sub = p.add_subparsers(dest="deploy_command", required=True)
    d = deploy_sub.add_parser("run", help="port what the run a deploy.yaml names evolved, and "
                                          "finalize it")
    d.add_argument("--spec", required=True, type=Path, help="experiments/<name>/deploy.yaml")
    d = deploy_sub.add_parser("evaluate", help="evaluate a finalized deployment on the held-out sets "
                                               "its deploy.yaml names")
    d.add_argument("--deployment", required=True, metavar="DEPLOY_ID",
                   help="the deployment's name, the folder its deploy.yaml is in")
    p.set_defaults(handler=deploy_command)

    args = parser.parse_args(argv)
    # `handler`, not `run`: one subcommand has a positional called `run`, and argparse would overwrite
    # the function with its value.
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())

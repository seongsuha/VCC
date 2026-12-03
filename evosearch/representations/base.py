"""The Representation contract — how a corpus becomes something an agent can search.

A representation answers two questions, and they are answered at different times:

    BUILD, offline, once, on a GPU        what goes into the index, and how it got there
    ATTACH, per worker, in seconds        how to reach it, and what tools the agent gets

Those two must never blur. `attach()` may not ingest: eight workers each starting a three-hour
rebuild is the shape of a very expensive accident, and a single method that does both makes it a
one-character mistake away.

Everything generic lives here rather than in the first concrete subclass. That is deliberate: if
the working code lived in `FlatES`, then inventing a representation from scratch would mean
implementing seven methods from nothing, everyone would subclass `FlatES` instead, and they would
inherit its Elasticsearch assumptions whether they wanted them or not. The aim is that a
representation reading one file type and exposing one tool fits in under 80 lines.

Six methods are genuinely abstract: `sources()`, `indices()`, `doc_types()`, `embed()`, `attach()`
and `toolset()`. `index_for()` also has to be written by a representation that declares more than
one index.

The seams, and what overriding each one means:

    sources          what enters at all                           rebuild
    derive           records -> records + derived records         rebuild   ← the structural seam
    embed_policy     which types get a vector                     rebuild
    indices          where it is stored                           rebuild
    attach           how a worker reaches it                      no
    toolset          what the agent can call                      no
    env_description  how the corpus is described in the prompt   no

`derive()` is the one that matters. A timeline, a rollup, a graph — each is an override of that
one method. A named place with one job, rather than a 200-line method buried in a build routine.

## Writing one

`derive()` receives every record `sources()` produced, in corpus order, and yields records. Yielding
what it receives keeps the corpus as it is; yielding extra records adds structure; yielding fewer
drops material. A derived record is an ordinary `Record` and needs four things to be reachable: a
`doc_id` nothing else uses, a `doc_type` that names its kind, the `text` that will be embedded and
searched, and whatever belongs in `meta`. Only declared fields survive the write, so a `meta` key
absent from the index's `fields` is dropped silently — which looks exactly like a record that was
never written.

Deriving across records means holding state. The stream arrives in order, so a record built from
many records accumulates until it has them all and yields at the end; nothing rewinds it.

`indices()` declares where records go and what each index stores, spreading any new field over the
corpus's own: `{**DOCUMENT_FIELDS, **MINE}`. `index_for()` then routes each record to one of them by
its `doc_type`, and `doc_types()` lists what exists — a type absent from it is unreachable however
well it was built.

## Reaching it

`toolset()` returns the tool objects the agent is given, and a tool is a class with a `name`, a
`description`, a `parameters` schema and a method that runs it. **The description and the schema are
the whole of what the agent knows** — content in the index that no tool's schema names cannot be
asked for. A tool reaches the index through `self.backend`, which carries the client, the index names
for this build, the corpus's entities and a query embedder.

`env_description()` is how the corpus is described in the agent's prompt. A structure the prompt does
not mention is one the agent has no reason to look for.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from evosearch.corpus import CorpusSpec, recorded_root
from evosearch.ingest import derived
from evosearch.ingest import embed_text
from evosearch.ingest import manifest as manifest_module
from evosearch.ingest.es import FieldType, IndexSpec
from evosearch.ingest.records import Record

__all__ = ["Representation", "StructureRepresentation", "EmbedPolicy", "EMBED_ALL", "BUILD_ROOT",
           "DOCUMENT_FIELDS", "VIDEO_FIELDS"]

BUILD_ROOT = Path(__file__).resolve().parent.parent.parent / "builds"

#: The build and execution ids `bind_probe` gives, which no real execution has: `new_execution` ids
#: are a timestamp and a random suffix.
PROBE_EXECUTION = ("probe", "probe")

#: What a record of this corpus carries besides its text and its vector, and how each is mapped.
#: These describe the source rather than any one way of organising it, so they live here and a
#: representation that adds fields spreads them over its own: `{**DOCUMENT_FIELDS, **MINE}`.
DOCUMENT_FIELDS = {
    "doc_type": FieldType.TEXT, "parent_doc_id": FieldType.TEXT, "chunk_index": FieldType.INT,
    "game_id": FieldType.TEXT, "season": FieldType.TEXT, "season_type": FieldType.TEXT,
    "date": FieldType.DATE, "teams": FieldType.TEXT, "players": FieldType.TEXT,
    "entity_id": FieldType.TEXT, "entity_name": FieldType.TEXT,
    "window": FieldType.TEXT,
}
#: A clip record is the window it covers and nothing about what happens in it: which game and when it
#: was played, which quarter, where it sits in the video file and on the game clock, and the game's two
#: teams. The same in both video modes, so a search filter means one thing whichever text the clip
#: carries.
VIDEO_FIELDS = {
    "clip_id": FieldType.TEXT, "game_id": FieldType.TEXT, "season": FieldType.TEXT,
    "date": FieldType.DATE, "period": FieldType.INT, "game_teams": FieldType.TEXT,
    "time_remaining_min": FieldType.FLOAT, "time_remaining_max": FieldType.FLOAT,
    "video_window_start": FieldType.FLOAT, "video_window_end": FieldType.FLOAT,
}

def directory_bytes(out: Path) -> int:
    """Everything this build put on disk. The other half of `bytes_stored`, next to Elasticsearch.

    For `raw_files` it is the whole of it — that representation has no index at all, and counting
    only Elasticsearch would report whatever its build writes, a laid-out tree included, as nothing.
    """
    try:
        return sum(p.stat().st_size for p in Path(out).rglob("*") if p.is_file())
    except OSError:
        return 0


def write_entities(out: Path, entities: dict[str, set[str]]) -> str:
    """The canonical team and player names, for the search tools to resolve against.

    One canonical location per build, referenced by id. The failure this shape exists to prevent is
    a file the runtime reads at startup not being where setup wrote it: the load silently no-ops and
    the run degrades for hours, producing plausible numbers the whole time.
    """
    import json

    path = out / "entities" / "entities.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: sorted(v) for k, v in entities.items()}, indent=1) + "\n")
    return str(path.relative_to(out))


def attach_execution(representation: "Representation", ref: str) -> tuple[Path, dict[str, Any]]:
    """Bind a finished build execution to `representation`. Returns its directory and manifest.

    `ref` is `<build_id>/<build_exec_id>`. Everything that identifies the execution — its build and
    execution ids, scope, namespace, video mode and corpus root — is read back from its own manifest
    rather than from the caller, so a build and an attach cannot disagree about any of it. Raises if
    the execution never finished or its manifest names a different one.
    """
    from evosearch.ingest import identity

    build_id, build_exec_id = identity.split_reference(ref)
    build = BUILD_ROOT / build_id / build_exec_id
    path = build / manifest_module.MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"no finished build execution at {build}. attach() will not create one — build it first.")
    manifest = json.loads(path.read_text())
    if (manifest["build_id"], manifest["build_exec_id"]) != (build_id, build_exec_id):
        raise ValueError(f"{path} records {manifest['build_id']}/{manifest['build_exec_id']}, "
                         f"not {ref}")
    representation.bind(build_id=build_id, build_exec_id=build_exec_id, sport=manifest["sport"],
                        scope=manifest["scope"], namespace=manifest["namespace"],
                        video_mode=manifest["video_mode"], corpus_root=manifest["corpus_root"])
    return build, manifest


def pinned_seasons(manifest: dict[str, Any]) -> tuple[str, ...]:
    """The seasons a finished build execution covers: those of the games in its scope, in the
    corpus it was created for, both read from its manifest."""
    from evosearch.corpus import CorpusSpec

    scope = None if manifest["scope"] == "all" else manifest["scope"]
    corpus = CorpusSpec(manifest["sport"], manifest["video_mode"], manifest["corpus_root"],
                        scope=scope)
    return tuple(sorted(corpus.scoped_seasons))


def recorded_indices(manifest: dict[str, Any], roles: Iterable[str]) -> dict[str, str]:
    """The index id the manifest records for each role. Raises for a role it records none for."""
    recorded = manifest.get("index_ids") or {}
    missing = [role for role in roles if role not in recorded]
    if missing:
        raise KeyError(f"the build execution records no index for {missing}; it records "
                       f"{sorted(recorded) or 'none'}")
    return {role: recorded[role] for role in roles}


def declared_indices(build: Path) -> list[str]:
    """The index names a finished build says it wrote, from its own manifest."""
    manifest = build / "build_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"no build at {build}. attach() will not create one — build it first.")
    declared = (json.loads(manifest.read_text()).get("declared") or {}).get("indices") or []
    return [spec["name"] if isinstance(spec, dict) else str(spec) for spec in declared]


def require_indices(client: Any, indices: dict[str, str], build: Path) -> None:
    """Raise unless every index an attach named exists on the cluster and holds something."""
    for role, name in indices.items():
        if not client.indices.exists(index=name):
            declared = declared_indices(build)
            raise FileNotFoundError(
                f"the {role} index {name!r} does not exist on this cluster. This build declares "
                f"{declared if declared else 'no index at all'}.")
        if client.count(index=name)["count"] == 0:
            raise ValueError(f"the {role} index {name!r} is empty")


def require_fields(client: Any, role: str, name: str, fields: dict[str, str]) -> None:
    """Raise unless the index `name` maps every field in `fields`. An index whose mapping lacks one
    has none, and a filter or a sort on it would then match nothing or fail mid-run."""
    mapped = client.indices.get_mapping(index=name)[name]["mappings"]["properties"]["metadata"]
    missing = sorted(set(fields) - set(mapped["properties"]))
    if missing:
        raise ValueError(f"the {role} index {name!r} has no {', '.join(missing)}, which the tools "
                         f"read; build a new execution")


def read_entities(build: Path) -> dict[str, set[str]]:
    """Load them back, refusing to pretend an empty set is fine."""
    import json

    path = build / "entities" / "entities.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing — this build cannot resolve team or player names. "
            f"Rebuild, or point at a complete build.")
    loaded = json.loads(path.read_text())
    entities = {k: set(v) for k, v in loaded.items()}
    if not entities.get("teams"):
        raise ValueError(f"{path} has no teams in it, so every name would resolve to nothing and "
                         f"no search would say why")
    return entities


@dataclass(frozen=True)
class EmbedPolicy:
    """Which record types get a dense vector, and which are left to keyword search only.

    Embedding everything is the default, and opting out is a real cost rather than a saving: a
    record with no vector is findable by keyword and invisible to meaning.
    """

    model: str = "BAAI/bge-m3"
    dim: int = 1024
    skip: frozenset[str] = frozenset()

    def embeds(self, doc_type: str) -> bool:
        return doc_type not in self.skip

    def skipping(self, *doc_types: str) -> "EmbedPolicy":
        return EmbedPolicy(self.model, self.dim, self.skip | frozenset(doc_types))


def _on_first_pull(make: Callable[[], Iterable[Record]]) -> Iterator[Record]:
    """Defer a stage until its records are asked for, so what it does is inside the meter above it.

    A stage written as a generator already behaves this way. One written as an ordinary function —
    which is what a stage that writes files rather than yielding records tends to be — would
    otherwise do all of its work while the chain was still being assembled, and be charged to no
    phase at all.
    """
    yield from make()


EMBED_ALL = EmbedPolicy()

#: How many records are gathered before `embed()` is asked for their vectors. Embedded and
#: unembedded types arrive interleaved, so the embedded ones are collected into groups the model can
#: work on while the rest pass around it. Large enough that the embedder is not called per record,
#: and small enough that what a build holds does not depend on the order the corpus happens to have.
EMBED_GROUP = 2048


#: What a build that called a model without declaring it fails with. The build gate hands it to the
#: proposer as the reason.
UNDECLARED_MODEL_CALL = ("derive called a model but this representation does not declare "
                         "build_calls_model")


class UndeclaredModelCall(RuntimeError):
    """A build reached for `self.llm` while its representation declares no model."""


class UndeclaredModel:
    """What `self.llm` is during a build whose representation does not declare `build_calls_model`.

    Every attribute raises `UndeclaredModelCall`, and the first use is remembered in `refused`, so
    the build fails even when the derive caught the exception itself.
    """

    def __init__(self) -> None:
        self.refused = False

    def __getattr__(self, name: str) -> Any:
        self.refused = True
        raise UndeclaredModelCall(UNDECLARED_MODEL_CALL)


class Representation:
    """One way of organising the corpus for search. Subclass and override the seams."""

    name: str = "unnamed"
    embed_policy: EmbedPolicy = EMBED_ALL

    #: Whether this representation's build or derive step invokes the build-time language model.
    #: True exactly when that model service is required. When it is False, `self.llm` is a client
    #: that refuses every call, and a call fails the build. Independent of whether the build also
    #: declares indices. The base class calls no model, so it declares False.
    build_calls_model: bool = False

    #: The video modes this representation can be built and attached in — see `corpus.VIDEO_MODES`.
    #: Binding to any other raises. Oracle unless a representation declares otherwise: one whose
    #: `sources()` reads Default windows lists `"default"` too.
    video_modes: tuple[str, ...] = ("oracle",)

    #: The representation whose finished build holds this one's evidence, for a representation that
    #: searches and reads another's documents and clips instead of indexing its own — see
    #: `ingest.evidence`. Empty for one that indexes its own evidence.
    evidence_representation: str = ""

    # ── build side ────────────────────────────────────────────────────────────

    def sources(self, corpus: CorpusSpec) -> Iterator[Record]:
        """Raw corpus files → records. Override to change what enters at all."""
        raise NotImplementedError(f"{type(self).__name__} must implement sources()")

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        """Records → records, plus any records derived from them. **The structural seam.**

        The default is identity: what came out of the corpus is what gets indexed. A timeline, a
        rollup, an entity dossier or a graph edge index is an override of this method, yielding
        the originals and then whatever it computed from them.
        """
        return iter(records)

    def indices(self) -> list[IndexSpec]:
        """The indices this representation writes, with their vector size and fields.

        This is a declaration, and the build checks it: an index named here that ends up empty,
        or one written to without being named, is a build failure rather than a surprise later.

        **Must answer with no build running.** Naming an index, checking a build and listing fields
        all ask, and `build_dir` is `None` in each. An implementation that declares fields it learnt
        while deriving reads them from `build_dir` when it is set and declares what it can without
        them when it is not; refusing belongs in `index_for()`, at the moment a row would be stored.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement indices()")

    def doc_types(self) -> list[str]:
        """The record types this representation will produce. Declared, then verified."""
        raise NotImplementedError(f"{type(self).__name__} must implement doc_types()")

    def index_for(self, record: Record) -> str:
        """Which declared index a record belongs in. One index means one answer."""
        specs = self.indices()
        if len(specs) == 1:
            return specs[0].name
        raise NotImplementedError(
            f"{type(self).__name__} writes {len(specs)} indices and must implement index_for()")

    def embed(self, records: Iterable[Record]) -> Iterator[Record]:
        """Give records their vectors. Override to use a different model, or more than one.

        Left abstract on purpose rather than defaulting to a text model: a representation that
        indexes video frames embeds them with something else entirely, and a default here would
        quietly do the wrong thing for it.

        **Only receives the types `embed_policy` embeds.** A representation that leaves a type to
        keyword search says so in the policy and does not filter here.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement embed()")

    def _embedding(self, records: Iterable[Record]) -> Iterator[Record]:
        """The stream with vectors on it, `embed()` having seen only what the policy embeds.

        A skipped type reaches its index with no vector, which is what leaves it findable by keyword
        and not by meaning. Order is not preserved — the embedded records are gathered into groups
        and the rest overtake them — and an index does not depend on the order it was written in.
        """
        group: list[Record] = []
        for record in records:
            if not self.embed_policy.embeds(record.doc_type):
                yield record
                continue
            group.append(record)
            if len(group) >= EMBED_GROUP:
                yield from self.embed(group)
                group = []
        if group:
            yield from self.embed(group)

    def verify_build(self, out: Path) -> list[str]:
        """What this representation can tell about its own finished build. Problems, or none.

        For what the generic verification cannot reach. That compares what was declared against what
        was written, which says nothing about a representation whose product is not records — a tree
        the agent's shell has to be able to work in is a claim only this class can check.

        Runs after the pipeline and before the manifest, so what it returns is recorded as the
        build's own problems rather than raised.
        """
        return []

    #: The model a build may call, set by `build()` before the pipeline starts: a metered client when
    #: the class declares `build_calls_model`, and one that refuses every call when it does not.
    #: `None` outside a build. Declared here so it is visible in the class a candidate subclasses.
    llm: Any = None

    #: Where this build is being written, set by `build()` before the pipeline starts. `None`
    #: wherever no build is running, which is most of the callers of `indices()`. Declared here so it
    #: is visible in the class a candidate subclasses.
    build_dir: Path | None = None

    #: What this build is being made from, set by `build()` before the pipeline starts. `sources()`
    #: is handed it, and a `derive()` that reads the corpus directly rather than deriving records
    #: from it — one whose product is files — has nowhere else to ask.
    corpus: Any = None

    @property
    def notes(self) -> dict[str, Any]:
        """Anything this representation wants said about its own build, copied into the manifest.

        For what only the representation can know: which of its record types came out short, what it
        fell back to, what it skipped. The counts in the manifest say what was produced and cannot
        say what was meant to be.
        """
        if not hasattr(self, "_notes"):
            self._notes: dict[str, Any] = {}
        return self._notes

    @property
    def artifacts(self) -> list[str]:
        """Files this representation produced that a reader may want, added to the manifest.

        The pipeline names what it wrote itself — the entity file, the samples. This is for what only
        the representation knows it made, such as a tree laid out for a shell to walk.
        """
        if not hasattr(self, "_artifacts"):
            self._artifacts: list[str] = []
        return self._artifacts

    #: The clips a build read and the ones it left out, set by `sources()` when it reads clips and
    #: written beside the manifest by the deriving pass. `None` for a build that reads no clips.
    coverage: Any = None

    def build(self, corpus: CorpusSpec, writer: Any, execution: Any,
              build_root: Path = BUILD_ROOT, samples: bool = True,
              shard: str | None = None, log: Any = None, expected: int | None = None,
              llm_api_base: str | None = None, llm_model: str | None = None,
              derive_only: bool = False, shards: int = 1) -> manifest_module.BuildManifest:
        """Run the seams in order and record what came out.

        `execution` is the `ingest.identity.Execution` this build is, and the build writes into its
        directory under `build_root`. The corpus must be the one the execution was created for — its
        mode, root, sport and scope, and in the deriving pass its fingerprint — and a mismatch raises
        before anything is read.

        `llm_api_base` and `llm_model` are required when the class declares `build_calls_model`, and
        refused when it does not: a build is given a model exactly when it declares one.

        **Two passes, and they never run at the same time.**

            derive    sources → derive → a file of records          once, one process
            index     a file of records → embed → index             once per shard

        The alternative — one lazy chain, run once per shard — puts the slice after `derive`, so
        every shard derives the whole corpus and discards the rest. That is repeated file reading
        for a representation that only parses, and the entire model bill multiplied by the shard
        count for one that summarises.

        Splitting the derive out instead is not available: a month-level summary needs every game in
        that month, and the dependency crosses any slice. So the derive runs whole, once, and what
        it produced is written down. Two further things follow, and each is worth the split by
        itself. A model server and an embedder can hold the same GPUs in turn rather than competing
        for them. And `derive()` may hold state across the whole corpus, because nothing downstream
        is waiting on it.

        Which pass this call runs:

            neither flag        both, in this process, one slice — the plain unsharded build
            derive_only=True    the first, writing `shards` slices
            shard="i/n"         the second, reading slice i

        Override the *parts*, not this — unless you are changing the shape of the pipeline itself,
        which is a legitimate thing to do and the reason this is a normal method. If you do override
        it, either keep the two passes or accept paying for `derive()` once per shard.

        Work done outside the stages is charged to no phase. Whatever a build does before calling
        this is absent from the grid the phases are read from, which is a reason to put it in a stage
        rather than around one — a stage that writes files and yields nothing is measured like any
        other.
        """
        from evosearch.ingest.log import BuildLog

        execution.require(representation=self.name, sport=corpus.sport,
                          scope=str(corpus.scope or "all"), video_mode=corpus.video_mode,
                          corpus_root=recorded_root(corpus.root))
        if self.evidence_representation:
            from evosearch.ingest import evidence

            evidence.require_evidence(execution, self.evidence_representation, build_root)
        elif execution.evidence_execution:
            raise ValueError(f"{execution.reference} names the evidence build "
                             f"{execution.evidence_execution}, and {self.name} indexes its own")
        out = execution.directory(build_root)
        log = log or BuildLog(out, shard=shard)
        self.bind_execution(execution)
        self.build_dir = Path(out)                          # before one asks what it derived
        self.corpus = corpus                                # and before one derives files from it
        self.coverage = None

        if derive_only and shard:
            raise ValueError(
                f"derive_only and shard={shard!r} ask for both passes at once. The deriving pass "
                f"runs whole and produces every slice; a shard reads one.")
        if shard is None and shards != 1 and not derive_only:
            raise ValueError(
                f"shards={shards} without derive_only asks this process to index {shards} slices, "
                f"which is what the shards themselves are for. Either run "
                f"`derive_only=True, shards={shards}` and then one call per slice, or leave shards "
                f"at 1.")

        if shard is None:
            first_pass = self._derive_pass(corpus, out=out, execution=execution, shards=shards,
                                           log=log, samples=samples, expected=expected,
                                           llm_api_base=llm_api_base, llm_model=llm_model)
            if derive_only:
                return first_pass
            # Still `shard=None`. An unsharded build writes `build_manifest.json` and is verified
            # against what it declared; a shard writes its own file and is not, because its counts
            # are a fraction of the build and a declared type it happened not to receive would look
            # like a type that never appeared. Reading slice 0 does not make this a shard.
            return self._index_pass(corpus, writer, out=out, execution=execution, shard=None,
                                    slice_index=0, log=log, expected=expected,
                                    first_pass=first_pass)

        return self._index_pass(corpus, writer, out=out, execution=execution, shard=shard,
                                slice_index=int(shard.partition("/")[0]),
                                log=log, expected=expected)

    def _manifest(self, corpus: CorpusSpec, execution: Any, **fields: Any
                  ) -> manifest_module.BuildManifest:
        """A manifest for this execution, carrying everything that identifies it."""
        return manifest_module.BuildManifest(
            build_id=execution.build_id, build_exec_id=execution.build_exec_id,
            representation=self.name, sport=corpus.sport, scope=execution.scope,
            namespace=execution.namespace, video_mode=execution.video_mode,
            corpus_root=execution.corpus_root, corpus_fingerprint=execution.corpus_fingerprint,
            evidence_execution=execution.evidence_execution,
            started=time.strftime("%Y-%m-%dT%H:%M:%S"), **fields)

    def _derive_pass(self, corpus: CorpusSpec, out: Path, execution: Any, shards: int, log: Any,
                     samples: bool, expected: int | None, llm_api_base: str | None,
                     llm_model: str | None) -> manifest_module.BuildManifest:
        """`sources → derive`, whole, once, onto disk.

        Everything that is a fact about the *whole* derived set rather than about one slice belongs
        here: the canonical entity names, and the samples. Collected in a shard they would each be a
        fraction of the truth written to one shared path, so the last process to finish would decide
        what the build claims — which for the entity file means an agent resolving names against an
        eighth of the corpus and no search reporting why.
        """
        from evosearch.ingest.answers import Answers
        from evosearch.ingest.answers import FILENAME as ANSWERS_FILE
        from evosearch.ingest.llm import MeteredClient
        from evosearch.ingest.meter import DERIVE_STAGE, FINISHING, Metrics

        if corpus.fingerprint() != execution.corpus_fingerprint:
            raise ValueError(f"the corpus at {corpus.root} has changed since {execution.reference} "
                             f"was created: its fingerprint no longer matches")
        started = time.time()
        report = self._manifest(corpus, execution, declared={"doc_types": self.doc_types()},
                                derive_model=llm_model or "")
        log.start(self.name, str(corpus.scope or "all"),
                  games=len(corpus.scoped_game_ids),
                  indices=f"deriving into {shards} slice(s)",
                  model=self.embed_policy.model)

        metrics = Metrics()
        # The answers this build has already paid for. A deriving pass that dies at hour ten
        # restarts and asks only for what it never got — the corpus is read again, which is a minute,
        # and the model is not.
        if self.build_calls_model and not (llm_api_base and llm_model):
            raise ValueError(
                f"{type(self).__name__} declares build_calls_model, and this build was given no "
                f"model endpoint and model name to call.")
        if not self.build_calls_model and (llm_api_base or llm_model):
            raise ValueError(
                f"{type(self).__name__} does not declare build_calls_model, and this build was "
                f"given a model to call.")

        answers = Answers(out / ANSWERS_FILE)
        self.llm = (MeteredClient(metrics, phase="derive",
                                  api_base=llm_api_base, model=llm_model,
                                  rejected_dir=out / "rejected", answers=answers)
                    if self.build_calls_model else UndeclaredModel())

        source = metrics.meter("sources", _on_first_pull(lambda: self.sources(corpus)))
        stream = metrics.meter("derive", _on_first_pull(lambda: self.derive(source)))

        entities: dict[str, set[str]] = {"teams": set(), "players": set()}
        kept: dict[str, list[Record]] = {}
        seen = 0
        past_the_embedder = 0
        longest = 0

        log.stage("reading and deriving", 1, 2)
        with derived.Slices(out, shards) as slices:
            for record in stream:
                slices.write(record)
                for kind in entities:
                    entities[kind].update(record.meta.get(kind) or [])
                report.records[record.doc_type] = report.records.get(record.doc_type, 0) + 1
                # Only what will be embedded, so a record type this representation deliberately left
                # to keyword search is not counted against a limit that does not apply to it.
                if self.embed_policy.embeds(record.doc_type):
                    longest = max(longest, len(record.text))
                    past_the_embedder += len(record.text) > embed_text.EMBEDDED_CHARS
                seen += 1
                log.progress(seen, expected)
                if samples:
                    bucket = kept.setdefault(record.doc_type, [])
                    if len(bucket) < manifest_module.SAMPLES_PER_TYPE:
                        bucket.append(record)

        # Checked again after the pass, because a derive that catches its own failures — a batch
        # that records a failed prompt as None — would otherwise swallow the refusal.
        if isinstance(self.llm, UndeclaredModel) and self.llm.refused:
            raise UndeclaredModelCall(UNDECLARED_MODEL_CALL)

        log.progress(seen, expected or seen, force=True)
        log.stage("finishing", 2, 2)
        with metrics.charging("derive", FINISHING, records=0):
            # Only when the corpus yielded any. A representation whose records carry no names has
            # nothing to resolve against, and a file holding two empty lists is a default value
            # rather than an artifact — `read_entities` refuses both its absence and its emptiness,
            # so an arm that needs one still says so at the moment it needs it.
            if any(entities.values()):
                report.artifacts.append(write_entities(out, entities))
            if samples and kept:
                flat = [r for bucket in kept.values() for r in bucket]
                report.artifacts += manifest_module.write_samples(flat, out / "samples")
        log.note(f"entities: {len(entities['teams'])} teams, {len(entities['players'])} players")
        if self.coverage is not None:
            report.artifacts.append(self.coverage.write(out))
            log.note(f"clips: {self.coverage.indexed:,} of {self.coverage.windows:,} indexed, "
                     f"{len(self.coverage.unavailable):,} with no caption")

        # Recorded rather than refused: a representation may mean to index something longer than the
        # model reads, and the record is still found by keyword either way. What it must not be is
        # silent — the model drops the rest of the text without raising, so a search that never
        # matches on the end of a record would otherwise look like a search that found nothing there.
        report.notes["longest_embedded_record"] = longest
        if past_the_embedder:
            report.notes["records_past_the_embedder"] = past_the_embedder
            log.note(f"{past_the_embedder:,} records are longer than the embedder reads, so only "
                     f"their first {embed_text.EMBEDDED_CHARS:,} characters decide what they match")

        report.index_time_s = round(time.time() - started, 1)
        report.finished = time.strftime("%Y-%m-%dT%H:%M:%S")
        report.notes["slices"] = shards
        report.notes["derived_records"] = seen
        report.notes["derived_per_slice"] = slices.counts
        report.notes.update(self.notes)
        # A reused answer is charged what it cost the first time, so resuming keeps the total the
        # price of the representation. An answer stored with no cost carries none, and a build that
        # reused one of those is reporting less than it spent and has to say so.
        if answers.reused:
            report.notes["answers_reused"] = answers.reused
            log.note(f"resumed: {answers.reused:,} answers reused, {len(answers):,} on file")
        if answers.reused_uncosted:
            report.notes["answers_reused_uncosted"] = answers.reused_uncosted
            report.cost = "resumed"

        metrics.note(games=len(corpus.scoped_game_ids),
                     unaccounted_s=round(max(report.index_time_s
                                             - metrics.resolve()["totals"]["wall_s"], 0.0), 2))
        metrics.write(out, stage=DERIVE_STAGE)
        (out / derived.MANIFEST_FILE).write_text(
            json.dumps(asdict(report), indent=1) + "\n")

        log.done(seen, verify="derived",
                 **{f"slice{i}": n for i, n in enumerate(slices.counts)})
        return report

    def _index_pass(self, corpus: CorpusSpec, writer: Any, out: Path, execution: Any,
                    shard: str | None, slice_index: int, log: Any,
                    expected: int | None,
                    first_pass: manifest_module.BuildManifest | None = None,
                    ) -> manifest_module.BuildManifest:
        """One slice of the derived records: read, embed, index, verify.

        `sources` here is the file rather than the corpus. That is what the phase means in this
        pass — where records come from — and it keeps the merged grid answering "how long did
        getting records into the pipeline take" across both passes.

        `first_pass` is the deriving pass's own manifest, and is passed only when the same process
        ran both. It carries two things this manifest would otherwise lose: the entity file and the
        samples, which are facts about the whole derived set rather than about one slice, and the
        time the deriving pass took. A sharded build gets both back through `--merge` instead, which
        reads them off disk.
        """
        from evosearch.ingest import es as es_module
        from evosearch.ingest import merge as merge_module
        from evosearch.ingest.meter import FINISHING, Metrics

        started = time.time()
        owned = self.owned_specs()
        specs = [spec for spec, _ in owned]
        report = self._manifest(
            corpus, execution,
            index_ids={owner["role"]: spec.name for spec, owner in owned},
            declared={"indices": [{"name": s.name, "dim": s.dim} for s in specs],
                      "doc_types": self.doc_types(),
                      "embedded": [t for t in self.doc_types() if self.embed_policy.embeds(t)]},
            embedding={"model": self.embed_policy.model, "dim": self.embed_policy.dim,
                       "skipped_types": sorted(self.embed_policy.skip)})

        log.start(self.name, str(corpus.scope or "all"),
                  games=len(corpus.scoped_game_ids),
                  indices=", ".join(f"{s.name} ({s.dim}d)" for s in self.indices()),
                  model=self.embed_policy.model)

        # One open index per declared index, each sending records onward in batches. Records are
        # not collected first: at a million of them, each carrying a 1,024-number vector, holding
        # the corpus in memory would cost tens of gigabytes, and it grows with anything derive()
        # adds.
        sinks = {spec.name: es_module.IndexWriter(spec, writer, owner,
                                                  unembedded=self.embed_policy.skip)
                 for spec, owner in owned}

        seen = 0

        # The meter wraps each phase of the chain in pipeline order. It measures from the inside
        # rather than around, because the phases are fused and interleaved — see meter.py. The
        # representation is not asked for any of this and cannot influence it: a self-reported cost,
        # on an axis a search optimises, is a self-reported score.
        metrics = Metrics()

        source = derived.path(out, slice_index)
        if not source.is_file():
            raise FileNotFoundError(
                f"{source} does not exist. The indexing pass reads what the deriving pass wrote, so "
                f"run that first:\n"
                f"    python -m evosearch.cli build {self.name} --execution {execution.reference} "
                f"--derive --shards {(shard or '').partition('/')[2] or 1}\n"
                f"(a candidate's build also takes --candidate <file>)")
        derived.check(out, shard)

        stream = metrics.meter("sources", derived.read(out, slice_index))
        stream = metrics.meter("embed", self._embedding(stream))

        log.stage("embedding and writing", 1, 2)
        for record in stream:
            # Everything the loop does per record is inside the charge. Work left outside it is
            # measured nowhere, however small, and `unaccounted_s` below is the check that keeps
            # anything from hiding there.
            with metrics.charging("index", record.doc_type):
                target = self.index_for(record)
                if target not in sinks:
                    raise ValueError(
                        f"{record.doc_id} routes to index {target!r}, which {self.name} did not "
                        f"declare in indices(). Declared: {sorted(sinks)}")
                sinks[target].add(record)

            report.records[record.doc_type] = report.records.get(record.doc_type, 0) + 1
            seen += 1
            log.progress(seen, expected)

        log.progress(seen, expected or seen, force=True)
        log.stage("finishing", 2, 2)
        # The final flush is index work and is the largest single write of the build, so it is
        # charged rather than left off the phase it belongs to.
        with metrics.charging("index", "close", records=0):
            report.indices = [sink.close() for sink in sinks.values()]
        for entry in report.indices:
            log.note(f"{entry['index']}: {entry['written']:,} written")

        this_pass_s = round(time.time() - started, 1)
        report.index_time_s = this_pass_s
        if first_pass is not None:
            report.artifacts += [a for a in first_pass.artifacts if a not in report.artifacts]
            report.records = dict(first_pass.records)
            report.index_time_s = round(report.index_time_s + first_pass.index_time_s, 1)
            report.notes["derive_time_s"] = first_pass.index_time_s
            report.started = first_pass.started
            # Only the deriving pass sees the whole set of records, so anything it noticed about them
            # reaches the manifest a reader opens through here.
            for note in manifest_module.DERIVE_NOTES:
                if note in first_pass.notes:
                    report.notes[note] = first_pass.notes[note]

        # Beside the manifest, never inside it. The manifest says what was built; this says what it
        # cost, and the two are stripped from a workspace by different rules.
        #
        # `unaccounted_s` is the backstop. The four phases should add up to the whole build, and
        # anything left over is work happening somewhere nothing measures — which is the only way
        # to find a hole in the accounting rather than guess at one. Against this pass's own elapsed
        # rather than the build's, because this grid holds this pass: the deriving pass accounts for
        # itself in its own, and is added to this one after the comparison.
        metrics.note(games=len(corpus.scoped_game_ids),
                     unaccounted_s=round(max(this_pass_s - metrics.resolve()["totals"]["wall_s"], 0.0), 2),
                     bytes_stored=es_module.stored_bytes(writer, [s.name for s in self.indices()])
                     + directory_bytes(out))
        # Deliberately not added to `report.artifacts`. That list travels inside the manifest, and
        # the manifest is copied into a workspace — naming the metrics file there would tell the
        # proposer that a record of what the build cost exists, which is what `visible_manifest`
        # keeps out.
        grid = metrics.write(out, shard=shard)
        if first_pass is not None:
            merge_module.fold_deriving_pass(out, grid)

        # After the pipeline, so a representation that learns something while embedding, indexing or
        # checking its own product reaches the manifest a reader opens rather than only the deriving
        # pass's own.
        problems = self.verify_build(out)
        report.notes.update(self.notes)
        report.artifacts += [a for a in self.artifacts if a not in report.artifacts]

        # A shard writes its own manifest. Shards sharing one path means the last to finish decides
        # what the build claims to be — see manifest.py's docstring.
        written = manifest_module.write(out, report, shard=shard, extra_problems=problems)
        for problem in written.problems:
            log.note(f"PROBLEM {problem}")
        log.done(seen, verify="ok" if written.ok else f"{len(written.problems)} problem(s)",
                 **{e["index"]: e["written"] for e in report.indices})
        return written

    # ── query side ────────────────────────────────────────────────────────────

    def attach(self, build_ref: str) -> None:
        """Connect to a finished build execution. Read-only, idempotent, seconds. **Never ingests.**

        `build_ref` is `<build_id>/<build_exec_id>`; `attach_execution` binds it and reads its
        manifest. Must fail loudly on an incomplete build rather than degrading quietly — a run that
        starts against a half-built index produces plausible numbers for hours before anything looks
        odd.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement attach()")

    def toolset(self) -> list[Any]:
        """The tools this representation hands the agent — configured instances, not classes.

        `evosearch/tools/` is the parts bin; this is the toolbelt for this corpus. A representation
        with no index exposes no search tools at all, and that is a coherent thing to be.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement toolset()")

    def env_description(self) -> str:
        """How the corpus is described to the agent in its system prompt."""
        return ""

    # ── helpers ───────────────────────────────────────────────────────────────

    #: Which sport this build is over. In every index name, so a list of indices says which corpus
    #: each holds, and bound with the rest of the execution: from its record by `build()`, and from
    #: its manifest by `attach()`, so a build and an attach name the same indices.
    sport: str = ""

    #: How much of the corpus this build covers. In the name for the same reason the sport is, and set
    #: the same two ways.
    scope: str = "all"

    #: Who this build belongs to, when it belongs to something. Empty for a representation built on
    #: its own, which is what the arms are; the run and the candidate for a build made inside a run.
    #: Part of the readable label of every index name.
    namespace: str = ""

    #: Which build execution this representation is bound to — see `identity.Execution`. Both empty
    #: until `bind()` is called, by `build()` for the execution it runs or by `attach()` for the
    #: finished one it reaches, and `index()` refuses to name anything until then.
    build_id: str = ""
    build_exec_id: str = ""

    #: What the bound execution's clips are, and where its corpus is — see `corpus.VIDEO_MODES`.
    video_mode: str = ""
    corpus_root: str = ""

    #: The SHA-256 of the corpus description the agent is shown, once `corpus_description` has read
    #: it; recorded with every answer, so an edited description is a recorded change.
    description_sha256: str = ""

    def corpus_description(self, name: str) -> str:
        """The bound corpus's description for the representation `name` — see
        `corpus.description`. Records the file's SHA-256 on `description_sha256`. Raises before a
        build is bound, when there is no corpus to read."""
        from evosearch.corpus import description

        if not self.corpus_root:
            raise ValueError("no corpus is bound, so there is no description to read; attach() "
                             "first")
        text, self.description_sha256 = description(self.corpus_root, name)
        return text

    def bind(self, *, build_id: str, build_exec_id: str, sport: str, scope: str, namespace: str,
             video_mode: str, corpus_root: str) -> None:
        """Bind this representation to one build execution, so `index()` can name its indices.
        Raises for a video mode it does not declare."""
        if video_mode not in self.video_modes:
            raise ValueError(f"{self.name} supports video modes {self.video_modes}, not "
                             f"{video_mode!r}")
        self.build_id, self.build_exec_id = build_id, build_exec_id
        self.sport, self.scope, self.namespace = sport, scope, namespace
        self.video_mode, self.corpus_root = video_mode, corpus_root

    def bind_probe(self, *, sport: str | None = None) -> None:
        """Bind to no real execution, so `indices()` can say what a build would declare before
        there is one. The names it then gives belong to no index. `sport` binds checks whose result
        may depend on the corpus sport; structural checks leave it unset."""
        self.build_id, self.build_exec_id = PROBE_EXECUTION
        if sport is not None:
            self.sport = sport

    def bind_execution(self, execution: Any) -> None:
        """`bind`, from an `ingest.identity.Execution`."""
        self.bind(build_id=execution.build_id, build_exec_id=execution.build_exec_id,
                  sport=execution.sport, scope=execution.scope, namespace=execution.namespace,
                  video_mode=execution.video_mode, corpus_root=execution.corpus_root)

    def index(self, role: str) -> str:
        """The id of this execution's index for `role` — `documents`, `video`, or a role of its own.

            flat_es__basketball__smoke20__video__<hash>
            <run>__<candidate>__flat_es__basketball__all__documents__<hash>

        The label before the hash is for a person reading a list of indices: the namespace, the
        representation, the sport, the scope and the role. **The hash is what makes the name this
        execution's own** — it is of the build, the execution and the role, so two executions never
        name one index, and an execution resumed after an interruption names the same ones again.
        Raises until the representation is bound to an execution.
        """
        from evosearch.ingest import identity

        if not (self.build_id and self.build_exec_id):
            raise RuntimeError(f"{type(self).__name__} is bound to no build execution, so it has no "
                               f"index names")
        label = "__".join(part for part in
                          (self.namespace, self.name, self.sport, self.scope, role) if part)
        name = identity.index_id(label, self.build_id, self.build_exec_id, role)
        self._roles[name] = role
        return name

    def owned_specs(self) -> list[tuple[IndexSpec, dict[str, str]]]:
        """Each declared index with the owner its mapping records. Raises for an index `index()`
        did not name, since that name would not be this execution's own."""
        from evosearch.ingest import identity

        specs = self.indices()
        unnamed = [spec.name for spec in specs if spec.name not in self._roles]
        if unnamed:
            raise ValueError(f"{self.name} declares {unnamed}, which `index()` did not name. Every "
                             f"index is named by `index(role)`, which is what makes it this "
                             f"execution's own.")
        return [(spec, identity.owner_meta(self.build_id, self.build_exec_id,
                                           self._roles[spec.name])) for spec in specs]

    @property
    def _roles(self) -> dict[str, str]:
        """The role of every index name `index()` has given out, so a write can record its owner."""
        if not hasattr(self, "_index_roles"):
            self._index_roles: dict[str, str] = {}
        return self._index_roles

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"


class StructureRepresentation(Representation):
    """A structure over another representation's finished build.

    Its evidence is that build's documents and clips, searched and read with the same tools through
    the same backend; see `ingest.evidence`. Its own build indexes only structure records, which carry
    no vector, into one index, and its toolset adds one tool that browses them.

    A subclass sets `name`, `embed_policy` (skipping every type it declares), `STRUCTURE_FIELDS` and
    `browse_tool`, and implements `sources()`, `derive()` and `doc_types()`.
    """

    evidence_representation = "flat_es"

    #: The role of the one index a structure builds.
    STRUCTURE = "structure"

    #: The evidence build's tools the agent searches and reads with, in the order they are offered.
    EVIDENCE_TOOLS = ("search_documents", "document_qa", "read_document",
                      "search_videos", "video_qa", "read_video")

    #: The fields a structure record carries, and how each is mapped. Declared by every subclass;
    #: there is no default, since an index declaring no fields would store records with none.
    STRUCTURE_FIELDS: dict[str, str]

    #: The tool class that browses the structure. Declared by every subclass that is attached.
    browse_tool: Any

    def indices(self) -> list[IndexSpec]:
        """The structure's one index. Raises when the subclass declares no fields for it."""
        if not self.STRUCTURE_FIELDS:
            raise ValueError(f"{self.name} declares no STRUCTURE_FIELDS, so its records would be "
                             f"stored with no metadata")
        return [IndexSpec(self.index(self.STRUCTURE), dim=self.embed_policy.dim,
                          fields=self.STRUCTURE_FIELDS)]

    def attach(self, build_ref: str, es_url: str | None = None, reader: Any = None) -> None:
        """Connect to a finished structure build and the evidence build it names. Raises when the
        evidence build is missing, unfinished, or made from anything but this build's corpus, mode,
        sport and scope, and when any index is missing, empty or owned by another build."""
        from evosearch.ingest import evidence

        build, manifest = attach_execution(self, build_ref)
        if not manifest.get("evidence_execution"):
            raise ValueError(f"{build_ref} names no evidence build to read from")
        evidence.check_evidence(manifest["evidence_execution"], self.evidence_representation,
                                {name: manifest[name] for name in evidence.PINNED}, BUILD_ROOT)
        self.backend = evidence.evidence_backend(
            manifest["evidence_execution"],
            structure=recorded_indices(manifest, (self.STRUCTURE,)), structure_build=build,
            build_root=BUILD_ROOT, es_url=es_url, reader=reader)

    def toolset(self) -> list[Any]:
        """The evidence build's tools, then the browse tool."""
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset([*self.EVIDENCE_TOOLS, self.browse_tool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        """The corpus's description for this representation, `descriptions/<name>.txt`, with its
        `{paging}` line filled with the search tools' paging note. Raises when the corpus has no such
        description, or one without that line."""
        from evosearch.tools import search

        text = self.corpus_description(self.name)
        if text.count("{paging}") != 1:
            raise ValueError(f"descriptions/{self.name}.txt must hold the {{paging}} line exactly "
                             f"once, where the search tools' paging note goes")
        return text.replace("{paging}", search.SWEEP_LIMIT)

# RawFiles reference

This document describes the interfaces exposed by the `raw_files` substrate: where each component
lives, what it does, what a candidate may override, and which settings are fixed by the experiment.

Paths below are relative to the candidate workspace. Imports use the installed `evosearch` package.
For example, the workspace file `representations/base.py` corresponds to:

```python
from evosearch.representations.base import Representation
```

---

## 1. Execution phases

A candidate participates in two phases.

### Build time

Build time creates persistent corpus-side artifacts used during evaluation. Build-time behavior is
owned by the representation.

Changes to build-time representation behavior require:

```json
{"rebuild": true}
```

in `proposal.json`.

### Query time

Query time starts with `attach()` and uses an existing build to answer questions. Query-time behavior
does not ingest or rebuild the corpus.

Three classes expose the relevant interfaces:

- `Representation` — `representations/base.py`
  - build-time corpus transformation
  - index definitions
  - query-time attachment
  - tool construction
  - environment description

- `RawFiles` — `representations/raw_files/representation.py`
  - subclass of `RawFilesBuild` (`representations/raw_files/build.py`), which holds the build side
  - `attach()`, `toolset()` and `env_description()` for this substrate

- `VideoResearchAgent` — `harness/agent.py`
  - system prompt
  - answer-format prompt
  - turn loop
  - context handling
  - representation selection
  - research skills

`RawFilesAgent` (`representations/raw_files/agent.py`) is the `VideoResearchAgent` subclass for this
substrate. It sets `representation = RawFiles` and its own `system_prompt`, written for an agent whose
tool is a shell.

### Minimal RawFiles candidate

```python
from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import RawFilesAgent


class Candidate(RawFilesAgent):
    representation = RawFiles
```

Anything not overridden is inherited.

A candidate that changes the corpus-side representation may define a `RawFiles` subclass in the same
file and assign it to the agent's `representation` attribute. `RawFilesBuild` alone has no `attach()`
or `toolset()`.

If a candidate defines `__init__`, it must accept the constructor inputs used by the harness:
`build_id`, `model`, `model_family`, `client`, `generate`, `max_turns`, `representation`, and
`skills`, or accept `**kwargs`.

---

## 2. Build-time representation interface

`Representation` exposes the following build-time override points.

| Interface | Function |
|---|---|
| `sources(corpus)` | converts source corpus inputs into `Record` objects |
| `derive(records)` | consumes records and yields records, including derived records |
| `embed(records)` | assigns vectors to records |
| `embed_policy` | determines which record types receive vectors |
| `indices()` | declares indices and their stored fields |
| `index_for(record)` | maps each record to a declared index |
| `doc_types()` | declares the record types exposed by the representation |
| `verify_build(out)` | reports problems with the finished build |

Changing any of these requires `rebuild: true`.

`derive(records)` receives the records emitted by `sources(corpus)` in corpus order. It may maintain
state while iterating over the input and may emit original and/or additional derived records. The
derive pass occurs before sharding.

During the build, `self.corpus` is the source corpus, `self.build_dir` is this build's directory, and
`self.llm` is the build-time model interface, usable only when the representation declares
`build_calls_model = True`.

The complete base representation contract is defined in `representations/base.py`.

### Build stages

Every build runs four stages in order: sources, derive, embed, index. For the `raw_files` seed each
stage runs and performs no substantive operation.

| Stage | What the build does | The `raw_files` seed |
|---|---|---|
| sources | calls `sources(corpus)` | yields no records |
| derive | calls `derive(records)` on the stage-1 records | inherited identity: receives and yields no records, writes no files |
| embed | passes the record types `embed_policy` covers through `embed()` | runs over an empty stream; no vectors are computed |
| index | writes each record to the index `index_for()` names | runs with zero declared indices; nothing is stored |

After the index stage, `verify_build(out)` runs and the build manifest is written.

### Directory layout

At query time the shell runs in one directory, chosen by `tree_in()` in
`representations/raw_files/build.py`:

- `<build_dir>/corpus/`, if the build wrote that directory
- otherwise the source corpus

Nothing has to be declared: the directory existing is what selects it. A build that lays out its own
tree writes it under `self.build_dir / "corpus"` during the build. Files there may be new files, or
copies, hard links or symbolic links to files of the source corpus.

The source corpus is read-only on disk. A hard link or symbolic link to one of its files is read-only
too; a file under `<build_dir>/corpus/` that is replaced rather than written in place is the build's own.

`RawFilesBuild.verify_build(out)` checks the directory the shell will run in: that it exists, is not
empty, the shell can list it, and a text file in it can be read. It records that directory in the
manifest's `notes` (`corpus_root`, `own_tree`).

### Record

`Record` is defined in `ingest/records.py`.

Required fields:

- `doc_id`
- `doc_type`
- `text`
- `sport`

Optional fields include:

- `season`
- `game_id`
- `meta`
- `vector`

Records are immutable. `with_meta()` and `with_vector()` return modified copies.

### Declaring a new record type

For a record type to be available through the representation, it must be reflected in:

1. `doc_types()`
2. `index_for(record)`
3. the relevant `IndexSpec.fields` returned by `indices()`

Only fields declared in the index specification are persisted.

For a record type or field to be addressable by the agent at query time, the query-time tool interface
must also expose a way to request it through its description and parameter schema.

### Index specification

`IndexSpec` is defined in `ingest/es.py`.

It contains:

- an index name
- vector width
- a mapping from stored metadata fields to `FieldType`

Index names are constructed through the representation rather than hard-coded. The generated name
includes the build namespace, representation index name, sport, scope, and suffix. `self.index(...)`
is the interface used to obtain the concrete index name.

The build namespace isolates build artifacts across candidates.

### Other build outputs

The build pipeline also manages:

- **Chunks** — text splitting implemented in `ingest/chunk.py`
- **Entities** — canonical names written by `write_entities()` and used by `Backend.resolve()`, when
  the build's records carry names
- **Manifest** — build metadata, including representation-provided `notes`

### Build-time model interface

`self.llm` is usable during the build or derive step only when the representation declares
`build_calls_model = True` as a class attribute. The declaration is independent of whether the
representation also declares indices. When `build_calls_model` is `False`, which is the base class's
value, no usable build-model client is provided: any model call through `self.llm` fails the build,
and the build gate reports the reason `derive called a model but this representation does not
declare build_calls_model`. A build that declares a model calls the build-time model servers and
never the evaluation endpoint.

The documented build-time model call is:

```python
self.llm.qwen(
    prompt,
    system=...,
    temperature=...,
    max_tokens=...,
    reasoning_tokens=...,
)
```

A single call is blocking.

`map_prompts(...)` in `ingest/summarise.py` provides batched prompt execution. It returns results in
input order and uses `None` for failed prompts.

`concurrency_for(client)` returns the concurrency setting associated with the provided build client.

Build-time model usage through the provided interfaces is metered by the experiment.

`LLMTruncated` is raised when a model response exhausts its configured token budget.

### Build answer cache and restart behavior

`ingest/answers.py` stores build-time model results using the whole request — model, prompt, options
and system prompt — as the key. Re-running an interrupted build can reuse stored results for
identical requests.

### Rebuild requirements

| Changed interface | `rebuild` |
|---|---|
| `sources`, `derive`, `embed`, `embed_policy`, `indices`, `index_for`, `doc_types`, `verify_build` | `true` |
| `attach`, `toolset`, `env_description` | `false` |
| agent prompt, loop, context, or skills | `false` |

---

## 3. Query-time agent interface

The following attributes are exposed on `VideoResearchAgent`.

| Attribute | Function |
|---|---|
| `system_prompt` | main agent instructions |
| `answer_format_prompt` | answer-format instructions |
| `model_family` | loop family used to communicate with the served model |
| `representation` | representation class used by the agent |
| `skills` | skill additions or rewrites |
| `skills_dropped` | inherited skills to remove |
| `loop_kwargs` | arguments forwarded when the loop is constructed |

`RawFilesAgent` sets `system_prompt` and `representation`. A candidate subclassing
`VideoResearchAgent` directly inherits the harness's `system_prompt`, which is written for search
tools.

The following methods are relevant override points.

| Method | Function |
|---|---|
| `prompt()` | assembles the system prompt |
| `skill_catalog()` | renders available skills into the prompt |
| `loop()` | constructs the loop for one question |
| `predict(question)` | runs the complete question-answering process |

`predict(question)` is expected to return a failure result rather than propagate an exception for a
failed question.

### Turn loop

The base turn loop is implemented in `harness/react/base.py`.

Default behavior includes:

- one model call per turn
- at most one executed tool call from a model response
- a reminder after a response containing neither content nor a tool call
- a final-turn warning before the last model call
- conversion of `ToolError` into a message returned to the model

Control flow can be changed by overriding `loop()` or by using a custom loop implementation compatible
with the harness.

Arguments in `loop_kwargs` are forwarded to the loop constructor.

---

## 4. Context and memory

`ContextManager` is implemented in `harness/context.py`.

It stores the conversation for one question and produces a view that fits within the configured
context limits.

A custom context manager can be passed through `loop_kwargs`:

```python
class Candidate(RawFilesAgent):
    representation = RawFiles
    loop_kwargs = {
        "context": MyContextManager(token_limit=180_000),
    }
```

The default context manager provides:

- `add()` to append messages
- `fit()` returning `(status, messages, meta)`
- status values `OK`, `PRUNED`, or `HARD_LIMIT_EXCEEDED`
- pruning of the model-visible view without modifying the stored full history
- a preserved prefix that includes the system message
- configurable `token_limit` and `max_context_tokens`

Context is reset for each question. There is no default cross-question conversational store.

`extend_system(text)` appends text to the system message. Content added there remains part of the
preserved system-message prefix for the rest of that question.

---

## 5. Tools and backend

Tools are the query-time interface between the agent and the corpus.

The base interface is defined in `tools/base.py`.

A tool exposes:

- `name`
- `description`
- `parameters`
- `run(**kwargs)`

`call()` wraps `run()` and returns a string.

`example`, when defined, is appended to the tool description during construction.

`DESCRIBED_SETTINGS` can substitute configured values into description placeholders.

The model receives the tool's name, description, and parameter schema.

### Backend

Each tool receives a `Backend` through `self.backend`.

The backend exposes:

- the storage client
- role-to-index mappings
- entities
- query embedding
- corpus root
- tool settings

`RawFiles.attach()` constructs a backend with the corpus root only: the directory the shell runs in.
It carries no storage client, indices, entities or query embedder.

Relevant methods include:

- `backend.index(role)` — resolves an index by role
- `backend.resolve(...)` — resolves names against the canonical entity set

`read_each(reader, calls)` executes source-specific reads and preserves the association between each
result and its source.

Invalid tool requests can raise `ToolError`; the loop converts the error into a model-visible message.

### The shell

`RawFiles.toolset()` returns one tool, `shell` (`tools/shell.py`). It runs one command line with the
backend's corpus root as its working directory.

- Allowed commands: `ls find cat head tail wc grep sed awk cut sort uniq tr nl rev tac column comm join
  paste diff jq xargs echo printf basename dirname`.
- Pipes and `;`, `&&`, `||`, `&` are split, and every command in the line is checked, including the
  command `xargs` runs.
- Refused: `$(`, backticks, newlines, `sudo`, `system(`, absolute paths, `..`, redirection to anything
  other than `/dev/null` or a stream number, `find -delete/-exec/-execdir/-ok/-fprint/-fprintf`, and
  `sed -i` / `--in-place`.
- A command's standard output is returned, cut at 20,000 characters with a note when longer; standard
  error is included when the command fails. A command is stopped after 30 seconds. These two limits
  are the tool's default settings.

### Candidate-defined tools

A candidate file may define additional `Tool` subclasses.

A custom tool must define its tool metadata and `run()` method, and must be returned by the
representation's `toolset()`.

Example:

```python
class CustomTool(Tool):
    name = "custom_tool"
    description = "..."
    parameters = [
        {
            "name": "value",
            "type": "string",
            "required": True,
            "description": "...",
        },
    ]

    def run(self, value):
        root = self.backend.corpus_root
        ...
        return "..."


class MyRepresentation(RawFiles):
    def toolset(self):
        return build_toolset(
            [
                "shell",
                CustomTool,
            ],
            self.backend,
            settings=getattr(self, "tool_settings", {}),
        )
```

`build_toolset()` is defined in `tools/registry.py`. It accepts registered tool names and tool classes
and returns configured tool instances. Tool names must be unique within a toolset. `settings` maps a
tool name to the settings that tool is constructed with.

### Environment description

`env_description()` contributes the representation's corpus/environment description to the agent's
system prompt.

`RawFiles.env_description()` returns the corpus's own description of itself,
`<corpus root>.descriptions/raw_files.txt` (in the workspace, `corpus/descriptions/raw_files.txt`),
read from the corpus the build was made on: its directory layout, seasons, game count, file sizes,
the structure of `clips_metadata.json`, and one example of each file type. It describes the source
corpus, so a candidate that lays out its own tree describes that tree by overriding
`env_description()`.

The corpus's video mode decides what that description says about the clips. In `oracle` a window
of `clips_metadata.json` holds its recorded events, each with a `caption`, beside the play-by-play
`game_logs`. In `default` the tree is the same apart from the clips: a window holds one event, keyed
by the window's id, whose `caption` was generated from the clip's frames; there are no `game_logs`,
players or event ids; and a window that could not be captioned has a `caption_status` other than
`ok`, a `failure_reason` and no events.

---

## 6. Research skills

A candidate may define **research skills**: named, reusable procedures for reasoning about evidence
(what to establish, in what order, and how to verify it) that the agent can activate while answering
a question. A skill's steps do not depend on this substrate's tools, fields, file layout or commands;
those belong in the candidate's code or prompt. The Research skills section of `SKILL.md` says how a
skill is written.

Skills are declared as class attributes on the candidate.

```python
skills = {
    "<name>": {
        "description": "one-line description of when the skill is useful",
        "body": "the procedure to follow when the skill is activated",
    },
}
```

Each skill contains:

- `name` — the dictionary key identifying the skill
- `description` — shown in the skill catalog before activation
- `body` — added to the agent context when the skill is activated

### Inheritance

A candidate inherits the effective skills of its parent.

A candidate may modify that inherited repertoire in three ways:

- declaring a new name in `skills` adds a skill
- declaring an existing inherited name in `skills` replaces that skill
- listing a name in `skills_dropped` removes an inherited skill

```python
skills_dropped = ("skill_name",)
```

Skills that are neither redeclared nor dropped are inherited unchanged.

A skill name cannot appear in both `skills` and `skills_dropped`.

The resulting repertoire is written to:

```text
effective_skills.json
```

in the candidate directory.

### Runtime behavior

The agent's prompt includes a skill catalog containing the name and description of each effective skill.

The full skill body is not included in the initial prompt. When the agent activates a skill, its body is
added to the system context for the remainder of that question.

Skill activation consumes one agent turn.

Skills do not persist across questions as runtime state. The candidate's effective skill repertoire
itself is available for every question handled by that candidate.

---

## 7. Experiment-fixed settings

The experiment specifies settings that are not candidate-controlled, including:

- agent model
- judge
- question sets
- corpus
- served endpoints
- shard count
- turn budget, when supplied by the experiment

If the experiment supplies `max_turns`, that value is passed to the agent constructor and overrides a
class-level `max_turns` value.

The workspace source tree is a read-only snapshot. Editing files such as `harness/` or `tools/`
directly in the workspace does not change the installed runtime. Runtime changes must be expressed
through the candidate file using the supported subclass/override interfaces.

The source corpus is read-only on disk.

A candidate cannot construct an independent query-time model client. The query-time model client is
provided by the harness. Build-time model access is provided through `self.llm`, for a
representation that declares `build_calls_model = True`.

---

## 8. Source map

```text
representations/base.py                     Representation interface and build pipeline
representations/raw_files/build.py          RawFilesBuild, tree_in, pinned_corpus
representations/raw_files/representation.py RawFiles: attach, toolset, env_description
representations/raw_files/agent.py          RawFilesAgent and its system prompt
harness/agent.py                            VideoResearchAgent and prompt assembly
harness/context.py                          ContextManager
harness/react/base.py                       turn loop and tool dispatch
tools/base.py                               Tool, Backend, read_each, ToolError
tools/registry.py                           toolset construction
tools/shell.py                              the shell
tools/*.py                                  built-in tool implementations
ingest/records.py                           Record
ingest/es.py                                IndexSpec, FieldType, index mapping
ingest/llm.py                               build-time LLM interface
ingest/summarise.py                         batched build-time prompt execution
ingest/answers.py                           build-time answer cache
ingest/chunk.py                             text chunking
ingest/manifest.py                          build manifest
corpus.py                                   source-side corpus types
corpus_examples/<id>/                       the current build manifest
```

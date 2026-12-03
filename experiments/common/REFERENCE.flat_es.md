# FlatES reference

This document describes the interfaces exposed by the `flat_es` substrate: where each component lives,
what it does, what a candidate may override, and which settings are fixed by the experiment.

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

Two main classes expose the relevant interfaces:

- `Representation` — `representations/base.py`
  - build-time corpus transformation
  - index definitions
  - query-time attachment
  - tool construction
  - environment description

- `VideoResearchAgent` — `harness/agent.py`
  - system prompt
  - answer-format prompt
  - turn loop
  - context handling
  - representation selection
  - research skills

### Minimal FlatES candidate

```python
from evosearch.harness.agent import VideoResearchAgent
from evosearch.representations.flat_es import FlatES


class Candidate(VideoResearchAgent):
    representation = FlatES
```

Anything not overridden is inherited.

A candidate that changes the corpus-side representation may define a `Representation` subclass in the
same file and assign it to the agent's `representation` attribute.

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

Changing any of these requires `rebuild: true`.

`derive(records)` receives the records emitted by `sources(corpus)` in corpus order. It may maintain
state while iterating over the input and may emit original and/or additional derived records. The
derive pass occurs before sharding.

The complete base representation contract is defined in `representations/base.py`.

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
- **Entities** — canonical names written by `write_entities()` and used by `Backend.resolve()`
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
| `sources`, `derive`, `embed`, `embed_policy`, `indices`, `index_for`, `doc_types` | `true` |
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
class Candidate(VideoResearchAgent):
    representation = FlatES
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

Relevant methods include:

- `backend.index(role)` — resolves an index by role
- `backend.resolve(...)` — resolves names against the canonical entity set

`read_each(reader, calls)` executes source-specific reads and preserves the association between each
result and its source.

Invalid tool requests can raise `ToolError`; the loop converts the error into a model-visible message.

### Candidate-defined tools

A candidate file may define additional `Tool` subclasses.

A custom tool must define its tool metadata and `run()` method, and must be returned by the
representation's `toolset()`.

Example:

```python
class SeasonSplits(Tool):
    name = "season_splits"
    description = "..."
    parameters = [
        {
            "name": "player",
            "type": "string",
            "required": True,
            "description": "...",
        },
    ]

    def run(self, player):
        index = self.backend.index("documents")
        ...
        return "..."


class MyRepresentation(FlatES):
    def toolset(self):
        return build_toolset(
            [
                "search_documents",
                "document_qa",
                "read_document",
                "search_videos",
                "video_qa",
                "read_video",
                SeasonSplits,
            ],
            self.backend,
            settings=getattr(self, "tool_settings", {}),
        )
```

`build_toolset()` is defined in `tools/registry.py`. It accepts registered tool names and tool classes
and returns configured tool instances. Tool names must be unique within a toolset.

### Environment description

`env_description()` contributes the representation's corpus/environment description to the agent's
system prompt.

`FlatES.env_description()` returns the corpus's own description of itself,
`<corpus root>.descriptions/flat_es.txt` (in the workspace, `corpus/descriptions/flat_es.txt`),
read from the corpus the build was made on — each source, what it cannot tell you, and one example
of each — with the search tools' paging note filled in.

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

A candidate cannot construct an independent query-time model client. The query-time model client is
provided by the harness. Build-time model access is provided through `self.llm`, for a
representation that declares `build_calls_model = True`.

---

## 8. Source map

```text
representations/base.py    Representation interface and build pipeline
representations/flat_es/   FlatES implementation
harness/agent.py           VideoResearchAgent and prompt assembly
harness/context.py         ContextManager
harness/react/base.py      turn loop and tool dispatch
tools/base.py              Tool, Backend, read_each, ToolError
tools/registry.py          toolset construction
tools/*.py                 built-in tool implementations
ingest/records.py          Record
ingest/es.py               IndexSpec, FieldType, index mapping
ingest/llm.py              build-time LLM interface
ingest/summarise.py        batched build-time prompt execution
ingest/answers.py          build-time answer cache
ingest/chunk.py            text chunking
ingest/manifest.py         build manifest
corpus.py                  source-side corpus types
corpus_examples/<id>/      the current build manifest
```

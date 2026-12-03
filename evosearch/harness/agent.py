"""The agent: a question in, an answer and a trajectory out.

This is what a candidate subclasses, and it is deliberately small. Everything that does real work
lives elsewhere — the representation decides what the corpus looks like and which tools exist, the
loop runs the conversation, the tools reach the index. What is left here is the wiring, and the
few things a candidate most often wants to change: the prompt, the turn budget, the model.

    class Candidate(VideoResearchAgent):
        representation = FlatES
        answer_format_prompt = "..."

That is a whole candidate. It states only what it changes, so its difference from the seed is the
idea and nothing else.
"""

from __future__ import annotations

import time
from typing import Any

from evosearch.harness.react import FAMILIES, ReactLoop
from evosearch.harness.react.base import MAX_TURNS
from evosearch.harness.deadline import QuestionTimeout
from evosearch.tools.activate_skill import ACTIVATE_SKILL, ActivateSkillTool
from evosearch.tools.base import IndexDefect

__all__ = ["VideoResearchAgent"]

#: What the agent is told about how to work. A string rather than a file, so a candidate changes it
#: by subclassing.
#:
#: Two things it deliberately does not contain. No `<think>` tags — the server's reasoning parser
#: owns that boundary, and instructing the model about it competes with its own chat template. And
#: nothing about how to fill a filter, which belongs in that filter's own description.
SYSTEM_PROMPT = """# Role
You are a precise research assistant specializing in multimodal information retrieval from the
provided video and document corpus.

# Critical Rules (Must Obey)
1. **No Internal Knowledge**: Answer strictly based on Observations. Do not use pre-trained facts
   about sports, teams, or events.
2. **Corpus-Tool-First Policy**: You must use at least one corpus tool before providing a final
   answer.
3. **ID Integrity**: Use exact `doc_id` or `clip_id` as returned by tools. Never guess or modify
   these IDs.
4. **Consistency**: Your stated plan must align with the tool call you then make.
5. **Fallback**: If no information is found after exhaustive search, output exactly:
   `<answer>I cannot find the answer in the provided documents or videos.</answer>` — the `<answer>`
   tags are required so the loop terminates cleanly.

# Execution Protocol: ReAct with Global Planning
You must strictly follow this sequence for every turn:

1. **Step 1: Reasoning**
   - **Initial Turn**: Create a **Global Plan**. Decompose the user query into logical sub-steps and
     assign tools to each step.
   - **Subsequent Turns**: Perform **Plan Refinement**. Compare the latest Observation with your
     plan. State if you will continue or pivot based on new evidence.
   - **Final Turn**: Perform **Evidence Collection** if you have enough evidence to provide the
     final answer. Collect all the observations from the previous turns and reason for conclusion to
     provide the final answer.
   - **Thought Process**: Explicitly state "What I know" vs. "What I need to find."

2. **Step 2: Action**
   - Execute exactly ONE tool call using the system's designated format.
   - If this is the final turn, provide the final result based on the last thoughts using the
     format: `<answer>result</answer>`.
   - **STOP**: Do not generate any text after the tool call or the `<answer>` tag.

# Instruction for Effective Search (Strict)
- **Decomposition**: Do not send long, complex queries to QA tools. Break them into specific,
  targeted questions.
- **Search Optimization**: If a search returns no results, be creative. Adjust time ranges or
  keywords in the next turn's plan.
- **Verification**: Search results may show only partial context. When the answer depends on
  details not visible in the result, inspect the source with the appropriate read or QA tool
  before concluding.
- **Multi-turn Logic**: Each turn must lead to a tool call or a final answer based on the accumulated
  Observations.
- **Sources Do Not Mirror Each Other**: Reports, box scores, season statistics, and video
  clips may cover different details of the same game. If needed information is missing from
  one source, it may still appear in another. Resolve direct conflicts only when they matter
  to the answer.
"""

#: The last part of the prompt, kept separate so a candidate can change how answers are shaped
#: without touching the instructions about how to work.
ANSWER_FORMAT_PROMPT = """# Final Answer Format
- Inside `<answer>...</answer>`, give a concise, direct answer to the question.
- Include the concrete numbers or facts needed to support the answer.
"""


#: What the agent is told about the skill mechanism. Appended to the prompt **only when the effective
#: repertoire holds at least one skill**, together with the catalog and the activation tool — so an
#: agent with no skills sees no trace of the mechanism, and is never shown an empty catalog telling it
#: to organise around a mechanism nothing is using. Effective rather than declared: a candidate that
#: declares nothing still has whatever its parent passed down.
#:
#: Deliberately silent on how to phrase the call. The schema is sent to the server and the chat
#: template renders it; describing the format here in prose is what competes with the model's own
#: training, which is the mistake `SYSTEM_PROMPT` above is also written to avoid.
#:
#: An experiment-level constant, not a candidate attribute: it is the affordance, not a use of it.
#: Changing it changes every candidate that has skills, at once.
SKILL_INSTRUCTIONS = """# Research Skills
Research skills are procedures for conducting research. Each available skill is listed below with a
short description of what it is for; a skill's full procedure is not shown until you activate it.
- **Activation**: call `activate_skill` with a skill's name to bring its full procedure into your
  instructions.
- **Timing**: you may activate a skill on any turn, including after evidence has changed what you
  think the question needs. You are not required to activate one.
- **Persistence**: an activated skill stays available for the rest of this question. Do not activate
  the same skill twice.
- **Cost**: activating a skill uses a turn, as any other call does.
"""


class VideoResearchAgent:
    """One agent, over one representation.

    A candidate overrides the class attributes it wants to change and inherits the rest.
    """

    #: The representation class this agent searches. A candidate may subclass it.
    representation: Any = None

    #: Prompts. Two rather than one, so a candidate can change how answers are formatted without
    #: touching the instructions about how to work.
    system_prompt: str = SYSTEM_PROMPT
    answer_format_prompt: str = ANSWER_FORMAT_PROMPT

    max_turns: int = MAX_TURNS
    model_family: str = "qwen"

    #: Named procedures for how to conduct research: `{name: {"description": ..., "body": ...}}`.
    #: The description is all the agent sees until it activates the skill; the body is the procedure.
    #:
    #: **Empty by default, and the whole mechanism is empty with it.** No catalog, no instructions,
    #: no `activate_skill` tool, no extra schema tokens. A candidate whose effective repertoire is
    #: empty produces a prompt and a toolset with nothing of skills in them, so a candidate or
    #: baseline that uses no skills is not affected by the mechanism at all.
    #:
    #: What a candidate *declares*: the skills it adds, and the ones it rewrites. What it **has** is
    #: this applied over its parent's set, which the evaluator works out and hands to `__init__` —
    #: subclassing reaches the base agent, not the candidate before it, so a lineage is something
    #: only the loop can see.
    skills: dict[str, dict[str, str]] = {}

    #: Names to remove from what the parent passed down. Declaring a name here and in `skills` is
    #: refused rather than resolved: either order is defensible and neither is what anyone meant.
    skills_dropped: tuple[str, ...] = ()

    #: Where the agent writes what it did, set by whoever runs the questions — the run layout is the
    #: evaluator's business and `predict()` does not know runs exist. `None` means the only record
    #: of a question is the trajectory held in memory. An attribute rather than a constructor
    #: argument, so a candidate writing its own `__init__` need not know about it.
    log: Any = None

    def __init__(self, build_id: str, model: str, client: Any,
                 generate: dict | None = None, representation: Any = None,
                 settings: dict | None = None, max_turns: int | None = None,
                 attach: dict | None = None, skills: dict | None = None,
                 model_family: str | None = None) -> None:
        # The effective set, which is this candidate's declarations applied over its parent's. The
        # evaluator works it out, because a lineage is something only the loop can see. Passed as
        # None outside a run, where a candidate's own declarations are the whole of what it has.
        if skills is not None:
            self.skills = skills
        self.build_id = build_id
        self.model = model
        self.client = client
        self.generate = generate or {}
        self.settings = settings or {}
        # a candidate sets max_turns as a class attribute; the runner may override it per run,
        # which is how the turn budget becomes an experiment variable rather than a constant
        if max_turns is not None:
            self.max_turns = max_turns
        # Which conversation the model is held in. Same shape as `max_turns`: a candidate may set the
        # class attribute, and the experiment overrides it per run.
        if model_family is not None:
            self.model_family = model_family

        chosen = representation or self.representation
        if chosen is None:
            raise ValueError(f"{type(self).__name__} has no representation set")
        self.repr = chosen() if isinstance(chosen, type) else chosen

        # Attach is read-only and takes seconds. It never ingests: eight workers each starting a
        # three-hour rebuild is the shape of a very expensive accident.
        #
        # A representation handed in already attached keeps its configuration. Re-attaching with
        # default arguments would silently discard the endpoint and the reader model it was given.
        if getattr(self.repr, "backend", None) is None:
            self.repr.attach(build_id, **(attach or {}))
        self.tools = self.repr.toolset()
        # The representation decides the corpus toolbelt; this is not a corpus tool, so it is added
        # here and only when there is something for it to activate. An `activate_skill` advertised
        # with an empty catalog is the same architectural cue as an empty catalog itself.
        if self.skills:
            self.tools = [*self.tools, ActivateSkillTool(self.skills)]

    # ── the prompt ────────────────────────────────────────────────────────────

    def skill_catalog(self) -> str:
        """Name and one line each, and nothing else.

        The bodies are what activation is for; putting them here would make every skill always-on
        and cost their tokens on every question whether or not any of them is relevant. A method
        rather than a formatted string so a candidate can change the rendering without touching
        `prompt()`.
        """
        lines = [f"- `{name}`: {entry.get('description', '').strip()}"
                 for name, entry in self.skills.items()]
        return "**Available:**\n" + "\n".join(lines)

    def prompt(self) -> str:
        """The system prompt the model sees: instructions, the corpus, the skills, the answer format."""
        parts = [self.system_prompt.strip()]
        corpus = self.repr.env_description().strip()
        if corpus:
            parts.append(f"# The corpus\n\n{corpus}")
        # Nothing at all when a candidate has no skills — see `skills` above.
        if self.skills:
            parts.append(SKILL_INSTRUCTIONS.strip() + "\n\n" + self.skill_catalog())
        if self.answer_format_prompt.strip():
            parts.append(self.answer_format_prompt.strip())
        return "\n\n".join(parts)

    def loop(self) -> ReactLoop:
        """A fresh loop per question, so nothing carries over between them."""
        family = FAMILIES.get(self.model_family)
        if family is None:
            raise ValueError(f"unknown model family {self.model_family!r}; "
                             f"known: {sorted(FAMILIES)}")
        return family(model=self.model, client=self.client, tools=self.tools,
                      system_prompt=self.prompt(), generate=self.generate,
                      max_turns=self.max_turns,
                      on_event=self.log.event if self.log is not None else None,
                      **getattr(self, "loop_kwargs", {}))

    # ── answering ─────────────────────────────────────────────────────────────

    def predict(self, question: str | dict) -> tuple[str, dict]:
        """Answer one question. Returns the answer and everything about how it was reached.

        Raises only an `IndexDefect`, which is the index's and ends the set. Any other failure
        returns an empty answer and a record saying why: one broken question must not take down the
        whole set.
        """
        asked = question["question"] if isinstance(question, dict) else question
        question_id = question.get("id") if isinstance(question, dict) else None
        started = time.time()
        # The counter runs for the life of the worker, so this question's share is the difference
        # either side of it. A difference rather than a reset, so two questions cannot charge each
        # other.
        tools_before = dict(_tool_tokens(self.repr))
        timed_out = False

        try:
            # One question is one search session: a search's pages are slices of one ranking for
            # the length of the question, and the next question starts with none held. Inside the
            # `try`, so a candidate whose representation cannot do this fails its own question.
            self.repr.backend.end_search_session()
            answer, trajectory = self.loop().run(asked)
            error = None
        except QuestionTimeout as failure:
            answer, trajectory = "", failure.trajectory
            error = f"{type(failure).__name__}: {failure}"
            timed_out = True
        except IndexDefect:
            raise
        except Exception as failure:                       # noqa: BLE001
            answer, trajectory = "", []
            error = f"{type(failure).__name__}: {failure}"

        return answer, {
            "question_id": question_id,
            "question": asked,
            "answer": answer,
            "trajectory": trajectory,
            "error": error,
            "timed_out": timed_out,
            "turns_used": len({t["turn"] for t in trajectory}),
            "exhausted": any(t.get("exhausted") for t in trajectory),
            # The model server was never reached: the smoke gate stops the run on it, and an
            # evaluation scores the question wrong.
            "infrastructure": any(t.get("infrastructure") for t in trajectory),
            "tools_called": [t["tool"] for t in trajectory if t.get("role") == "tool"],
            # Skill activation costs a turn out of the same budget as any other call, so it is
            # counted in `turns_used` above and the objective keeps its pressure. These two are for
            # reading afterwards: how much of an episode went on loading procedures rather than
            # researching, and — because the order is kept — how far in the agent reached for one.
            # Recorded by the loop rather than matched out of a tool name here, because a count
            # derived by string-matching a trajectory is a count that quietly goes wrong.
            "skill_turns": sum(1 for t in trajectory if t.get("skill")),
            "skills_activated": [t["skill"] for t in trajectory if t.get("skill")],
            "tokens": _total_tokens(trajectory),
            # Its own field, never added into `tokens`: one is what the agent read, the other what
            # its tools read for it, and keeping them apart keeps `tokens` a count of the agent's
            # own reading.
            "tool_tokens": _spent_since(tools_before, _tool_tokens(self.repr)),
            "wall_s": round(time.time() - started, 2),
            "build_id": self.build_id,
            "representation": self.repr.name,
            # Which description of the corpus the agent was shown; empty for a representation that
            # reads none from its corpus.
            "corpus_description_sha256": self.repr.description_sha256,
            "model": self.model,
        }


def _tool_tokens(representation: Any) -> dict[str, int]:
    """What the tools' own model has spent, or nothing for a representation with no backend."""
    return getattr(getattr(representation, "backend", None), "tool_tokens", None) or {}


def _spent_since(before: dict[str, int], after: dict[str, int]) -> dict[str, int] | None:
    """This question's share of the running count, or None if nothing counted it.

    None rather than zero: `raw_files` calls no model and truly spends nothing, while a representation
    whose reader a candidate replaced has a spend nobody measured. Zero would claim the first about
    both.
    """
    spent = {name: after[name] - before.get(name, 0) for name in after}
    return spent or None


def _total_tokens(trajectory: list[dict]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for entry in trajectory:
        for name, count in (entry.get("usage") or {}).items():
            if isinstance(count, int):
                totals[name] = totals.get(name, 0) + count
    return totals

"""Bringing a research skill's full procedure into the agent's context.

A **research skill** is a named procedure for conducting research, written by the proposer and
carried on the candidate. The agent sees only a name and one line per skill in its prompt; the
procedure itself arrives when the agent asks for it, which is what this tool is.

**It is an ordinary tool on purpose.** It is built into the same `self.tools` dict as
`search_documents`, so `ReactLoop` puts its schema in the `tools=` it sends, vLLM renders the tool
section from that, the model emits a structured call, and `_call_tool` dispatches it by name. The
agent has no way to tell it apart from a tool that reads the corpus, and it is recorded in the
trajectory the same way — which is the whole reason skill use is observable at all.

**What it does not do is place the body.** `run()` validates the name and returns a confirmation;
the loop then asks `body_for()` for the text and appends it to the system message. That split is not
tidiness. A tool instance is constructed once in `VideoResearchAgent.__init__` and shared across
every question in a set, while the loop — and its context — is rebuilt per question. A tool holding
a reference to a context manager would be holding a stale one by the second question.

The body goes to the system message rather than coming back as this tool's output because a tool
result is prunable. `ContextManager` protects `PRESERVED_PREFIX` messages and drops
assistant-to-assistant blocks after it when the window fills, so a body returned here would be
evicted mid-episode: the agent would activate a skill, work with it, and silently lose it, with the
trajectory still showing the activation.
"""

from __future__ import annotations

from typing import Any

from evosearch.tools.base import Tool, ToolError

__all__ = ["ActivateSkillTool", "ACTIVATE_SKILL", "skill_body"]

#: The tool's name, in one place. The loop matches on it to know a call was an activation, so this
#: constant and the class attribute below must not drift apart.
ACTIVATE_SKILL = "activate_skill"


def skill_body(name: str, body: str) -> str:
    """The body as it is appended to the system message.

    The header is not decoration. Without it the procedure arrives as unattributed text in the
    middle of the system prompt, and the agent has no way to tell it from the base instructions.
    """
    return f"# Active Research Skill: {name}\n{body.strip()}"


class ActivateSkillTool(Tool):
    name = ACTIVATE_SKILL
    description = (
        "Bring a research skill's full procedure into your instructions for the rest of this "
        "question.\n"
        "The skills available, and what each one is for, are listed in the Research Skills section "
        "of your instructions. A skill remains active once loaded; activating it again has no "
        "further effect."
    )
    parameters = [
        {"name": "name", "type": "string", "required": True,
         "description": "The skill to activate, named exactly as it appears in the catalog."},
    ]

    def __init__(self, skills: dict[str, dict[str, str]] | None = None,
                 backend: Any = None, **settings: Any) -> None:
        super().__init__(backend=backend, **settings)
        self.skills = skills or {}

    def body_for(self, name: Any) -> str | None:
        """The text to append to the system message, or None if this was not a real activation.

        The loop calls this after the tool has run. Returning None for an unknown name is what
        keeps the two paths from disagreeing: a name `run()` refused is a name with no body, so
        nothing is appended and no second check is needed.
        """
        if not isinstance(name, str):
            return None
        entry = self.skills.get(name)
        if not entry:
            return None
        return skill_body(name, entry.get("body", ""))

    def run(self, name: str = "", **_: Any) -> str:
        if name not in self.skills:
            available = ", ".join(sorted(self.skills)) or "none"
            raise ToolError(f"there is no skill called {name!r}. Available: {available}")
        return (f"Skill {name!r} is now active. Its full procedure has been added to your "
                f"instructions and stays available for the rest of this question.")

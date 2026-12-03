"""Reading what the model said, and building the schemas it is offered.

**Tool calls arrive structured from the server**, which parses them with the model's own chat
template, so nothing here reads a call out of text. A reply carrying no structured call is a reply
that made none, and the loop treats it as such rather than searching the prose for one.

What is left is the other direction: turning a tool into the schema the server is sent, and reading
a reply for the phrases that end a question.

No agent framework is imported here. Tools are read by duck typing — anything with `name`,
`description` and `parameters` will do — so this module is importable and testable anywhere.
"""

from __future__ import annotations

from typing import Any, Protocol

__all__ = ["NO_ANSWER_PHRASE", "is_termination", "tool_to_openai_schema", "tool_prompt"]

NO_ANSWER_PHRASE = "I cannot find the answer in the provided documents or videos."


class ToolLike(Protocol):
    name: str
    description: str
    parameters: list[dict[str, Any]]


def is_termination(content: str) -> bool:
    """Has the agent finished? Either it answered, or it said it could not."""
    return ("<answer>" in content) or (NO_ANSWER_PHRASE in content)


# ─────────────────────────────────────────────────────────────────────────────
# Telling the model what it can call
# ─────────────────────────────────────────────────────────────────────────────

def tool_to_openai_schema(tool: ToolLike) -> dict:
    """One tool as an OpenAI function schema."""
    properties, required = {}, []
    for param in tool.parameters:
        # `name` identifies the outer property and the boolean `required` belongs in the outer
        # required list. Everything else is that property's JSON Schema and must reach the model.
        definition = {key: value for key, value in param.items()
                      if key not in ("name", "required")}
        definition["type"] = param["type"]
        definition.setdefault("description", "")
        if param["type"] == "array":
            definition.setdefault("items", {"type": "string"})
        properties[param["name"]] = definition
        if param.get("required", False):
            required.append(param["name"])
    return {"type": "function",
            "function": {"name": tool.name, "description": tool.description,
                         "parameters": {"type": "object", "properties": properties,
                                        "required": required}}}


def tool_prompt(tools: list[ToolLike]) -> str:
    """Nothing. `ReactLoop` appends what this returns to the system prompt, and it returns an
    empty string.

    **Describing the tools in the system prompt is the wrong place for it.** The schemas go to the
    server as `tools=[...]` and it renders them into the prompt using the model's own template — in
    the slot and the syntax the model was trained on. Writing our own `# Tools` block instead means
    the model reads two descriptions of the same tools, and a hand-written format instruction asks
    for a shape it was never trained to produce.

    The tools are still described to the model, just not by us. `tool_to_openai_schema` builds what
    gets sent.
    """
    return ""

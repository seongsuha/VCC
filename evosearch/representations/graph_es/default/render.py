"""Deterministic action text projected from explicit source predicates and roles."""

from __future__ import annotations

import re
from typing import Sequence

from .events import Participant


#: Version of the deterministic action-text projection.
VERSION = 1


def action_text(kind: str, participants: Sequence[Participant], predicate_text: str) -> str:
    """Render one bound action without adding inferred participants or outcomes."""
    if kind == "assist":
        given = next(person.name for person in participants if person.role == "involved_in_assist_given")
        received = next(person.name for person in participants if person.role == "involved_in_assist_received")
        if given is not None and received is not None:
            return f"{given} assisted {received}."
        if given is not None:
            return f"{given} gave an assist."
        if received is not None:
            return f"An assist for {received}."
        return "An assist."
    principal = next(person for person in participants if person.role == "involved_in_" + kind)
    if principal.name is None:
        return _sentence(predicate_text)
    if kind == "foul":
        return f"{principal.name} committed a foul."
    if kind == "rebound" and re.match(r"(?:a |the )?rebound\s+by\b", predicate_text, re.I):
        return _sentence(predicate_text)
    for present, past in (("attempting", "attempted"), ("making", "made"), ("missing", "missed"),
                          ("scoring", "scored"), ("converting", "converted")):
        if re.match(present + r"\b", predicate_text, re.I):
            predicate_text = past + predicate_text[len(present):]
            break
    return _sentence(principal.name + " " + predicate_text)


def _sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ,.;")
    if not text:
        raise ValueError("an action requires nonempty source text")
    return text[0].upper() + text[1:] + "."

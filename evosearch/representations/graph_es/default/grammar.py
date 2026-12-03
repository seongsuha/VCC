"""Bounded English caption frames and source-preserving lexical structure."""

from __future__ import annotations

import re
from typing import Sequence

from .events import NameSpan, SourceSpan


#: Source annotations decorate names but never establish identity.
ANNOTATION = re.compile(r"\s*(?:\(#[0-9]+\)|,?\s*wearing\s+#[0-9]+,?)", re.I)

#: Proper-name slots may retain an explicit actor absent from the public catalogue.
PROPER_NAME = re.compile(r"\b(?:[A-Z](?:\.[A-Z])+\.|[A-Z][\w’'-]*)(?:\s+[A-Z][\w’'-]*){1,4}")

#: Predicate families recognized by the parser, independent of optional details.
SHOT_NOUN = (r"(?:free[ -]throw|(?:[23]|two|three)[ -]*(?:pt|point)"
             r"(?:[ -]+(?:made|missed))?(?:[ -]+(?:shot|jumper|layup|dunk|floater|tip-in))?"
             r"|shot|jumper|layup|dunk|floater|tip-in|basket)")
SHOT_PREFIX = (r"(?:(?:a|an|the|another|contested|uncontested|successful|right-handed|left-handed"
               r"|two-handed|and-one|reverse|hook|alley-oop|two-point|three-point)\s+){0,8}")
PREDICATES = (
    ("assist_by", "assist", r"\bassisted\s+by\b"),
    ("assist_receive", "assist", r"\breceiv(?:ed|ing)\s+an?\s+assist\s+from\b"),
    ("assist_from", "assist", r"\b(?:an?\s+)?assist\s+from\b"),
    ("assist_to", "assist", r"\b(?:delivered|provided|recorded|made)\s+an?\s+assist\s+to\b"),
    ("assist_for", "assist", r"\b(?:an?\s+)?assist\s+(?:for|to)\b"),
    ("assist_direct", "assist", r"\bassist(?:ed|ing)\b(?!\s+by\b)"),
    ("shot", "shot", r"\b(?:attempt(?:ed|ing)|made|making|missed|missing|scored|scoring"
     r"|converted|converting|executed|finished(?:\s+with)?)\s+" + SHOT_PREFIX + SHOT_NOUN + r"\b"),
    ("rebound", "rebound", r"\b(?:secured|grabbed|collected|gathered|snagged|pulled down)\s+"
     r"(?:a |the |another )?(?:offensive |defensive )?rebound\b"),
    ("rebound_by", "rebound", r"\b(?:a |the )?(?:offensive |defensive )?rebound\s+by\b"),
    ("rebound_result", "rebound", r"\bresulted\s+in\s+a\s+rebound\b"),
    ("steal", "steal", r"\b(?:executed|made|recorded|secured)\s+a\s+steal\b"),
    ("turnover", "turnover", r"\bcommitted\s+(?:a|the)\s+turnover\b"),
    ("foul", "foul", r"\bcommitted\s+(?:a|the)\s+foul\b"),
    ("foul_called", "foul", r"\bwas\s+called\s+for\s+a\s+foul\b"),
    ("foul_by", "foul", r"\b(?:being\s+|was\s+)?fouled\s+by\b"),
    ("foul_from", "foul", r"\bdrawing\s+(?:a|the)\s+foul\s+from\b"),
    ("foul_continued", "foul", r"\band\s+(?:then|subsequently)\s+a\s+foul\b"),
    ("error", "error", r"\bcommitted\s+(?:a|the)\s+error\b"),
)
FRAMES = tuple((name, kind, re.compile(pattern, re.I)) for name, kind, pattern in PREDICATES)

#: These cues detect residual action language without claiming semantic completeness.
CUES = re.compile(r"\b(?:shots?|jumpers?|layups?|dunks?|floaters?|baskets?|free[ -]throws?"
                  r"|rebounds?|assists?|turnovers?|steals?|fouls?|errors?)\b", re.I)
SCORE = re.compile(r"\b(?:score(?:\s+(?:standing|stands))?(?:\s+(?:at|of|to|is))?"
                   r"|tied\s+at|lead(?:s|ing)?(?:\s+with)?)\s*[:=]?\s*"
                   r"(?:[A-Z][a-z]*\s+)?([0-9]{1,3})\s*[-–]\s*([0-9]{1,3})\b", re.I)
GUARD = re.compile(r"\b(?:uncontested\s+by(?:\s+defender)?|contested\s+by(?:\s+defender)?"
                   r"|guarded\s+by|unchallenged\s+by(?:\s+defender)?"
                   r"|facing\s+no\s+contest\s+from(?:\s+defender)?)\s+", re.I)
SETUP = re.compile(r"\b(?:executed\s+a\s+(?:pick\s*(?:['’\-]?n['’\-]?|and)\s*roll"
                   r"|post\s+move)|set\s+a\s+screen)\b", re.I)
CONTEXT_START = re.compile(r"^(?:The\s+(?:teams?|matchup|current\s+score)|In\s+a\s+(?:tense\s+moment|thrilling\s+matchup)"
                           r"|Score\s*:)", re.I)
SUBJECT_GAP = re.compile(r"\s*(?:['’]s\s+)?(?:(?:then|successfully|also)\s+)?"
                         r"(?:,?\s*who\s+(?:then\s+)?)?\s*", re.I)


def names(text: str, public: Sequence[NameSpan]) -> tuple[NameSpan, ...]:
    """Return nonoverlapping public names and explicit proper-name slots."""
    result = list(public)
    for match in PROPER_NAME.finditer(text):
        if match.group().split()[0] in {"The", "A", "An", "In", "During", "Both", "As"}:
            continue
        if any(item.span.start < match.end() and match.start() < item.span.end for item in public):
            continue
        result.append(NameSpan(match.group(), SourceSpan(*match.span())))
    return tuple(sorted(result, key=lambda item: item.span.start))


def sentences(text: str, mentions: Sequence[NameSpan]) -> tuple[SourceSpan, ...]:
    """Split source sentences without breaking punctuation inside explicit names."""
    result = []
    start = 0
    for match in re.finditer(r"[.!?](?:\s+|$)", text):
        protected = [item for item in mentions if item.span.start <= match.start() < item.span.end]
        if protected:
            final_dot = all(item.span.end == match.start() + 1 for item in protected)
            if not final_dot or (match.end() < len(text) and not text[match.end()].isupper()):
                continue
        end = match.start() + 1
        if text[start:end].strip():
            while text[start].isspace():
                start += 1
            result.append(SourceSpan(start, end))
        start = match.end()
    if text[start:].strip():
        while text[start].isspace():
            start += 1
        result.append(SourceSpan(start, len(text)))
    return tuple(result)


def undecorated(text: str) -> str:
    """Remove source jersey decoration from a grammatical gap."""
    return ANNOTATION.sub("", text)


#: Explicit spelling variants for the fixed shot-local play vocabulary.
PLAY_PATTERNS = (
    ("Transition", r"\btransition\b"),
    ("Isolation", r"\bisolation\b"),
    ("Post", r"\bpost(?:[ -]+move|[ -]+up)\b"),
    ("Cut", r"\bcut\b"),
    ("Screen off", r"\b(?:screen[ -]+off|off[ -]+screen)\b"),
    ("Pick-n-roll without a ball", r"\bpick[ -]?(?:n|and)[ -]?roll without (?:a |the )?ball\b"),
    ("Pick'n'Roll", r"\bpick\s*(?:['’\-]?n['’\-]?|and)\s*roll\b(?! without)"),
    ("Pick'n'pop", r"\bpick\s*(?:['’\-]?n['’\-]?|and)\s*pop\b"),
    ("Catch and shoot", r"\bcatch[ -]+and[ -]+shoot\b"),
    ("Catch and Drive", r"\bcatch[ -]+and[ -]+drive\b"),
    ("Hand offs", r"\bhand[ -]?offs?\b"),
    ("Putbacks", r"\bputbacks?\b"),
)
PLAYS = tuple((name, re.compile(pattern, re.I)) for name, pattern in PLAY_PATTERNS)

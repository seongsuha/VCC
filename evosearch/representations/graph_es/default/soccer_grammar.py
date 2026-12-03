"""Bounded Soccer action frames and literal name/clause recognition."""

from __future__ import annotations

import re

from .events import NameSpan, SourceSpan


#: Public position decorations identify lexical labels, not action roles.
POSITIONS = frozenset({"GK", "LB", "RB", "LWB", "RWB", "CB", "LCB", "RCB", "CDM", "LDM",
                       "RDM", "LCM", "RCM", "CAM", "LAM", "RAM", "LW", "RW", "CF", "SS"})


#: Explicit predicate frames, ordered from specific forms to general actions.
MODIFIERS = r'(?:(?:a|an|the|another|successful|unsuccessful|successfully|short|medium|long|to|forward|backward|lateral|precise|accurate|high|low|through|right-footed|left-footed|header|penalty)\s+){0,9}'
VERB = r'\b(?:executed|made|making|completed|delivered|played|attempted|attempting|took|taking|followed up with|unleashed|struck)\s+'
PREDICATES = (
    ('own_by', 'own_goal', r'\bown goal by\b'),
    ('own_goal', 'own_goal', r'\bscored an own goal\b'),
    ('assist', 'assist', VERB + MODIFIERS + r'assist\b'),
    ('assist_by', 'assist', r'\bassisted by\b'),
    ('assist', 'assist', r'\b(?:provided|providing)\s+(?:the |an? )?assist\b'),
    ('assist', 'assist', r'\bassisted\b(?!\s+by)'),
    ('pass_receive', 'pass', r'\breceived\s+(?:a |the )?pass\s+from\b'),
    ('pass', 'pass', VERB + MODIFIERS + r'(?:header\s+)?(?:pass|cross|through ball)\b'),
    ('pass', 'pass', r'\b(?:passed|crossed)(?:\s+the ball)?\b'),
    ('header_to', 'pass', VERB + MODIFIERS + r'header(?=\s+to\b)'),
    ('converted_penalty', 'shot', r'\bconverted\s+(?:a |the )?penalty\b'),
    ('shot', 'shot', VERB + MODIFIERS + r'shot\b'),
    ('shot', 'shot', r'\bscored(?:\s+(?:a goal|with a (?:right-footed|left-footed|header) shot))?\b(?!\s+an own)'),
    ('interception_by', 'interception', r'\bintercepted\s+by\b'),
    ('interception', 'interception', VERB + MODIFIERS + r'interception\b'),
    ('interception', 'interception', r'\bintercepted\s+(?:a |the )?(?:ball|(?:forward |lateral |backward )?pass)\b'),
    ('block_by', 'block', r'\bblocked\s+by\b'),
    ('block', 'block', r'\bblocked\s+(?:a |the )?(?:shot|ball|pass)\b'),
    ('clearance', 'clearance', r'\b(?:cleared\s+the\s+ball|headed\s+the\s+ball\s+clear)\b'),
    ('clearance', 'clearance', VERB + r'(?:a |the )?clearance\b'),
    ('save_by', 'goalkeeping', r'\bsaved\s+by\b'),
    ('save', 'goalkeeping', r'\b(?:made|making|executed|performed)\s+(?:a |the )?(?:reflex |successful )?save\b'),
    ('save', 'goalkeeping', r'\bsaved\s+(?:a |the )?(?:shot|ball|penalty)\b'),
    ('duel', 'duel', r'\b(?:engaged|engaging)\s+in\s+(?:a |an? )?(?:aerial |ground |defensive |offensive )?duel\b'),
    ('duel', 'duel', r'\bchallenged\s+for\s+(?:the |a loose )?ball\b'),
    ('dribble', 'dribble', VERB + r'(?:a |the )?(?:successful |unsuccessful )?dribble\b'),
    ('dribble', 'dribble', r'\b(?:dribbled|tried to take on)\b'),
    ('tackle', 'tackle', VERB + r'(?:a |the )?(?:sliding |successful |unsuccessful )?tackle\b'),
    ('tackle', 'tackle', r'\btackled\b'),
    ('fouled', 'foul', r'\bwas\s+fouled\b'),
    ('foul', 'foul', r'\bcommitted\s+(?:a |the )?(?:violent |offensive |defensive )?(?:foul|handball)\b'),
    ('foul', 'foul', r'\bconceded\s+a\s+penalty\b'),
    ('card', 'card', r'\b(?:was shown|received)\s+(?:a |the )?(?:second yellow|yellow|red)\s+card\b'),
    ('infraction', 'infraction', r'\b(?:was penalised for|committed an infraction)\b'),
    ('offside', 'offside', r'\bwas\s+(?:caught\s+|in an?\s+)?offside(?:\s+position)?\b'),
    ('restart', 'throw_in', VERB + MODIFIERS + r'throw-in\b'),
    ('restart', 'goal_kick', VERB + MODIFIERS + r'goal kick\b'),
    ('restart', 'free_kick', VERB + MODIFIERS + r'free[ -]kick(?:\s+cross)?\b'),
    ('restart', 'corner', VERB + MODIFIERS + r'corner(?:\s+kick)?\b'),
    ('restart', 'penalty', VERB + MODIFIERS + r'penalty(?:\s+kick)?\b'),
)
FRAMES = tuple((name, kind, re.compile(pattern, re.I)) for name, kind, pattern in PREDICATES)
CUES = re.compile(r'\b(?:pass(?:ed|es)?|cross(?:ed|es)?|assist(?:ed|s)?|shots?|scored|scoring|saves?|duels?|dribbl\w*|tackl\w*|intercept\w*|block\w*|clearance|cleared|fouls?|handball|cards?|offside|own goal|corner|free[ -]kick|throw-in|goal kick|penalty|carr(?:ied|ies|ying|y)|accelerat(?:ed|es|ing)|progressive run|touch(?:ed|es|ing)?|runs?|running|ran)\b', re.I)
LOCATION = re.compile(r'\b((?:outer )?(?:top|bottom) (?:left|right) corner|penalty area)\b', re.I)
CONTEXT = re.compile(r'^(?:The teams? (?:competing|playing)|The (?:current )?score|Score\s*:|Play continued\b|The ball went out of play\b|The crowd\b|The referee\b)', re.I)
ANONYMOUS = re.compile(r'\b(?:an?|the) (?:opposing |unnamed |unidentified )?(?:player|teammate|opponent|goalkeeper)\b', re.I)
#: A dot belongs to a single-letter initial, not to a surname's sentence terminator.
NAME_PART = r"(?:[A-ZÀ-ÖØ-ÞĀ-ŽŁ]\.|[A-ZÀ-ÖØ-ÞĀ-ŽŁ][\w’'-]*)"
PROPER_NAME = re.compile(rf"(?<![\w]){NAME_PART}(?:\s+(?:(?:de|del|da|dos|van|von)\s+)?{NAME_PART}){{0,4}}")


def names(text: str, public: tuple[NameSpan, ...]) -> tuple[NameSpan, ...]:
    """Retain public mentions and explicit unlisted proper-name slots."""
    result = list(public)
    for match in PROPER_NAME.finditer(text):
        label = match.group().rstrip('.')
        if label.endswith(("'s", "’s")):
            continue
        if not label[0].isupper() or label.split()[0] in {
                'The', 'A', 'An', 'He', 'His', 'It', 'This', 'Following', 'In', 'During', 'Play', 'Score'}:
            continue
        if any(item.span.start < match.end() and match.start() < item.span.end for item in public):
            continue
        if re.search(r'\b(?:for|of|against|between)\s*$', text[:match.start()], re.I):
            continue
        result.append(NameSpan(label, SourceSpan(*match.span())))
    for match in ANONYMOUS.finditer(text):
        prefix = text[:match.start()]
        if any(name.span.start >= match.end() and not text[match.end():name.span.start].strip()
               for name in result):
            continue
        if (not prefix.strip() or re.search(r'[.!?]\s+$|\b(?:to|from|by|with|on|against)\s+$', prefix, re.I)):
            if not any(item.span.start < match.end() and match.start() < item.span.end for item in result):
                result.append(NameSpan(match.group(), SourceSpan(*match.span())))
    return tuple(sorted(result, key=lambda item: (item.span.start, item.span.end)))


def subject_gap(value: str) -> bool:
    """Recognize an action subject's local team/position apposition and connector."""
    if any(pattern.search(value) for _, _, pattern in FRAMES):
        return False
    value = re.sub(r'^\s+of\s+[^,]+', '', value)
    value = re.sub(r',\s*(?:the|playing as|positioned as|serving as|who plays as|who is positioned as)\b[^,]*,?', '', value, flags=re.I)
    return re.fullmatch(r"\s*,?\s*(?:who\s+)?(?:(?:then|subsequently|successfully|also)\s+)*", value, re.I) is not None

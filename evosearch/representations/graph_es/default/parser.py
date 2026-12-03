"""Bounded caption parsing with explicit source evidence and local abstention."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

from . import grammar, render
from .events import (ActionDetails, ActionOccurrence, CaptionContext, ClipExtraction,
                     GameExtraction, GameInput, NameSpan, ParseIssue, Participant,
                     ScoreEvidence, SourceClip, SourceSpan)
from .players import Players
from .relations import PRINCIPAL_ROLES


#: Version of the bounded extraction and recognition-state contract.
VERSION = 1


@dataclass(frozen=True, slots=True)
class _Predicate:
    frame: str
    kind: str
    span: SourceSpan


@dataclass(frozen=True, slots=True)
class _Bound:
    predicate: _Predicate
    participants: tuple[Participant, ...]
    subject: NameSpan | None
    body: SourceSpan


def contract() -> dict:
    """Return the fixed rule vocabulary and rendering identity recorded by a build."""
    lexical = {name: getattr(grammar, name).pattern for name in (
        "ANNOTATION", "PROPER_NAME", "CUES", "SCORE", "GUARD", "SETUP", "CONTEXT_START", "SUBJECT_GAP")}
    rules = json.dumps({"predicates": grammar.PREDICATES, "plays": grammar.PLAY_PATTERNS,
                        "lexical": lexical}, sort_keys=True, separators=(",", ":"))
    return {"method": "rules", "version": VERSION, "render_version": render.VERSION,
            "grammar_sha256": hashlib.sha256(rules.encode()).hexdigest()}


def parse_game(game: GameInput, players: Players) -> GameExtraction:
    """Parse every available caption once in its original source order."""
    return GameExtraction(game, tuple(parse_clip(source, players) for source in game.clips))


def _predicates(text: str, sentence: SourceSpan) -> list[_Predicate]:
    found = []
    for frame, kind, pattern in grammar.FRAMES:
        for match in pattern.finditer(text, sentence.start, sentence.end):
            span = SourceSpan(*match.span())
            if any(old.span.start <= span.start and span.end <= old.span.end for old in found):
                continue
            found = [old for old in found if not (span.start <= old.span.start and old.span.end <= span.end)]
            found.append(_Predicate(frame, kind, span))
    ordered = sorted(found, key=lambda item: (item.span.start, item.span.end, item.frame))
    result = []
    for item in ordered:
        if (result and item.kind == result[-1].kind == "shot"
                and re.match(r"making\b", item.span.text(text), re.I)
                and re.search(r",\s*(?:successfully\s*)?$",
                              text[result[-1].span.end:item.span.start], re.I)):
            continue
        result.append(item)
    return result


def _direct_subject(text: str, at: int, mentions: tuple[NameSpan, ...], start: int) -> NameSpan | None:
    before = [name for name in mentions if start <= name.span.start and name.span.end <= at]
    if not before:
        return None
    name = before[-1]
    gap = grammar.undecorated(text[name.span.end:at])
    return name if grammar.SUBJECT_GAP.fullmatch(gap) else None


def _subject(text: str, predicate: _Predicate, mentions: tuple[NameSpan, ...],
             sentence: SourceSpan, previous: _Bound | None, antecedent: NameSpan | None) -> NameSpan | None:
    at = predicate.span.start
    direct = _direct_subject(text, at, mentions, sentence.start)
    if direct is not None:
        return direct
    preceding = text[sentence.start:at]
    if re.fullmatch(r"\s*He\s+(?:then\s+|successfully\s+)?", preceding, re.I):
        return antecedent
    if previous is not None and previous.subject is not None:
        gap = text[previous.predicate.span.end:at]
        intervening = [name for name in mentions
                       if previous.predicate.span.end <= name.span.start < at]
        coordination = re.search(r"(?:,|\band)\s*(?:(?:then|subsequently|successfully|also)\s+)*$", gap, re.I)
        if not intervening and (coordination or (not gap.strip() and predicate.frame == "foul_continued")):
            return previous.subject
    for name in reversed(mentions):
        if not sentence.start <= name.span.start < at:
            continue
        gap = grammar.undecorated(text[name.span.end:at])
        if any(other.span.start >= name.span.end and other.span.end <= at for other in mentions):
            continue
        if grammar.SETUP.match(gap.strip()) and re.search(r"(?:,|\band)\s*(?:then\s+)?$", gap, re.I):
            return name
    return None


def _after(text: str, at: int, mentions: tuple[NameSpan, ...], end: int) -> NameSpan | None:
    for name in mentions:
        if at <= name.span.start < end:
            gap = text[at:name.span.start]
            if re.fullmatch(r"\s*(?:defender\s+)?", gap, re.I):
                return name
            break
    return None


def _body_end(text: str, predicate: _Predicate, end: int, predicates: list[_Predicate]) -> int:
    """Stop a primary action before a linked, unrecognized different action."""
    for cue in grammar.CUES.finditer(text, predicate.span.end, end):
        if _cue_kind(cue.group()) == predicate.kind:
            continue
        if any(item.span.start <= cue.start() < item.span.end for item in predicates):
            continue
        links = list(re.finditer(r"\b(?:leading to|followed by|while|as|and then|before|after)\b",
                                 text[predicate.span.end:cue.start()], re.I))
        if links:
            return predicate.span.end + links[-1].start()
    return end


def _person(name: NameSpan | None, role: str, players: Players, season: str) -> Participant:
    return Participant(None if name is None else name.name, role,
                       None if name is None else players.resolve(name.name, season=season))


def _bind(source: SourceClip, predicate: _Predicate, body: SourceSpan, mentions: tuple[NameSpan, ...],
          sentence: SourceSpan, previous: _Bound | None, antecedent: NameSpan | None,
          players: Players) -> _Bound | None:
    text = source.caption
    subject = _subject(text, predicate, mentions, sentence, previous, antecedent)
    following = _after(text, predicate.span.end, mentions, body.end)
    frame, kind = predicate.frame, predicate.kind
    names: tuple[NameSpan | None, ...]
    if kind == "assist":
        if frame == "assist_from":
            given = following
            received = None
            if given is not None:
                link = re.match(r"\s+to\s+", text[given.span.end:body.end], re.I)
                if link:
                    received = _after(text, given.span.end + link.end(), mentions, body.end)
            if given is None or received is None:
                return None
            names = given, received
        elif frame in ("assist_by", "assist_receive"):
            if subject is None or following is None:
                return None
            names = following, subject
        elif frame == "assist_for":
            if following is None:
                return None
            names = None, following
        else:
            if subject is None or following is None:
                return None
            names = subject, following
    elif frame in ("foul_by", "foul_from", "rebound_by"):
        if following is None:
            if frame != "rebound_by" or not re.match(
                    r"\s*(?:the |an? )?(?:opposing |unnamed |unidentified )?player\b",
                    text[predicate.span.end:body.end], re.I):
                return None
        names = (following,)
        subject = following
    elif frame == "rebound_result":
        names = (None,)
    elif frame == "foul_continued":
        if previous is None or previous.predicate.kind != "turnover" or previous.subject is None:
            return None
        subject = previous.subject
        names = (subject,)
    else:
        if subject is None:
            return None
        names = (subject,)
    participants = tuple(_person(name, role, players, source.season)
                         for name, role in zip(names, PRINCIPAL_ROLES[kind]))
    if kind == "shot":
        guards = []
        for match in grammar.GUARD.finditer(text, predicate.span.end, body.end):
            guard = _after(text, match.end(), mentions, body.end)
            if guard is not None and guard.name not in {person.name for person in guards}:
                guards.append(_person(guard, "involved_in_guarding", players, source.season))
        participants += tuple(guards)
    return _Bound(predicate, participants, subject, body)


def _details(text: str, kind: str) -> ActionDetails:
    family, value, outcome = "unknown", None, "unknown"
    and_one = contested = None
    location = shot_type = move = direction = hand = foul_type = None
    if kind == "shot":
        if re.search(r"\bfree[ -]throw\b", text, re.I):
            family, value = "free_throw", 1
        elif re.search(r"\b(?:jumper|layup|dunk|floater|tip-in|hook|[23]\s+Pt\s+(?:Made|Missed))\b", text, re.I):
            family = "field_goal"
        points = re.search(r"\b([123]|one|two|three)[ -]*(?:point|pt)\b", text, re.I)
        if points:
            value = {"one": 1, "two": 2, "three": 3}.get(points[1].lower())
            if value is None:
                value = int(points[1])
        made = bool(re.search(r"\b(?:made|making|scored|scoring|converted|converting|and-one)\b", text, re.I))
        missed = bool(re.search(r"\b(?:missed|missing)\b", text, re.I))
        if made != missed:
            outcome = "made" if made else "missed"
        and_one = True if re.search(r"\band-one\b", text, re.I) else None
        for key, pattern in (
            ("location", r"\bfrom\s+(?:the\s+)?(restricted area|short corner|corner|wing|point|top|high post|low post|paint)\b"),
            ("shot_type", r"\b(jumper|layup|dunk|floater|tip-in|hook|reverse)\b"),
            ("move", r"\b(change of speed|step back|crossover|fake shot|quick first step|spin)\b"),
            ("direction", r"\bdriv(?:ing|e)\s+(left|right)\b"),
            ("hand", r"\b(right|left|both)[ -](?:hand|handed)\b"),
        ):
            match = re.search(pattern, text, re.I)
            if match:
                if key == "location":
                    location = match[1].lower()
                elif key == "shot_type":
                    shot_type = match[1].lower()
                elif key == "move":
                    move = match[1].lower()
                elif key == "direction":
                    direction = match[1].lower()
                else:
                    hand = match[1].lower()
        if re.search(r"\b(?:uncontested|unchallenged|no contest)\b", text, re.I):
            contested = False
        elif re.search(r"\bcontested\b", text, re.I):
            contested = True
    elif kind == "foul":
        match = re.search(r"\b(technical|personal|offensive|defensive|shooting|flagrant)\s+foul\b", text, re.I)
        foul_type = None if match is None else match[1].lower()
    return ActionDetails(family, value, outcome, and_one, foul_type, location,
                         shot_type, move, direction, hand, contested)


def _context(source: SourceClip, sentences: tuple[SourceSpan, ...],
             predicates: list[_Predicate], ordered: bool) -> CaptionContext:
    text = source.caption
    quotes = tuple(span.text(text) for span in sentences
                   if not any(span.start <= item.span.start < span.end for item in predicates)
                   and grammar.CONTEXT_START.match(span.text(text)))
    scores = list(grammar.SCORE.finditer(text))
    score = None
    if scores and len({(int(match[1]), int(match[2])) for match in scores}) == 1:
        match = scores[0]
        sentence = next(span for span in sentences if span.start <= match.start() < span.end)
        score = ScoreEvidence(sentence.text(text), (int(match[1]), int(match[2])))
    return CaptionContext(quotes, score, ordered)


def parse_clip(source: SourceClip, players: Players) -> ClipExtraction:
    """Return accepted actions and explicit local skips without model requests."""
    text = source.caption
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a caption parser requires nonempty source text")
    mentions = grammar.names(text, players.mentions(text, season=source.season))
    sentences = grammar.sentences(text, mentions)
    issues = []
    bound = []
    all_predicates = []
    antecedent = None
    for sentence in sentences:
        predicates = _predicates(text, sentence)
        all_predicates.extend(predicates)
        previous = None
        subjects = {}
        sentence_bound = []
        for index, predicate in enumerate(predicates):
            following_index = index + 1
            if (predicate.kind == "shot" and following_index < len(predicates)
                    and predicates[following_index].frame == "assist_by"):
                following_index += 1
            end = predicates[following_index].span.start if following_index < len(predicates) else sentence.end
            if following_index < len(predicates) and predicate.kind != "assist":
                next_subject = _direct_subject(text, end, mentions, predicate.span.end)
                if next_subject is not None:
                    relative = text[next_subject.span.end:predicates[following_index].span.start]
                    end = next_subject.span.end if re.search(r"\bwho\b", relative, re.I) else next_subject.span.start
            end = _body_end(text, predicate, end, predicates)
            body = SourceSpan(predicate.span.start, end)
            candidate = _bind(source, predicate, body, mentions, sentence, previous, antecedent, players)
            if candidate is None:
                issues.append(ParseIssue(predicate.span, "ambiguous_actor_or_attachment"))
                previous = None
                continue
            sentence_bound.append(candidate)
            if candidate.subject is not None:
                subjects[candidate.subject.name] = candidate.subject
            previous = candidate
        bound.extend(sentence_bound)
        antecedent = next(iter(subjects.values())) if len(subjects) == 1 else None
        if not predicates and not grammar.CONTEXT_START.match(sentence.text(text)):
            if not grammar.SETUP.search(sentence.text(text)):
                issues.append(ParseIssue(sentence, "unmatched_expression"))
        for cue in grammar.CUES.finditer(text, sentence.start, sentence.end):
            if grammar.CONTEXT_START.match(sentence.text(text)) and not predicates:
                continue
            if any(item.span.start <= cue.start() < item.span.end for item in predicates):
                continue
            if any(item.body.start <= cue.start() < item.body.end
                   and item.predicate.kind == _cue_kind(cue.group()) for item in sentence_bound):
                continue
            issues.append(ParseIssue(SourceSpan(*cue.span()), "unmatched_expression"))
    ordered = len(bound) <= 1 or all(
        re.search(r"\bthen\b|\bsubsequently\b", text[left.predicate.span.end:right.predicate.span.end], re.I)
        for left, right in zip(bound, bound[1:]))
    context = _context(source, sentences, all_predicates, bool(ordered))
    actions = []
    for ordinal, item in enumerate(bound, 1):
        predicate = item.predicate
        body_text = item.body.text(text).strip(" ,.;")
        if predicate.kind == "shot":
            for other in bound:
                if (other.predicate.frame == "assist_by"
                        and item.body.start < other.predicate.span.start < item.body.end):
                    giver = other.participants[0].name
                    if giver is not None:
                        body_text = re.sub(r",?\s*assisted\s+by\s+" + re.escape(giver)
                                           + r"(?:\s*\(#[0-9]+\))?,?", "", body_text, flags=re.I)
        body_text = re.sub(r"(?:[, ]+(?:and|then|subsequently|successfully|also|while|as|before|after|leading to|followed by))+$",
                           "", body_text, flags=re.I)
        local_sentence = next(span for span in sentences if span.start <= predicate.span.start < span.end)
        prefix = text[local_sentence.start:predicate.span.start]
        earlier_shot = any(other.predicate.kind == "shot"
                           and local_sentence.start <= other.predicate.span.start < predicate.span.start for other in bound)
        play_text = body_text if earlier_shot else prefix + body_text
        plays = tuple(name for name, pattern in grammar.PLAYS if pattern.search(play_text)) if predicate.kind == "shot" else ()
        evidence = [item.body]
        for person in item.participants:
            if person.name is not None:
                name = next((name for name in mentions if name.name == person.name), None)
                if name is not None:
                    evidence.append(name.span)
        spans = tuple(dict.fromkeys(evidence))
        actions.append(ActionOccurrence(source, context, ordinal, predicate.kind,
                                        render.action_text(predicate.kind, item.participants, body_text),
                                        item.participants, plays, _details(body_text, predicate.kind),
                                        tuple(span.text(text) for span in spans), predicate.span, spans))
    unique_issues = tuple(sorted(set(issues), key=lambda item: (item.span.start, item.span.end, item.reason)))
    status = ("partial" if unique_issues else "events") if actions else (
        "unparsed" if unique_issues else "no_supported_event")
    return ClipExtraction(source, status, context, tuple(actions), unique_issues)


def _cue_kind(word: str) -> str:
    word = word.lower().replace("-", " ").rstrip("s")
    if word in {"shot", "jumper", "layup", "dunk", "floater", "basket", "free throw"}:
        return "shot"
    return word

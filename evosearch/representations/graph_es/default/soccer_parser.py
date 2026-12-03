"""Source-grounded Soccer clauses, explicit roles and bounded local abstention."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

from . import grammar as lexical
from . import soccer_grammar as grammar
from .events import (ActionOccurrence, CaptionContext, ClipExtraction, GameExtraction, GameInput,
                     NameSpan, ParseIssue, ScoreEvidence, SoccerDetails, SoccerParticipant,
                     SourceClip, SourceSpan)
from .soccer_players import SoccerPlayers


#: Versions of clause binding and deterministic action rendering.
VERSION = 3
RENDER_VERSION = 1


@dataclass(frozen=True, slots=True)
class _Predicate:
    frame: str
    kind: str
    span: SourceSpan


@dataclass(frozen=True, slots=True)
class _Bound:
    actor: NameSpan
    participants: tuple[SoccerParticipant, ...]
    mentions: tuple[NameSpan, ...]


def contract() -> dict:
    """Return the fixed Soccer grammar and interpretation identity."""
    rules = json.dumps({'predicates': grammar.PREDICATES,
                        'lexical': {key: getattr(grammar, key).pattern for key in
                                    ('CUES', 'CONTEXT', 'PROPER_NAME', 'ANONYMOUS', 'LOCATION')}}, sort_keys=True)
    return {'method': 'rules', 'sport': 'soccer', 'version': VERSION,
            'render_version': RENDER_VERSION,
            'grammar_sha256': hashlib.sha256(rules.encode()).hexdigest()}


def _predicates(text: str, sentence: SourceSpan) -> list[_Predicate]:
    found = []
    for frame, kind, pattern in grammar.FRAMES:
        for match in pattern.finditer(text, sentence.start, sentence.end):
            if not any(old.span.start < match.end() and match.start() < old.span.end for old in found):
                found.append(_Predicate(frame, kind, SourceSpan(*match.span())))
    return sorted(found, key=lambda item: item.span.start)


def _subject(text: str, predicate: _Predicate, names: tuple[NameSpan, ...],
             sentence: SourceSpan, previous: _Bound | None,
             antecedent: NameSpan | None) -> NameSpan | None:
    for name in reversed(names):
        if not sentence.start <= name.span.start < name.span.end <= predicate.span.start:
            continue
        gap = text[name.span.end:predicate.span.start]
        before = text[sentence.start:name.span.start]
        named_gerund = grammar.subject_gap(gap) and re.match(
            r'(?:making|taking|attempting|providing|engaging)\b', predicate.span.text(text), re.I)
        if (re.search(r'\b(?:to|toward|towards|with|by)\s*$', before, re.I)
                and not re.search(r'\bwho\b', gap, re.I) and not named_gerund):
            continue
        if grammar.subject_gap(gap):
            return name
    prefix = text[sentence.start:predicate.span.start]
    if re.fullmatch(r'\s*He\s+(?:then\s+|subsequently\s+)?', prefix, re.I):
        return antecedent
    unattached = ([] if previous is None else [name for name in names
                  if previous.actor.span.end <= name.span.start < predicate.span.start
                  and name not in previous.mentions])
    if previous is not None and not unattached:
        if re.search(r'(?:,|\band)\s*(?:then\s+|subsequently\s+)?$', prefix, re.I):
            return previous.actor
        if (re.search(r'\b(?:before|after)\s*$', prefix, re.I)
                and re.match(r'(?:making|taking|attempting|providing|engaging)\b', predicate.span.text(text), re.I)):
            return previous.actor
    return None


def _after(text: str, at: int, end: int, names: tuple[NameSpan, ...]) -> NameSpan | None:
    for name in names:
        if at <= name.span.start < end:
            gap = text[at:name.span.start]
            if re.fullmatch(r'\s*(?:(?:the |a )?(?:goalkeeper|defender)\s+)?', gap, re.I):
                return name
            return None
    return None


def _target(text: str, start: int, end: int, names: tuple[NameSpan, ...], phrase: str) -> NameSpan | None:
    for match in re.finditer(phrase, text[start:end], re.I):
        name = _after(text, start + match.end(), end, names)
        if name is not None:
            return name
    return None


def _bind(source: SourceClip, predicate: _Predicate, body: SourceSpan,
          names: tuple[NameSpan, ...], sentence: SourceSpan, previous: _Bound | None,
          antecedent: NameSpan | None, players: SoccerPlayers) -> _Bound | None:
    text, frame, kind = source.caption, predicate.frame, predicate.kind
    by_actor = frame in ('own_by', 'interception_by', 'block_by', 'save_by')
    actor = (_after(text, predicate.span.end, body.end, names) if by_actor else
             _subject(text, predicate, names, sentence, previous, antecedent))
    if actor is None:
        return None
    roles = []
    mentioned = [actor]

    def add(name: NameSpan | None, role: str) -> None:
        label = None if name is None else name.name
        resolution = players.resolve(label, league=source.league, season=source.season)
        roles.append(SoccerParticipant(label, 'involved_in_' + role, resolution.player,
                                        resolution.status, resolution.candidates))
        if name is not None:
            mentioned.append(name)

    start, end = predicate.span.end, body.end
    if kind == 'pass':
        if frame == 'pass_receive':
            giver = _after(text, start, end, names)
            add(giver, 'pass_given')
            add(actor, 'pass_target')
            add(actor, 'pass_received')
        else:
            add(actor, 'pass_given')
            target = _target(text, start, end, names, r'\b(?:to|toward|towards)\s+')
            received = _target(text, start, end, names, r'\b(?:successfully\s+)?received\s+by\s+')
            if frame == 'header_to' and target is None:
                return None
            if target is not None:
                add(target, 'pass_target')
                if re.search(r'\b(?:successful|completed)\b', body.text(text), re.I):
                    add(target, 'pass_received')
            if received is not None and (target is None or received != target):
                add(received, 'pass_received')
            for label, pattern in [('cross', r'\bcross(?:ed)?\b'), ('through_ball', r'\bthrough (?:ball|pass)\b')]:
                if re.search(pattern, predicate.span.text(text), re.I):
                    add(actor, label)
                    if target is not None:
                        add(target, label)
    elif kind == 'assist':
        if frame == 'assist_by':
            giver, receiver = _after(text, start, end, names), actor
        else:
            giver = actor
            receiver = _target(text, start, end, names, r'\b(?:to|for)\s+')
            if receiver is None and re.fullmatch(r'assisted', predicate.span.text(text), re.I):
                receiver = _after(text, start, end, names)
        add(giver, 'assist_given')
        add(receiver, 'assist_received')
    elif kind == 'foul':
        if frame == 'fouled':
            add(actor, 'foul_suffered')
            offender = _target(text, start, end, names, r'\bby\s+(?:a sliding tackle from\s+)?')
            if offender is not None:
                add(offender, 'foul_committed')
                add(offender, 'infraction')
        else:
            add(actor, 'foul_committed')
            add(actor, 'infraction')
            victim = _target(text, start, end, names, r'\b(?:on|against)\s+')
            if victim is not None:
                add(victim, 'foul_suffered')
    elif kind == 'duel':
        add(actor, 'duel')
        other = _target(text, start, end, names, r'\bwith\s+')
        if other is not None:
            add(other, 'duel')
    elif kind == 'shot':
        add(actor, 'shot')
        if re.search(r'\bpenalty\b', predicate.span.text(text), re.I):
            add(actor, 'penalty')
        keeper = _target(text, start, end, names,
                         r'\b(?:(?:against|past)\s+(?:the\s+)?goalkeeper\s+|saved\s+by\s+)')
        if keeper is not None:
            add(keeper, 'goalkeeping')
    elif kind in ('free_kick', 'corner', 'throw_in', 'goal_kick', 'penalty'):
        add(actor, kind)
        target = _target(text, start, end, names, r'\b(?:to|toward|towards)\s+')
        received = _target(text, start, end, names, r'\b(?:successfully\s+)?received\s+by\s+')
        if target is not None or received is not None or re.search(r'\bcross\b', predicate.span.text(text), re.I):
            add(actor, 'pass_given')
        if target is not None:
            add(target, 'pass_target')
        if received is not None:
            add(received, 'pass_received')
            add(received, kind)
        if re.search(r'\bcross\b', predicate.span.text(text), re.I):
            add(actor, 'cross')
    else:
        add(actor, {'card': 'card_received'}.get(kind, kind))
    return _Bound(actor, tuple(dict.fromkeys(roles)), tuple(dict.fromkeys(mentioned)))


def _details(text: str, kind: str, frame: str) -> SoccerDetails:
    def value(pattern: str) -> str | None:
        found = re.search(pattern, text, re.I)
        return None if found is None else found[1].lower()

    outcome = 'unknown'
    if kind == 'shot':
        if frame == 'converted_penalty':
            outcome = 'scored'
        for word, pattern in [('scored', r'\bscor(?:ed|ing)\b'), ('saved', r'\bsaved\b'),
                              ('blocked', r'\bblocked\b'), ('off_target', r'\b(?:off target|wide|over the bar)\b'),
                              ('woodwork', r'\b(?:post|crossbar)\b'), ('on_target', r'\bon target\b')]:
            if re.search(pattern, text, re.I):
                outcome = word
                break
    elif kind == 'pass' or kind in ('free_kick', 'corner', 'throw_in', 'goal_kick'):
        if re.search(r'\bunsuccessful\b', text, re.I):
            outcome = 'unsuccessful'
        elif frame == 'pass_receive' or re.search(r'\b(?:successful|completed|received)\b', text, re.I):
            outcome = 'successful'
    elif kind in ('duel', 'dribble', 'tackle'):
        outcome = value(r'\b(won|lost|successful|unsuccessful)\b') or 'unknown'
    foot = value(r'\b(right|left)[ -]foot(?:ed)?\b')
    body_part = None if foot is None else foot + '_foot'
    if re.search(r'\bhead(?:er)?\b', text, re.I):
        body_part = 'head'
    restart = kind if kind in ('free_kick', 'corner', 'throw_in', 'goal_kick', 'penalty') else None
    if kind == 'shot' and re.search(r'\bpenalty\b', text, re.I):
        restart = 'penalty'
    return SoccerDetails(outcome, body_part,
                          value(r'\b(forward|backward|lateral)\b'),
                          value(grammar.LOCATION.pattern),
                          value(r'\b(through ball|through pass|cross)\b'), restart,
                          value(r'\b(second yellow|yellow|red)\s+card\b') if kind == 'card' else None,
                          value(r'\b(violent|offensive|defensive)\s+foul\b') if kind == 'foul' else None)


def _caption(source: SourceClip, predicate: _Predicate, body: SourceSpan, bound: _Bound) -> str:
    text = body.text(source.caption).strip(' ,.;')
    for present, past in [('making', 'made'), ('taking', 'took'), ('attempting', 'attempted'),
                          ('providing', 'provided'), ('engaging', 'engaged')]:
        if re.match(present + r'\b', text, re.I):
            text = past + text[len(present):]
            break
    if predicate.frame in ('interception_by', 'block_by', 'save_by'):
        text = 'The ball was ' + text
    elif predicate.frame == 'own_by':
        text = 'An ' + text
    elif predicate.kind == 'assist':
        given, received = bound.participants[:2]
        text = (f'{given.name} assisted {received.name}' if given.name is not None and received.name is not None
                else bound.actor.name + ' ' + text)
    else:
        text = bound.actor.name + ' ' + text
    return ' '.join(text.split()).rstrip(' ,.;') + '.'


def _body_end(text: str, predicate: _Predicate, end: int) -> int:
    """Stop a recognized action before a linked unsupported action expression."""
    for cue in grammar.CUES.finditer(text, predicate.span.end, end):
        if predicate.kind in ('shot', 'goalkeeping'):
            if re.fullmatch(r'scoring|scored|blocked|saved|shot|shots|penalty', cue.group(), re.I):
                continue
            if any(m.start() <= cue.start() < m.end() for m in grammar.LOCATION.finditer(
                    text, predicate.span.end, end)):
                continue
        prefix = text[predicate.span.end:cue.start()]
        links = list(re.finditer(r'\b(?:who(?:\s+then)?|which|then|subsequently|and|while|before|after|followed by|leading to|resulting in)\b|,\s*(?=[A-ZÀ-ÖØ-ÞĀ-Ž])', prefix))
        if links:
            return predicate.span.end + links[-1].start()
    return end


def parse_clip(source: SourceClip, players: SoccerPlayers) -> ClipExtraction:
    """Extract only bound Soccer clauses and retain every skipped source expression."""
    if source.sport != 'soccer' or not isinstance(source.caption, str) or not source.caption.strip():
        raise ValueError('Soccer parsing requires an original nonempty Soccer caption')
    text = source.caption
    names = grammar.names(text, players.mentions(text, league=source.league, season=source.season))
    sentences = lexical.sentences(text, names)
    prepared = []
    issues = []
    context_quotes = []
    antecedent = None
    for sentence in sentences:
        predicates = _predicates(text, sentence)
        if grammar.CONTEXT.match(sentence.text(text)) and not predicates:
            context_quotes.append(sentence.text(text))
            antecedent = None
            continue
        if not predicates:
            issues.append(ParseIssue(sentence, 'unmatched_expression'))
        previous = None
        actors = {}
        for index, predicate in enumerate(predicates):
            end = predicates[index + 1].span.start if index + 1 < len(predicates) else sentence.end
            if index + 1 < len(predicates):
                following = _subject(text, predicates[index + 1], names, sentence, None, None)
                if following is not None and following.span.start >= predicate.span.end:
                    relative = text[following.span.end:predicates[index + 1].span.start]
                    end = following.span.end if re.search(r'\bwho\b', relative, re.I) else following.span.start
            end = _body_end(text, predicate, end)
            while end > predicate.span.end and text[end - 1].isspace():
                end -= 1
            tail = re.search(r'(?:[, ]+(?:and|then|subsequently|as|while|before|after|that was|which was|resulting in an|resulting in a|resulting in|leading to|followed by))+$',
                             text[predicate.span.start:end], re.I)
            if tail is not None:
                end = predicate.span.start + tail.start()
            body = SourceSpan(predicate.span.start, max(end, predicate.span.end))
            bound = _bind(source, predicate, body, names, sentence, previous, antecedent, players)
            if bound is None:
                issues.append(ParseIssue(predicate.span, 'ambiguous_actor_or_attachment'))
                previous = None
                continue
            prepared.append((predicate, body, bound))
            previous = bound
            actors[bound.actor.name] = bound.actor
        people = {name.name for name in names if sentence.start <= name.span.start < sentence.end}
        antecedent = next(iter(actors.values())) if len(actors) == len(people) == 1 else None
        for cue in grammar.CUES.finditer(text, sentence.start, sentence.end):
            if any(p.span.start <= cue.start() < p.span.end for p in predicates):
                continue
            accepted = [(p, b) for p, b, _ in prepared if b.start <= cue.start() < b.end]
            if any(p.kind == 'shot' and any(m.start() <= cue.start() < m.end()
                    for m in grammar.LOCATION.finditer(text, b.start, b.end)) for p, b in accepted):
                continue
            if any(p.kind in ('shot', 'goalkeeping') for p, _ in accepted) and re.fullmatch(
                    r'scoring|scored|shot|shots|blocked|saved|penalty', cue.group(), re.I):
                continue
            issues.append(ParseIssue(SourceSpan(*cue.span()), 'unmatched_expression'))
    scores = list(lexical.SCORE.finditer(text))
    score = None
    if scores and len({(int(m[1]), int(m[2])) for m in scores}) == 1:
        match = scores[0]
        sentence = next(span for span in sentences if span.start <= match.start() < span.end)
        score = ScoreEvidence(sentence.text(text), (int(match[1]), int(match[2])))
    context = CaptionContext(tuple(context_quotes), score, len(prepared) <= 1 or all(
        re.search(r'\b(?:then|subsequently)\b', text[left[0].span.end:right[0].span.end], re.I)
        for left, right in zip(prepared, prepared[1:])))
    actions = []
    for ordinal, (predicate, body, bound) in enumerate(prepared, 1):
        spans = tuple(dict.fromkeys([body, *(name.span for name in bound.mentions)]))
        if predicate.kind == 'assist' and bound.participants[0].name == bound.participants[1].name:
            issues.append(ParseIssue(predicate.span, 'self_assist_in_source'))
        actions.append(ActionOccurrence(source, context, ordinal, predicate.kind,
                                        _caption(source, predicate, body, bound), bound.participants, (),
                                        _details(body.text(text), predicate.kind, predicate.frame),
                                        tuple(span.text(text) for span in spans), predicate.span, spans))
    unique_issues = tuple(sorted(set(issues), key=lambda item: (item.span.start, item.span.end, item.reason)))
    status = ('partial' if unique_issues else 'events') if actions else (
        'unparsed' if unique_issues else 'no_supported_event')
    return ClipExtraction(source, status, context, tuple(actions), unique_issues)


def parse_game(game: GameInput, players: SoccerPlayers) -> GameExtraction:
    """Parse the complete game's original captions in source order without model requests."""
    if game.sport != 'soccer' or any((clip.sport, clip.league) != (game.sport, game.league) for clip in game.clips):
        raise ValueError('Soccer game and clip identities disagree')
    return GameExtraction(game, tuple(parse_clip(clip, players) for clip in game.clips))

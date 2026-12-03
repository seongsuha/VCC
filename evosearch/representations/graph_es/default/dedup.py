"""Conservative local canonicalization of extracted action observations."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from .events import (ActionOccurrence, CanonicalEvent, Canonicalization, ClipExtraction,
                     GameExtraction, SoccerDetails)
from .relations import PRINCIPAL_ROLES

#: Version of the fixed local matching policy recorded with its audit.
POLICY_VERSION = 2
SOCCER_POLICY_VERSION = 1


def policy_version(sport: str) -> int:
    """Return the declared matching policy of the selected sport."""
    if sport == "basketball":
        return POLICY_VERSION
    if sport == "soccer":
        return SOCCER_POLICY_VERSION
    raise ValueError(f"unsupported Default Graph sport {sport!r}")


def identity_key(action: ActionOccurrence) -> tuple | None:
    """Return a resolved principal identity, or None when identity evidence is missing."""
    if action.source.sport == "soccer":
        if not isinstance(action.details, SoccerDetails):
            raise ValueError("Soccer canonicalization requires Soccer action details")
        if not action.participants or any(person.player is None for person in action.participants):
            return None
        roles = tuple(sorted((person.role, person.player.player_id) for person in action.participants))
        clause = action.evidence_spans[0].text(action.source.caption)
        return action.kind, roles, " ".join(clause.split()).casefold()
    policy_version(action.source.sport)
    if action.context.score is None:
        return None
    identities = []
    for role in PRINCIPAL_ROLES[action.kind]:
        participants = [person for person in action.participants if person.role == role]
        if len(participants) != 1:
            raise ValueError(f"{action.occurrence_id}: invalid principal role assignment")
        if participants[0].player is None:
            return None
        identities.append(participants[0].player.player_id)
    if action.kind == "shot":
        if action.details.shot_family == "unknown":
            return None
        identities.append(action.details.shot_family)
    return action.kind, *identities


def _normal(value: Any) -> Any:
    return " ".join(value.split()).casefold() if isinstance(value, str) else value


def _constraints(action: ActionOccurrence) -> dict:
    known = {name: _normal(value) for name, value in asdict(action.details).items()
             if value is not None and not (name in ("shot_family", "outcome") and value == "unknown")}
    if action.context.score is not None:
        known["score"] = action.context.score.points
    if action.play_types:
        known["play_types"] = frozenset(action.play_types)
    guards = frozenset(
        ("id", person.player.player_id) if person.player is not None else ("name", _normal(person.name))
        for person in action.participants
        if person.role == "involved_in_guarding" and (person.player is not None or person.name is not None))
    if guards:
        known["guards"] = guards
    return known


def compatible(left: dict, right: dict) -> bool:
    """Return whether all jointly known constraints agree."""
    return all(left[key] == right[key] for key in left.keys() & right.keys())


@dataclass
class _Group:
    """An active first representative and its cumulative internal matching evidence."""

    first: ActionOccurrence
    position: int
    start: float
    end: float
    known: dict
    members: list[str] = field(default_factory=list)
    source_ids: set[str] = field(default_factory=set)

    def accepts(self, action: ActionOccurrence) -> bool:
        source = action.source
        return (source.clip_id not in self.source_ids
                and source.game_id == self.first.source.game_id
                and (source.sport, source.league) == (self.first.source.sport, self.first.source.league)
                and source.period == self.first.source.period
                and max(self.start, source.video_start) < min(self.end, source.video_end)
                and compatible(self.known, _constraints(action)))

    def add(self, action: ActionOccurrence) -> None:
        self.members.append(action.occurrence_id)
        self.source_ids.add(action.source.clip_id)
        self.start = max(self.start, action.source.video_start)
        self.end = min(self.end, action.source.video_end)
        self.known.update(_constraints(action))


@dataclass(frozen=True, slots=True)
class _Selection:
    """Mutual matches and the observations retained for ambiguity or order conflict."""

    matches: dict[int, _Group]
    ambiguous: int
    crossing: int


def unique_ordered_matches(clip: ClipExtraction,
                           candidates: dict[int, list[_Group]]) -> _Selection:
    """Select mutually unique matches and reject any known-order inversion."""
    degree = Counter(group.position for groups in candidates.values() for group in groups)
    selected = {index: groups[0] for index, groups in candidates.items()
                if len(groups) == 1 and degree[groups[0].position] == 1}
    ambiguous = sum(bool(groups) and index not in selected for index, groups in candidates.items())
    blocked = set()
    if clip.context.sequence_order_known:
        ordered = [(index, selected[index]) for index in sorted(selected)
                   if selected[index].first.context.sequence_order_known]
        maximum = None
        for index, group in ordered:
            if maximum is not None and group.position < maximum:
                blocked.add(index)
            maximum = group.position if maximum is None else max(maximum, group.position)
        minimum = None
        for index, group in reversed(ordered):
            if minimum is not None and group.position > minimum:
                blocked.add(index)
            minimum = group.position if minimum is None else min(minimum, group.position)
    return _Selection(matches={index: group for index, group in selected.items() if index not in blocked},
                       ambiguous=ambiguous, crossing=len(blocked))


def _occurrences(game: GameExtraction) -> tuple[ActionOccurrence, ...]:
    if tuple(clip.source for clip in game.clips) != game.source.clips:
        raise ValueError("caption extractions must cover the original game clips in source order")
    if game.source.source_windows != len(game.source.clips) + len(game.source.unavailable):
        raise ValueError("source window accounting is incomplete")
    policy_version(game.source.sport)
    if not game.source.has_video and (game.source.clips or game.source.source_windows or game.source.unavailable):
        raise ValueError("a no-video game cannot contain video observations")
    result = []
    previous = None
    clip_ids = set()
    for clip in game.clips:
        source = clip.source
        if ((source.game_id, source.season, source.date, source.teams, source.sport, source.league)
                != (game.source.game_id, game.source.season, game.source.date, game.source.teams,
                    game.source.sport, game.source.league)):
            raise ValueError("caption extraction belongs to another game")
        order = source.period, source.video_start, source.position
        if source.clip_id in clip_ids or (previous is not None and order < previous):
            raise ValueError("caption inputs must retain unique source-video order")
        clip_ids.add(source.clip_id)
        previous = order
        if clip.status not in ("events", "partial", "unparsed", "no_supported_event"):
            raise ValueError("caption has an unknown parser state")
        if bool(clip.actions) != (clip.status in ("events", "partial")):
            raise ValueError("caption parser state disagrees with accepted actions")
        if bool(clip.issues) != (clip.status in ("partial", "unparsed")):
            raise ValueError("caption parser state disagrees with recorded skips")
        for issue in clip.issues:
            issue.span.text(source.caption)
        for ordinal, action in enumerate(clip.actions, 1):
            if action.source != source or action.context != clip.context or action.ordinal != ordinal:
                raise ValueError("action occurrence disagrees with its source caption")
            action.anchor.text(source.caption)
            if (not action.evidence_spans or action.evidence_quotes != tuple(
                    span.text(source.caption) for span in action.evidence_spans)):
                raise ValueError("action evidence disagrees with the original caption")
            result.append(action)
    if len({action.occurrence_id for action in result}) != len(result):
        raise ValueError("action occurrence IDs must be unique")
    return tuple(result)


def canonicalize_game(game: GameExtraction) -> Canonicalization:
    """Compile source-ordered actions using the fixed conservative local matching policy."""
    occurrences = _occurrences(game)
    groups: list[_Group] = []
    active: dict[tuple, list[_Group]] = {}
    ambiguous = crossing = 0
    for clip in game.clips:
        for key in list(active):
            active[key] = [group for group in active[key]
                           if group.first.source.period == clip.source.period
                           and group.end > clip.source.video_start]
            if not active[key]:
                del active[key]
        candidates = {}
        keys = [identity_key(action) for action in clip.actions]
        for index, (action, key) in enumerate(zip(clip.actions, keys)):
            candidates[index] = [group for group in active.get(key, []) if group.accepts(action)]
        selected = unique_ordered_matches(clip, candidates)
        ambiguous += selected.ambiguous
        crossing += selected.crossing
        for index, (action, key) in enumerate(zip(clip.actions, keys)):
            group = selected.matches.get(index)
            if group is None:
                group = _Group(first=action, position=len(groups), start=action.source.video_start,
                               end=action.source.video_end, known={})
                groups.append(group)
                if key is not None:
                    active.setdefault(key, []).append(group)
            group.add(action)
    events = tuple(CanonicalEvent(first=group.first, position=group.position,
                                  members=tuple(group.members), video_start=group.start,
                                  video_end=group.end) for group in groups)
    owners = {member: event.node_id for event in events for member in event.members}
    membership = tuple((action.occurrence_id, owners[action.occurrence_id]) for action in occurrences)
    audit = {"source_captions": len(game.clips), "occurrences": len(occurrences), "events": len(events),
             "duplicates": len(occurrences) - len(events),
             **{status + "_captions": sum(clip.status == status for clip in game.clips)
                for status in ("events", "partial", "unparsed", "no_supported_event")},
             "unresolved_participants": sum(person.player is None for action in occurrences
                                            for person in action.participants),
             "policy_version": policy_version(game.source.sport),
             "ambiguous_occurrences": ambiguous, "crossing_matches": crossing}
    return Canonicalization(source=game.source, events=events, membership=membership, audit=audit)


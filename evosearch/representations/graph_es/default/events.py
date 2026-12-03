"""Immutable source inputs for action extraction and graph derivation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """A half-open character interval in an unchanged source caption."""

    start: int
    end: int

    def text(self, caption: str) -> str:
        """Return the source interval, rejecting an invalid span."""
        if not 0 <= self.start < self.end <= len(caption):
            raise ValueError("source span is outside the caption")
        return caption[self.start:self.end]


@dataclass(frozen=True, slots=True)
class NameSpan:
    """An explicit name mention, its full-name antecedent and source interval."""

    name: str
    span: SourceSpan


@dataclass(frozen=True, slots=True)
class ParseIssue:
    """A skipped source expression and its bounded recognition reason."""

    span: SourceSpan
    reason: str


@dataclass(frozen=True, slots=True)
class SourceClip:
    """One original caption and its placement within a game."""

    clip_id: str
    game_id: str
    season: str
    date: str
    teams: tuple[str, str]
    position: int
    period: int
    video_start: float
    video_end: float
    start_remaining: str
    end_remaining: str
    remaining_min: float
    remaining_max: float
    caption: str
    sport: str = field(kw_only=True)
    league: str = field(kw_only=True)
    start_elapsed: str | None = field(kw_only=True)
    end_elapsed: str | None = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class UnavailableClip:
    """A source window with no generated caption and its recorded reason."""

    clip_id: str
    status: str
    reason: str


@dataclass(frozen=True, slots=True)
class GameInput:
    """Ordered successful captions and complete source coverage for one game."""

    game_id: str
    season: str
    date: str
    teams: tuple[str, str]
    clips: tuple[SourceClip, ...]
    source_windows: int
    unavailable: tuple[UnavailableClip, ...]
    sport: str = field(kw_only=True)
    league: str = field(kw_only=True)
    has_video: bool = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class Player:
    """A public player ID and its unchanged catalogue name."""

    player_id: str
    name: str


@dataclass(frozen=True, slots=True)
class Participant:
    """An explicit action role, original name and optional resolved identity."""

    name: str | None
    role: str
    player: Player | None


@dataclass(frozen=True, slots=True)
class SoccerParticipant(Participant):
    """A literal role mention with its explicit public-identity resolution result."""

    resolution: str
    candidates: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SoccerDetails:
    """Literal Soccer qualifiers without invented action times or Basketball attributes."""

    outcome: str
    body_part: str | None
    direction: str | None
    location: str | None
    pass_type: str | None
    restart: str | None
    card: str | None
    foul_type: str | None


@dataclass(frozen=True, slots=True)
class ActionDetails:
    """Explicit action attributes, with unknown values retained."""

    shot_family: str
    shot_value: int | None
    outcome: str
    and_one: bool | None
    foul_type: str | None
    location: str | None
    shot_type: str | None
    dribble_move: str | None
    drive_direction: str | None
    hand: str | None
    contested: bool | None


@dataclass(frozen=True, slots=True)
class ScoreEvidence:
    """The score reported by a source caption, without assigning it to an action."""

    quote: str
    points: tuple[int, int]


@dataclass(frozen=True, slots=True)
class CaptionContext:
    """Shared literal context and ordering evidence for one source caption."""

    quotes: tuple[str, ...]
    score: ScoreEvidence | None
    sequence_order_known: bool


@dataclass(frozen=True, slots=True)
class ActionOccurrence:
    """One extracted action before cross-clip canonicalization."""

    source: SourceClip
    context: CaptionContext
    ordinal: int
    kind: str
    caption: str
    participants: tuple[Participant, ...]
    play_types: tuple[str, ...]
    details: ActionDetails | SoccerDetails
    evidence_quotes: tuple[str, ...]
    anchor: SourceSpan
    evidence_spans: tuple[SourceSpan, ...]

    @property
    def occurrence_id(self) -> str:
        """Return the source-local identity assigned by code."""
        return f"{self.source.clip_id}#a{self.ordinal}"


@dataclass(frozen=True, slots=True)
class ClipExtraction:
    """A caption recognition result, accepted actions and explicit skipped portions."""

    source: SourceClip
    status: str
    context: CaptionContext
    actions: tuple[ActionOccurrence, ...]
    issues: tuple[ParseIssue, ...]


@dataclass(frozen=True, slots=True)
class GameExtraction:
    """A game's completed caption extractions and original source coverage."""

    source: GameInput
    clips: tuple[ClipExtraction, ...]


@dataclass(frozen=True, slots=True)
class CanonicalEvent:
    """A first representative and its conservatively matched source occurrences."""

    first: ActionOccurrence
    position: int
    members: tuple[str, ...]
    video_start: float
    video_end: float

    @property
    def node_id(self) -> str:
        """Return the stable game-scoped Event identity."""
        return f"{self.first.source.game_id}:event:{self.first.occurrence_id}"


@dataclass(frozen=True, slots=True)
class Canonicalization:
    """A game's canonical Events, complete membership and matching counters."""

    source: GameInput
    events: tuple[CanonicalEvent, ...]
    membership: tuple[tuple[str, str], ...]
    audit: dict[str, int]

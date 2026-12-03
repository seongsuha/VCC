"""Involvement roles from the complete public Soccer caption grammar.

Public entity labels serve only as lexical tokens. Edges come from the action clauses those
labels occupy; a name's presence alone never establishes a role.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from evosearch.ingest.playbyplay import Event
from evosearch.representations.graph_es.oracle.players import POSITIONS, SoccerPlayers

#: Selected Soccer involvement roles and action types.
RELATIONS = tuple(f"involved_in_{suffix}" for suffix in (
    "pass_given", "pass_target", "pass_received", "shot", "goalkeeping", "assist_given",
    "assist_received", "duel", "dribble", "tackle", "interception", "block", "clearance",
    "foul_committed", "foul_suffered", "infraction", "card_received", "offside", "own_goal",
    "cross", "through_ball", "corner", "free_kick", "throw_in", "goal_kick", "penalty",
))


@dataclass(frozen=True, slots=True)
class Name:
    """A public participant label, before unique-ID resolution."""

    text: str


class SoccerRelations:
    """Tokenize known public names and parse explicit action roles within their clauses."""

    def __init__(self, people: SoccerPlayers) -> None:
        self.people = people
        self._lexers: dict[tuple[str, str], re.Pattern] = {}

    def participants(self, event: Event, *, league: str, season: str) -> list[tuple[str, str]]:
        """Return explicit label/relation pairs; reject an unrecognized caption clause."""
        key = league, season
        if key not in self._lexers:
            labels = self.people.labels(*key)
            if not labels:
                raise ValueError(f"event {event.event_id!r}: no public player catalog for {league}/{season}")
            names = "|".join(re.escape(label) for label in labels)
            positions = "|".join(sorted(POSITIONS))
            self._lexers[key] = re.compile(
                rf"(?P<name>(?:{names})(?: \((?:{positions})\))?(?![\w]))|"
                r"(?P<word>\w+(?:-\w+)*)|(?P<punct>[^\w\s])")
        body, separator, _ = event.caption.rpartition(" (Score:")
        if not separator:
            raise ValueError(f"event {event.event_id!r}: caption has no score suffix")
        tokens = [Name(match["name"]) if match["name"] is not None else match[0]
                  for match in self._lexers[key].finditer(body + ".")]
        parser = Caption(tokens)
        try:
            return parser.parse()
        except ValueError as error:
            raise ValueError(f"event {event.event_id!r}: {error}; caption={event.caption!r}") from None


class Caption:
    """Consume action clauses and collect their explicit participant roles."""

    def __init__(self, tokens: list[str | Name]) -> None:
        self.tokens = tokens
        self.position = 0
        self.links: list[tuple[str, str]] = []
        self.subject: str | None = None
        self.opponent: str | None = None

    def take(self, phrase: str) -> bool:
        words = phrase.split()
        if self.tokens[self.position:self.position + len(words)] != words:
            return False
        self.position += len(words)
        return True

    def expect(self, phrase: str) -> None:
        if not self.take(phrase):
            raise ValueError(f"expected {phrase!r} at {self.tokens[self.position:self.position + 8]!r}")

    def name(self) -> str:
        if self.position >= len(self.tokens) or not isinstance(self.tokens[self.position], Name):
            raise ValueError(f"expected a public player label at {self.tokens[self.position:self.position + 8]!r}")
        name = self.tokens[self.position].text
        self.position += 1
        return name

    def add(self, name: str | None, *roles: str) -> None:
        if name is None:
            raise ValueError("an action has no explicit subject")
        self.links.extend((name, f"involved_in_{role}") for role in roles)

    def foul(self, offender: str) -> None:
        self.add(offender, "infraction", "foul_committed")

    def parse(self) -> list[tuple[str, str]]:
        while self.position < len(self.tokens):
            if self.take("."):
                self.subject = self.opponent = None
                continue
            if self.take(",") or self.take("and") or self.take("but"):
                continue
            if self.take("Following a"):
                if not any(self.take(value) for value in ("corner", "free kick", "throw-in")):
                    raise ValueError("unknown preceding restart context")
                self.expect(",")
            if self._context_sentence():
                continue
            if self.position < len(self.tokens) and isinstance(self.tokens[self.position], Name):
                self.subject = self.name()
                self.opponent = None
                if self.take("' s"):
                    self._tag()
                    continue
                if self.take("and"):
                    other = self.name()
                    self._challenge(self.subject, other)
                    self.subject = None
                    continue
            self._action()
        return self.links

    def _context_sentence(self) -> bool:
        for phrase in ("The ball went out of play", "The referee stopped play", "Play was stopped"):
            if self.take(phrase):
                self.expect(".")
                return True
        if self.take("The"):
            self._tag()
            return True
        if self.take("This set up a shot"):
            self.expect(".")
            return True
        return False

    def _tag(self) -> None:
        if not any(self.take(word) for word in ("pass", "header", "action")):
            raise ValueError("unknown caption tag subject")
        if self.take("set up a shot"):
            self.expect(".")
            return
        self.expect("was")
        while True:
            if not any(self.take(value) for value in (
                    "a key pass", "a smart pass", "a progressive pass", "a deep completion")):
                raise ValueError("unknown pass-characteristic tag")
            if self.take("."):
                return
            if not (self.take(",") or self.take("and")):
                raise ValueError("invalid pass-characteristic list")
            self.take("and")

    def _challenge(self, first: str, second: str | None) -> None:
        self.expect("challenged for")
        if not (self.take("the ball") or self.take("a loose ball")):
            raise ValueError("unknown challenge object")
        self.take("in the air")
        self.take("with a sliding challenge")
        self.add(first, "duel")
        if second is not None:
            self.add(second, "duel")

    def _action(self) -> None:
        actor = self.subject
        if self.take("providing the assist for") or self.take("provided the assist for"):
            self.add(actor, "assist_given")
            self.add(self.name(), "assist_received")
            self.expect("' s goal")
        elif self.take("intercepted the ball"):
            self.add(actor, "interception")
            self.take("with a header")
        elif self.take("blocked a shot"):
            self.add(actor, "block")
            self.take("with a header")
        elif self.take("cleared the ball") or self.take("headed the ball clear"):
            self.add(actor, "clearance")
        elif self.take("came off his line") or self.take("made a fair-play gesture"):
            pass
        elif self.take("was caught offside"):
            self.add(actor, "offside")
        elif self.take("scored an own goal"):
            self.add(actor, "own_goal")
            self.take("with a header")
        elif self.take("was shown a"):
            if not any(self.take(color) for color in ("yellow", "red", "second yellow")):
                raise ValueError("unknown card color")
            self.expect("card")
            self.add(actor, "card_received")
        elif self.take("was penalised for"):
            if not any(self.take(kind) for kind in ("dissent", "time-wasting", "simulation")):
                raise ValueError("unknown explicit infraction")
            self.add(actor, "infraction")
        elif self.take("committed an infraction"):
            self.add(actor, "infraction")
        elif self.take("committed a handball"):
            self.foul(actor)
        elif self.take("committed a"):
            self.take("violent")
            self.expect("foul")
            self.foul(actor)
            if self.take("on"):
                self.add(self.name(), "foul_suffered")
            elif self.opponent is not None:
                self.add(self.opponent, "foul_suffered")
            self.take("while the ball was out of play")
        elif self.take("was fouled"):
            self.add(actor, "foul_suffered")
            if self.take("by"):
                sliding = self.take("a sliding tackle from")
                offender = self.name()
                self.foul(offender)
                if sliding:
                    self.add(offender, "tackle")
        elif self.take("conceded a penalty"):
            self.foul(actor)
        elif self.take("tried to take on") or self.take("dribbled at"):
            other = self.name()
            self.add(actor, "duel", "dribble")
            self.add(other, "duel")
            self.opponent = other
            if self.take("with a sliding challenge"):
                self.add(actor, "tackle")
        elif self.take("who made a sliding tackle"):
            self.add(self.opponent, "tackle")
        elif self.take("made a sliding tackle on"):
            other = self.name()
            self.add(actor, "duel", "tackle")
            self.add(other, "duel")
            self.opponent = other
        elif self.tokens[self.position:self.position + 2] == ["challenged", "for"]:
            self._challenge(actor, None)
        elif self.take("kept the ball") or self.take("lost the ball"):
            pass
        elif self.take("won the ball"):
            if self.take("with a sliding tackle"):
                self.add(actor, "tackle")
        elif self.take("neither player won the ball"):
            pass
        elif self._ball_action(actor):
            pass
        else:
            raise ValueError(f"unrecognized action at {self.tokens[self.position:self.position + 12]!r}")

    def _ball_action(self, actor: str) -> bool:
        restart = None
        pass_type = None
        shot = False
        ambiguous = False
        if self.take("shot directly from a corner"):
            restart, shot = "corner", True
        elif self.take("scored with"):
            self._article()
            self._foot()
            if not (self.take("shot") or self.take("header")):
                raise ValueError("unknown scoring action")
            shot = True
        elif self.take("took"):
            self._article()
            foot = self._foot()
            self.take("high") or self.take("low")
            if self.take("shot"):
                shot = True
            elif self.take("free kick"):
                restart, shot, ambiguous = "free_kick", foot, not foot
            elif self.take("penalty"):
                restart, shot = "penalty", True
            elif self.take("corner"):
                restart = "corner"
            elif self.take("throw-in"):
                restart = "throw_in"
            elif self.take("goal kick"):
                restart = "goal_kick"
            else:
                raise ValueError("unknown kick action")
        elif self.take("delivered"):
            self._article()
            self.take("high") or self.take("low")
            self.expect("free-kick cross")
            restart, pass_type = "free_kick", "cross"
        elif self.take("made") or self.take("played"):
            self._article()
            self.take("long")
            any(self.take(value) for value in ("forward", "lateral", "backward"))
            if self.take("cross"):
                pass_type = "cross"
            elif self.take("through ball"):
                pass_type = "through_ball"
            elif not (self.take("pass") or self.take("throw")):
                raise ValueError("unknown pass action")
        elif self.take("crossed the ball"):
            pass_type = "cross"
        elif self.take("threw the ball"):
            pass
        elif self.take("headed"):
            if self.take("the ball"):
                ambiguous = not any(self.take(value) for value in ("forward", "laterally", "back"))
            else:
                self._article()
                self.take("long")
                any(self.take(value) for value in ("forward", "lateral", "backward"))
                if self.take("cross"):
                    pass_type = "cross"
                else:
                    self.expect("ball")
                    any(self.take(value) for value in ("forward", "laterally", "back"))
        else:
            return False
        if restart:
            self.add(actor, restart)
        before_tail = len(self.links)
        if self._shot_tail():
            shot = True
        if shot:
            self.add(actor, "shot")
            if restart:
                self.links.extend((name, f"involved_in_{restart}") for name, role in self.links[before_tail:]
                                  if role == "involved_in_goalkeeping")
            return True
        recipient = None
        roles = ()
        self.take("into the penalty area")
        if self.take("to"):
            recipient, roles = self.name(), ("pass_target", "pass_received")
        elif self.take("toward"):
            recipient, roles = self.name(), ("pass_target",)
        self.take("into the penalty area")
        if self.take(", but the ball went to"):
            recipient, roles = self.name(), ("pass_received",)
        elif self.take(", but it was blocked") or self.take(", but it was not completed"):
            ambiguous = False
        if not ambiguous or recipient is not None:
            self.add(actor, "pass_given")
            if recipient is not None:
                self.add(recipient, *roles)
            for name in (actor, recipient):
                if name is not None:
                    if pass_type:
                        self.add(name, pass_type)
                    if restart and name != actor:
                        self.add(name, restart)
        return True

    def _article(self) -> None:
        if not (self.take("a") or self.take("an")):
            raise ValueError("expected an action article")

    def _foot(self) -> bool:
        return self.take("right-footed") or self.take("left-footed")

    def _shot_tail(self) -> bool:
        self._placement()
        scored = self.take("and scored")
        if scored:
            self._placement()
        if self.take("past"):
            self.add(self.name(), "goalkeeping")
            return True
        if self.take(", and"):
            if self.take("it was saved"):
                return True
            keeper = self.name()
            self.expect("made")
            if not (self.take("the save") or self.take("a reflex save")):
                raise ValueError("unknown named save")
            self.add(keeper, "goalkeeping")
            return True
        if self.take(", but the shot"):
            if self.take("was blocked"):
                return True
            if self.take("hit"):
                self.expect("the")
                if not any(self.take(value) for value in (
                        "crossbar", "top of the left post", "top of the right post",
                        "bottom of the left post", "bottom of the right post", "left post", "right post")):
                    raise ValueError("unknown woodwork outcome")
                return True
            self.expect("went")
            if not any(self.take(value) for value in ("over the bar", "wide to the left", "wide to the right")):
                raise ValueError("unknown off-target outcome")
            return True
        return scored

    def _placement(self) -> None:
        for phrase in ("low down the middle", "high down the middle", "down the middle",
                       "into the top left corner", "into the top right corner",
                       "into the bottom left corner", "into the bottom right corner",
                       "toward the top left corner", "toward the top right corner",
                       "toward the bottom left corner", "toward the bottom right corner",
                       "into the left side of the net", "into the right side of the net",
                       "toward the left side of the goal", "toward the right side of the goal"):
            if self.take(phrase):
                return

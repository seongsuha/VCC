"""Sport-specific question forms for the video QA tool, and the rule for asking it.

**Examples, not a boundary.** Nothing refuses a question outside this list, and nothing should: it
shows the shapes that get a focused answer, and a question that falls outside them gets whatever the
clip's record supports. Several of the forms below are not in every clip's record — asking one of
those returns "there is no evidence", which is itself worth knowing. A tool receives only the forms
for its attached corpus's sport.
"""

from __future__ import annotations

__all__ = ["SPORT_CATEGORIES", "categories_for"]

BASKETBALL_CATEGORIES = """
**Ask about ONE category at a time.** Mixing action recognition with player identification in a
single question gets a worse answer to both.

**Question categories and example templates:**
- Atomic action: "What is the atomic action displayed in this clip?"
- Action sequence: "What is the sequence of actions that takes place in this clip?"
- Contested shot: "Determine whether the shot shown is contested."
- Dribble move: "What is the direction of the dribble move shown?"
- Drive direction: "Determine whether the drive shown is to the left or to the right."
- Play type: "What is the play type executed in this clip?"
- Shot type: "What type of shot does the player use?"
- Shooting hand: "Which hand does the player use for the shot?"
- Spatial position: "Which area of the court is the player in when the {action} occurs?"
- Player name: "What is the name of the player who performs {action}?"
- Player number: "What is the jersey number of the player who performs {action}?"
- Player position: "What is the position of the player who performs {action}?"
- Current score: "What is the score at this point in the game?"
- Which quarter: "Which quarter of the game is this?"
- Which teams: "What are the two teams playing?"
""".strip()


SOCCER_CATEGORIES = """
**Ask about ONE category at a time.** Mixing action recognition with player identification in a
single question gets a worse answer to both.

**Question categories and example templates:**
- Action recognition: "What is the action taking place in this soccer clip?"
- Action sequence: "What is the sequence of actions taking place in this clip?"
- Attack flank: "From which direction does this play develop?"
- Pass accuracy: "Is the pass in this soccer clip successful or not?"
- Pass type: "What type of pass is made in this clip?"
- Shot body part: "Which body part does the player use to take the shot?"
- Shot placement: "Where in the goal is the shot placed?"
- Foul type: "What type of foul is committed in this clip?"
- Set-piece type: "What type of set piece is shown in this clip?"
- Player name: "What is the name of the player who performs {action}?"
- Current score: "What is the score at this point in the match?"
- Current time: "What is the approximate match time when {action} occurs?"
- Which half: "Which half of the match is this?"
- Which teams: "What are the two teams playing?"
""".strip()


HOCKEY_CATEGORIES = """
**Ask about ONE category at a time.** Mixing action recognition with player identification in a
single question gets a worse answer to both.

**Question categories and example templates:**
- Action recognition: "What is the atomic action shown in this hockey clip?"
- Action sequence: "What is the sequence of actions taking place in this clip?"
- Goalie stance: "What is the goalie's stance?"
- Shot type: "What type of shot does the player use?"
- Penalty violation: "What type of penalty or violation occurs?"
- Rink zone: "In which rink zone does {action} occur?"
- Player name: "What is the name of the player who performs {action}?"
- Player number: "What is the jersey number of the player who performs {action}?"
- Current score: "What is the score at this point in the game?"
- Which period: "Which period of the game is this?"
- Which teams: "What are the two teams playing?"
""".strip()


SPORT_CATEGORIES = {
    "basketball": BASKETBALL_CATEGORIES,
    "soccer": SOCCER_CATEGORIES,
    "hockey": HOCKEY_CATEGORIES,
}


def categories_for(sport: str) -> str:
    """Return the question forms for `sport`; raise when that sport has none."""
    if sport not in SPORT_CATEGORIES:
        raise ValueError(f"video_qa has no question categories for sport {sport!r}; it has "
                         f"{sorted(SPORT_CATEGORIES)}")
    return SPORT_CATEGORIES[sport]

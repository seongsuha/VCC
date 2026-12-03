"""Soccer literals for the Event–Player Graph interface."""

SEARCH_EXAMPLE = r"""Input:
{
  "query": "",
  "league": "EPL",
  "game_ids": [
    "5234817"
  ],
  "period": 1,
  "game_clock": "00:00-00:03",
  "page": 1
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 2,
  "results": [
    {
      "event_id": "5234817:event:1483819375",
      "score": null,
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-08-14",
        "game_id": "5234817",
        "teams": [
          "Watford",
          "Aston Villa"
        ],
        "period": 1,
        "game_clock": "00:01"
      }
    },
    {
      "event_id": "5234817:event:1483819376",
      "score": null,
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-08-14",
        "game_id": "5234817",
        "teams": [
          "Watford",
          "Aston Villa"
        ],
        "period": 1,
        "game_clock": "00:03"
      }
    }
  ]
}"""

READ_EXAMPLE = r"""Input:
{
  "event_ids": [
    "5234817:event:1483819375",
    "5234817:event:1483819376"
  ]
}

Output:
{
  "events": {
    "5234817:event:1483819375": {
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-08-14",
        "game_id": "5234817",
        "teams": [
          "Watford",
          "Aston Villa"
        ],
        "period": 1,
        "game_clock": "00:01"
      },
      "text": "E. Dennis made a backward pass to P. Etebo (Score: Watford 0 - 0 Aston Villa)."
    },
    "5234817:event:1483819376": {
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-08-14",
        "game_id": "5234817",
        "teams": [
          "Watford",
          "Aston Villa"
        ],
        "period": 1,
        "game_clock": "00:03"
      },
      "text": "P. Etebo made a backward pass to C. Kabasele (Score: Watford 0 - 0 Aston Villa)."
    }
  }
}"""

QA_EXAMPLE = r"""Input:
{
  "event_ids": [
    "5234817:event:1483819375",
    "5234817:event:1483819376"
  ],
  "query": "What action is described in this event?"
}

Output:
{
  "answers": {
    "5234817:event:1483819375": {
      "answer": "E. Dennis made a backward pass to P. Etebo.",
      "evidence": "The caption states that E. Dennis made a backward pass to P. Etebo."
    },
    "5234817:event:1483819376": {
      "answer": "P. Etebo made a backward pass to C. Kabasele.",
      "evidence": "The caption states that P. Etebo made a backward pass to C. Kabasele."
    }
  }
}"""

BROWSE_DESCRIPTION = r"""Browse Event and Player nodes within a game. Returns node metadata and compact
lists of connected nodes and their involvement relations, without captions.

For an Event, includes up to three previous and three next Events and the Player
connections for each. The requested Event is marked Requested. The previous and
next fields identify its immediate neighbors. For a Player, lists that player's
connected Events. Player node IDs appear in Event browse results.

Supported role relations:
- involved_in_pass_given: the player making the pass, whether completed or not.
- involved_in_pass_target: the explicitly named intended target of the pass.
- involved_in_pass_received: the explicitly named recipient, including an opponent
  when the caption states that the ball went to that player.
- involved_in_shot: the shooter, regardless of the shot's outcome.
- involved_in_goalkeeping: the goalkeeper explicitly named in the shot caption,
  whether making a save or conceding the goal.
- involved_in_assist_given: the player explicitly credited with the assist.
- involved_in_assist_received: the scorer explicitly named as receiving the assist.
- involved_in_duel: the named participants in a challenge, including aerial and
  loose-ball challenges, take-ons and tackles.
- involved_in_dribble: the player dribbling or attempting to take on an opponent.
- involved_in_tackle: the player explicitly making a tackle.
- involved_in_interception: the player explicitly intercepting the ball.
- involved_in_block: the player explicitly blocking a shot.
- involved_in_clearance: the player clearing the ball, including a headed clearance.
- involved_in_foul_committed: the player committing a foul, including handball.
- involved_in_foul_suffered: the player being fouled.
- involved_in_infraction: the player explicitly committing a rule violation,
  including fouls, handball, dissent and time-wasting.
- involved_in_card_received: the player explicitly shown a card.
- involved_in_offside: the player explicitly caught offside.
- involved_in_own_goal: the player explicitly scoring an own goal.

Fouls carry both infraction and foul_committed for the offending player.
A card alone does not establish a foul or infraction.

Supported pass-type relations:
- involved_in_cross: a cross.
- involved_in_through_ball: a through ball.

A pass-type relation applies to the players with pass_given, pass_target or
pass_received roles in that same pass.

Supported restart-type relations:
- involved_in_corner: a corner kick.
- involved_in_free_kick: a free kick.
- involved_in_throw_in: a throw-in.
- involved_in_goal_kick: a goal kick.
- involved_in_penalty: a penalty kick.

A restart-type relation applies to those same pass participants, or to the shooter
and explicitly named goalkeeper for a direct shot. It describes the restart
itself, not a later action following that restart.

Filter each Event-Player connection with relations.values and relations.match:
any matches at least one selected relation; all matches every selected relation
on that same connection. Omit relations to include all connections. Matching
connections retain all their relation labels. For Event browsing, the filter
selects Player connections; it does not remove the surrounding Events.

An Event neighborhood occupies one page; total counts the displayed Events.
For a Player, one page holds up to 100 matching Events. The reply includes page,
pages, total, previous_page and next_page. Request another page with the same
node_id and relation filters."""

BROWSE_EXAMPLE = r"""Input:
{
  "node_id": "5234817:event:1483819375"
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 4,
  "previous_page": null,
  "next_page": null,
  "node_id": "5234817:event:1483819375",
  "node_type": "event",
  "metadata": {
    "league": "EPL",
    "game_id": "5234817",
    "period": 1,
    "game_clock": "00:01"
  },
  "previous": null,
  "next": {
    "node_id": "5234817:event:1483819376",
    "period": 1,
    "game_clock": "00:03"
  },
  "results": "Event 5234817:event:1483819375 | 1H 00:01 | Requested\nNode ID                Node type  Relation                                            Locator\n5234817:player:444152  player     involved_in_pass_given                              E. Dennis\n5234817:player:424624  player     involved_in_pass_received, involved_in_pass_target  P. Etebo\n\nEvent 5234817:event:1483819376 | 1H 00:03\nNode ID                Node type  Relation                                            Locator\n5234817:player:68085   player     involved_in_pass_received, involved_in_pass_target  C. Kabasele\n5234817:player:424624  player     involved_in_pass_given                              P. Etebo\n\nEvent 5234817:event:1483819377 | 1H 00:06\nNode ID                Node type  Relation                                            Locator\n5234817:player:232822  player     involved_in_pass_received, involved_in_pass_target  A. Masina\n5234817:player:68085   player     involved_in_pass_given                              C. Kabasele\n\nEvent 5234817:event:1483819378 | 1H 00:08\nNode ID                Node type  Relation                                            Locator\n5234817:player:232822  player     involved_in_pass_given                              A. Masina\n5234817:player:68085   player     involved_in_pass_received, involved_in_pass_target  C. Kabasele"
}

Input:
{
  "node_id": "5234817:player:444152",
  "relations": {
    "values": [
      "involved_in_shot",
      "involved_in_cross"
    ],
    "match": "any"
  },
  "page": 1
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 5,
  "previous_page": null,
  "next_page": null,
  "node_id": "5234817:player:444152",
  "node_type": "player",
  "metadata": {
    "league": "EPL",
    "game_id": "5234817",
    "player_id": "444152",
    "player_name": "E. Dennis"
  },
  "results": "Node ID                   Node type  Relation                                   Locator\n5234817:event:1483819513  event      involved_in_shot                           1H 09:50\n5234817:event:1483819514  event      involved_in_shot                           1H 09:51\n5234817:event:1483819712  event      involved_in_cross, involved_in_pass_given  1H 28:30\n5234817:event:1483819951  event      involved_in_shot                           2H 50:48\n5234817:event:1483820067  event      involved_in_shot                           2H 63:50"
}

Input:
{
  "node_id": "5234817:player:444152",
  "relations": {
    "values": [
      "involved_in_pass_given",
      "involved_in_cross"
    ],
    "match": "all"
  },
  "page": 1
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 1,
  "previous_page": null,
  "next_page": null,
  "node_id": "5234817:player:444152",
  "node_type": "player",
  "metadata": {
    "league": "EPL",
    "game_id": "5234817",
    "player_id": "444152",
    "player_name": "E. Dennis"
  },
  "results": "Node ID                   Node type  Relation                                   Locator\n5234817:event:1483819712  event      involved_in_cross, involved_in_pass_given  1H 28:30"
}"""

SEARCH_PARAMETERS = {
    'league': r"""The league of the game: "EPL" or "LaLiga".""",
    'period': r"""The half of the match: 1 for the first half, 2 for the second half.
Required with game_clock.""",
    'game_clock': r"""A moment or span of the game clock, e.g. "47:30" or "90:00-95:00",
written as minutes:seconds on the match clock. The second half starts
at 45:00, and the clock continues during added time. Needs period.
Events whose game clock matches the requested moment or falls within
the requested span, including both endpoints, are returned.""",
    'date': r"""The date the game was played: "2021-08-14", or a range
"2021-08-14..2021-08-29". Open-ended either side: "2021-08-14.." or
"..2021-08-29".""",
}

"""Soccer descriptions and source-derived examples for the Default graph interface."""

from __future__ import annotations

import json

#: Sport-specific parameter descriptions for Event search.
SEARCH_PARAMETERS = {
    "period": {"enum": [1, 2],
               "description": "The half: 1 or 2. Required with game_clock."},
    "game_clock": {"description": 'A match-elapsed moment or span, such as "12:30" or '
                   '"78:10-78:25". Needs period. The second half starts at 45:00. '
                   'Added time is retained, for example 47:30 in half 1 or 92:10 in half 2. '
                   'Returns Events whose source clock interval overlaps the request, including endpoints.'},
    "date": {"description": 'Game date as "2022-08-13" or a range "2022-08-13..2023-05-28". '
             'Either end may be open: "2022-08-13.." or "..2023-05-28".'},
}

#: Node browsing with the roles emitted by the Soccer caption compiler.
BROWSE_DESCRIPTION = '''Browse Event and Player nodes within a game. Returns node metadata and compact
lists of connected nodes and their involvement relations, without captions.

For an Event, includes up to three previous and three next Events and the Player
connections for each. The requested Event is marked Requested. The previous and
next fields identify immediate neighbors in compiled source order. For a Player,
lists that player's connected Events. Player node IDs appear in Event browse results.
Clock locators show the half (H1 or H2) and the source's match-elapsed interval.

Supported involvement relations:
- involved_in_pass_given: the passer.
- involved_in_pass_target: the explicitly named intended recipient.
- involved_in_pass_received: the explicitly named recipient of a successful pass or reception.
- involved_in_shot: the shooter.
- involved_in_goalkeeping: the explicitly named goalkeeper or player making a save.
- involved_in_assist_given: the player providing an explicit assist.
- involved_in_assist_received: the player receiving an explicit assist.
- involved_in_duel: a player explicitly participating in a duel.
- involved_in_dribble: the dribbler.
- involved_in_tackle: the player making a tackle.
- involved_in_interception: the player making an interception.
- involved_in_block: the player blocking a shot or pass.
- involved_in_clearance: the player clearing the ball.
- involved_in_foul_committed: the player committing a foul.
- involved_in_foul_suffered: the player suffering a foul.
- involved_in_infraction: the player committing an infraction.
- involved_in_card_received: the player receiving a card.
- involved_in_offside: the player called offside.
- involved_in_own_goal: the player scoring an own goal.
- involved_in_cross: the cross taker and explicitly named target.
- involved_in_through_ball: the through-ball giver and explicitly named target.
- involved_in_corner: the corner taker and an explicitly confirmed recipient.
- involved_in_free_kick: the free-kick taker and an explicitly confirmed recipient.
- involved_in_throw_in: the throw-in taker and an explicitly confirmed recipient.
- involved_in_goal_kick: the goal-kick taker and an explicitly confirmed recipient.
- involved_in_penalty: the penalty taker and an explicitly confirmed recipient.

Filter each Event-Player connection with relations.values and relations.match:
any matches at least one selected relation; all matches every selected relation
on that same connection. Omit relations to include all connections. Matching
connections retain all their relation labels. For Event browsing, the filter
selects Player connections; it does not remove the surrounding Events.

An Event neighborhood occupies one page; total counts the displayed Events.
For a Player, one page holds up to 100 matching Events. The reply includes page,
pages, total, previous_page and next_page. Request another page with the same
node_id and relation filters.'''

#: The Soccer corpus description for the Default Graph interface. The agent is shown the copy in the
#: corpus's `descriptions/`, which `scripts/write_graph_default_description.py` writes from this.
CORPUS_DESCRIPTION = '''A corpus of EPL and LaLiga soccer games. Each game has:

- [espn_report]: Post-game news reports and summaries.

- [game_stat_player, game_stat_team]: Player and team performance statistics for a game.

- [season_stat_player, season_stat_team]: Player and team performance statistics for a season.

- [events]: Individual actions compiled from generated video captions where video captions are available. Each Event carries its source clip's half and match-elapsed clock interval. The second half starts at 45:00; added time is retained. These are source interval estimates, not individual action timestamps. Repeated observations are merged conservatively, so duplicate actions may remain. Source-caption context accompanying an action is labeled separately.

Events and Players form a graph within each game. Events connect to Players explicitly identified in their actions through the supported involvement relations. A participant without a unique public player identity has no Player connection. Each Player node represents a player in that game. Previous and next links follow compiled source order. Games without video captions retain their documents and have no Events.

{paging}

[Example] An Event compiled from a generated video caption.

event - 5241447:event:5241447_28#a2
    LaLiga, 21-22, Levante - Granada, half 1, source clock interval 05:05-05:21.
    José Campaña took a right-footed shot aimed at the outer top right corner, but it went off target and out of play.

    Source caption context:
    The teams competing are Granada and Levante.'''


def example(kind: str) -> str:
    """Render the source-derived worked examples for one graph tool."""
    from .soccer_examples import EXAMPLES

    return "\n\n".join("Input:\n" + json.dumps(item["input"], ensure_ascii=False, indent=2)
                       + "\n\nOutput:\n" + json.dumps(item["output"], ensure_ascii=False, indent=2)
                       for item in EXAMPLES[kind])

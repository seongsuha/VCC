"""Involvement vocabularies for compiled Default actions."""

#: Principal role assignments required by each supported action family.
PRINCIPAL_ROLES = {
    "shot": ("involved_in_shot",),
    "assist": ("involved_in_assist_given", "involved_in_assist_received"),
    "rebound": ("involved_in_rebound",),
    "steal": ("involved_in_steal",),
    "turnover": ("involved_in_turnover",),
    "foul": ("involved_in_foul",),
    "error": ("involved_in_error",),
}

#: Explicit play types carried by a shot's shooter and named guarding players.
PLAY_TYPE_RELATIONS = {
    "Transition": "involved_in_transition",
    "Isolation": "involved_in_isolation",
    "Post": "involved_in_post",
    "Cut": "involved_in_cut",
    "Screen off": "involved_in_screen_off",
    "Pick'n'Roll": "involved_in_pick_and_roll",
    "Pick'n'pop": "involved_in_pick_and_pop",
    "Pick-n-roll without a ball": "involved_in_pick_and_roll_without_ball",
    "Catch and shoot": "involved_in_catch_and_shoot",
    "Catch and Drive": "involved_in_catch_and_drive",
    "Hand offs": "involved_in_handoff",
    "Putbacks": "involved_in_putback",
}

#: The role and play-type labels accepted by graph construction and browsing.
ROLE_RELATIONS = (
    "involved_in_shot", "involved_in_assist_given", "involved_in_assist_received",
    "involved_in_guarding", "involved_in_rebound", "involved_in_steal",
    "involved_in_turnover", "involved_in_foul", "involved_in_error",
)
RELATIONS = (*ROLE_RELATIONS, *PLAY_TYPE_RELATIONS.values())


#: Soccer clauses use separate involvement roles within each game.
SOCCER_RELATIONS = tuple(f"involved_in_{suffix}" for suffix in (
    "pass_given", "pass_target", "pass_received", "shot", "goalkeeping", "assist_given",
    "assist_received", "duel", "dribble", "tackle", "interception", "block", "clearance",
    "foul_committed", "foul_suffered", "infraction", "card_received", "offside", "own_goal",
    "cross", "through_ball", "corner", "free_kick", "throw_in", "goal_kick", "penalty",
))


def for_sport(sport: str) -> tuple[str, ...]:
    """Return the involvement vocabulary of the explicitly selected sport."""
    if sport == "basketball":
        return RELATIONS
    if sport == "soccer":
        return SOCCER_RELATIONS
    raise ValueError(f"unsupported Default Graph sport {sport!r}")

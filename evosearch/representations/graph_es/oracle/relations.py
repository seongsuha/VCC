"""Event–Player involvement relations from explicit Oracle caption fields."""

from __future__ import annotations

from evosearch.ingest import basketball_caption
from evosearch.ingest.playbyplay import Event

#: Roles explicitly assigned to a caption's participants.
ROLE_RELATIONS = (
    "involved_in_shot", "involved_in_assist_given", "involved_in_assist_received",
    "involved_in_guarding", "involved_in_rebound", "involved_in_steal",
    "involved_in_turnover", "involved_in_foul", "involved_in_error",
)

#: The involvement category for each non-assist caption action.
ACTION_RELATIONS = {
    "2 PT Made": "involved_in_shot", "2 PT Missed": "involved_in_shot",
    "3 PT Made": "involved_in_shot", "3 PT Missed": "involved_in_shot",
    "Free Throw Made": "involved_in_shot", "Free Throw Missed": "involved_in_shot",
    "And One": "involved_in_shot", "And One (3 PT)": "involved_in_shot",
    "Rebound": "involved_in_rebound", "Steal": "involved_in_steal",
    "Turnover": "involved_in_turnover", "Foul": "involved_in_foul",
    "2 Point Foul": "involved_in_foul", "Technical Foul": "involved_in_foul",
    "Unsportsmanlike Foul": "involved_in_foul", "Error leading to goal": "involved_in_error",
}

#: Play types attached to the shooter and any explicitly named guarding participant.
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

#: The supported involvement vocabulary for graph construction and browsing.
RELATIONS = (*ROLE_RELATIONS, *PLAY_TYPE_RELATIONS.values())


def participants(event: Event) -> list[tuple[str, str]]:
    """Return explicit participant names paired with their role and play-type labels."""
    match = basketball_caption.ASSIST.fullmatch(event.caption)
    if match is not None:
        return [(match.group("player"), "involved_in_assist_received"),
                (match.group("assisted_by"), "involved_in_assist_given")]
    match = basketball_caption.EVENT.fullmatch(event.caption)
    if match is None:
        raise ValueError(f"event {event.event_id!r} has malformed caption {event.caption!r}")
    subject = match.group("player")
    relation = ACTION_RELATIONS[match.group("action")]
    play_type = match.group("play_type")
    if play_type is not None and play_type not in PLAY_TYPE_RELATIONS:
        raise ValueError(f"event {event.event_id!r} has unsupported play type {play_type!r}")
    named = [(subject, relation)]
    if relation == "involved_in_shot":
        defender = match.group("defender")
        if defender is not None:
            named.append((defender, "involved_in_guarding"))
        if play_type is not None:
            named.append((subject, PLAY_TYPE_RELATIONS[play_type]))
            if defender is not None:
                named.append((defender, PLAY_TYPE_RELATIONS[play_type]))
    return named

"""Hierarchy records and the integrity contract of their tree.

Game, Period and Segment records are produced one game at a time. The lightweight grouping nodes
are produced after the game stream, and record order has no effect on tree traversal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from evosearch.ingest.records import Record
from evosearch.representations.hierarchy_es import schema, segments
from evosearch.representations.hierarchy_es.content import Entry
from evosearch.representations.hierarchy_es.source import GamePlan, PHASE_ORDER, SOCCER_LEAGUES

__all__ = ["Integrity", "game_nodes", "group_nodes"]


def game_nodes(plan: GamePlan, periods: Iterable[int], entries: Iterable[Entry]) -> Iterator[Record]:
    """Yield one Game and all of its Period and Segment descendants."""
    scope_meta = {"league": plan.league} if plan.sport == "soccer" else {}
    game_meta = ({**scope_meta, "has_video": plan.has_video} if plan.sport == "soccer"
                 else {"phase": plan.phase})
    yield _record(
        plan.game_id, "game", plan.sport, plan.season, plan.game_id,
        parent_id=plan.parent_id,
        position=plan.position,
        date=plan.date,
        **game_meta,
        teams=list(plan.teams),
        final_scores=plan.final_scores,
    )

    if plan.sport == "soccer" and not plan.has_video:
        if tuple(periods) or tuple(entries):
            raise ValueError(f"{plan.game_id}: a no-video Game has temporal inputs")
        return

    compiled = (segments.compile_default_segments(plan.game_id, periods, entries, sport=plan.sport)
                if plan.video_mode == "default"
                else segments.compile_segments(plan.game_id, periods, entries, sport=plan.sport))
    by_period: dict[int, list[segments.Segment]] = {}
    for segment in compiled:
        by_period.setdefault(segment.period, []).append(segment)
    for position, period in enumerate(sorted(by_period)):
        period_id = f"{plan.game_id}#p{period}"
        parts = by_period[period]
        yield _record(
            period_id, "period", plan.sport, plan.season, plan.game_id,
            parent_id=plan.game_id,
            position=position,
            date=plan.date,
            teams=list(plan.teams),
            period=period,
            game_clock={"start": parts[0].game_clock_start, "end": parts[-1].game_clock_end},
            **scope_meta,
        )
        for segment in parts:
            text, blocks = segment.render()
            count_meta = ({"n_captions": segment.n_captions, "caption_blocks": blocks}
                          if plan.video_mode == "default" else {"n_events": segment.n_events})
            yield _record(
                segment.segment_id, "segment", plan.sport, plan.season, plan.game_id,
                text=text,
                parent_id=period_id,
                position=segment.ordinal - 1,
                date=plan.date,
                teams=list(plan.teams),
                period=period,
                segment_ordinal=segment.ordinal,
                game_clock=segment.game_clock,
                clock_elapsed_start=segment.elapsed_start,
                clock_elapsed_stop=segment.elapsed_stop,
                **count_meta,
                **scope_meta,
            )


def group_nodes(sport: str, plans: Iterable[GamePlan]) -> Iterator[Record]:
    """Yield the sport-specific ancestors of the planned games."""
    planned = tuple(plans)
    if not planned:
        raise ValueError("a hierarchy needs at least one game")
    if {plan.sport for plan in planned} != {sport}:
        raise ValueError("every planned game must belong to the hierarchy sport")

    schema.child_types(sport)
    yield _record(sport, "root", sport, None, None, parent_id=None, position=0)
    if sport == "soccer":
        yield from _soccer_groups(planned)
        return
    by_season = _group(planned, lambda plan: plan.season)
    seasons = sorted(by_season, key=lambda season: (
        min(plan.date for plan in by_season[season]), season,
    ))
    for season_position, season in enumerate(seasons):
        season_plans = by_season[season]
        yield _group_record(sport, "season", season, sport, season_position,
                            season, season_plans)
        by_phase = _group(season_plans, lambda plan: plan.phase)
        ordered_phases = [phase for phase in PHASE_ORDER if phase in by_phase]
        for phase_position, phase in enumerate(ordered_phases):
            phase_id = f"{season}/{phase}"
            phase_plans = by_phase[phase]
            yield _group_record(sport, "phase", phase_id, season, phase_position,
                                season, phase_plans, phase=phase)
            if phase == "regular":
                months = _group(phase_plans, lambda plan: plan.date[:7])
                for position, month in enumerate(sorted(months)):
                    yield _group_record(
                        sport, "month", f"{phase_id}/{month}", phase_id, position,
                        season, months[month], phase=phase, month=month,
                    )
            elif phase == "post":
                series = _group(phase_plans, lambda plan: plan.parent_id)
                ordered = sorted(series, key=lambda node_id: (
                    min(plan.date for plan in series[node_id]), node_id,
                ))
                for position, node_id in enumerate(ordered):
                    teams = sorted(series[node_id][0].teams)
                    yield _group_record(
                        sport, "series", node_id, phase_id, position, season,
                        series[node_id], phase=phase, teams=teams,
                    )


def _soccer_groups(plans: tuple[GamePlan, ...]) -> Iterator[Record]:
    """Yield League, Season and Month nodes spanning all scoped Soccer games."""
    by_league = _group(plans, lambda plan: plan.league)
    unknown = set(by_league) - set(SOCCER_LEAGUES)
    if unknown:
        raise ValueError(f"unsupported Soccer leagues {sorted(unknown)}")
    leagues = [league for league in SOCCER_LEAGUES if league in by_league]
    for position, league in enumerate(leagues):
        league_plans = by_league[league]
        yield _group_record("soccer", "league", league, "soccer", position,
                            None, league_plans, league=league)
        by_season = _group(league_plans, lambda plan: plan.season)
        seasons = sorted(by_season, key=lambda season: (
            min(plan.date for plan in by_season[season]), season,
        ))
        for season_position, season in enumerate(seasons):
            season_id = f"{league}/{season}"
            season_plans = by_season[season]
            yield _group_record("soccer", "season", season_id, league, season_position,
                                season, season_plans, league=league)
            months = _group(season_plans, lambda plan: plan.date[:7])
            for month_position, month in enumerate(sorted(months)):
                yield _group_record("soccer", "month", f"{season_id}/{month}", season_id,
                                    month_position, season, months[month], league=league,
                                    month=month)


@dataclass(frozen=True, slots=True)
class _Node:
    node_id: str
    node_type: str
    parent_id: str | None
    position: int
    game_id: str | None
    period: int | None
    segment_ordinal: int | None


class Integrity:
    """Collect hierarchy identities and raise unless they form one complete tree."""

    def __init__(self, sport: str) -> None:
        self.sport = sport
        self.child_types = schema.child_types(sport)
        self.nodes: dict[str, _Node] = {}

    def add(self, record: Record) -> None:
        """Record one hierarchy node after validating its local identity fields."""
        meta = record.meta
        node_id = meta.get("node_id")
        node_type = meta.get("node_type")
        if record.sport != self.sport:
            raise ValueError(f"{record.doc_id}: node sport differs from the hierarchy sport")
        if record.doc_type not in self.child_types or node_type != record.doc_type:
            raise ValueError(f"{record.doc_id}: inconsistent hierarchy node type")
        if node_id != record.doc_id:
            raise ValueError(f"{record.doc_id}: node_id does not match its document ID")
        if node_id in self.nodes:
            raise ValueError(f"duplicate hierarchy node ID {node_id!r}")
        position = meta.get("position")
        if not isinstance(position, int) or isinstance(position, bool) or position < 0:
            raise ValueError(f"{node_id}: position must be a non-negative integer")
        self.nodes[node_id] = _Node(
            node_id=node_id,
            node_type=node_type,
            parent_id=meta.get("parent_id"),
            position=position,
            game_id=record.game_id,
            period=meta.get("period"),
            segment_ordinal=meta.get("segment_ordinal"),
        )

    def validate(self) -> None:
        """Raise unless the collected nodes form one complete hierarchy."""
        roots = [node for node in self.nodes.values() if node.node_type == "root"]
        if len(roots) != 1:
            raise ValueError(f"hierarchy has {len(roots)} root nodes, expected one")
        if roots[0].node_id != self.sport:
            raise ValueError("the hierarchy root ID does not match its sport")
        if roots[0].parent_id is not None:
            raise ValueError("the hierarchy root has a parent")

        children: dict[str, list[_Node]] = {}
        for node in self.nodes.values():
            if node.node_type == "root":
                continue
            parent = self.nodes.get(node.parent_id or "")
            if parent is None:
                raise ValueError(f"{node.node_id}: parent {node.parent_id!r} does not exist")
            if node.node_type not in self.child_types[parent.node_type]:
                raise ValueError(
                    f"{node.node_id}: {parent.node_type} cannot parent {node.node_type}"
                )
            children.setdefault(parent.node_id, []).append(node)
            self._validate_temporal_id(node)

        for parent_id, siblings in children.items():
            positions = sorted(node.position for node in siblings)
            if positions != list(range(len(siblings))):
                raise ValueError(f"{parent_id}: child positions are not unique and contiguous")

    @staticmethod
    def _validate_temporal_id(node: _Node) -> None:
        """Raise unless a Period or Segment ID agrees with its metadata."""
        if node.node_type == "period":
            expected = f"{node.game_id}#p{node.period}"
            parent_id = node.game_id
        elif node.node_type == "segment":
            expected = f"{node.game_id}#p{node.period}#s{node.segment_ordinal}"
            parent_id = f"{node.game_id}#p{node.period}"
        else:
            return
        if node.parent_id != parent_id:
            raise ValueError(f"{node.node_id}: temporal metadata implies parent {parent_id!r}")
        if node.node_id != expected:
            raise ValueError(f"{node.node_id}: temporal metadata implies {expected!r}")


def _record(doc_id: str, doc_type: str, sport: str, season: str | None,
            game_id: str | None, text: str = "", **meta) -> Record:
    """Return one hierarchy record with its identity fields populated."""
    return Record(
        doc_id=doc_id,
        doc_type=doc_type,
        text=text,
        sport=sport,
        season=season,
        game_id=game_id,
        meta={"node_id": doc_id, "node_type": doc_type, **meta},
    )


def _group_record(sport: str, node_type: str, node_id: str, parent_id: str,
                  position: int, season: str | None, plans: Iterable[GamePlan], **meta) -> Record:
    """Return a grouping node spanning the dates of its descendant games."""
    dates = [plan.date for plan in plans]
    return _record(
        node_id, node_type, sport, season, None,
        parent_id=parent_id,
        position=position,
        date_range={"start": min(dates), "end": max(dates)},
        **meta,
    )


def _group(plans: Iterable[GamePlan], key) -> dict[str, list[GamePlan]]:
    """Group plans without changing their order within a group."""
    grouped: dict[str, list[GamePlan]] = {}
    for plan in plans:
        grouped.setdefault(key(plan), []).append(plan)
    return grouped

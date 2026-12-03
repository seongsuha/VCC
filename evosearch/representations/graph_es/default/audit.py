"""Streaming private transformation evidence and compact build verification."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

from evosearch.ingest import identity
from evosearch.ingest.records import Record
from . import parser
from .dedup import policy_version
from .events import Canonicalization, GameExtraction

#: Private source, accepted-action and canonical-membership evidence.
STREAMS = ("source_captions.jsonl", "action_occurrences.jsonl", "event_membership.jsonl")
SUMMARY = "default_graph_audit.json"


def contract_for(sport: str) -> dict:
    """Return the sport's declared parser and matching contract."""
    if sport == "basketball":
        return {"parser": parser.contract(), "matching_version": policy_version(sport)}
    if sport == "soccer":
        from . import soccer_parser
        return {"sport": sport, "parser": soccer_parser.contract(),
                "matching_version": policy_version(sport)}
    raise ValueError(f"unsupported Default Graph sport {sport!r}")


class Audit:
    """Write one deriving pass's evidence and publish completion only after all games pass."""

    def __init__(self, out: Path, contract: dict[str, Any]) -> None:
        self.out = out
        self.contract = contract
        self.execution = asdict(identity.execution_in(out))
        self.sport = self.execution["sport"]
        if contract != contract_for(self.sport):
            raise ValueError("Default Graph derivation contract disagrees with its sport")
        self.counts = Counter(dict.fromkeys((
            "games", "source_windows", "captioned_windows", "failed_windows",
            "captions_with_actions", "events_captions", "partial_captions", "unparsed_captions",
            "no_supported_event_captions", "occurrences", "canonical_events",
            "duplicates", "unresolved_participants", "ambiguous_occurrences", "crossing_matches",
            "player_nodes", "forward_connections", "inverse_connections"), 0))
        if self.sport == "soccer":
            self.counts.update(video_games=0, no_video_games=0)
        self.by_league_season: dict[str, Counter] = {}
        self.identity_statuses: Counter[str] = Counter()
        self.documents: Counter[str] = Counter()
        self.unavailable: Counter[str] = Counter()
        self.by_season: dict[str, Counter] = {}
        self.action_kinds: Counter[str] = Counter()
        self.skips: Counter[str] = Counter()
        self.stack = ExitStack()
        self.streams = {}

    def __enter__(self) -> Audit:
        self._summary(complete=False)
        try:
            for name in STREAMS:
                handle = self.stack.enter_context((self.out / name).open("wb"))
                self.streams[name] = {"handle": handle, "digest": hashlib.sha256(),
                                      "rows": 0, "bytes": 0}
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stack.__exit__(*exc)

    def _write(self, name: str, value: dict[str, Any]) -> None:
        raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        stream = self.streams[name]
        stream["handle"].write(raw)
        stream["digest"].update(raw)
        stream["rows"] += 1
        stream["bytes"] += len(raw)

    def document(self, record: Record) -> None:
        """Count an unchanged document emitted by derive."""
        self.documents[record.doc_type] += 1

    def game(self, extracted: GameExtraction, canonical: Canonicalization,
             topology: dict[str, int]) -> None:
        """Persist validated source, extraction and partition evidence for one game."""
        source = extracted.source
        if (source != canonical.source or topology["event_nodes"] != len(canonical.events)
                or source.sport != self.sport):
            raise ValueError("audit graph and extraction name different canonical inputs")
        if source.source_windows != len(source.clips) + len(source.unavailable):
            raise ValueError("source window coverage does not balance")
        if tuple(item.source for item in extracted.clips) != source.clips:
            raise ValueError("validated extractions do not cover the ordered source captions")
        self.counts.update(games=1, source_windows=source.source_windows,
                           captioned_windows=len(source.clips), failed_windows=len(source.unavailable),
                           captions_with_actions=sum(bool(item.actions) for item in extracted.clips),
                           canonical_events=len(canonical.events))
        for key in ("occurrences", "duplicates", "events_captions", "partial_captions", "unparsed_captions",
                    "no_supported_event_captions", "unresolved_participants", "ambiguous_occurrences", "crossing_matches"):
            self.counts[key] += canonical.audit[key]
        for key in ("player_nodes", "forward_connections", "inverse_connections"):
            self.counts[key] += topology[key]
        season = self.by_season.setdefault(source.season, Counter())
        season.update(games=1, source_windows=source.source_windows,
                      captioned_windows=len(source.clips), failed_windows=len(source.unavailable),
                      occurrences=canonical.audit["occurrences"], canonical_events=len(canonical.events),
                      duplicates=canonical.audit["duplicates"])
        if self.sport == "soccer":
            availability = "video_games" if source.has_video else "no_video_games"
            self.counts[availability] += 1
            scoped = self.by_league_season.setdefault(f"{source.league}/{source.season}", Counter())
            scoped.update(games=1, source_windows=source.source_windows,
                          captioned_windows=len(source.clips), failed_windows=len(source.unavailable),
                          occurrences=canonical.audit["occurrences"], canonical_events=len(canonical.events),
                          duplicates=canonical.audit["duplicates"])
            scoped[availability] += 1
            self.identity_statuses.update(person.resolution for clip in extracted.clips
                                          for action in clip.actions for person in action.participants)
        for item in extracted.clips:
            season[item.status + "_captions"] += 1
            self.action_kinds.update(action.kind for action in item.actions)
            self.skips.update(issue.reason for issue in item.issues)
            self._write(STREAMS[0], {"status": "captioned", **asdict(item.source)})
            self._write(STREAMS[1], {
                "game_id": source.game_id, "clip_id": item.source.clip_id,
                "status": item.status, "context": asdict(item.context),
                "issues": [asdict(issue) for issue in item.issues],
                "actions": [{"occurrence_id": action.occurrence_id, "ordinal": action.ordinal,
                             "kind": action.kind, "caption": action.caption,
                             "participants": [asdict(person) for person in action.participants],
                             "play_types": action.play_types, "details": asdict(action.details),
                             "anchor": asdict(action.anchor),
                             "evidence_spans": [asdict(span) for span in action.evidence_spans],
                             "evidence_quotes": action.evidence_quotes} for action in item.actions]})
        for item in source.unavailable:
            self.unavailable[item.status] += 1
            self._write(STREAMS[0], {"game_id": source.game_id, **asdict(item)})
        for occurrence_id, event_id in canonical.membership:
            self._write(STREAMS[2], {"game_id": source.game_id, "occurrence_id": occurrence_id,
                                    "event_id": event_id})

    def finish(self) -> None:
        """Close evidence streams and mark a balanced transformation complete."""
        for stream in self.streams.values():
            stream["handle"].flush()
        problems = _balance(dict(self.counts), self._streams())
        if problems:
            raise ValueError("; ".join(problems))
        self.stack.close()
        self._summary(complete=True)

    def _streams(self) -> dict[str, dict[str, Any]]:
        return {name: {"rows": stream["rows"], "bytes": stream["bytes"],
                       "sha256": stream["digest"].hexdigest()}
                for name, stream in self.streams.items()}

    def _summary(self, *, complete: bool) -> None:
        value = {"version": 3 if self.sport == "soccer" else 2,
                 "complete": complete, "execution": self.execution,
                 "contract": self.contract, "counts": dict(self.counts),
                 "documents": dict(self.documents), "unavailable_statuses": dict(self.unavailable),
                 "by_season": {season: dict(counts) for season, counts in self.by_season.items()},
                 "actions_by_kind": dict(self.action_kinds), "skips_by_reason": dict(self.skips),
                 "streams": self._streams()}
        if self.sport == "soccer":
            value.update(by_league_season={key: dict(counts) for key, counts in self.by_league_season.items()},
                         identity_statuses=dict(self.identity_statuses))
        (self.out / SUMMARY).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _balance(counts: dict[str, int], streams: dict[str, dict]) -> list[str]:
    equations = (
        (counts["source_windows"], counts["captioned_windows"] + counts["failed_windows"]),
        (counts["captioned_windows"], sum(counts[status + "_captions"]
                                         for status in ("events", "partial", "unparsed", "no_supported_event"))),
        (counts["captions_with_actions"], counts["events_captions"] + counts["partial_captions"]),
        (counts["occurrences"], counts["canonical_events"] + counts["duplicates"]),
        (counts["forward_connections"], counts["inverse_connections"]),
        (streams[STREAMS[0]]["rows"], counts["source_windows"]),
        (streams[STREAMS[1]]["rows"], counts["captioned_windows"]),
        (streams[STREAMS[2]]["rows"], counts["occurrences"]),
    )
    if "video_games" in counts:
        equations += ((counts["games"], counts["video_games"] + counts["no_video_games"]),)
    if any(type(value) is not int or value < 0 for value in counts.values()):
        return ["Default Graph audit counts must be nonnegative integers"]
    return ["Default Graph audit coverage or graph counts do not balance"] if any(
        left != right for left, right in equations) else []


def verify(out: Path) -> list[str]:
    """Check immutable completion, ownership, counts and file sizes without rescanning streams."""
    try:
        value = json.loads((out / SUMMARY).read_text())
        execution = asdict(identity.execution_in(out))
        expected_version = 3 if execution["sport"] == "soccer" else 2
        if value["version"] != expected_version or value["complete"] is not True:
            return ["Default Graph extraction audit is incomplete"]
        if value["execution"] != execution:
            return ["Default Graph audit belongs to a different build execution"]
        contract = value["contract"]
        if contract != contract_for(execution["sport"]):
            return ["Default Graph parser or matching contract is incompatible"]
        counts, streams = value["counts"], value["streams"]
        problems = _balance(counts, streams)
        if execution["sport"] == "soccer":
            grouped = value["by_league_season"]
            for key in ("games", "source_windows", "captioned_windows", "failed_windows",
                        "occurrences", "canonical_events", "duplicates", "video_games", "no_video_games"):
                if sum(group.get(key, 0) for group in grouped.values()) != counts[key]:
                    problems.append(f"Soccer audit league/season counts disagree: {key}")
            statuses = value["identity_statuses"]
            if set(statuses) - {"resolved", "unknown", "ambiguous"}:
                problems.append("Soccer audit has an unknown identity-resolution state")
            if statuses.get("unknown", 0) + statuses.get("ambiguous", 0) != counts["unresolved_participants"]:
                problems.append("Soccer audit unresolved participant counts disagree")
        for name in STREAMS:
            entry = streams[name]
            if not (out / name).is_file() or (out / name).stat().st_size != entry["bytes"]:
                problems.append(f"Default Graph audit stream is missing or incomplete: {name}")
            if (not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64
                    or type(entry["bytes"]) is not int or entry["bytes"] < 0):
                problems.append(f"Default Graph audit stream receipt is invalid: {name}")
        from evosearch.ingest import derived

        first = json.loads((out / derived.MANIFEST_FILE).read_text())
        expected = {**value["documents"], "event": counts["canonical_events"],
                    "player": counts["player_nodes"]}
        if {k: v for k, v in expected.items() if v} != first["records"]:
            problems.append("Default Graph audit counts disagree with derived records")
        return problems
    except (OSError, ValueError, TypeError, KeyError) as error:
        return [f"Default Graph audit cannot be verified: {error}"]

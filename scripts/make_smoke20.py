#!/usr/bin/env python3
"""Regenerate configs/scopes/smoke20.json — the twenty-game test fixture.

Twenty *scattered* games would be a bad fixture. A season rollup would have nothing to roll up,
a graph would have no repeated matchups, and a timeline would have no continuity — so a
representation could fail on the fixture for reasons that say nothing about the representation.

So the fixture is one team's densest twenty-game run: contiguous, one season, one team on every
game, and therefore structurally complete at every granularity the four representations care
about. The selection is deterministic — shortest calendar span, ties broken by season then team
name — so re-running this reproduces the same twenty games.

    python scripts/make_smoke20.py --video-mode oracle --game-set 18-19_to_22-23 [--write]

The games are chosen from that mode's corpus of that game set.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
from pathlib import Path

from evosearch.corpus import MANIFEST_DIR, VIDEO_MODES, CorpusSpec, resolve_root

WINDOW = 20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write the manifest")
    parser.add_argument("--video-mode", required=True, choices=VIDEO_MODES,
                        help="whose corpus the games are read from")
    parser.add_argument("--game-set", required=True,
                        help="which of that mode's corpora, e.g. 18-19_to_22-23")
    args = parser.parse_args()

    corpus = CorpusSpec("basketball", args.video_mode,
                        resolve_root(args.video_mode, "basketball", args.game_set))
    by_team: dict[tuple[str, str], list] = collections.defaultdict(list)
    for game in corpus.games():
        info = game.info
        for team in (info["team1"], info["team2"]):
            by_team[(game.season, team)].append((info["date"], game.game_id))

    candidates = []
    for (season, team), rows in by_team.items():
        rows.sort()
        for start in range(len(rows) - WINDOW + 1):
            window = rows[start:start + WINDOW]
            span = (datetime.date.fromisoformat(window[-1][0])
                    - datetime.date.fromisoformat(window[0][0])).days
            candidates.append((span, season, team, window))
    span, season, team, window = min(candidates, key=lambda c: (c[0], c[1], c[2]))

    manifest = {
        "name": "smoke20",
        "purpose": "test fixture — a structurally complete twenty-game subset",
        "selection": f"the densest {WINDOW}-game run for one team in one season, "
                     f"chosen deterministically by shortest calendar span",
        "season": season,
        "team": team,
        "date_range": [window[0][0], window[-1][0]],
        "span_days": span,
        "games": [game_id for _, game_id in window],
    }

    print(f"{team}, {season}: {window[0][0]} → {window[-1][0]} ({span} days, {WINDOW} games)")
    print("  " + " ".join(manifest["games"]))

    path = MANIFEST_DIR / "smoke20.json"
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"\nwrote {path}")
    else:
        print(f"\n(dry run — pass --write to update {path})")


if __name__ == "__main__":
    main()

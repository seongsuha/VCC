"""Render the Default Graph corpus description to a new file."""

from __future__ import annotations

import argparse
from pathlib import Path

from evosearch.representations.graph_es.default.prompts import CORPUS_DESCRIPTION
from evosearch.representations.graph_es.default.soccer_prompts import CORPUS_DESCRIPTION as SOCCER_DESCRIPTION


def render(sport: str, video_mode: str) -> str:
    """Return the Default Graph description for the explicitly selected sport."""
    descriptions = {"basketball": CORPUS_DESCRIPTION, "soccer": SOCCER_DESCRIPTION}
    if sport not in descriptions or video_mode != "default":
        raise ValueError("graph_es in default video mode requires Basketball or Soccer")
    return descriptions[sport]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sport", required=True, choices=["basketball", "soccer"])
    parser.add_argument("--video-mode", required=True, choices=["default"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as output:
        output.write(render(args.sport, args.video_mode) + "\n")


if __name__ == "__main__":
    main()

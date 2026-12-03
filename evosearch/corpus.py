"""`CorpusSpec` — the single place that knows where corpus files are.

**One root per video mode.** The mode says what a clip's text is:

    oracle    the clip's recorded event captions
    default   one caption per clip, generated offline from its frames

Each mode has its own root, and that root is everything a solver in that mode may see — the
documents, the clips and the metadata. The principle is:

    Everything under a mode's root is available to any representation in that mode.
    Nothing outside it is.

A second path into another tree would only exist to re-admit something the root deliberately
leaves out, which is the thing that principle forbids. In particular a Default build never reads
the Oracle root: the Oracle tree's event captions are what Default exists to do without.

The roots are named in `configs/corpora.yaml`, by mode, sport and game set — the seasons a corpus
holds, each its own copy — and resolved once, by whoever starts a build or a run. A `CorpusSpec` is
given the resolved root rather than looking it up, so editing that file cannot move a build or a run
that has already recorded where its corpus is.

**A root inside the project is recorded relative to it** (`recorded_root`), and joined back to the
project wherever it is read (`in_project`). The project's absolute path is not the same on every
host, so an absolute record made on one would name a folder another does not have.

**A corpus describes itself.** What the agent is told about a corpus lives beside that corpus, one
file per representation in `<root>.descriptions/` — see `descriptions_root` — so a corpus of four
seasons, a smoke subset or a Default corpus each says what is true of it, and no code changes when a
corpus does.

**The records of how the corpus was assembled sit beside it**, in `<root>.support/audit/` — see
`support_root`. They are not evidence, and nothing that builds or runs a representation reads them.

**What the corpus's builders recorded and no agent may read sits beside it too**, in
`<root>.internal/` — see `internal_root`: each clip's video path, source path and player map.

A `CorpusSpec` is handed to a candidate's `sources()`. A path on it to files that candidate must not
read is a hazard with no upside.

Sport is a parameter throughout, and the corpora for different sports are not built alike, so
nothing here may assume a uniform shape across them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Iterator

__all__ = ["CorpusSpec", "Game", "Entity", "VIDEO_MODES", "CORPORA_FILE", "resolve_root",
           "in_project", "recorded_root", "season_span", "DESCRIPTIONS", "DESCRIPTIONS_SUFFIX",
           "descriptions_root", "description", "SUPPORT_SUFFIX", "AUDIT_DIR", "support_root", "INTERNAL_SUFFIX", "internal_root",
           "clips_internal"]

#: What a clip's text can be. See the module docstring.
VIDEO_MODES = ("oracle", "default")

#: The project folder. A corpus root named relative to it is joined to it.
PROJECT = Path(__file__).resolve().parent.parent

#: Where each corpus root is named, by mode, sport and game set.
CORPORA_FILE = PROJECT / "configs" / "corpora.yaml"

#: The Soccer leagues, in the order they are shown.
SOCCER_LEAGUES = ("EPL", "LaLiga")

#: Where a named scope's games are listed, one manifest per scope. In the project rather than the
#: corpus, because a scope is a choice of what to build rather than a part of the corpus.
MANIFEST_DIR = PROJECT / "configs" / "scopes"


#: The name a corpus's descriptions go by where they are copied: `target_corpus/descriptions/`.
DESCRIPTIONS = "descriptions"

#: A corpus's descriptions folder is its root's path with this added: `….descriptions`.
DESCRIPTIONS_SUFFIX = ".descriptions"


def descriptions_root(root: Path | str) -> Path:
    """The folder beside a corpus root that holds what the agent is told about that corpus, one file
    per representation.

    Outside the root so that the corpus holds evidence only: an agent that reads the root's files
    does not come across descriptions written for other representations.
    """
    return Path(f"{in_project(root)}{DESCRIPTIONS_SUFFIX}")


def description(root: Path | str, name: str) -> tuple[str, str]:
    """`<root>.descriptions/<name>.txt` as the agent reads it, and the file's SHA-256.

    Raises when the corpus holds no description for `name`: a representation never describes a
    corpus in words of its own.
    """
    import hashlib

    path = descriptions_root(root) / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"the corpus at {root} has no {path.name} in {path.parent}, so the "
                                f"agent cannot be told what is in it; write it with "
                                f"scripts/write_corpus_descriptions.py, or for Graph and "
                                f"Hierarchy their own scripts/write_*_description.py")
    data = path.read_bytes()
    return data.decode().removesuffix("\n"), hashlib.sha256(data).hexdigest()


#: A corpus's support folder is its root's path with this added: `…/basketball.support`.
SUPPORT_SUFFIX = ".support"

#: The folder in a support folder holding the records of how the corpus was assembled. Nothing that
#: builds or runs a representation reads it.
AUDIT_DIR = "audit"


def support_root(root: Path | str) -> Path:
    """The folder beside a corpus root that holds what no research tool reads about it: the records
    of how the corpus was assembled.

    Outside the root on purpose: the `shell` tool refuses absolute paths and `..`, so no research
    tool reaches it, and nothing that enumerates a corpus reads it.
    """
    return Path(f"{in_project(root)}{SUPPORT_SUFFIX}")


#: A corpus's internal store is its root's path with this added: `…/18-19_to_22-23.internal`.
INTERNAL_SUFFIX = ".internal"


def internal_root(root: Path | str) -> Path:
    """The folder beside a corpus root that holds what its builders recorded and no agent may read,
    at the root's own relative paths.

    Outside the root for the same reason as `support_root`.
    """
    return Path(f"{in_project(root)}{INTERNAL_SUFFIX}")


def clips_internal(root: Path | str, game: Game) -> Path:
    """`game`'s `clips_internal.json` in the internal store of the corpus at `root`: each of its
    clips' source path, player map and event possession times, keyed by window id."""
    clips = game.files["clips_metadata"].relative_to(in_project(root))
    return internal_root(root) / clips.with_name("clips_internal.json")


def season_span(seasons: Iterable[str], quote: str = "") -> str:
    """Seasons as a description names them: `18-19 through 21-22` when they run without a gap,
    `19-20` alone, and `18-19, 20-21 and 22-23` otherwise. Each is wrapped in `quote`. Raises for
    no seasons, or one not written `YY-YY` with the second year the first's next."""
    ordered = sorted(set(seasons))
    if not ordered:
        raise ValueError("there are no seasons to name")
    starts = []
    for season in ordered:
        first, _, second = season.partition("-")
        if not (len(first) == len(second) == 2 and first.isdigit() and second.isdigit()
                and int(second) == (int(first) + 1) % 100):
            raise ValueError(f"season {season!r} is not written YY-YY")
        starts.append(int(first))
    named = [f"{quote}{season}{quote}" for season in ordered]
    if len(named) == 1:
        return named[0]
    if starts == list(range(starts[0], starts[0] + len(starts))):
        return f"{named[0]} through {named[-1]}"
    return f"{', '.join(named[:-1])} and {named[-1]}"


def in_project(path: Path | str) -> Path:
    """`path` as an absolute path: itself when absolute, otherwise joined to the project folder.

    Never resolved, so a root reached through the project's `data/` link is read through it.
    """
    path = Path(path)
    return path if path.is_absolute() else PROJECT / path


def recorded_root(root: Path | str) -> str:
    """`root` as a build or a run records it: relative to the project folder when inside it,
    absolute otherwise. `in_project` reads it back."""
    root = Path(root)
    return str(root.relative_to(PROJECT)) if root.is_relative_to(PROJECT) else str(root)


def resolve_root(video_mode: str, sport: str, game_set: str, corpora: Path = CORPORA_FILE) -> Path:
    """The corpus root `corpora` names for this mode, sport and game set, as an absolute path.

    Raises when the mode is unknown, when the file names no root for it, or when the root it names
    is not a directory. Called once by whoever starts a build or a run; everything after that is
    handed the path this returned.
    """
    import yaml

    if video_mode not in VIDEO_MODES:
        raise ValueError(f"video_mode {video_mode!r} is not one of {VIDEO_MODES}")
    named = ((yaml.safe_load(corpora.read_text()) or {}).get(video_mode) or {}).get(sport) or {}
    if game_set not in named or not named[game_set]:
        raise KeyError(f"{corpora} names no {video_mode} corpus root for {sport} {game_set}")
    root = in_project(named[game_set])
    if not root.is_dir():
        raise FileNotFoundError(f"{corpora} names {root} for {video_mode}/{sport}/{game_set}, which "
                                f"is not a directory")
    return root


@dataclass(frozen=True, slots=True)
class Game:
    """One game, with its files already resolved to absolute paths."""

    game_id: str
    season: str
    league: str
    sport: str
    files: dict[str, Path]
    _info_path: Path

    @property
    def info(self) -> dict[str, Any]:
        """game_info.json: date, team1/team2, scores, season, season_type.

        Read on demand — there are thousands of these, and iterating for one field should not load
        them all. In a basketball game `team1`/`team2` carry no venue meaning, and anything inferring
        home/away from field order is wrong; in a soccer game `team1` is the home team.
        """
        return json.loads(self._info_path.read_text())

    @property
    def teams(self) -> list[str]:
        info = self.info
        return [info["team1"], info["team2"]]


@dataclass(frozen=True, slots=True)
class Entity:
    """A player-season or team-season, holding that season's aggregate stats."""

    entity_type: str          # "player" | "team"
    entity_id: str
    season: str
    sport: str
    files: dict[str, Path]
    _info_path: Path
    #: The league this record's document ids name: its own league in a corpus of several leagues,
    #: where one player can hold a season record in each; None in a corpus of one league.
    id_league: str | None

    @property
    def info(self) -> dict[str, Any]:
        """entity_info.json: entity_name, games_played, the team (team_name) or teams (teams), and
        merged_from if merged."""
        return json.loads(self._info_path.read_text())

    @property
    def name(self) -> str:
        return self.info["entity_name"]


class CorpusSpec:
    """One mode's corpus, iterated, optionally narrowed to a scope.

        CorpusSpec(sport, mode, root)                              every game
        CorpusSpec(sport, mode, root, scope="smoke20")             a manifest in configs/scopes/
        CorpusSpec(sport, mode, root, scope={"seasons": ["18-19"]})  one season
        CorpusSpec(sport, mode, root, scope={"games": ["22597"]})    an explicit list

    `root` is the resolved root — see `resolve_root` — or one relative to the project, which is
    joined to it. It is required rather than looked up here, so a spec is always about the corpus
    its caller recorded.

    Scope narrows games. Season-level entities follow: an entity is in scope when its season is
    one of the scoped games' seasons, so a subset never leaves a game without the season stats
    that describe its players.
    """

    def __init__(self, sport: str, video_mode: str, root: Path | str, scope: Any = None) -> None:
        if video_mode not in VIDEO_MODES:
            raise ValueError(f"video_mode {video_mode!r} is not one of {VIDEO_MODES}")
        self.sport = sport
        self.video_mode = video_mode
        self.root = in_project(root)
        self.scope = scope

        if not (self.root / "metadata.json").is_file():
            raise FileNotFoundError(f"no metadata.json in the {video_mode} corpus root {self.root}")

    # ── metadata ──────────────────────────────────────────────────────────────

    @cached_property
    def metadata(self) -> dict[str, Any]:
        return json.loads((self.root / "metadata.json").read_text())

    @property
    def leagues(self) -> list[str]:
        """The corpus's leagues. A corpus of one names it as `league`; a corpus of several names
        them as `leagues` and keys its season sections by league. Raises for neither or both."""
        if ("league" in self.metadata) == ("leagues" in self.metadata):
            raise ValueError(f"{self.root}/metadata.json must name either league or leagues")
        return [self.metadata["league"]] if "league" in self.metadata else self.metadata["leagues"]

    def _season_sections(self, section: str) -> Iterator[tuple[str | None, dict[str, Any]]]:
        """`(league for the document ids, {entity_id: {season: files}})` for each league's part of a
        season section: the whole section, with no league, in a corpus of one."""
        leagues = self.leagues
        if "league" in self.metadata:
            yield None, self.metadata[section]
            return
        by_league = self.metadata[section]
        if set(by_league) != set(leagues):
            raise ValueError(f"{section} is keyed by {sorted(by_league)}, not the corpus's leagues "
                             f"{sorted(leagues)}")
        yield from by_league.items()

    # ── scope ─────────────────────────────────────────────────────────────────

    @cached_property
    def scoped_game_ids(self) -> list[str]:
        """The game ids this spec covers, in metadata order."""
        every = list(self.metadata["games"])
        if self.scope is None:
            return every

        if isinstance(self.scope, str):
            manifest_path = MANIFEST_DIR / f"{self.scope}.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"no scope manifest at {manifest_path}")
            selector: Any = json.loads(manifest_path.read_text())
        else:
            selector = self.scope

        if isinstance(selector, list):
            selector = {"games": selector}
        if not isinstance(selector, dict):
            raise TypeError(f"scope must be a name, a list of game ids, or a dict: {selector!r}")

        wanted = list(every)
        if "games" in selector:
            requested = [str(g) for g in selector["games"]]
            missing = [g for g in requested if g not in self.metadata["games"]]
            if missing:
                raise KeyError(f"scope names {len(missing)} games not in the corpus: {missing[:5]}")
            wanted = requested
        if "seasons" in selector:
            seasons = set(selector["seasons"])
            wanted = [g for g in wanted if self.metadata["games"][g]["season"] in seasons]
        return wanted

    @cached_property
    def scoped_seasons(self) -> set[str]:
        return {self.metadata["games"][g]["season"] for g in self.scoped_game_ids}

    def narrowed(self, scope: Any) -> "CorpusSpec":
        """A copy of this spec restricted to `scope`."""
        return CorpusSpec(self.sport, self.video_mode, self.root, scope=scope)

    # ── iteration ─────────────────────────────────────────────────────────────

    def games(self) -> Iterator[Game]:
        for game_id in self.scoped_game_ids:
            entry = self.metadata["games"][game_id]
            files = {k: self.root / v for k, v in entry.items()
                     if k not in ("season", "league")}
            yield Game(game_id=game_id, season=entry["season"], league=entry["league"],
                       sport=self.sport, files=files, _info_path=files["game_info"])

    def game(self, game_id: str) -> Game:
        entry = self.metadata["games"][game_id]
        files = {k: self.root / v for k, v in entry.items() if k not in ("season", "league")}
        return Game(game_id=game_id, season=entry["season"], league=entry["league"],
                    sport=self.sport, files=files, _info_path=files["game_info"])

    def _entities(self, section: str, entity_type: str) -> Iterator[Entity]:
        seasons = self.scoped_seasons
        for id_league, by_entity in self._season_sections(section):
            for entity_id, by_season in by_entity.items():
                for season, entry in by_season.items():
                    if season not in seasons:
                        continue
                    files = {k: self.root / v for k, v in entry.items()}
                    yield Entity(entity_type=entity_type, entity_id=entity_id, season=season,
                                 sport=self.sport, files=files, _info_path=files["entity_info"],
                                 id_league=id_league)

    def season_players(self) -> Iterator[Entity]:
        yield from self._entities("season_players", "player")

    def season_teams(self) -> Iterator[Entity]:
        yield from self._entities("season_teams", "team")

    # ── identity ──────────────────────────────────────────────────────────────

    def fingerprint(self) -> str:
        """A hash of the path, size and modification time of every file in scope, and of metadata.

        A metadata fingerprint, not a content digest: it changes when a file is added, removed,
        resized or touched, and two corpora with the same fingerprint are not thereby known to hold
        the same bytes.
        """
        import hashlib

        paths = {self.root / "metadata.json"}
        for game in self.games():
            paths.update(game.files.values())
        for entity in (*self.season_players(), *self.season_teams()):
            paths.update(entity.files.values())
        digest = hashlib.sha256()
        for path in sorted(paths):
            stat = path.stat()
            digest.update(f"{path.relative_to(self.root)}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
                          .encode())
        return digest.hexdigest()

    # ── counts, for verification ──────────────────────────────────────────────

    def counts(self) -> dict[str, int]:
        return {
            "games": len(self.scoped_game_ids),
            "season_players": sum(1 for _ in self.season_players()),
            "season_teams": sum(1 for _ in self.season_teams()),
        }

    def __repr__(self) -> str:
        scope = "all" if self.scope is None else repr(self.scope)
        return (f"CorpusSpec(sport={self.sport!r}, video_mode={self.video_mode!r}, scope={scope}, "
                f"games={len(self.scoped_game_ids)})")

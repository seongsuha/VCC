"""One game's scoring, rebuilt against its box score: a `game_flow` tool over the parent's tables.

The captions' names are the weakest thing in the corpus: they name a star, a player from another
season or the defender for someone else's basket, so a player's points in a stretch counted from the
`player` column can be far from what his box score allows — a season's caption 3-pointers for one
shooter came out with a make rate a tenth of his box score's. Questions about a stretch of one game — a run,
a comeback, the minutes after a lead peaked or a player left, who scored in it — were answered from
those names and from a scoreboard column the agent had to walk itself with window functions.

This candidate leaves the build alone and adds one query-time tool. For one game it reads the play
rows and the per-period box score from the parent's database and rebuilds the scoring: the
scoreboard readings kept are the longest run that never goes down and stays inside the box score's
running total at each period's end; each change is matched to the made baskets the captions tell
(the caption's team preferred), and what is left is logged as uncaptioned scoring at the clock it
was first seen, so every period's points equal the box score's. Each basket then goes to the
caption's shooter only while his period line still has such a make (`named`), else to the one
teammate who has (`inferred`), else it lists the teammates who might. The log is numbered, carries
each team's largest lead, first lead, lead changes and runs, and a second call with `start`/`end`
returns one stretch's score change, captioned makes and attempts and points by player. The prompt
names the tool, and the corpus description says when to reach for it.

The rest of this docstring is the parent's.

Every action a caption tells: one play row per shot narrated, with who rebounded, stole, turned it
over, fouled and screened.

The parent's play rows read one shot from each clip caption, but a caption often tells more: a miss
and the putback, a miss, the defensive rebound and the basket at the other end. The second shot was
dropped — mostly made layups, tip-ins and transition baskets, so restricted-area and second-chance
counts came out low. The rebound, steal, turnover and foul a caption names were left in the caption
text, so "what followed his steal" or "who turned it over" meant reading captions one by one. And
when no name stood before the shot (a sentence opening "Gordon then made ..." right after a sentence
ending in a name), the parser fell back on the first name it saw, which was often the defender: made
baskets were credited to the player guarding them.

This build splits each caption at every sentence that tells a shot, so each shot is its own row
(`part` orders them within a window), resolves a surname that opens a sentence, never falls back on
a defender or passer for the shooter, gives a part opening with "He" the previous part's shooter, and
records the actor of each rebound, steal, turnover, foul and screen in its own column, read from the
caption grammar's connectives (`X secured the rebound`, `a foul from X`). The SQL database and tool
are the parent's, loading the new columns with the rest.

The rest of this docstring is the parent's.

Queryable tables: the parsed-play files, also loaded into one read-only SQL database with a tool.

The parent laid every box score and every parsed clip caption out as tab-separated tables, but the
agent could reach them only through `grep` and `awk` by field number: it mistook column numbers,
could not join a play to its box-score line, could not look at the play before or after another, and
spent one turn per filter it refined. This build keeps everything the parent wrote and also loads the
same tables, under the same names and with typed columns, into one SQLite file; a `sql` tool runs a
single read-only SELECT over it — named columns, joins, GROUP BY, and window functions such as LAG
and LEAD for "what happened next" — so one turn answers what took several.

The rest of this docstring is the parent's.

Parsed plays: the line-indexed files, with every clip caption also read into the fields it states.

The line-indexed build (the parent) made box scores one grep away, but a play was still a sentence:
"Jimmy Butler assisted Bam Adebayo, who executed a 2-point dunk from the restricted area during a
cut, using both hands while contested by Julius Randle." Counting a player's corner threes, a team's
restricted-area misses in a quarter, or who assisted whom meant grepping free text whose phrasing
the caption generator varies ("attempted ... Y secured the rebound" is a miss; "2 Pt Made" is a make;
"Gallinari then made" names a player by surname), and the agent spent its turns on regexes.

This build keeps everything the parent wrote and reads each caption once, at build time, into
columns: event kind, shooter (matched against that game's box-score roster, so it carries the box
score's spelling, team and opponent), made/missed, point value, finish, zone, play, move, drive
direction, hand, contest, defender, assister, and the scoreboard oriented to the game's two teams.
Every row keeps the caption it came from. The per-game `plays.tsv` gains these columns, and each
season's plays are also concatenated into one file, so a question over a season or all seasons is one
`awk`.

**Nothing about the values is written here.** The parser knows only the caption grammar's
connectives — `from the ...`, `during a ...`, `contested by ...`, `assisted ...`, a point value. Which
words fill those slots (the zones, finishes, plays, moves) is counted from a sample of the corpus's
own captions before the full pass, kept when frequent, and written to `index/play_vocab.tsv`.

Everything in the tables is parsed from the corpus at build time; the stat columns are the labels the
box-score lines themselves use.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import shutil
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from evosearch.representations.raw_files import RawFiles
from evosearch.representations.raw_files.agent import RawFilesAgent
from evosearch.representations.raw_files.build import TREE
from evosearch.ingest.records import Record
from evosearch.tools.base import Tool, ToolError

INDEX_DIR = "index"
PLAYS_FILE = "plays.tsv"
PLAYS_DIR = "plays"

GAME_COLUMNS = ["date", "season", "season_type", "game_id"]

_ITEM = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(.+?)\s*$")
_PERIOD = re.compile(r"^##\s*Period\s+(\d+)\s*$")


# ── parsing ──────────────────────────────────────────────────────────────────

def _clean(value: Any) -> str:
    return " ".join(str(value if value is not None else "").split())


def _number(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def stat_items(text: str) -> list[tuple[str, int | float]]:
    """`4 points, 3 rebounds` → [("points", 4), ("rebounds", 3)], in the order written."""
    out = []
    for piece in text.split(","):
        found = _ITEM.match(piece)
        if found:
            out.append((found.group(2).strip(), _number(found.group(1))))
    return out


def parse_box(text: str, team_headings: bool) -> list[tuple[int, str, str, list]]:
    """Rows of a per-period box score: `(period, team, name, items)`.

    With `team_headings` (a player sheet) a `### Team` heading names the team of the lines below it
    and `name` is the player; without (a team sheet) the line's own name is the team.
    """
    rows = []
    period = None
    team = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        found = _PERIOD.match(line)
        if found:
            period, team = int(found.group(1)), None
            continue
        if line.startswith("###"):
            team = line.lstrip("#").strip()
            continue
        if line.startswith("#") or ":" not in line or period is None:
            continue
        name, _, rest = line.partition(":")
        name = name.strip()
        if not name:
            continue
        if team_headings:
            if team is None:
                continue
            rows.append((period, team, name, stat_items(rest)))
        else:
            rows.append((period, name, name, stat_items(rest)))
    return rows


def see(columns: dict, items: list) -> None:
    """Record where each stat label sits within one line, so columns follow the corpus's own order."""
    count = max(len(items) - 1, 1)
    for index, (label, _) in enumerate(items):
        entry = columns.setdefault(label, [0.0, 0])
        entry[0] += index / count
        entry[1] += 1


def ordered(columns: dict) -> list[str]:
    """The stat labels seen, ordered by where they usually sit within a line."""
    return sorted(columns, key=lambda k: (columns[k][0] / columns[k][1], k))


def _header(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return _clean(value)


def _write_tsv(path: Path, header: list[str], rows: Iterable[list]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(_fmt(v) for v in row) + "\n")
            count += 1
    os.replace(temporary, path)
    return count


def _mirror(source: Path, target: Path) -> int:
    """The source tree under `target`, file for file: hard links, or copies where linking fails."""
    linked = 0
    for directory, subdirectories, files in os.walk(source):
        relative = Path(directory).relative_to(source)
        (target / relative).mkdir(parents=True, exist_ok=True)
        for name in files:
            origin = Path(directory) / name
            destination = target / relative / name
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            try:
                os.link(origin, destination)
            except OSError:
                shutil.copyfile(origin, destination)
            linked += 1
    return linked


# ── captions: the grammar's connectives; values come from the corpus ──────────

_JERSEY = re.compile(r"\s*\(#\s*\d+\)")
_SPACE = re.compile(r"\s+")
_DELIM = (r"(?=\s*(?:[,.;:!?)]|$)|\s+(?:with|during|using|utilizing|while|but|after|before|on|in|off|"
          r"for|as|and|to|which|that|where|when|leading|resulting|despite|against|contested|"
          r"uncontested|guarded|defended|facing|without|driving|then|by|following|bringing|"
          r"executing|attempting|making|missing|scoring|finishing|from|into|at)\b)")
_FROM = re.compile(r"\bfrom the ((?:[A-Za-z'-]+)(?:\s+[A-Za-z'-]+){0,2}?)" + _DELIM, re.I)
_VALUE = re.compile(r"\b([123])[- ]?(?:point(?:er)?s?|pt)\b|\b(two|three)[- ]point(?:er)?s?\b", re.I)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*")
#: words that end a slot phrase: the caption's own connectives, never a value
STOP = set("""with during using utilizing utilized used while but after before on in off for as to which that
where when leading resulting despite against contested uncontested guarded defended facing without driving
then by following bringing executing attempting making missing scoring finishing from into at his her
their the a an was is were allowing giving and n or who also both successfully""".split())
#: where a finish word sits: after a point value, after `with a`, after `-handed`, before `from the`
_FINISH_ANCHORS = [
    re.compile(r"\b[23][- ]?(?:point(?:er)?|pt)\s+(?:(?:made|missed)\s+)?(?=[A-Za-z])", re.I),
    re.compile(r"\b(?:two|three)-point\s+(?=[A-Za-z])", re.I),
    re.compile(r"\bwith an?\s+(?:[A-Za-z]+-handed\s+)?(?=[A-Za-z])", re.I),
    re.compile(r"\b[A-Za-z]+-handed\s+(?=[A-Za-z])", re.I),
]
_FINISH_BEFORE = re.compile(r"\ban?\s+(?:(?:contested|uncontested)\s+)?([A-Za-z][A-Za-z-]*)\s+(?:shot\s+)?from the\b", re.I)
#: where a play sits: `during a ...`, or what a player `executed`/`set`/`ran`
_PLAY_ANCHORS = [
    re.compile(r"\b(?:during|in|on|off|via|through|out of)\s+(?:a|an)\s+(?=[A-Za-z])", re.I),
    re.compile(r"\b(?:executed|executing|ran|running|set|setting|initiated|initiating|ran)\s+(?:a|an)\s+(?=[A-Za-z])", re.I),
]
#: where a move sits: what a shot was taken `using` or `after`
_MOVE_ANCHORS = [
    re.compile(r"\b(?:using|utilizing|utilized|used|employing|employed|with|after|after executing|following)\s+(?:a|an)\s+(?=[A-Za-z])", re.I),
]
_HAND = re.compile(r"\b([A-Za-z]+)[- ]hand(?:ed|s)?\b", re.I)
_DRIVE = re.compile(r"\bdriv(?:ing|e|es)\s+(?:to\s+(?:the\s+|his\s+)?)?([A-Za-z]+)\b", re.I)


_ARTICLES = {"his", "her", "their", "the", "a", "an", "one", "its"}


def phrases(text: str, at: int, words: int = 4) -> list[str]:
    """The slot phrase starting at `at`, and its prefixes: up to `words` words, stopping at a connective."""
    out, taken = [], []
    pos = at
    for _ in range(words):
        m = _TOKEN.match(text, pos)
        if not m:
            break
        word = m.group(0)
        low = word.lower()
        if low in STOP and taken and low not in ("and", "n"):
            break
        if low in STOP and not taken:
            break
        if re.match(r"[a-z]+-handed$", low):
            pos = m.end()
            pos += len(text[pos:]) - len(text[pos:].lstrip(" "))
            continue
        taken.append(word)
        if low not in ("and", "n"):
            out.append(norm(" ".join(taken)))
        rest = text[m.end():]
        if not rest.startswith(" "):
            break
        pos = m.end() + 1
    return out
_SCORE = re.compile(r"(\d{1,3})\s*[-–]\s*(\d{1,3})")
_NOT_UN = re.compile(r"\b(?:uncontested|without (?:a )?contest|no contest|not contested|unguarded|wide open|open look)\b", re.I)
_CONTEST = re.compile(r"\b(?:contested|guarded|defended|contest)\b", re.I)
_DEFENDER = re.compile(r"\b(?:contested by|guarded by|defended by|defender|over|against|contest from)\s+(?:defender\s+)?$", re.I)
_MISS = re.compile(r"\b(?:miss(?:ed|es|ing)?|unsuccessful(?:ly)?|failed|fail(?:s|ing)?|no good|blocked|rimmed out|off the mark)\b", re.I)
_MADE = re.compile(r"\b(?:made|make|makes|making|scor(?:ed|es|ing)|success(?:ful(?:ly)?)?|convert(?:ed|s|ing)?|"
                   r"hit|hits|sank|sinks|drained|drains|knock(?:ed|s)? down|finish(?:ed|es|ing)|and-one|"
                   r"execut(?:ed|es|ing)|connect(?:ed|s)|good)\b", re.I)
_ATTEMPT = re.compile(r"\battempt(?:ed|s|ing)?\b", re.I)
_REBOUND = re.compile(r"\brebound", re.I)
_ASSIST = re.compile(r"\bassist", re.I)
_FREE = re.compile(r"\bfree[- ]throws?\b", re.I)
_PRONOUN = re.compile(r"^\s*(?:he|she|the player|they)\b", re.I)
_ABBREV = re.compile(r"\b(Jr|Sr|St|Mr|Dr|Jos)\.")
_NAME_TOKEN = r"(?:[A-Z][a-zA-Z'’.-]*[a-zA-Z]|[A-Z]\.(?:[A-Z]\.)*)"
_RAW_NAME = re.compile(rf"\b{_NAME_TOKEN}(?:\s+(?:{_NAME_TOKEN}|III|II|IV|Jr\.?|Sr\.?))+")
_SUFFIX = re.compile(r"\s+(?:Jr\.?|Sr\.?|II|III|IV|V)$")


def caption_text(text: str) -> str:
    return _SPACE.sub(" ", _JERSEY.sub("", text or "")).strip()


def norm(phrase: str) -> str:
    """Lower case, `'n'`/`-n-`/` and ` spelled one way, separators as hyphens."""
    p = phrase.lower().replace("’", "'")
    p = re.sub(r"(?:'n'|-n-|\s+n\s+|'n\b|\bn')", " and ", p)
    p = re.sub(r"[^a-z0-9]+", "-", p).strip("-")
    return p


def sentences(text: str) -> list[tuple[int, int]]:
    """Spans of sentences in text whose name periods have already been neutralised."""
    spans, start = [], 0
    for found in re.finditer(r"[.!?](?=\s+[A-Z§]|\s*$)", text):
        spans.append((start, found.end()))
        start = found.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


# ── names ────────────────────────────────────────────────────────────────────

def _ends_sentence(word: str) -> bool:
    """Whether a capitalised word written with a closing period ends a sentence (not `Jr.`, `J.J.`)."""
    if not word.endswith("."):
        return False
    stem = word[:-1]
    return not (_ABBREV.fullmatch(word) or re.fullmatch(r"(?:[A-Z]\.)*[A-Z]", stem))


class Roster:
    """The players of one game, and every way a caption may write one of them."""

    def __init__(self, players: dict[str, str]) -> None:
        self.team = dict(players)  # full name -> team
        forms: dict[str, set[str]] = {}
        for full in players:
            base = _SUFFIX.sub("", full).strip()
            for form in {full, base}:
                forms.setdefault(form, set()).add(full)
            parts = base.split()
            if len(parts) >= 2:
                forms.setdefault(parts[-1], set()).add(full)
                forms.setdefault(" ".join(parts[1:]), set()).add(full)
        self.forms = {f: next(iter(v)) for f, v in forms.items() if len(v) == 1 and len(f) >= 3}
        ordered = sorted(self.forms, key=len, reverse=True)
        self.pattern = (re.compile(r"(?<![A-Za-z])(" + "|".join(map(re.escape, ordered)) + r")(?![A-Za-z])")
                        if ordered else None)

    def find(self, text: str, reject=None) -> list[tuple[int, int, str]]:
        found = []
        if self.pattern is not None:
            for m in self.pattern.finditer(text):
                full = self.forms[m.group(1)]
                # a surname alone that is the tail of a longer capitalised name is someone else's —
                # unless the word before it closes a sentence ("... Aaron Gordon. Gordon then made")
                if " " not in m.group(1) and m.group(1) != full:
                    before = re.search(r"([A-Z][\w'’.-]*)\s$", text[:m.start()])
                    if before and not _ends_sentence(before.group(1)):
                        continue
                found.append((m.start(), m.end(), full))
        taken = [(a, b) for a, b, _ in found]
        for m in _RAW_NAME.finditer(text):
            start, name = m.start(), m.group(0)
            # a name does not run across the end of a sentence ("... the Rebound. Kevon Looney")
            tokens = list(re.finditer(r"\S+", name))
            for i, token in enumerate(tokens[:-1]):
                if _ends_sentence(token.group(0)):
                    start, name = m.start() + tokens[i + 1].start(), m.group(0)[tokens[i + 1].start():]
            if " " not in name:
                continue
            if any(a < m.end() and start < b for a, b in taken):
                continue
            name = re.sub(r"['’]s$", "", name)
            if name.split()[0] in ("The", "In", "A", "An", "This", "With", "After", "As", "During", "Both"):
                continue
            if re.search(r"(?:\bthe|\d)\s*$", text[:start], re.I):
                continue
            if reject is not None and reject(name):
                continue
            found.append((start, start + len(name), name))
        return sorted(found)


# ── vocabulary derivation ────────────────────────────────────────────────────

class Vocab:
    """Slot values found at structural anchors, kept when frequent enough to be the generator's own."""

    CATEGORIES = ("zone", "finish", "play", "move", "hand", "drive")

    def __init__(self) -> None:
        self.counts = {c: Counter() for c in self.CATEGORIES}
        self.in_shots = {c: Counter() for c in self.CATEGORIES}
        self.first = {c: Counter() for c in self.CATEGORIES}
        self.words = Counter()
        self.finish_kinds: dict[str, set] = {}
        self.shots = 0
        self.value_by_zone: dict[str, Counter] = {}
        self.final: dict[str, dict[str, int]] = {c: {} for c in self.CATEGORIES}
        self.zone_value: dict[str, str] = {}
        self.rx: dict = {}

    def observe(self, caption: str) -> None:
        text = caption_text(caption)
        for m in _TOKEN.finditer(text):
            self.words[norm(m.group(0))] += 1
        zones = [norm(m.group(1)) for m in _FROM.finditer(text)]
        value = _VALUE.search(text)
        if zones or value:
            self.shots += 1
        if zones and value:
            v = value.group(1) or ("2" if value.group(2).lower() == "two" else "3")
            self.value_by_zone.setdefault(zones[0], Counter())[v] += 1
        for z in zones:
            self.counts["zone"][z] += 1
        for kind, rx in enumerate(_FINISH_ANCHORS):
            for m in rx.finditer(text):
                for p in phrases(text, m.end(), 1):
                    self.counts["finish"][p] += 1
                    self.finish_kinds.setdefault(p, set()).add(kind)
        for m in _FINISH_BEFORE.finditer(text):
            p = norm(m.group(1))
            self.counts["finish"][p] += 1
            self.finish_kinds.setdefault(p, set()).add(len(_FINISH_ANCHORS))
        for cat, anchors in (("play", _PLAY_ANCHORS), ("move", _MOVE_ANCHORS)):
            for rx in anchors:
                for m in rx.finditer(text):
                    found = phrases(text, m.end(), 4)
                    if found:
                        self.first[cat][found[0]] += 1
                    for p in found:
                        self.counts[cat][p] += 1
                        if zones or value:
                            self.in_shots[cat][p] += 1
        for m in _HAND.finditer(text):
            self.counts["hand"][norm(m.group(1))] += 1
        for m in _DRIVE.finditer(text):
            self.counts["drive"][norm(m.group(1))] += 1

    def settle(self, share: float = 0.002, floor: int = 20) -> None:
        """Keep each category's frequent values; a value claimed by two categories goes to one."""
        def frequent(cat: str) -> dict[str, int]:
            counter = self.counts[cat]
            total = sum(counter.values()) or 1
            return {v: n for v, n in counter.items()
                    if v and n >= max(floor, share * total) and not re.search(r"\d", v)}

        zone = frequent("zone")
        hand = {v: n for v, n in frequent("hand").items() if v not in _ARTICLES}
        drive = {v: n for v, n in frequent("drive").items() if v not in STOP}
        top = max(drive.values(), default=0)
        drive = {v: n for v, n in drive.items() if n >= 0.05 * top}
        # a finish word is one that, wherever it is written, mostly sits at a finish anchor
        finish = {v: n for v, n in frequent("finish").items()
                  if v not in STOP and v not in zone and v not in hand and n >= 0.5 * self.words.get(v, n)
                  and len(self.finish_kinds.get(v, ())) >= 2}
        excluded = set(zone) | set(hand) | set(drive)

        def clean_phrases(cat: str) -> dict[str, int]:
            values = frequent(cat)
            out = {}
            for v, n in values.items():
                parts = v.split("-")
                if v in excluded or _VALUE.search(v.replace("-", " ")):
                    continue
                if any("-".join(parts[i:j]) in finish or "-".join(parts[i:j]) in hand
                       for i in range(len(parts)) for j in range(i + 1, len(parts) + 1)):
                    continue
                # written mostly where a shot is described, and its first word mostly at an anchor
                if self.in_shots[cat][v] < 0.5 * n:
                    continue
                first = next((f for f in self.first[cat] if v == f or v.startswith(f + "-")), v)
                if self.first[cat][first] < 0.3 * self.words.get(first, 0):
                    continue
                out[v] = n
            # a closing word several phrases share is a carrier (`... play`): fold it into the phrase
            tails = Counter()
            for v in out:
                parts = v.split("-")
                if len(parts) > 1 and "-".join(parts[:-1]) in out:
                    tails[parts[-1]] += 1
            carriers = {t for t, k in tails.items() if k >= 3}
            folded: dict[str, int] = {}
            for v, n in out.items():
                parts = v.split("-")
                if len(parts) > 1 and parts[-1] in carriers:
                    continue
                folded[v] = n
            # a prefix that is (nearly) always followed by the same words is not a value of its own
            final = {}
            for v, n in folded.items():
                longer = [w for w in folded if w.startswith(v + "-")]
                if any(folded[w] >= 0.9 * n for w in longer):
                    continue
                shorter = [w for w in folded if v.startswith(w + "-")]
                # `screen and assisted`: a phrase joined to another clause, not a compound of its own
                if self.words.get(v, 0) < 0.5 * n and any(v[len(w) + 1:].split("-")[0] in STOP
                                                          and n < 0.6 * folded[w] for w in shorter):
                    continue
                final[v] = n
            self.carriers = getattr(self, "carriers", set()) | carriers
            return final

        play = clean_phrases("play")
        move = clean_phrases("move")
        # a phrase seen at both kinds of anchor belongs to the one that sees it more
        for v in set(play) & set(move):
            if play[v] >= move[v]:
                del move[v]
            else:
                del play[v]
        self.final = {"zone": zone, "finish": finish, "play": play, "move": move,
                      "hand": hand, "drive": drive}
        # a zone whose shots are (nearly) always worth the same, for when the caption leaves it unsaid
        self.zone_value = {}
        for z, counter in self.value_by_zone.items():
            total = sum(counter.values())
            value, n = counter.most_common(1)[0]
            if z in zone and total >= floor and n >= 0.97 * total:
                self.zone_value[z] = value
        self._compile()

    def _compile(self) -> None:
        self.rx = {}
        for cat, values in self.final.items():
            if not values:
                self.rx[cat] = None
                continue
            alts = []
            for v in sorted(values, key=len, reverse=True):
                parts = []
                for p in v.split("-"):
                    parts.append(r"(?:and|n)" if p == "and" else re.escape(p))
                alts.append(r"['’\s-]*".join(parts))
            self.rx[cat] = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(alts) + r")(?![A-Za-z0-9])", re.I)

    def is_slot(self, phrase: str) -> bool:
        """Whether a capitalised phrase is one of the caption's slot values rather than a name."""
        n = norm(phrase)
        return any(n in values or any(p in values for p in n.split("-"))
                   for values in self.final.values())

    def match(self, cat: str, text: str) -> list[tuple[int, str]]:
        rx = self.rx.get(cat)
        if rx is None:
            return []
        return [(m.start(), norm(m.group(1))) for m in rx.finditer(text)]

    def to_rows(self) -> list[list]:
        rows = []
        for cat in self.CATEGORIES:
            for v, n in sorted(self.final.get(cat, {}).items(), key=lambda kv: -kv[1]):
                rows.append([cat, v, n])
        return rows


# ── one caption ──────────────────────────────────────────────────────────────

FIELDS = ["event", "player", "result", "value", "finish", "zone", "play", "move", "drive", "hand",
          "contest", "defender", "assist_by", "score_a", "score_b"]


def _canon(value: str, vocab: "Vocab", cat: str) -> str:
    return value if value in vocab.final.get(cat, {}) else ""


def shot_anchor(sentence: str, vocab: "Vocab") -> tuple[str, int] | None:
    """`(kind, position)` of the first shot a sentence describes — a field goal (a point value, a
    known zone or a finish word) or a free throw — or None when it describes no shot."""
    z = _FROM.search(sentence)
    v = _VALUE.search(sentence)
    f = vocab.match("finish", sentence)
    positions = [p for p in ([z.start()] if z and _canon(norm(z.group(1)), vocab, "zone") else [])
                 + ([v.start()] if v else []) + [p for p, _ in f]]
    if positions:
        return "shot", min(positions)
    fr = _FREE.search(sentence)
    if fr:
        return "free_throw", fr.start()
    return None


def neutralise(text: str, roster: Roster, vocab: "Vocab") -> tuple[str, list[str]]:
    """The text with each name replaced by `§i§` (so its periods do not end sentences), and the names."""
    names = roster.find(text, vocab.is_slot)
    slots: list[str] = []
    pieces, last = [], 0
    for a, b, full in names:
        if a < last:
            continue
        pieces.append(text[last:a])
        pieces.append(f"§{len(slots)}§")
        slots.append(full)
        last = b
    pieces.append(text[last:])
    return _ABBREV.sub(r"\1", "".join(pieces)), slots


def parse(caption: str, roster: Roster, vocab: Vocab) -> dict:
    """The primary event a caption describes, as fields. Empty strings where it says nothing."""
    out = {k: "" for k in FIELDS}
    text = caption_text(caption)
    scores = _SCORE.findall(text)
    if scores:
        out["score_a"], out["score_b"] = scores[-1]
    work, slots = neutralise(text, roster, vocab)
    spans = sentences(work)

    def people(seg_start: int, seg_end: int) -> list[tuple[int, int, str]]:
        return [(m.start(), m.end(), slots[int(m.group(1))])
                for m in re.finditer(r"§(\d+)§", work[seg_start:seg_end])]

    # which sentence holds the primary shot
    shot_span, kind, anchor = None, "", None
    for a, b in spans:
        found = shot_anchor(work[a:b], vocab)
        if found:
            shot_span, (kind, anchor) = (a, b), found
            break
    if shot_span is None:
        out["event"] = "other"
        return out
    a, b = shot_span
    seg = work[a:b]
    out["event"] = kind
    ppl = people(a, b)
    before = [p for p in ppl if p[0] < anchor]
    # the shooter: who the anchor's clause is about
    shooter = ""
    for s, e, full in reversed(before):
        prefix = seg[:s]
        if _DEFENDER.search(prefix[-25:]):
            continue
        if re.search(r"\bassist(?:ed|s)?\s+from\s+$|\bassisted by\s+$|\bfrom\s+$", prefix[-22:], re.I):
            continue
        shooter = full
        break
    if not shooter and _PRONOUN.match(seg):
        prev = [sp for sp in spans if sp[1] <= a]
        if prev:
            pa, pb = prev[-1]
            pp = people(pa, pb)
            if pp:
                shooter = pp[0][2]
    if not shooter and kind == "shot":
        # nobody named ahead of the shot: the first person named after it who is not its
        # defender or passer — never the defender by default
        for s, e, full in ppl:
            if s < anchor:
                continue
            if _DEFENDER.search(seg[max(0, s - 25):s]) or re.search(
                    r"\b(?:assist(?:ed|s)?|by|from|to|for)\s+$", seg[max(0, s - 22):s], re.I):
                continue
            shooter = full
            break
    out["player"] = shooter
    # the assister, anywhere up to the end of the shot sentence
    head = work[:b]
    assist = ""
    for m in _ASSIST.finditer(head):
        after = head[m.end():m.end() + 40]
        by = re.match(r"\w*\s+(?:\w+\s+)?(?:from|by)\s+§(\d+)§", after)
        if by:
            who = slots[int(by.group(1))]
        else:
            sent_start = max([sa for sa, _ in spans if sa <= m.start()] or [0])
            prior = list(re.finditer(r"§(\d+)§", head[sent_start:m.start()]))
            if not prior:
                continue
            who = slots[int(prior[-1].group(1))]
        if who != shooter:
            assist = who
    out["assist_by"] = assist if kind == "shot" else ""
    # result, from the clause after the shooter
    tail_from = 0
    if shooter:
        for s, e, full in ppl:
            if full == shooter:
                tail_from = s
                break
    clause = seg[tail_from:]
    if _MISS.search(clause):
        out["result"] = "missed"
    elif _MADE.search(clause) and not (_ATTEMPT.search(clause) and not re.search(
            r"\b(?:made|scor|success|convert|and-one|sank|hit)", clause, re.I)):
        out["result"] = "made"
    elif assist:
        out["result"] = "made"
    elif _ATTEMPT.search(clause) and _REBOUND.search(work[a:]):
        out["result"] = "missed"
    elif _ATTEMPT.search(clause):
        out["result"] = "missed"
    if kind == "free_throw":
        out["value"] = "1"
        return out
    v = _VALUE.search(seg)
    if v:
        out["value"] = v.group(1) or ("2" if v.group(2).lower() == "two" else "3")
    z = [norm(m.group(1)) for m in _FROM.finditer(seg)]
    z = [x for x in z if x in vocab.final.get("zone", {})]
    if z:
        out["zone"] = z[0]
    if not out["value"] and out["zone"]:
        out["value"] = vocab.zone_value.get(out["zone"], "")
    fin = vocab.match("finish", seg[tail_from:]) or vocab.match("finish", seg)
    if fin:
        # most specific: the rarest finish word named
        out["finish"] = min((f for _, f in fin), key=lambda f: vocab.final["finish"].get(f, 0))
    masked = _FROM.sub(lambda m: " " * len(m.group(0)), seg)
    plays = vocab.match("play", masked)
    if not plays:
        prev = [sp for sp in spans if sp[1] <= a]
        if prev:
            plays = vocab.match("play", _FROM.sub(lambda m: " " * len(m.group(0)), work[prev[-1][0]:prev[-1][1]]))
    if plays:
        out["play"] = "+".join(dict.fromkeys(p for _, p in plays))
    moves = vocab.match("move", masked)
    moves = [m for _, m in moves if m not in out["play"].split("+")]
    if moves:
        out["move"] = "+".join(dict.fromkeys(moves))
    dr = [x for x in _DRIVE.finditer(seg[tail_from:])]
    if dr:
        cand = norm(dr[0].group(1))
        if cand in vocab.final.get("drive", {}):
            out["drive"] = cand
    hands = [norm(m.group(1)) for m in _HAND.finditer(seg[tail_from:])]
    hands = [h for h in hands if h in vocab.final.get("hand", {})]
    if hands:
        out["hand"] = hands[0]
    if _NOT_UN.search(seg):
        out["contest"] = "uncontested"
    elif _CONTEST.search(seg):
        out["contest"] = "contested"
    for s, e, full in ppl:
        if full != shooter and _DEFENDER.search(seg[max(0, s - 25):s]):
            out["defender"] = full
            break
    return out


# ── every action a caption narrates ──────────────────────────────────────────

#: Who did each non-shot action a caption names. Only the grammar's own nouns and verbs are written
#: here; the actor is the person the caption attaches to the word.
ACTORS = ("rebound_by", "steal_by", "turnover_by", "foul_by", "screen_by")
_ACTION_WORDS = {
    "rebound_by": re.compile(r"\brebound(?:s|ed)?\b", re.I),
    "steal_by": re.compile(r"\b(?:steals?|stole)\b", re.I),
    "turnover_by": re.compile(r"\bturnovers?\b|\bturned (?:it|the ball) over\b", re.I),
    "foul_by": re.compile(r"\bfoul(?:ed|s)?\b", re.I),
    "screen_by": re.compile(r"\b(?:set|sets|setting|executed|executes|executing|ran|runs|running|"
                            r"initiated|initiating)\s+(?:a|an|the)\s+(?:[A-Za-z-]+\s+)?(?:screen|"
                            r"pick(?:\s*['’]?\s*n\s*['’]?\s*|[- ]and[- ]|\s+)?(?:roll|pop))\b", re.I),
}
_ACTOR_AFTER = re.compile(r"[A-Za-z' -]{0,14}?\b(?:by|from)\s+(?:defender\s+)?§(\d+)§")
_NO_ACTOR = re.compile(r"(?:followed by|leading to|resulting in|ended with|concluded with)\s+"
                       r"(?:a|an|the)\s+(?:[A-Za-z-]+\s+)?$", re.I)
_SLOT = re.compile(r"§(\d+)§")


def actors(work: str, slots: list[str], anchor: int | None) -> tuple[dict[str, str], str]:
    """Who rebounded, stole, turned it over, fouled and screened in one part of a caption.

    `work` is the part with its names replaced by `§i§`. The actor is the person written right after
    the word with `by`/`from` ("a foul from X"), else the last person named before it in its
    sentence ("X secured the rebound"). A rebound written before the part's shot (`anchor`) belongs
    to the shot before it, and is returned separately.
    """
    out = {k: "" for k in ACTORS}
    earlier_rebound = ""
    spans = sentences(work)
    for column, rx in _ACTION_WORDS.items():
        for m in rx.finditer(work):
            sentence_start = max([a for a, _ in spans if a <= m.start()] or [0])
            after = _ACTOR_AFTER.match(work, m.end(), m.end() + 60)
            who = ""
            if after:
                who = slots[int(after.group(1))]
            elif column == "screen_by" or not _NO_ACTOR.search(work[sentence_start:m.start()]):
                named = list(_SLOT.finditer(work, sentence_start, m.start()))
                if named:
                    who = slots[int(named[-1].group(1))]
            if not who:
                continue
            if column == "rebound_by" and anchor is not None and m.start() < anchor:
                earlier_rebound = earlier_rebound or who
                continue
            if not out[column]:
                out[column] = who
    return out, earlier_rebound


def parse_all(caption: str, roster: Roster, vocab: "Vocab") -> list[dict]:
    """Every shot a caption narrates, one dict each in the caption's order, with the actors of the
    other actions written around it. A caption without a shot gives one `other` row.

    A caption may tell a miss and then the putback, or a miss, the rebound and the outlet basket:
    each sentence that holds a shot starts a new part, which runs until the next such sentence, so
    a part carries its shot and what the caption says right after it. A part that opens with a
    pronoun ("He then grabbed the rebound and scored") is about the previous part's shooter.
    """
    text = caption_text(caption)
    work, slots = neutralise(text, roster, vocab)
    starts = [a for a, b in sentences(work) if shot_anchor(work[a:b], vocab)]
    cuts = [0] + starts[1:] + [len(work)]
    whole = _SCORE.findall(text)

    def restore(piece: str) -> str:
        return _SLOT.sub(lambda m: slots[int(m.group(1))], piece)

    rows: list[dict] = []
    for k, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        piece = work[lo:hi]
        pronoun = _PRONOUN.match(piece)
        if k > 0 and pronoun and rows[-1]["player"]:
            piece = f"§{len(slots)}§" + piece[pronoun.end():]
            slots.append(rows[-1]["player"])
        row = parse(caption if len(cuts) == 2 else restore(piece), roster, vocab)
        anchor = next((found[1] + a for a, b in sentences(piece)
                       for found in [shot_anchor(piece[a:b], vocab)] if found), None)
        found, earlier = actors(piece, slots, anchor)
        row.update(found)
        if earlier and rows and not rows[-1]["rebound_by"]:
            rows[-1]["rebound_by"] = earlier
        elif earlier and not rows:
            row["rebound_before"] = earlier  # the rebound of the window before's miss
        row["part"] = k + 1
        rows.append(row)
    # the scoreboard is read once, after everything the caption tells
    for row in rows[:-1]:
        row["score_a"] = row["score_b"] = ""
    if whole and len(rows) > 1:
        rows[-1]["score_a"], rows[-1]["score_b"] = whole[-1]
    return rows


# ── plays ────────────────────────────────────────────────────────────────────

PLAY_COLUMNS = [*GAME_COLUMNS, "matchup", "period", "clock_start_remaining", "clock_end_remaining",
                "window_id", "seq", "part", "event", "player", "team", "opponent", "result", "value",
                "points",
                "finish", "zone", "play", "move", "drive", "hand", "contest", "defender", "assist_by",
                *ACTORS, "team1_score", "team2_score", "team_score", "opp_score", "caption_status",
                "caption"]

#: How many games the vocabulary is counted from, at most. Enough for every slot value the generator
#: uses with any regularity; the full pass then reads every caption once.
VOCAB_GAMES = 600


def _windows(clips: Path | None) -> list[tuple[str, dict, str, str]]:
    """`(window_id, window, caption_status, caption)` for each clip window, in the file's order."""
    if clips is None or not clips.is_file():
        return []
    try:
        data = json.loads(clips.read_text(errors="replace"))
    except ValueError:
        return []
    out = []
    for window_id, window in (data.get("windows") or {}).items():
        if not isinstance(window, dict):
            continue
        metadata = window.get("metadata") or {}
        events = metadata.get("events") or {}
        captions = [_clean(event.get("caption")) for event in events.values()
                    if isinstance(event, dict) and event.get("caption")]
        out.append((str(window_id), window, _clean(window.get("caption_status") or ""),
                    " | ".join(captions)))
    return out


def _seq(window_id: str) -> int | str:
    tail = window_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else ""


def _monotone(values: list) -> set[int]:
    """Indices of one longest non-decreasing run through `values` (None skipped): the plausible ones."""
    tails: list[int] = []      # value at the end of the best run of each length
    ends: list[int] = []       # index of that value
    back: dict[int, int] = {}
    for i, v in enumerate(values):
        if v is None:
            continue
        k = bisect.bisect_right(tails, v)
        back[i] = ends[k - 1] if k else -1
        if k == len(tails):
            tails.append(v)
            ends.append(i)
        else:
            tails[k] = v
            ends[k] = i
    keep, i = set(), (ends[-1] if ends else -1)
    while i != -1:
        keep.add(i)
        i = back[i]
    return keep


def parsed_play_rows(windows: list, base: list, team1: str, team2: str, final: dict, roster: "Roster",
              opponent, vocab: "Vocab") -> list[list]:
    """One row per shot a clip window's caption narrates (one row for a window without a shot): the
    caption's fields, its team, and the scoreboard oriented."""
    parsed = []
    for window_id, window, status, text in windows:
        if text:
            parts = parse_all(text, roster, vocab)
        else:
            parts = [{**{k: "" for k in FIELDS}, **{k: "" for k in ACTORS}, "part": 1}]
            text = f"(no caption: {_clean(window.get('failure_reason') or status)})"
        before = parts[0].pop("rebound_before", "")
        if before and parsed:
            last = parsed[-1][4]
            if last["event"] in ("shot", "free_throw") and last["result"] == "missed" \
                    and not last["rebound_by"]:
                last["rebound_by"] = before
        for fields in parts:
            team = roster.team.get(fields["player"], "") if fields["player"] else ""
            parsed.append((window_id, window, status, text, fields, team))

    # the scoreboard: keep readings that rise monotonically, then orient them to team1/team2
    def number(x: str):
        return int(x) if x and x.isdigit() else None
    raw_a = [number(f["score_a"]) for *_, f, _ in parsed]
    raw_b = [number(f["score_b"]) for *_, f, _ in parsed]
    good = _monotone(raw_a) & _monotone(raw_b)
    a = [raw_a[i] if i in good else None for i in range(len(parsed))]
    b = [raw_b[i] if i in good else None for i in range(len(parsed))]
    votes = Counter()
    last = None
    for i, (*_, f, team) in enumerate(parsed):
        if a[i] is None:
            continue
        if last is not None and team and f["result"] == "made" and f["value"].isdigit():
            da, db, v = a[i] - a[last], b[i] - b[last], int(f["value"])
            if (da, db) == (v, 0):
                votes["a_is_1" if team == team1 else "a_is_2"] += 1
            elif (da, db) == (0, v):
                votes["a_is_2" if team == team1 else "a_is_1"] += 1
        last = i
    if votes:
        a_is_1 = votes["a_is_1"] >= votes["a_is_2"]
    else:
        s1, s2 = final.get(team1), final.get(team2)
        ends = [i for i in range(len(parsed)) if a[i] is not None]
        if ends and isinstance(s1, (int, float)) and isinstance(s2, (int, float)):
            i = max(ends, key=lambda j: a[j] + b[j])
            a_is_1 = abs(a[i] - s1) + abs(b[i] - s2) <= abs(a[i] - s2) + abs(b[i] - s1)
        else:
            a_is_1 = None

    rows = []
    previous = None
    for i, (window_id, window, status, text, f, team) in enumerate(parsed):
        metadata = window.get("metadata") or {}
        clock = metadata.get("game_clock_window") or {}
        t1 = t2 = None
        if a[i] is not None and a_is_1 is not None:
            t1, t2 = (a[i], b[i]) if a_is_1 else (b[i], a[i])
        mine = theirs = None
        if team and t1 is not None:
            mine, theirs = (t1, t2) if team == team1 else (t2, t1)
        # a result the caption left unsaid, read off the scoreboard when it is clean
        if team and not f["result"] and f["value"].isdigit() and t1 is not None and previous is not None:
            before = previous[0] if team == team1 else previous[1]
            if mine - before == int(f["value"]):
                f["result"] = "made"
            elif mine == before:
                f["result"] = "missed"
        if t1 is not None:
            previous = (t1, t2)
        points = ""
        if f["event"] in ("shot", "free_throw") and f["result"]:
            points = int(f["value"]) if f["result"] == "made" and f["value"].isdigit() else 0
        rows.append([*base, f"{team1} vs {team2}", window.get("period", ""),
                     clock.get("start_remaining", ""), clock.get("end_remaining", ""), window_id,
                     _seq(window_id), f["part"], f["event"], f["player"], team,
                     opponent(team) if team else "",
                     f["result"], f["value"], points, f["finish"], f["zone"], f["play"], f["move"],
                     f["drive"], f["hand"], f["contest"], f["defender"], f["assist_by"],
                     *(f[k] for k in ACTORS),
                     "" if t1 is None else t1, "" if t2 is None else t2,
                     "" if mine is None else mine, "" if theirs is None else theirs, status, text])
    return rows


# ── the representation ───────────────────────────────────────────────────────

class ParsedPlayFiles(RawFiles):
    """The corpus tree unchanged, plus one-row-per-fact tables — plays read into their fields."""

    def derive(self, records: Iterable[Record]) -> Iterator[Record]:
        self._lay_out()
        yield from records

    def _lay_out(self) -> None:
        corpus = self.corpus
        source = Path(corpus.root)
        tree = Path(self.build_dir) / TREE
        self.notes["mirrored_files"] = _mirror(source, tree)
        index = tree / INDEX_DIR
        index.mkdir(parents=True, exist_ok=True)

        games, team_totals, team_periods, player_totals, player_periods = [], [], [], [], []
        team_columns: dict = {}
        player_columns: dict = {}
        play_rows = 0
        season_plays: dict[str, list] = {}

        all_games = list(corpus.games())
        vocab = self._vocabulary(all_games)
        _write_tsv(index / "play_vocab.tsv", ["slot", "value", "count_in_sample"], vocab.to_rows())

        for game in all_games:
            try:
                info = game.info
            except (OSError, ValueError):
                continue
            base = [info.get("date", ""), game.season, info.get("season_type", ""), game.game_id]
            team1, team2 = info.get("team1", ""), info.get("team2", "")
            scores = {team1: info.get("team1_score"), team2: info.get("team2_score")}
            game_dir = game.files["game_info"].parent.parent
            relative_dir = game_dir.relative_to(source)

            team_rows = []
            path = game.files.get("game_stat_team")
            if path is not None and path.is_file():
                team_rows = parse_box(path.read_text(errors="replace"), team_headings=False)
            player_rows = []
            path = game.files.get("game_stat_player")
            if path is not None and path.is_file():
                player_rows = parse_box(path.read_text(errors="replace"), team_headings=True)

            box_teams = list(dict.fromkeys([t for _, t, _, _ in team_rows]
                                           + [t for _, t, _, _ in player_rows]))
            names = list(dict.fromkeys([n for n in (team1, team2) if n] + box_teams))

            def opponent(team: str) -> str:
                others = [n for n in (team1, team2) if n and n != team]
                if team in (team1, team2) and len(others) == 1:
                    return others[0]
                others = [n for n in box_teams if n != team]
                return others[0] if len(others) == 1 else ""

            # team totals and periods
            per_team: dict[str, dict] = {}
            for period, team, _, items in team_rows:
                see(team_columns, items)
                entry = per_team.setdefault(team, {"periods": {}, "totals": {}})
                stats = dict(items)
                entry["periods"][period] = stats
                for label, value in items:
                    entry["totals"][label] = entry["totals"].get(label, 0) + value
                team_periods.append((base, team, opponent(team), period, stats))

            points_label = _points_label(team_columns)
            final: dict[str, Any] = {}
            for team in names:
                score = scores.get(team)
                if score is None and team in per_team and points_label:
                    score = per_team[team]["totals"].get(points_label, 0)
                final[team] = score

            def result(team: str) -> tuple[str, Any, Any]:
                other = opponent(team)
                mine, theirs = final.get(team), final.get(other)
                if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
                    outcome = "W" if mine > theirs else ("L" if mine < theirs else "T")
                else:
                    outcome = ""
                return outcome, mine if mine is not None else "", theirs if theirs is not None else ""

            periods = max([p for p, _, _, _ in team_rows] + [p for p, _, _, _ in player_rows] or [0])
            winner = ""
            if isinstance(final.get(team1), (int, float)) and isinstance(final.get(team2), (int, float)):
                winner = team1 if final[team1] > final[team2] else (team2 if final[team2] > final[team1] else "")
            games.append([*base, team1, scores.get(team1, ""), team2, scores.get(team2, ""), winner,
                          periods or "", str(relative_dir)])

            for team, entry in per_team.items():
                outcome, mine, theirs = result(team)
                by_period = "-".join(_fmt(entry["periods"][p].get(points_label, 0) if points_label else "")
                                     for p in sorted(entry["periods"]))
                team_totals.append((base, team, opponent(team), outcome, mine, theirs,
                                    len(entry["periods"]), by_period, entry["totals"]))

            # player totals and periods
            per_player: dict[tuple[str, str], dict] = {}
            for period, team, player, items in player_rows:
                see(player_columns, items)
                stats = dict(items)
                entry = per_player.setdefault((team, player), {"periods": [], "totals": {}})
                entry["periods"].append(period)
                for label, value in items:
                    entry["totals"][label] = entry["totals"].get(label, 0) + value
                player_periods.append((base, team, opponent(team), player, period, stats))
            for (team, player), entry in per_player.items():
                outcome, mine, theirs = result(team)
                player_totals.append((base, team, opponent(team), outcome, mine, theirs, player,
                                      ",".join(str(p) for p in sorted(set(entry["periods"]))),
                                      entry["totals"]))

            # plays, one file per game, each caption read into its fields
            clips = game.files.get("clips_metadata")
            windows = _windows(clips)
            if windows:
                roster = Roster({player: team for (team, player) in per_player})
                target = tree / relative_dir / PLAYS_FILE
                play_rows += _write_tsv(target, PLAY_COLUMNS,
                                        parsed_play_rows(windows, base, team1, team2, final, roster,
                                                         opponent, vocab))
                season_plays.setdefault(str(game.season), []).append((base[0], game.game_id, target))

        games.sort(key=lambda r: (r[0], r[3]))
        game_header = [*GAME_COLUMNS, "team1", "team1_score", "team2", "team2_score", "winner",
                       "periods", "dir"]
        self.notes["games_indexed"] = _write_tsv(index / "games.tsv", game_header, games)
        self.notes["play_rows"] = play_rows
        self.notes["season_play_files"] = self._season_plays(index, season_plays)

        tcols = ordered(team_columns)
        pcols = ordered(player_columns)
        context = ["team", "opponent"]
        key = lambda r: (r[0][0], r[0][3], r[1])  # noqa: E731

        _write_tsv(index / "team_games.tsv",
                   [*GAME_COLUMNS, *context, "result", "team_score", "opp_score", "periods",
                    "points_by_period", *map(_header, tcols)],
                   ([*b, t, o, res, m, th, n, bp, *(tot.get(c, 0) for c in tcols)]
                    for b, t, o, res, m, th, n, bp, tot in sorted(team_totals, key=key)))
        _write_tsv(index / "team_periods.tsv",
                   [*GAME_COLUMNS, *context, "period", *map(_header, tcols)],
                   ([*b, t, o, p, *(s.get(c, 0) for c in tcols)]
                    for b, t, o, p, s in sorted(team_periods, key=lambda r: (*key(r), r[3]))))
        self.notes["player_game_rows"] = _write_tsv(
            index / "player_games.tsv",
            [*GAME_COLUMNS, *context, "result", "team_score", "opp_score", "player",
             "periods_listed", *map(_header, pcols)],
            ([*b, t, o, res, m, th, pl, ps, *(tot.get(c, 0) for c in pcols)]
             for b, t, o, res, m, th, pl, ps, tot in
             sorted(player_totals, key=lambda r: (*key(r), r[6]))))
        _write_tsv(index / "player_periods.tsv",
                   [*GAME_COLUMNS, *context, "player", "period", *map(_header, pcols)],
                   ([*b, t, o, pl, p, *(s.get(c, 0) for c in pcols)]
                    for b, t, o, pl, p, s in
                    sorted(player_periods, key=lambda r: (*key(r), r[3], r[4]))))

        self._entities(index, source)

    def _entities(self, index: Path, source: Path) -> None:
        for kind, method in (("players", self.corpus.season_players),
                             ("teams", self.corpus.season_teams)):
            rows = []
            for entity in method():
                try:
                    info = entity.info
                except (OSError, ValueError):
                    continue
                teams = info.get("teams") or info.get("team_name") or ""
                if isinstance(teams, (list, tuple)):
                    teams = "; ".join(_clean(t) for t in teams)
                elif isinstance(teams, dict):
                    teams = "; ".join(f"{_clean(k)}: {_clean(v)}" for k, v in teams.items())
                directory = entity.files["entity_info"].parent.parent.relative_to(source)
                rows.append([entity.season, _clean(info.get("entity_name", "")), entity.entity_id,
                             _clean(teams), info.get("games_played", ""), str(directory)])
            rows.sort(key=lambda r: (r[0], r[1]))
            name = "player" if kind == "players" else "team"
            _write_tsv(index / f"{kind}.tsv",
                       ["season", name, f"{name}_id", "teams", "games_played", "dir"], rows)

    def _vocabulary(self, games: list) -> "Vocab":
        """The slot values captions use, counted from an evenly spaced sample of games."""
        vocab = Vocab()
        step = max(1, len(games) // VOCAB_GAMES)
        for game in games[::step]:
            for _, _, _, text in _windows(game.files.get("clips_metadata")):
                if text:
                    vocab.observe(text)
        vocab.settle()
        self.notes["vocabulary"] = {cat: len(values) for cat, values in vocab.final.items()}
        return vocab

    def _season_plays(self, index: Path, season_plays: dict) -> dict:
        """Each season's per-game play files, concatenated in date order under one header."""
        written = {}
        directory = index / PLAYS_DIR
        directory.mkdir(parents=True, exist_ok=True)
        for season, entries in season_plays.items():
            target = directory / f"{season}.tsv"
            temporary = target.with_name(target.name + ".tmp")
            count = 0
            with temporary.open("w") as out:
                out.write("\t".join(PLAY_COLUMNS) + "\n")
                for _, _, path in sorted(entries, key=lambda e: (e[0], e[1])):
                    with path.open() as handle:
                        handle.readline()
                        for line in handle:
                            out.write(line)
                            count += 1
            os.replace(temporary, target)
            written[season] = count
        return written

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        index = Path(out) / TREE / INDEX_DIR
        for name in ("games.tsv", "player_games.tsv", "team_games.tsv", "play_vocab.tsv"):
            path = index / name
            if not path.is_file():
                problems.append(f"the build wrote no {INDEX_DIR}/{name}")
                continue
            with path.open() as handle:
                if sum(1 for _ in zip(range(2), handle)) < 2:
                    problems.append(f"{INDEX_DIR}/{name} holds no rows")
        seasons = sorted((index / PLAYS_DIR).glob("*.tsv"))
        if not seasons:
            problems.append(f"the build wrote no {INDEX_DIR}/{PLAYS_DIR}/<season>.tsv")
        for path in seasons:
            with path.open() as handle:
                if sum(1 for _ in zip(range(2), handle)) < 2:
                    problems.append(f"{INDEX_DIR}/{PLAYS_DIR}/{path.name} holds no rows")
        return problems

    def env_description(self) -> str:
        base = super().env_description()
        root = Path(self.backend.corpus_root)
        index = root / INDEX_DIR
        if not (index / "games.tsv").is_file():
            return base

        def header(name: str) -> str:
            path = index / name
            if not path.is_file():
                return "(missing)"
            with path.open() as handle:
                names = handle.readline().rstrip("\n").split("\t")
            return ", ".join(f"{number} {name}" for number, name in enumerate(names, start=1))

        def rows(name: str) -> str:
            path = index / name
            try:
                with path.open() as handle:
                    return f"{sum(1 for _ in handle) - 1:,}"
            except OSError:
                return "?"

        example = ""
        with (index / "games.tsv").open() as handle:
            head = handle.readline().rstrip("\n").split("\t")
            first = handle.readline().rstrip("\n").split("\t")
        if "dir" in head and len(first) == len(head):
            example = f"{first[head.index('dir')]}/{PLAYS_FILE}"
        play_columns = ", ".join(f"{n} {c}" for n, c in enumerate(PLAY_COLUMNS, start=1))
        col = {c: n for n, c in enumerate(PLAY_COLUMNS, start=1)}
        seasons = ", ".join(sorted(p.stem for p in (index / PLAYS_DIR).glob("*.tsv"))) or "none"
        slots: dict[str, list[str]] = {}
        try:
            with (index / "play_vocab.tsv").open() as handle:
                handle.readline()
                for line in handle:
                    cells = line.rstrip("\n").split("\t")
                    if len(cells) >= 2:
                        slots.setdefault(cells[0], []).append(cells[1])
        except OSError:
            pass
        vocabulary = "\n".join(f"  - `{slot}`: {', '.join(values)}" for slot, values in slots.items())

        return base + f"""

## Derived tables (added by this build)

Everything above is still here, unchanged. Beside it this build wrote tab-separated tables, each with
one header line, in which **every row is one fact and repeats its own context** (date, season,
season_type, game_id, and team/opponent where they apply). A line matched by `grep` is therefore
complete on its own, and `sort`, `cut -f` and `awk -F'\\t'` can filter or total a column across many
games in one command. Rows are in date order. Columns are listed below with their field numbers.
Stat columns are totals of the box-score lines in `game_stat_player.txt` / `game_stat_team.txt`; a
stat the line does not mention is 0. A player who has no line in a game's box score has no row.

- `{INDEX_DIR}/games.tsv` ({rows('games.tsv')} rows) — one row per game.
  Columns: {header('games.tsv')}. `periods` counts the periods in the box score; `dir` is the
  game's directory.
- `{INDEX_DIR}/team_games.tsv` ({rows('team_games.tsv')} rows) — one row per team per game, whole
  game. Columns: {header('team_games.tsv')}.
- `{INDEX_DIR}/team_periods.tsv` — the same, one row per team per period.
- `{INDEX_DIR}/player_games.tsv` ({rows('player_games.tsv')} rows) — one row per player per game,
  whole game. Columns: {header('player_games.tsv')}. `periods_listed` lists the periods the player
  has a box-score line in.
- `{INDEX_DIR}/player_periods.tsv` — the same, one row per player per period. Columns:
  {header('player_periods.tsv')}.
- `{INDEX_DIR}/players.tsv`, `{INDEX_DIR}/teams.tsv` — one row per season record (name, id, teams,
  games played, and the directory holding its season stats).
- `{INDEX_DIR}/{PLAYS_DIR}/<season>.tsv` (one file per season: {seasons}) — **every shot told by
  every clip window of every game of that season, one row each (a window without a shot is one row),
  in date and game order**, with the caption read into fields. The same rows, one game at a time,
  are in `<game dir>/{PLAYS_FILE}` (e.g. `{example}`).
  Columns: {play_columns}.

### Reading the play rows

Each row is one shot a clip window's caption tells; its caption (last column) is kept verbatim on
every row, and the columns before it are what this build read out of that caption:
- `seq` orders the windows of a game; `part` orders the shots one caption tells (a miss and its
  putback, or a miss and the basket at the other end, are parts 1 and 2 of one window). Play order
  within a game is `seq`, then `part`.
- `event` — `shot` (a field-goal attempt), `free_throw`, or `other` (a window that tells no shot:
  a steal, turnover, foul or rebound on its own).
- `player` — the shooter, written as in the box score when the caption's name matched that game's
  roster; `team`/`opponent` are then filled. A name not in the box score keeps the caption's spelling
  and has no team.
- `result` `made`/`missed` (empty if the caption does not say); `value` 1, 2 or 3; `points` = value
  if made, else 0 — so `awk` can sum it.
- `finish`, `zone`, `play`, `move`, `drive`, `hand` — the caption's own words for these, one spelling
  each (lower case, hyphenated). Several plays or moves are joined with `+`. Empty means the caption
  did not say. The values the captions use:
{vocabulary}
- `contest` `contested`/`uncontested`; `defender` the named defender; `assist_by` the passer
  credited with the assist (made shots).
- `rebound_by` — who rebounded this row's missed shot (a rebound told at the start of a caption
  goes to the previous window's miss); `steal_by`, `turnover_by`, `foul_by` — who the caption says
  stole the ball, turned it over or committed a foul in this part (a steal on a shot row is the
  steal that started that possession); `screen_by` — who set the screen or ran the pick-and-roll.
  Their teams come from `player_games` on `game_id` and the name.
- `team1_score`/`team2_score` — the caption's scoreboard after the window (on its last part),
  oriented to the `matchup` column's team order (`team1 vs team2`); `team_score`/`opp_score` — the
  same from the shooter's team's side. Readings that broke the score's running order are left empty.

These are generated descriptions of video, read by a parser: a field can be missing or wrong where
the caption was, so count over many rows rather than trusting one, and check the caption column (or
the box score) when a single play decides the answer. The box-score tables are exact; prefer them for
totals they can answer.

Example — a player's 3-point makes and attempts by zone over a season:
`awk -F'\\t' '${col['player']}=="Name" && ${col['event']}=="shot" && ${col['value']}==3 {{n[${col['zone']}]++; m[${col['zone']}]+=(${col['result']}=="made")}} END {{for (z in n) print z, m[z]"/"n[z]}}' {INDEX_DIR}/{PLAYS_DIR}/<season>.tsv`
(column numbers as listed above; `{INDEX_DIR}/{PLAYS_DIR}/*.tsv` covers every season).

Typical moves: a game by date or teams — grep `games.tsv`; a player's games, highs or season totals —
grep `player_games.tsv` and sort or sum a column; anything about how shots were taken, made, assisted
or defended — filter the play rows by column with `awk` and count; who scored in a stretch of a game —
that game's `{PLAYS_FILE}` for the period and clock range, using `points` and the score columns."""


# ── the same tables, queryable with SQL ──────────────────────────────────────

DB_FILE = "tables.sqlite"
#: The tables loaded, by the file each comes from under the index directory. `plays` is every
#: season's play file in one table.
DB_TABLES = ["games", "team_games", "team_periods", "player_games", "player_periods", "players",
             "teams", "play_vocab"]
#: Columns looked up by value often enough to be worth an index.
DB_INDEXES = {
    "games": ["date", "game_id"],
    "team_games": ["game_id", "team"],
    "team_periods": ["game_id"],
    "player_games": ["player", "game_id"],
    "player_periods": ["player", "game_id"],
    "plays": ["game_id", "player", "assist_by", "defender", "season", "steal_by", "turnover_by"],
}
SQL_MAX_ROWS = 200
SQL_MAX_CHARS = 20_000
SQL_SECONDS = 30


def _column_types(path: Path) -> tuple[list[str], list[str]]:
    """A table file's header and, per column, the narrowest SQL type every non-empty value fits."""
    with path.open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        kinds = ["INTEGER"] * len(header)
        for line in handle:
            cells = line.rstrip("\n").split("\t")
            for i, cell in enumerate(cells[:len(header)]):
                if not cell or kinds[i] == "TEXT":
                    continue
                if kinds[i] == "INTEGER":
                    try:
                        int(cell)
                        continue
                    except ValueError:
                        kinds[i] = "REAL"
                try:
                    float(cell)
                except ValueError:
                    kinds[i] = "TEXT"
    return header, kinds


def _typed(cell: str, kind: str) -> Any:
    if cell == "":
        return None
    if kind == "INTEGER":
        return int(cell)
    if kind == "REAL":
        return float(cell)
    return cell


def _load_tables(db: sqlite3.Connection, name: str, paths: list[Path]) -> int:
    """Every row of `paths` (one header each, the same columns) into table `name`."""
    paths = [p for p in paths if p.is_file()]
    if not paths:
        return 0
    header, kinds = _column_types(paths[0])
    for other in paths[1:]:
        h, k = _column_types(other)
        kinds = [a if a == b else ("TEXT" if "TEXT" in (a, b) else "REAL") for a, b in zip(kinds, k)]
    columns = [_header(c) or f"c{i}" for i, c in enumerate(header, start=1)]
    definitions = ", ".join(f'"{c}" {k}' for c, k in zip(columns, kinds))
    db.execute(f'CREATE TABLE "{name}" ({definitions})')
    insert = f'INSERT INTO "{name}" VALUES ({", ".join("?" * len(columns))})'
    count = 0
    for path in paths:
        with path.open() as handle:
            handle.readline()
            batch = []
            for line in handle:
                cells = line.rstrip("\n").split("\t")
                cells = (cells + [""] * len(columns))[:len(columns)]
                batch.append([_typed(c, k) for c, k in zip(cells, kinds)])
                if len(batch) >= 20_000:
                    db.executemany(insert, batch)
                    count += len(batch)
                    batch = []
            db.executemany(insert, batch)
            count += len(batch)
    for column in DB_INDEXES.get(name, []):
        if column in columns:
            db.execute(f'CREATE INDEX "{name}_{column}" ON "{name}" ("{column}")')
    return count


def _seconds(clock: Any) -> Any:
    """`MM:SS` (or `M:SS.s`) as seconds; None for anything else."""
    if clock is None:
        return None
    found = re.match(r"^\s*(\d+):(\d+(?:\.\d+)?)\s*$", str(clock))
    if not found:
        return None
    return int(found.group(1)) * 60 + float(found.group(2))


def _regexp(pattern: Any, value: Any) -> int:
    if pattern is None or value is None:
        return 0
    try:
        return 1 if re.search(str(pattern), str(value)) else 0
    except re.error as bad:
        raise ValueError(f"bad regular expression: {bad}")


#: What a query may do: read tables and call functions. Anything that writes, attaches another
#: file or changes a setting is refused before it runs.
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                    getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _authorize(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


class SqlTool(Tool):
    """One read-only SELECT over the build's tables."""

    name = "sql"
    description = (
        "Run one read-only SQLite query (SELECT or WITH ... SELECT) over the tables this build "
        "derived from the corpus — the same tables as the files under index/, with the same column "
        "names and meanings, every season's play rows together in `plays`. Columns are typed, so "
        "numbers compare and sum as numbers; an empty cell is NULL. Use it to filter, join, count, "
        "group and order in one step, and window functions (LAG/LEAD/ROW_NUMBER over "
        "`PARTITION BY game_id ORDER BY seq, part`) to see the play before or after another. Extra "
        "functions: `x REGEXP 'pattern'` (Python regular expression, case-sensitive; LIKE is "
        "case-insensitive) and `secs('MM:SS')` (a clock as seconds). Results come back as "
        "tab-separated rows under a header line, at most {max_rows} rows; when there are more, the "
        "total is reported — aggregate or add LIMIT."
    )
    DESCRIBED_SETTINGS = ("max_rows",)
    MAX_ROWS = SQL_MAX_ROWS
    parameters = [
        {"name": "query", "type": "string", "required": True,
         "description": "One SQL statement, e.g. \"SELECT zone, COUNT(*) AS att, SUM(result='made') "
                        "AS made FROM plays WHERE player='Name' AND season='19-20' AND "
                        "event='shot' AND value=3 GROUP BY zone\". Only reading is allowed."},
    ]

    def _path(self) -> Path:
        root = self.backend.corpus_root
        if root is None:
            raise ToolError("no corpus root is attached — attach() has not run, or it failed")
        return Path(root) / INDEX_DIR / DB_FILE

    def _description(self) -> str:
        text = type(self).description
        try:
            path = self._path()
        except ToolError:
            return text
        if not path.is_file():
            return text
        try:
            db = self._connect(path)
            try:
                lines = []
                for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                           "ORDER BY name"):
                    columns = [f"{row[1]} {row[2]}" for row in
                               db.execute(f'SELECT * FROM pragma_table_info("{table}")')]
                    lines.append(f"- {table}({', '.join(columns)})")
            finally:
                db.close()
        except sqlite3.Error:
            return text
        return text + "\n\nTables:\n" + "\n".join(lines)

    @staticmethod
    def _connect(path: Path) -> sqlite3.Connection:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True,
                             check_same_thread=False)
        db.create_function("secs", 1, _seconds, deterministic=True)
        db.create_function("regexp", 2, _regexp, deterministic=True)
        return db

    def run(self, query: str = "", **_: Any) -> Any:
        query = (query or "").strip().rstrip(";").strip()
        if not query:
            raise ToolError("give one SQL query to run")
        path = self._path()
        if not path.is_file():
            raise ToolError(f"the table database {INDEX_DIR}/{DB_FILE} is not in this build")
        limit_rows = int(self.settings.get("max_rows", SQL_MAX_ROWS))
        limit_chars = int(self.settings.get("max_output_chars", SQL_MAX_CHARS))
        seconds = float(self.settings.get("timeout", SQL_SECONDS))
        deadline = time.monotonic() + seconds
        notes = []
        db = self._connect(path)
        try:
            db.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20_000)
            db.set_authorizer(_authorize)
            try:
                cursor = db.execute(query)
                header = [d[0] for d in (cursor.description or [])]
                rows = cursor.fetchmany(limit_rows + 1)
            except (sqlite3.Error, ValueError) as bad:
                if "interrupted" in str(bad):
                    raise ToolError(f"the query ran longer than {seconds:g} seconds and was stopped "
                                    f"— filter on an indexed column (game_id, player, date) or "
                                    f"aggregate before joining")
                if "user-defined function" in str(bad):
                    raise ToolError("SQL error: a REGEXP pattern is not a valid Python regular "
                                    "expression, or secs() was given something that is not a clock")
                raise ToolError(f"SQL error: {bad}")
            if len(rows) > limit_rows:
                total = len(rows)
                try:
                    while True:
                        chunk = cursor.fetchmany(5000)
                        if not chunk:
                            break
                        total += len(chunk)
                    notes.append(f"{total:,} rows in all; the first {limit_rows} are shown — "
                                 f"aggregate, filter further, or add LIMIT/OFFSET")
                except sqlite3.Error:
                    notes.append(f"more than {total:,} rows; the first {limit_rows} are shown — "
                                 f"aggregate, filter further, or add LIMIT/OFFSET")
                rows = rows[:limit_rows]
        finally:
            db.close()
        if not header:
            return {"output": "(the statement returned no columns)"}
        lines = ["\t".join(header)] + ["\t".join("" if v is None else _fmt(v) for v in row)
                                        for row in rows]
        text = "\n".join(lines) + "\n"
        if not rows:
            notes.insert(0, "0 rows")
        if len(text) > limit_chars:
            text = text[:limit_chars]
            notes.append(f"output was cut at {limit_chars:,} characters — select fewer columns "
                         f"(the caption column is long) or fewer rows")
        result: dict[str, Any] = {"output": text}
        if notes:
            result["note"] = "; ".join(notes)
        return result


class ActionPlayTables(ParsedPlayFiles):
    """The tree, its tables with one play row per narrated shot and the actors of each action, and the
    same tables in one SQLite file behind a `sql` tool."""

    def _lay_out(self) -> None:
        super()._lay_out()
        index = Path(self.build_dir) / TREE / INDEX_DIR
        target = index / DB_FILE
        temporary = target.with_name(target.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        db = sqlite3.connect(str(temporary))
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            loaded = {}
            for name in DB_TABLES:
                loaded[name] = _load_tables(db, name, [index / f"{name}.tsv"])
            loaded["plays"] = _load_tables(db, "plays", sorted((index / PLAYS_DIR).glob("*.tsv")))
            db.commit()
        finally:
            db.close()
        os.replace(temporary, target)
        self.notes["sql_tables"] = loaded

    def verify_build(self, out: Path) -> list[str]:
        problems = super().verify_build(out)
        path = Path(out) / TREE / INDEX_DIR / DB_FILE
        if not path.is_file():
            return problems + [f"the build wrote no {INDEX_DIR}/{DB_FILE}"]
        try:
            db = SqlTool._connect(path)
            try:
                for name in ("games", "player_games", "team_games", "plays"):
                    (count,) = db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()
                    if not count:
                        problems.append(f"{DB_FILE} table {name} holds no rows")
            finally:
                db.close()
        except sqlite3.Error as bad:
            problems.append(f"{INDEX_DIR}/{DB_FILE} cannot be queried: {bad}")
        return problems

    def toolset(self) -> list[Any]:
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", SqlTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        text = super().env_description()
        if not (Path(self.backend.corpus_root) / INDEX_DIR / DB_FILE).is_file():
            return text
        return text + f"""

## The same tables in SQL

Every derived table above is also loaded into `{INDEX_DIR}/{DB_FILE}`, which the `sql` tool queries:
tables `games`, `team_games`, `team_periods`, `player_games`, `player_periods`, `players`, `teams`,
`play_vocab`, and `plays` (every season's play rows in one table), with the column names listed
above. Prefer `sql` for anything that filters, counts, sums, joins or compares rows — a player's or
team's shots by zone/play/finish, who assisted whom, a stretch of a game by period and clock, the
play right before or after another (`LAG`/`LEAD` over `PARTITION BY game_id ORDER BY seq, part`;
who stole, turned it over, rebounded or fouled has its own column), plays joined to box-score lines
on `game_id` — and the shell for reading documents such as the game reports and for looking at
whole captions. The tables hold exactly what the files hold: the
box-score tables are exact, the parsed play fields are only as right as the caption they came from.

Example — one player's 3-point accuracy by zone over a season:
`SELECT zone, SUM(result='made') AS made, COUNT(*) AS att FROM plays WHERE player='Name' AND
season='<season>' AND event='shot' AND value=3 GROUP BY zone ORDER BY att DESC`"""


# ── one game's scoring, reconciled with its box score ───────────────────────

#: Which shot a box-score column counts, read off its own words (`three_pointers_made` -> 3, made).
_FLOW_VALUE_WORDS = {"free": 1, "two": 2, "three": 3}
#: A window's made baskets are matched to the scoreboard's change by trying every split; beyond this
#: many unsettled baskets the earliest are dropped as unconfirmed.
FLOW_MAX_PENDING = 6
FLOW_MAX_CHARS = 18_000
FLOW_MIN_RUN = 8
_FLOW_MARK = {"named": "✓", "inferred": "=", "ambiguous": "?", "none": "?", "": "?"}


def _flow_key(column: str) -> Any:
    """`(value, 'made'|'attempted')`, `'assist'` or None for one box-score column name."""
    words = column.split("_")
    if words and words[0].startswith("assist"):
        return "assist"
    values = [_FLOW_VALUE_WORDS[w] for w in words if w in _FLOW_VALUE_WORDS]
    kinds = [w for w in words if w in ("made", "attempted")]
    if len(values) == 1 and len(kinds) == 1:
        return values[0], kinds[0]
    return None


def _flow_rows(db: sqlite3.Connection, table: str, game_id: str) -> list[dict]:
    args: list[Any] = [game_id, int(game_id) if game_id.isdigit() else game_id]
    cursor = db.execute(f'SELECT * FROM "{table}" WHERE game_id IN (?, ?)', args)
    names = [d[0] for d in cursor.description or []]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _flow_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and float(value).is_integer():
        return int(value)
    text = str(value if value is not None else "").strip()
    return int(text) if text.isdigit() else None


def _flow_clock(secs: float | None) -> str:
    if secs is None:
        return "--:--"
    whole = int(round(secs))
    return f"{whole // 60:02d}:{whole % 60:02d}"


def _flow_period_name(period: int) -> str:
    return f"Q{period}" if period <= 4 else f"OT{period - 4}"


def _flow_position(text: str, end: bool) -> tuple:
    """`'4 06:00'`, `'Q4 6:00'`, `'OT1 2:30'`, `'3'` (a whole period) or `'#37'` (an event number)
    as a comparable position."""
    text = str(text).strip()
    found = re.match(r"^#\s*(\d+)$", text)
    if found:
        return ("event", int(found.group(1)))
    found = re.match(r"^(?:(?:q|p|period)\s*(\d+)|ot\s*(\d*)|(\d+)(?:st|nd|rd|th)?)\s*[,@ ]?\s*"
                     r"(\d{1,2}:\d{2}(?:\.\d+)?)?$", text, re.I)
    if not found:
        raise ToolError(f"cannot read the position {text!r}: give a period and a clock remaining "
                        f"such as '4 06:00', 'OT1 2:30', a whole period such as '3', or an event "
                        f"number from the log such as '#37'")
    if found.group(1) or found.group(3):
        period = int(found.group(1) or found.group(3))
    else:
        period = 4 + int(found.group(2) or 1)
    secs = _seconds(found.group(4)) if found.group(4) else None
    if secs is None:
        return ("clock", (period, 0.0 if end else -1e9))
    return ("clock", (period, -secs))


class GameFlow:
    """One game's scoring, event by event, from the caption scoreboard checked against the box score.

    The order and timing of baskets come from the clip windows and the scoreboard their captions
    read, kept only where it rises steadily and stays inside the box score's running total at each
    period's end; every point the box score gives a team in a period is therefore in the log, the
    ones no caption tells as `uncaptioned`. Each basket is then credited to a player the box score
    allows: the caption's own shooter when his line for that period still has such a make left
    (`named`), otherwise the one teammate who does (`inferred`), otherwise the teammates who might
    (`ambiguous`).
    """

    def __init__(self, db: sqlite3.Connection, game_id: str) -> None:
        self.game_id = game_id
        games = _flow_rows(db, "games", game_id)
        if not games:
            raise ToolError(f"no game {game_id!r} in the games table — find its game_id there first "
                            f"(by date and teams)")
        self.game = games[0]
        self.team1, self.team2 = str(self.game.get("team1") or ""), str(self.game.get("team2") or "")
        self.teams = (self.team1, self.team2)
        self.short = self._short_names()
        self.team_periods = _flow_rows(db, "team_periods", game_id)
        self.player_periods = _flow_rows(db, "player_periods", game_id)
        self.plays = _flow_rows(db, "plays", game_id)
        self.notes: list[str] = []
        self.unconfirmed: Counter = Counter()
        self._ledger()
        self._order_plays()
        self.events: list[dict] = []
        self._scoring()
        if any(self.unconfirmed.values()):
            self.notes.append("baskets a caption called made that never moved the scoreboard (left "
                              "out): " + ", ".join(f"{_flow_period_name(p)} {n}" for p, n in
                                                   sorted(self.unconfirmed.items()) if n))
        self._credit()
        self._misses()
        self._number()

    # ── inputs ───────────────────────────────────────────────────────────────

    def _short_names(self) -> dict[str, str]:
        short = {}
        for team in self.teams:
            words = team.split()
            short[team] = words[-1] if words else team
        if len(set(short.values())) < len(short):
            short = {team: team for team in self.teams}
        return short

    def _canon(self, name: Any) -> str:
        """A box-score team name as the games table writes it: the same, or the one of the two
        sharing its last word."""
        name = str(name or "")
        if name in self.teams:
            return name
        last = name.split()[-1:] if name else []
        same = [t for t in self.teams if t.split()[-1:] == last]
        return same[0] if len(same) == 1 else name

    def _ledger(self) -> None:
        """Per-period team points and per-period player lines, from the box score."""
        self.points: dict[tuple[str, int], int] = {}
        self.team_box: dict[tuple[str, int], Counter] = {}
        for row in self.team_periods:
            period, team = _flow_int(row.get("period")), self._canon(row.get("team"))
            if period is None or team not in self.teams:
                continue
            got = Counter()
            for column, value in row.items():
                key = _flow_key(column)
                if key is not None and _flow_int(value) is not None:
                    got[key] += _flow_int(value)
            self.team_box[(team, period)] = got
            if _flow_int(row.get("points")) is not None:
                self.points[(team, period)] = _flow_int(row.get("points"))
        self.left: dict[tuple[int, str, str], Counter] = {}
        self.box_line: dict[tuple[int, str, str], Counter] = {}
        self.roster: dict[str, str] = {}
        for row in self.player_periods:
            period, team = _flow_int(row.get("period")), self._canon(row.get("team"))
            player = str(row.get("player") or "")
            if period is None or not player:
                continue
            got: dict = {}
            for column, value in row.items():
                key = _flow_key(column)
                if key is not None and _flow_int(value) is not None:
                    got[key] = got.get(key, 0) + _flow_int(value)
            line = Counter()
            for value in (1, 2, 3):
                made, tried = got.get((value, "made"), 0), got.get((value, "attempted"), 0)
                line[(value, "made")] += made
                line[(value, "missed")] += max(tried - made, 0)
            line["assist"] += got.get("assist", 0)
            self.box_line[(period, team, player)] = line
            self.left[(period, team, player)] = Counter(line)
            self.roster.setdefault(player, team)
        periods = {p for _, p in self.points} | {_flow_int(r.get("period")) for r in self.plays}
        self.periods = sorted(p for p in periods if p is not None)

    def _order_plays(self) -> None:
        def key(row: dict) -> tuple:
            seq, part = _flow_int(row.get("seq")), _flow_int(row.get("part"))
            return (_flow_int(row.get("period")) or 0, 10**9 if seq is None else seq, part or 0)

        self.plays.sort(key=key)
        self.length: dict[int, float] = {}
        for row in self.plays:
            period = _flow_int(row.get("period"))
            secs = _seconds(row.get("clock_start_remaining"))
            if period is not None and secs is not None:
                self.length[period] = max(self.length.get(period, 0.0), secs)
        for period, secs in list(self.length.items()):
            self.length[period] = 60.0 * -(-secs // 60)

    def _elapsed(self, period: int, secs: float | None) -> float | None:
        if secs is None or any(p not in self.length for p in range(1, period + 1)):
            return None
        return sum(self.length[p] for p in range(1, period)) + self.length[period] - secs

    @staticmethod
    def _value(row: dict) -> int | None:
        value = _flow_int(row.get("value"))
        return value if value in (1, 2, 3) else None

    def _made(self, row: dict) -> bool:
        return row.get("event") in ("shot", "free_throw") and row.get("result") == "made" \
            and self._value(row) is not None

    def _side(self, row: dict) -> str:
        """The team a caption row's own names put the shot with: its shooter's, or else the
        opponent of its defender."""
        team = self.roster.get(str(row.get("player") or ""), "")
        if team in self.teams:
            return team
        defender = self.roster.get(str(row.get("defender") or ""), "")
        if defender in self.teams:
            return self.team2 if defender == self.team1 else self.team1
        return ""

    # ── the scoreboard ───────────────────────────────────────────────────────

    def _scoring(self) -> None:
        cum = [0, 0]
        for period in self.periods:
            known = all((team, period) in self.points for team in self.teams)
            start = tuple(cum)
            end = (cum[0] + self.points.get((self.team1, period), 0),
                   cum[1] + self.points.get((self.team2, period), 0)) if known else None
            prev = start
            pending: list[tuple[dict, bool]] = []
            rows = [r for r in self.plays if _flow_int(r.get("period")) == period]
            kept = self._readings(rows, start, end)
            for k, row in enumerate(rows):
                if self._made(row):
                    pending.append((row, False))
                if k not in kept:
                    continue
                now = kept[k]
                pending = self._settle(period, pending, prev, now, row)
                prev = now
            if end:
                pending = self._settle(period, pending, prev, end, None)
                cum = list(end)
            else:
                cum = list(prev)
                self.notes.append(f"{_flow_period_name(period)}: the box score has no team line for "
                                  f"this period, so its scoring is only what the scoreboard read")
            self.unconfirmed[period] += len(pending)

    @staticmethod
    def _readings(rows: list[dict], start: tuple, end: tuple | None) -> dict[int, tuple]:
        """Row index -> scoreboard, for the longest run of the period's readings that never goes
        down for either team and stays between the score at the period's start and at its end."""
        found = []
        for k, row in enumerate(rows):
            a, b = _flow_int(row.get("team1_score")), _flow_int(row.get("team2_score"))
            if a is None or b is None or a < start[0] or b < start[1]:
                continue
            if end and (a > end[0] or b > end[1]):
                continue
            found.append((k, (a, b)))
        best: list[int] = []
        back: list[int] = []
        for i, (_, (a, b)) in enumerate(found):
            best.append(1)
            back.append(-1)
            for j in range(i):
                pa, pb = found[j][1]
                if pa <= a and pb <= b and best[j] + 1 > best[i]:
                    best[i], back[i] = best[j] + 1, j
        kept: dict[int, tuple] = {}
        i = max(range(len(found)), key=lambda x: (best[x], x)) if found else -1
        while i != -1:
            kept[found[i][0]] = found[i][1]
            i = back[i]
        return kept

    def _settle(self, period: int, pending: list, prev: tuple, now: tuple, at: dict | None) -> list:
        """Account for the scoreboard's change from `prev` to `now` with the made baskets pending,
        crediting the rest to uncaptioned scoring; returns the baskets that it did not explain,
        carried once into the next change."""
        d = (now[0] - prev[0], now[1] - prev[1])
        if len(pending) > FLOW_MAX_PENDING:
            self.unconfirmed[period] += len(pending) - FLOW_MAX_PENDING
            pending = pending[-FLOW_MAX_PENDING:]
        best, best_score = None, None
        if d != (0, 0) and pending:
            import itertools

            for choice in itertools.product((0, 1, 2), repeat=len(pending)):
                sums = [0, 0]
                score = 0
                for (row, carried), side in zip(pending, choice):
                    if not side:
                        continue
                    team = self.teams[side - 1]
                    sums[side - 1] += self._value(row)
                    own = self._side(row)
                    score += 10 if own == team else (-10 if own else 0)
                    score -= 1 if carried else 0
                if sums[0] > d[0] or sums[1] > d[1]:
                    continue
                score += 100 * (sums[0] + sums[1])
                if best_score is None or score > best_score:
                    best, best_score = choice, score
        if best is None:
            best = (0,) * len(pending)
        score = list(prev)
        clock = _seconds(at.get("clock_end_remaining")) if at else 0.0
        used = [0, 0]
        for (row, _), side in zip(pending, best):
            if not side:
                continue
            team = self.teams[side - 1]
            score[side - 1] += self._value(row)
            used[side - 1] += self._value(row)
            self.events.append(self._event(period, _seconds(row.get("clock_end_remaining")), team,
                                           self._value(row), row, tuple(score), "caption"))
        for side in (0, 1):
            rest = d[side] - used[side]
            if rest > 0:
                score[side] += rest
                self.events.append(self._event(period, clock, self.teams[side], rest, None,
                                               tuple(score), "uncaptioned", end=at is None))
        self.unconfirmed[period] += sum(1 for (_, carried), side in zip(pending, best)
                                        if carried and not side)
        return [(row, True) for (row, carried), side in zip(pending, best) if not side and not carried]

    def _event(self, period: int, secs: float | None, team: str, points: int, row: dict | None,
               score: tuple, kind: str, end: bool = False) -> dict:
        return {"period": period, "secs": secs, "team": team, "points": points, "row": row,
                "score": score, "kind": kind, "end": end, "player": "", "status": "",
                "options": [], "assist": "", "made": True}

    # ── who ──────────────────────────────────────────────────────────────────

    def _players(self, period: int, team: str) -> list[str]:
        return [name for (p, t, name) in self.left if p == period and t == team]

    def _assign(self, items: list[dict], kind: str) -> None:
        """Credit each item (one shot of `item['value']`) to a player whose period line has room."""
        for item in items:
            row = item["row"]
            name = str(row.get("player") or "") if row else ""
            room = self.left.get((item["period"], item["team"], name))
            if name and room is not None and room[(item["value"], kind)] > 0:
                room[(item["value"], kind)] -= 1
                item["player"], item["status"] = name, "named"
        pending = [i for i in items if not i["status"] and i["value"] in (1, 2, 3)]
        changed = True
        while pending and changed:
            changed = False
            still = []
            for item in pending:
                options = [n for n in self._players(item["period"], item["team"])
                           if self.left[(item["period"], item["team"], n)][(item["value"], kind)] > 0]
                if len(options) == 1:
                    self.left[(item["period"], item["team"], options[0])][(item["value"], kind)] -= 1
                    item["player"], item["status"] = options[0], "inferred"
                    changed = True
                elif not options:
                    item["status"] = "none"
                else:
                    item["options"] = options
                    still.append(item)
            pending = still
        for item in pending:
            item["status"] = "ambiguous"
            item["options"] = sorted(item["options"], key=lambda n: -self.left[
                (item["period"], item["team"], n)][(item["value"], kind)])

    def _credit(self) -> None:
        covered = {(p, t) for p, t, _ in self.left}
        for event in self.events:
            event["value"] = event["points"] if event["points"] in (1, 2, 3) else 0
            if event["row"] is not None:
                event["value"] = self._value(event["row"]) or 0
        mine = [e for e in self.events if (e["period"], e["team"]) in covered and e["value"]]
        # captioned baskets first, so an uncaptioned one takes what they leave
        self._assign([e for e in mine if e["row"] is not None], "made")
        self._assign([e for e in mine if e["row"] is None], "made")
        for event in self.events:
            row = event["row"]
            if row is None or event["value"] not in (2, 3):
                continue
            passer = str(row.get("assist_by") or "")
            if not passer:
                continue
            room = self.left.get((event["period"], event["team"], passer))
            if room is not None and passer != event["player"] and room["assist"] > 0:
                room["assist"] -= 1
                event["assist"] = passer
            else:
                event["assist"] = passer + "?"

    def _misses(self) -> None:
        self.missed: list[dict] = []
        covered = {(p, t) for p, t, _ in self.left}
        for row in self.plays:
            if row.get("event") not in ("shot", "free_throw") or row.get("result") != "missed":
                continue
            value, period = self._value(row), _flow_int(row.get("period"))
            if value is None or period is None:
                continue
            item = self._event(period, _seconds(row.get("clock_end_remaining")), self._side(row), 0,
                               row, (), "caption")
            item["made"], item["value"] = False, value
            self.missed.append(item)
        self._assign([m for m in self.missed if m["team"] and (m["period"], m["team"]) in covered],
                     "missed")

    def _number(self) -> None:
        """The log: baskets in scoreboard order, each miss slotted in before the first basket at or
        after its clock, numbered from 1."""
        def place(item: dict) -> tuple:
            return (item["period"], -(item["secs"] if item["secs"] is not None else 0.0))

        misses = [m for _, m in sorted(enumerate(self.missed), key=lambda km: (place(km[1]), km[0]))]
        self.log = []
        score: tuple = (0, 0)
        k = 0
        for event in self.events:
            while k < len(misses) and place(misses[k]) <= place(event):
                misses[k]["score"] = score
                self.log.append(misses[k])
                k += 1
            self.log.append(event)
            score = event["score"]
        for miss in misses[k:]:
            miss["score"] = score
            self.log.append(miss)
        for number, item in enumerate(self.log, start=1):
            item["n"] = number

    # ── rendering ────────────────────────────────────────────────────────────

    def _margin(self, score: tuple) -> str:
        diff = score[0] - score[1]
        if diff == 0:
            return "tied"
        return f"{self.short[self.team1 if diff > 0 else self.team2]} +{abs(diff)}"

    def _when(self, item: dict) -> str:
        clock = ("end" if item.get("end") else _flow_clock(item["secs"]))
        elapsed = self._elapsed(item["period"], item["secs"])
        game_time = f" [{_flow_clock(elapsed)}]" if elapsed is not None else ""
        approx = "~" if item["kind"] == "uncaptioned" else " "
        return f"{_flow_period_name(item['period'])} {approx}{clock}{game_time}"

    def _who(self, item: dict) -> str:
        mark = _FLOW_MARK.get(item["status"], "?")
        if item["player"]:
            return f"{item['player']}{mark}"
        if item["options"]:
            return "one of " + "/".join(item["options"][:4]) + ("/…" if len(item["options"]) > 4 else "") + "?"
        return "?"

    def _what(self, item: dict) -> str:
        row = item["row"]
        if row is None:
            return "(no caption tells it; scoreboard only)"
        if row.get("event") == "free_throw":
            text = "FT"
        else:
            text = f"{item['value']}PT"
        for column in ("zone", "play", "finish", "move", "contest"):
            value = row.get(column)
            if value:
                text += f" {value}"
        if item.get("assist"):
            text += f", ast {item['assist']}"
        return text

    def line(self, item: dict) -> str:
        team = self.short.get(item["team"], item["team"] or "team?")
        if item["made"]:
            head = f"#{item['n']:<3} {self._when(item)}  {team} +{item['points']}  " \
                   f"{item['score'][0]}-{item['score'][1]} ({self._margin(item['score'])})"
        else:
            head = f"#{item['n']:<3} {self._when(item)}  {team} miss  " \
                   f"{item['score'][0]}-{item['score'][1]}" if item["score"] else \
                   f"#{item['n']:<3} {self._when(item)}  {team} miss"
        return f"{head} | {self._who(item)} {self._what(item)}"

    def summary(self) -> list[str]:
        out = []
        biggest = {self.team1: (0, []), self.team2: (0, [])}
        first_lead: dict[str, dict] = {}
        changes = ties = 0
        leader = None
        for item in (e for e in self.log if e["made"]):
            diff = item["score"][0] - item["score"][1]
            team = self.team1 if diff > 0 else (self.team2 if diff < 0 else None)
            if team:
                size, where = biggest[team]
                if abs(diff) > size:
                    biggest[team] = (abs(diff), [item])
                elif abs(diff) == size:
                    where.append(item)
                first_lead.setdefault(team, item)
                if leader and team != leader:
                    changes += 1
                leader = team
            else:
                ties += 1
        for team in self.teams:
            size, where = biggest[team]
            if size:
                at = "; ".join(f"#{i['n']} {self._when(i).strip()} {i['score'][0]}-{i['score'][1]}"
                               for i in where[:3])
                out.append(f"largest {self.short[team]} lead: {size} (reached at {at}"
                           f"{'; …' if len(where) > 3 else ''}); first {self.short[team]} lead at "
                           f"#{first_lead[team]['n']} {self._when(first_lead[team]).strip()}")
            else:
                out.append(f"{self.short[team]} never led")
        out.append(f"lead changes: {changes}; ties after a basket: {ties}")
        runs, current = [], []
        for item in (e for e in self.log if e["made"]):
            if current and item["team"] != current[0]["team"]:
                runs.append(current)
                current = []
            current.append(item)
        if current:
            runs.append(current)
        for run in runs:
            total = sum(i["points"] for i in run)
            if total >= FLOW_MIN_RUN:
                a, b = run[0], run[-1]
                side = self.teams.index(a["team"])
                was = list(a["score"])
                was[side] -= a["points"]
                out.append(f"{self.short[a['team']]} {total}-0 run: #{a['n']} {self._when(a).strip()} "
                           f"→ #{b['n']} {self._when(b).strip()}, {was[0]}-{was[1]} to "
                           f"{b['score'][0]}-{b['score'][1]}")
        return out

    def coverage(self) -> list[str]:
        out = []
        for period in self.periods:
            parts = []
            for team in self.teams:
                made = [e for e in self.events if e["period"] == period and e["team"] == team]
                told = sum(e["points"] for e in made if e["kind"] == "caption")
                total = sum(e["points"] for e in made)
                parts.append(f"{self.short[team]} {total} pts ({told} told by captions)")
            text = f"{_flow_period_name(period)}: " + ", ".join(parts)
            out.append(text)
        return out

    def stretch(self, items: list[dict]) -> list[str]:
        out = []
        made = [i for i in items if i["made"]]
        if made:
            before = None
            first = items[0]["n"]
            for item in self.log:
                if item["n"] >= first:
                    break
                if item["made"]:
                    before = item["score"]
            before = before or (0, 0)
            after = made[-1]["score"]
            out.append(f"score {before[0]}-{before[1]} → {after[0]}-{after[1]}: "
                       f"{self.short[self.team1]} {after[0] - before[0]}, "
                       f"{self.short[self.team2]} {after[1] - before[1]}")
        for team in self.teams:
            mine = [i for i in items if i["team"] == team]
            if not mine:
                continue
            parts = []
            for value, label in ((2, "2PT"), (3, "3PT"), (1, "FT")):
                hits = sum(1 for i in mine if i["made"] and i["value"] == value and i["row"] is not None)
                misses = sum(1 for i in mine if not i["made"] and i["value"] == value)
                parts.append(f"{label} {hits}/{hits + misses}")
            loose = sum(i["points"] for i in mine if i["made"] and i["row"] is None)
            players: dict[str, list[int]] = {}
            for item in mine:
                if not item["made"]:
                    continue
                if item["player"]:
                    players.setdefault(item["player"], [0, 0])[0] += item["points"]
                for name in item["options"] if not item["player"] else []:
                    players.setdefault(name, [0, 0])[1] += item["points"]
            scorers = ", ".join(f"{n} {sure}" + (f" (+up to {maybe})" if maybe else "")
                                for n, (sure, maybe) in sorted(players.items(),
                                                               key=lambda kv: -kv[1][0]))
            out.append(f"{self.short[team]}: captioned makes/attempts " + ", ".join(parts)
                       + (f"; {loose} pts only on the scoreboard" if loose else "")
                       + f"; points by player: {scorers or 'none credited'}")
        return out


class GameFlowTool(Tool):
    """One game's scoring log, its leads and runs, and any stretch of it, reconciled with the box
    score."""

    name = "game_flow"
    description = (
        "One game's scoring, basket by basket, with every basket credited to a player the box "
        "score allows. Caption names are often wrong (a famous player or the defender is named for "
        "someone else's shot), so this tool does not trust them: it rebuilds the order of scoring "
        "from the scoreboard the captions read, keeps each period's points equal to the box score's, "
        "and gives each basket to the caption's shooter only if that player's box-score line for the "
        "period still has such a make left (✓); otherwise to the one teammate who does (=), or lists "
        "the teammates who might (?). Points the scoreboard shows but no caption tells are logged as "
        "`~` with the clock they were first seen. It reports each team's largest lead (when reached), "
        "first lead, lead changes and scoring runs, per-period coverage, and numbers every line "
        "(#n). Give `start`/`end` to get one stretch with its score change, each team's captioned "
        "makes/attempts by shot value and each player's points (sure, plus 'up to' from baskets "
        "that may be his). Use it for anything about a stretch of one game — a run, a comeback, "
        "after someone left or before a lead was lost, who scored when, how long a lead lasted. "
        "Clocks are time remaining in the period; [mm:ss] is game time elapsed."
    )
    parameters = [
        {"name": "game_id", "type": "string", "required": True,
         "description": "The game's game_id, as in the games table."},
        {"name": "start", "type": "string", "required": False,
         "description": "Where the stretch starts (exclusive): an event number from an earlier "
                        "log ('#37' = everything after #37), a period and clock remaining "
                        "('4 06:00', 'OT1 2:30') or a whole period ('3' = from the start of Q3). "
                        "Omit for the start of the game."},
        {"name": "end", "type": "string", "required": False,
         "description": "Where it ends (inclusive): '#52', '4 00:35', or '4' (through the end of "
                        "Q4). Omit for the end of the game."},
        {"name": "misses", "type": "boolean", "required": False,
         "description": "Also list missed shots and free throws (default: only when a stretch is "
                        "given)."},
    ]

    def _db(self) -> sqlite3.Connection:
        root = self.backend.corpus_root
        if root is None:
            raise ToolError("no corpus root is attached")
        path = Path(root) / INDEX_DIR / DB_FILE
        if not path.is_file():
            raise ToolError(f"the table database {INDEX_DIR}/{DB_FILE} is not in this build")
        return SqlTool._connect(path)

    def run(self, game_id: Any = "", start: Any = None, end: Any = None, misses: Any = None,
            **_: Any) -> str:
        game_id = str(game_id or "").strip()
        if not game_id:
            raise ToolError("give the game_id of one game")
        db = self._db()
        try:
            flow = GameFlow(db, game_id)
        finally:
            db.close()
        g = flow.game
        ranged = bool(start) or bool(end)
        show_misses = bool(misses) if misses is not None else ranged
        if isinstance(misses, str):
            show_misses = misses.strip().lower() in ("1", "true", "yes")
        head = [f"{g.get('date', '')} {g.get('season_type', '')} game {game_id}: "
                f"{flow.team1} {g.get('team1_score', '')} – {flow.team2} {g.get('team2_score', '')} "
                f"(scores below are {flow.short[flow.team1]}-{flow.short[flow.team2]})"]
        per = []
        for team in flow.teams:
            per.append(f"{flow.short[team]} " + "-".join(
                str(flow.points.get((team, p), "?")) for p in flow.periods))
        head.append("by period: " + "; ".join(per))
        ranged = bool(start) or bool(end)
        if not ranged:
            head += flow.summary()
            head += flow.coverage()
        head += flow.notes

        items = flow.log
        if ranged:
            lo = _flow_position(start, end=False) if start else None
            hi = _flow_position(end, end=True) if end else None

            def place(item: dict) -> tuple:
                return (item["period"], -(item["secs"] if item["secs"] is not None else 0.0))

            def inside(item: dict) -> bool:
                if lo is not None:
                    if lo[0] == "event" and item["n"] <= lo[1]:
                        return False
                    if lo[0] == "clock" and place(item) <= lo[1]:
                        return False
                if hi is not None:
                    if hi[0] == "event" and item["n"] > hi[1]:
                        return False
                    if hi[0] == "clock" and place(item) > hi[1]:
                        return False
                return True

            items = [i for i in items if inside(i)]
        totals = flow.stretch(items) if ranged else []
        if not show_misses:
            items = [i for i in items if i["made"]]
        body = [flow.line(i) for i in items]
        text = "\n".join(head) + "\n\n"
        if ranged:
            text += (f"STRETCH after {start or 'tip-off'} through {end or 'the end'}:\n"
                     + "\n".join(totals or ["nothing logged"]) + "\n\n")
        text += "\n".join(body) if body else "(no lines in this range)"
        limit = int(self.settings.get("max_output_chars", FLOW_MAX_CHARS))
        if len(text) > limit:
            text = text[:limit] + "\n… cut here — give start/end to see one stretch"
        return text


class GameFlowTables(ActionPlayTables):
    """The parent's build, unchanged, with one more tool over its tables."""

    def toolset(self) -> list[Any]:
        from evosearch.tools.registry import build_toolset

        if getattr(self, "backend", None) is None:
            raise RuntimeError("attach() must run before toolset()")
        return build_toolset(["shell", SqlTool, GameFlowTool], self.backend,
                             settings=getattr(self, "tool_settings", {}))

    def env_description(self) -> str:
        text = super().env_description()
        return text + """

## One game's scoring: `game_flow`

The names in the captions are often wrong — a caption may name a star, a player from another
season or the defender for someone else's shot — so a player's count built from the `player` column
can be far from his box score. For anything inside one game (a run, a comeback, the stretch after a
lead peaked or a player left, who scored or assisted in it, how long it took), call `game_flow` with
the game_id: it rebuilds the scoring from the scoreboard, checks every scorer against the period box
score, and numbers each basket so a second call with `start`/`end` gives that stretch's totals.
Prefer its ✓ and = credits and its stretch totals over counting caption names yourself; a `?`
basket is one of the listed players. Totals for whole periods or games come from the box-score
tables, which are exact."""


#: The seed's prompt, with its one sentence about how the corpus is reached naming both tools.
_SHELL_ONLY = "The\ncorpus is ordinary files in ordinary directories, and you reach it with a read-only shell."
_BOTH_TOOLS = ("The\ncorpus is ordinary files in ordinary directories, which you reach with a read-only "
               "shell, and\ntables derived from them, which you query with read-only SQL.")


_THREE_TOOLS = ("The\ncorpus is ordinary files in ordinary directories, which you reach with a read-only "
                "shell,\ntables derived from them, which you query with read-only SQL, and one game's "
                "scoring\nrebuilt against its box score, which `game_flow` lays out.")


class Candidate(RawFilesAgent):
    representation = GameFlowTables
    system_prompt = RawFilesAgent.system_prompt.replace(_SHELL_ONLY, _THREE_TOOLS)


def _points_label(columns: dict) -> str:
    """The label the team sheet uses for points: the stat summed into a game's score."""
    for label in columns:
        if _header(label) == "points":
            return label
    return ""

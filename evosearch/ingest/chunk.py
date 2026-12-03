"""Split a record's text into smaller records, one per sentence.

A whole document is a poor unit to embed: one vector spread over a 10 KB stat sheet barely moves
for the specific fact you searched for. So a document becomes one record per sentence, and each
carries its neighbouring sentences in `meta["window"]` so a hit can be read in context.

Sentence splitting is done here rather than by a library because the general-purpose ones are
wrong on this corpus. A tokenizer trained on ordinary English breaks basketball text at every
initial:

    "A.J. Smith hit the shot."    ->   "A.J. " | "Smith hit the shot. "
    "Chris Jones Jr. added 12."   ->   "Chris Jones Jr. " | "added 12. "
    "The No. 1 seed advanced."    ->   "The No. " | "1 seed advanced. "

The rule below keeps those together: a period only ends a sentence when the word before it is
neither a single initial nor a known abbreviation.

A blank line also ends a piece. Prose is unaffected by that — a paragraph break falls where a
sentence already ended — but the stat sheets are not prose and contain no sentence-ending
punctuation at all, so without it a 10 KB player sheet would become a single vector. With it,
each sheet breaks at its own section boundaries into per-period, per-team blocks.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator

from evosearch.ingest.records import Record

__all__ = ["sentences", "split_sentences", "DEFAULT_WINDOW"]

DEFAULT_WINDOW = 3

#: Words that end in a period without ending a sentence. Lower-cased for comparison.
ABBREVIATIONS = frozenset("""
    jr sr mr mrs ms dr prof st mt no vs etc inc co ltd corp dept est approx
    jan feb mar apr jun jul aug sep sept oct nov dec
    a.m p.m u.s u.k
""".split())

#: A run of sentence-ending punctuation followed by whitespace or the end of the text.
_BOUNDARY = re.compile(r"[.!?]+(?=\s|$)")

#: A blank line — the only structural break the splitter honours.
_BLANK_LINE = re.compile(r"\n[ \t]*\n")

#: The final word before a candidate boundary — letters, digits and interior periods.
_WORD_BEFORE = re.compile(r"([\w.]+)$", re.UNICODE)


def _ends_a_sentence(text: str, punct_start: int) -> bool:
    """Is the punctuation at `punct_start` a real sentence end?"""
    before = _WORD_BEFORE.search(text[:punct_start])
    if before is None:
        return True
    word = before.group(1)

    # "J.J", "N.C", "B.J" — the last piece is a single letter, so this is an initial
    last_piece = word.rsplit(".", 1)[-1] or word
    if len(last_piece) == 1 and last_piece.isalpha():
        return False

    if word.lower().strip(".") in ABBREVIATIONS:
        return False

    return True


def split_sentences(text: str) -> list[str]:
    """Split text into pieces at sentence ends and blank lines.

    Returns the text unchanged, as a single item, when it has neither.
    """
    # each cut is (where this piece ends, where the next one starts) — they differ for a blank
    # line, whose own characters belong to neither piece
    cuts: list[tuple[int, int]] = []
    for match in _BOUNDARY.finditer(text):
        if _ends_a_sentence(text, match.start()):
            cuts.append((match.end(), match.end()))
    for match in _BLANK_LINE.finditer(text):
        cuts.append((match.start(), match.end()))
    cuts.sort()

    pieces: list[str] = []
    start = 0
    for piece_end, next_start in cuts:
        if piece_end > start:
            piece = text[start:piece_end].strip()
            if piece:
                pieces.append(piece)
        start = max(start, next_start)

    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def sentences(records: Iterable[Record], window: int = DEFAULT_WINDOW) -> Iterator[Record]:
    """One record per sentence, each carrying `window` neighbours either side as context.

    The chunk's own sentence is what gets embedded and matched; the window is what a reader — or
    the agent — needs to make sense of the hit. Chunk ids are `<parent doc_id>#<n>`, so a result
    always names the document it came from.
    """
    for record in records:
        pieces = split_sentences(record.text)
        if not pieces:
            continue
        for i, piece in enumerate(pieces):
            context = " ".join(pieces[max(0, i - window): i + window + 1])
            yield Record(
                doc_id=f"{record.doc_id}#{i}",
                doc_type=record.doc_type,
                text=piece,
                sport=record.sport,
                season=record.season,
                game_id=record.game_id,
                meta={**record.meta,
                      "parent_doc_id": record.doc_id,
                      "chunk_index": i,
                      "window": context},
            )

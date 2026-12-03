"""Give records a vector, from their text, using BGE-M3.

BGE-M3 turns a piece of text into 1024 numbers. It is used for two different things that happen
to both be text: the documents, and the text of each video clip — its recorded event captions in an
Oracle corpus, its generated caption in a Default one.

Every embedder in this project has the same shape: records in, the same records out with `vector`
set. Nothing else about a record changes.

Parallelism is by shard, not by process pool. One process takes one slice of the work on one GPU
and writes its results straight out; a SLURM array runs several. That is how evaluation is already
parallelised, and it means there is no worker spawning, no temporary files and no merge step in
this file.
"""

from __future__ import annotations

import os
import threading
from typing import Iterable, Iterator

from evosearch.ingest.records import Record

__all__ = ["MODEL", "DIM", "PADDED_CHARS", "EMBEDDED_CHARS", "bge_m3", "shard", "load_model"]

MODEL = "BAAI/bge-m3"
DIM = 1024

#: The most one group of texts may ask of the GPU, counted as **the number of texts in it times the
#: length of the longest.** The model pads every text in a group out to the longest one, so a group
#: costs what it would if all of its texts were that long, and its total says nothing about it.
#:
#: A count on its own cannot stand in for this. A representation may index sentences or whole
#: documents, and the same number of either differs by orders of magnitude in what it asks for. The
#: value is set to a fraction of one card, so a shard holding something else still has room.
PADDED_CHARS = 1_000_000

#: The most text the model turns into one vector. Text past this does not reach the vector, so design
#: what gets embedded accordingly. Stated in characters because a record's length is what a
#: representation controls; the conversion from tokens is this corpus's own and approximate.
EMBEDDED_CHARS = 31_000

_MODEL_CACHE: dict[tuple[str, str | None], object] = {}
#: Held while a model is loaded, so two threads asking at once load it once.
_MODEL_LOCK = threading.Lock()


def load_model(model_name: str = MODEL, device: str | None = None):
    """Load the embedding model once per process.

    A **build** shard gets its own GPU from `srun --gpus=1`, so torch sees one device, picks it, and
    `device=None` is right.

    An **evaluation** worker does not. Eight of them land on the node the models are served from,
    with no GPU of their own, and torch falls through to `cuda:0` — where the agent model already
    holds most of its memory — so eight workers land on one full device and die out of memory
    before their first turn. When `EMBEDDING_GPUS` names devices, a worker takes one by its array
    index instead.
    """
    if device is None:
        device = gpu_from_environment()
    key = (model_name, device)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            _MODEL_CACHE[key] = HuggingFaceEmbedding(
                model_name=model_name, embed_batch_size=256, device=device)
        return _MODEL_CACHE[key]


def shard(records: Iterable[Record], index: int, total: int) -> Iterator[Record]:
    """Take one slice of a stream, by position.

    Slicing by position rather than by game keeps the shards even when documents differ wildly in
    length, and it needs no coordination between them.
    """
    if total < 1 or not 0 <= index < total:
        raise ValueError(f"bad shard {index}/{total}")
    for i, record in enumerate(records):
        if i % total == index:
            yield record


def bge_m3(records: Iterable[Record], batch: int = 256, model_name: str = MODEL,
           device: str | None = None, embed_field: str = "text",
           padded_chars: int = PADDED_CHARS) -> Iterator[Record]:
    """Records in, the same records out with `vector` set.

    `embed_field` names what gets embedded. It is the record's own text by default; a
    representation that wants the surrounding window embedded instead of the bare sentence can
    say so without changing anything else.

    **A group closes at whichever limit it meets first**, `batch` records or `padded_chars`. Texts
    short enough for the count to bind never reach the second one, so a representation of sentences
    is grouped by count and one of whole documents by size.
    """
    model = load_model(model_name, device)
    pending: list[tuple[Record, str]] = []
    longest = 0

    def flush() -> Iterator[Record]:
        nonlocal longest
        if not pending:
            return
        vectors = model._get_text_embeddings([text for _, text in pending])
        for (record, _), vector in zip(pending, vectors):
            yield record.with_vector(list(vector))
        pending.clear()
        longest = 0

    for record in records:
        text = (record.text if embed_field == "text"
                else str(record.meta.get(embed_field, record.text)))
        # Asked before the record joins, because a record longer than the rest raises what every
        # other text in the group costs. A group tested afterwards is one that has already been sent.
        if pending and max(longest, len(text)) * (len(pending) + 1) > padded_chars:
            yield from flush()
        pending.append((record, text))
        longest = max(longest, len(text))
        if len(pending) >= batch:
            yield from flush()
    yield from flush()


def gpu_from_environment() -> str | None:
    """The device a SLURM array task should use, if the launcher pinned one.

    Round-robin by array index, so eight workers over two devices are four apiece. The launcher is
    `loop/evaluate.py`, which reads the list from `configs/gpus.yaml` — this module cannot, because
    it is inside the proposer's read surface and the extracted workspace has no `configs/`.
    """
    gpus = os.environ.get("EMBEDDING_GPUS", "").strip()
    if not gpus:
        return None
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    choices = [g.strip() for g in gpus.split(",") if g.strip()]
    return f"cuda:{choices[task % len(choices)]}"

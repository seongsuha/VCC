"""document_qa — ask a question of specific documents, rather than searching for them.

Search returns passages. Sometimes what is wanted is an answer drawn from a document already
found: "in this box score, who took the most shots in the third?" That is a reading task, so it
goes to a language model with the document in front of it rather than to the index.

**One question per document, all asked at once**, which is what `read_each` does and what
`video_qa` does as well. Joining the documents and asking once instead produces a single answer
that cannot say which document it came from, and runs out of room before it finishes.
"""

from __future__ import annotations

from typing import Any

from evosearch.tools import sources
from evosearch.tools.base import Tool, ToolError, read_each


PROMPT = """You are a helpful assistant. Read the provided document content and answer the user's \
question with high accuracy.
If you can't find the relevant information to answer, return "there is no evidence" as the answer.

=== Document Content ===
{context}
========================

Question: {query}

You MUST provide your answer in the following JSON format within answer tags as below.

<answer>
{{
  "answer": "Your answer here.",
  "evidence": "A short paragraph giving the text that supports your answer and your reasoning."
}}
</answer>"""


class DocumentQATool(Tool):
    name = "document_qa"
    description = (
        "Ask a focused question about specific documents you have already found, by their doc_ids. "
        "To inspect a document's text directly, use read_document.\n"
        "Note that the QA model reads each document independently and does not know about the "
        "other documents. Be careful of this when formulating your question — a question that "
        "compares two documents cannot be answered by either of them alone."
    )
    #: One worked example for each sport whose document corpus this tool supports.
    examples = {
        "basketball": """Input:
{"doc_ids": ["937750_game_stat_player"], "query": "How many points did Nikola Jokic score?"}

Output:
{
  "answers": {
    "937750_game_stat_player": {
      "answer": "37 points.",
      "evidence": "The player line for Nikola Jokic reads 37 points, 8 rebounds, 6 assists."
    }
  }
}
""",
        "soccer": """Input:
{"doc_ids": ["5235001_game_stat_player"], "query": "How many goals did P. Foden score in the first half?"}

Output:
{
  "answers": {
    "5235001_game_stat_player": {
      "answer": "1 goal.",
      "evidence": "Under 1st Half for Manchester City, P. Foden's player line begins: 1 goals, 1 shots (1 on target)."
    }
  }
}
""",
    }
    examples["hockey"] = """Input:
{"doc_ids": ["228112_espn_report"], "query": "How many goals did Auston Matthews score?"}

Output:
{
  "answers": {
    "228112_espn_report": {
      "answer": "2 goals.",
      "evidence": "The report states that Matthews scored twice in Toronto's four-goal second period."
    }
  }
}
"""
    parameters = [
        {"name": "doc_ids", "type": "array", "items": {"type": "string"}, "required": True,
         "description": "Documents to read by exact doc_id. Use doc_id values returned by "
                        "search_documents."},
        {"name": "query", "type": "string", "required": True,
         "description": "The question to answer from them."},
    ]

    def _example(self) -> str:
        """The worked example for the attached corpus's sport."""
        sport = self.backend.sport
        if sport not in self.examples:
            raise ValueError(f"{self.name} has no example for sport {sport!r}; it has "
                             f"{sorted(self.examples)}")
        return self.examples[sport]

    def run(self, doc_ids: list[str] | str = (), query: str = "", **_: Any) -> Any:
        if isinstance(doc_ids, str):
            doc_ids = [doc_ids]
        if not doc_ids:
            raise ToolError("give at least one doc_id, from a search_documents result")
        if not query:
            raise ToolError("give a question to answer")

        documents = self._fetch(list(doc_ids))
        if not documents:
            raise ToolError(f"nothing in the document index has those ids: {list(doc_ids)}. "
                            f"Use a doc_id exactly as a search result or another tool's reply "
                            f"gives it.")

        answers = read_each(self._reader(),
                            {doc_id: {"prompt": PROMPT.format(context=text, query=query)}
                             for doc_id, text in self._trimmed(documents).items()})
        missing = [d for d in doc_ids if d not in documents]
        return {"answers": answers,
                **({"warning": f"no such document: {missing}"} if missing else {})}

    def _fetch(self, doc_ids: list[str]) -> dict[str, str]:
        return sources.document_text(self.backend.client, self.backend.index("documents"), doc_ids)

    def _reader(self) -> Any:
        reader = self.backend.settings.get("reader")
        if reader is None:
            raise ToolError("no reader model is attached for document_qa")
        return reader

    def _trimmed(self, documents: dict[str, str]) -> dict[str, str]:
        """Each document capped on its own.

        A cap over all of them joined together drops the last documents entirely and says nothing.
        Per document, a long one is shortened and the rest arrive whole.
        """
        limit = self.settings.get("max_chars", sources.MAX_CHARS)
        return {doc_id: text[:limit] for doc_id, text in documents.items()}

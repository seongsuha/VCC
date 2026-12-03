"""Is this answer right? A model decides, because the answers are sentences.

The questions want things like "Jordan Avery" or "23 points", and a candidate may reply "Jordan Avery
scored it" or "Avery, off a Collins assist". String comparison cannot grade that, so a model does.

**How it grades is fixed, and that is deliberate.** The grading rules, message shape, JSON shape,
the `<think>` stripping, `temperature=0` and the seed define the metric. The corpus sport is the one
bound value: it is required from the experiment's validated corpus identity and rendered into both
messages. A number graded under different rendered wording is not comparable with another.

**The judge is shown the question.** Given only two answers it cannot tell a detail the question
already supplied from one the prediction dropped, so it rejects "Left" for "Drives Left" and "6" for
"Six days" — and it rejects them unevenly, giving the same answer different verdicts on different
candidates. The question is therefore a required argument rather than an optional one.

Every question the judge grades gets one of two statuses, kept on its row in `val.json` (`report.py`
adds `question_timeout` and `solver_api_error` for questions never sent to the judge):

    clean                a verdict came back and parsed
    judge_parse_error    a reply came back that holds no readable verdict, or none at all

A parse error is graded wrong and stays in the denominator, and its status keeps it distinguishable
from a wrong answer the judge actually gave. A request that fails raises.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["JudgeConfig", "Score", "grade", "parse_verdict", "judge_prompt",
           "system_message", "prompt_identity", "CLEAN", "PARSE_ERROR"]

PROMPTS = Path(__file__).resolve().parent / "prompts"

#: Two braces in the prompt file are escaped for `format`.
JUDGE_PROMPT_PATH = PROMPTS / "judge_prompt.txt"

#: Who the grader is told it is, and the shape it is told to reply in. Part of the metric in the same
#: way the prompt is: it is sent on every call, so a change to it changes every number that follows.
#: The judge is told to return only JSON, and `parse_verdict` still assumes it may not.
SYSTEM_MESSAGE_TEMPLATE = (
    "You are an expert judge for {sport} research questions. Return only a valid JSON object "
    "with keys 'verdict' and 'reason'.")

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_VERDICT_OBJECT = re.compile(r'\{[^{}]*"verdict"\s*:\s*"(Right|Wrong)"[^{}]*\}', re.DOTALL)

#: The reason is kept for reading, not for scoring, so it does not need to be long.
REASON_CHARS = 500


@dataclass
class JudgeConfig:
    """How the judge is called. Everything here but the key goes into the run manifest; the endpoint
    is the node's judge endpoint, found when grading."""

    model: str
    sport: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    seed: int = 42
    max_output_tokens: int = 4096
    timeout_s: float = 300.0


#: The two statuses a graded question can have.
CLEAN = "clean"
PARSE_ERROR = "judge_parse_error"


@dataclass
class Score:
    """One verdict, and whether the judge's reply could be read."""

    correct: bool
    score: float
    judge_status: str
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"correct": self.correct, "score": self.score,
                "judge_status": self.judge_status, "reason": self.reason}


def system_message(sport: str) -> str:
    """Return the judge's system message for the required corpus sport."""
    return SYSTEM_MESSAGE_TEMPLATE.format(sport=sport)


def judge_prompt(question: str, expected: str, predicted: str, sport: str) -> str:
    """Return the question and graded pair with their corpus sport.

    `question` is first and required. A grader shown two answers and not what was asked cannot tell
    a detail the question already supplied from one the prediction dropped, and a default here would
    make the shorter contract the rule for every caller that forgot.
    """
    template = JUDGE_PROMPT_PATH.read_text()
    return template.format(sport=sport, question=str(question), gt_answer=str(expected),
                           pred_answer=str(predicted))


def prompt_identity(sport: str) -> dict[str, str]:
    """Return hashes identifying the judge messages and their bound sport."""
    return {
        "sport": sport,
        "system_message_sha256": hashlib.sha256(system_message(sport).encode()).hexdigest(),
        "prompt_template_sha256": hashlib.sha256(JUDGE_PROMPT_PATH.read_bytes()).hexdigest(),
    }


def parse_verdict(content: str) -> dict[str, str] | None:
    """`{"verdict", "reason"}`, or None if nothing in there is a verdict.

    Three attempts: strip any thinking, parse the whole thing as JSON, then find a JSON object with a
    verdict in it. A thinking model puts prose around its JSON often enough that the last attempt
    earns its place. Returning None is a distinct outcome the caller reports, not a failure to be
    avoided.
    """
    cleaned = _THINK.sub("", content or "")
    cleaned = cleaned.rsplit("</think>", 1)[-1].strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and parsed.get("verdict") in ("Right", "Wrong"):
            return {"verdict": parsed["verdict"],
                    "reason": str(parsed.get("reason", ""))[:REASON_CHARS]}
    except ValueError:
        pass

    found = _VERDICT_OBJECT.search(cleaned)
    if found:
        try:
            parsed = json.loads(found.group())
            return {"verdict": parsed.get("verdict"),
                    "reason": str(parsed.get("reason", ""))[:REASON_CHARS]}
        except ValueError:
            return {"verdict": found.group(1), "reason": ""}

    return None


def grade(predicted: str, expected: str, question: str, config: JudgeConfig,
          client: Any = None) -> Score:
    """Grade one answer against what was asked. Returns its `Score`.

    A reply with no readable verdict is graded wrong with status `judge_parse_error`, and its text is
    kept as the reason so its shape can be looked at afterwards. Raises `ValueError` when no judge is
    configured or the row has no question, since the prompt grades against what was asked; a request
    that fails raises whatever the client raises.
    """
    if not config.model:
        raise ValueError("no judge model configured")
    if not str(question or "").strip():
        raise ValueError("no question text for this row — the judge grades against what was asked")

    client = client or _client(config)
    prompt = judge_prompt(question, expected, predicted, config.sport)
    response = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "system", "content": system_message(config.sport)},
                  {"role": "user", "content": prompt}],
        temperature=config.temperature,
        seed=config.seed,
        max_tokens=config.max_output_tokens,
    )

    content = _content_of(response)
    verdict = parse_verdict(content)
    if verdict is None:
        return Score(False, 0.0, PARSE_ERROR, content[:REASON_CHARS])

    correct = verdict["verdict"] == "Right"
    return Score(correct, 1.0 if correct else 0.0, CLEAN, verdict.get("reason", ""))


def _client(config: JudgeConfig) -> Any:
    from openai import OpenAI

    from evosearch import services

    return OpenAI(api_key=config.api_key, base_url=services.judge_url(), timeout=config.timeout_s)


def _content_of(response: Any) -> str:
    """The reply's text; an empty reply is the empty string."""
    return response.choices[0].message.content or ""

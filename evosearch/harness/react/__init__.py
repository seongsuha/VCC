from evosearch.harness.react.base import MAX_TURNS, ReactLoop, Reply, Turn
from evosearch.harness.react.gpt5_responses import GPT5ResponsesReactLoop
from evosearch.harness.react.qwen import QwenReactLoop

#: Which loop a model family uses. The agent picks by name; nothing else branches on it.
FAMILIES = {
    "qwen": QwenReactLoop,
    "oai": QwenReactLoop,               # anything OpenAI-compatible served locally
    "gpt5_responses": GPT5ResponsesReactLoop,
}

__all__ = ["ReactLoop", "Turn", "Reply", "MAX_TURNS", "FAMILIES",
           "QwenReactLoop", "GPT5ResponsesReactLoop"]

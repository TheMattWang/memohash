"""Minimal ReAct loop: Thought -> Action -> Observation, over a MemoryBackend.

Deliberately thin. The loop is an instrument, not the subject of the experiment — it
exists to get one query answered through a given memory backend and to hand back
enough transcript to score both metrics from the same run.
"""

import anthropic

from . import config
from .tools import TOOLS, system_prompt


class RunResult:
    def __init__(self):
        self.text_blocks = []
        self.tool_calls = []
        self.stats = {}
        self.iterations = 0
        self.stop_reason = None
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.error = None

    @property
    def text(self) -> str:
        return "\n".join(self.text_blocks)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tool_calls": self.tool_calls,
            "iterations": self.iterations,
            "stop_reason": self.stop_reason,
            "usage": self.usage,
            "error": self.error,
            **self.stats,
        }


def run(backend, client=None, model: str = None, max_tokens: int = None) -> RunResult:
    """Run one query through `backend` and collect the transcript."""
    client = client or anthropic.Anthropic()
    model = model or config.MODEL
    max_tokens = max_tokens or config.MAX_TOKENS

    result = RunResult()
    system = system_prompt(backend.item.attribute)
    messages = list(backend.build_context(system, backend.item.query))

    # Measured before the first call, on exactly the context the model will see.
    result.stats = backend.stats(tools=TOOLS)

    for _ in range(config.MAX_LOOP_ITERATIONS):
        result.iterations += 1
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                tools=TOOLS,
                messages=messages,
            )
        except anthropic.RateLimitError as exc:
            result.error = f"rate_limit: {exc}"
            return result
        except anthropic.APIStatusError as exc:
            result.error = f"api_status_{exc.status_code}: {exc}"
            return result
        except anthropic.APIConnectionError as exc:
            result.error = f"connection: {exc}"
            return result

        result.stop_reason = response.stop_reason
        result.usage["input_tokens"] += response.usage.input_tokens
        result.usage["output_tokens"] += response.usage.output_tokens

        if response.stop_reason == "refusal":
            result.error = "refusal"
            return result

        tool_uses = []
        for block in response.content:
            if block.type == "text":
                result.text_blocks.append(block.text)
            elif block.type == "tool_use":
                tool_uses.append(block)
                result.tool_calls.append({"name": block.name, "input": dict(block.input)})

        if response.stop_reason != "tool_use":
            return result

        # Acknowledge every tool_use in a single user turn — splitting them across
        # messages trains the model out of parallel calls.
        messages.append({"role": "assistant", "content": response.content})
        messages.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": b.id, "content": "recorded"}
                for b in tool_uses
            ],
        })

    return result

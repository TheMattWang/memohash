"""One live round trip: confirms the API key works and tool calling comes back.

Run this before anything else. It's the cheapest possible check that the credentials,
the model ID, and the tool schema are all valid.
"""

import sys

from agent import config
from agent.tools import TOOLS


def main() -> int:
    if not config.api_key_present():
        print("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
        return 1

    import anthropic

    client = anthropic.Anthropic()

    print(f"model: {config.MODEL}")
    response = client.messages.create(
        model=config.MODEL,
        max_tokens=512,
        system="You are a project-records assistant.",
        tools=TOOLS,
        messages=[{
            "role": "user",
            "content": (
                "Project Halberd-01's deployment region is us-west-2. "
                "State that region, then call submit_record for it."
            ),
        }],
    )

    text = [b.text for b in response.content if b.type == "text"]
    calls = [(b.name, dict(b.input)) for b in response.content if b.type == "tool_use"]

    print(f"stop_reason: {response.stop_reason}")
    print(f"text: {' '.join(text)[:300]}")
    print(f"tool calls: {calls}")

    counted = client.messages.count_tokens(
        model=config.MODEL,
        messages=[{"role": "user", "content": "hello"}],
    ).input_tokens
    print(f"count_tokens endpoint reachable: {counted} tokens for 'hello'")

    if not calls:
        print("\nWARNING: no tool call came back. The loop needs tool use to score "
              "actionability — check the tool schema before running a sweep.")
        return 1

    print("\nOK — API key, model, tool calling, and token counting all work.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

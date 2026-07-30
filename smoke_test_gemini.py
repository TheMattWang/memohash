"""One live round trip against Gemini: confirms the API key works, tool calling
comes back, and the countTokens endpoint is reachable.

Run this before wiring Gemini into agent/loop.py properly. Mirrors smoke_test.py's
checks but for the alternate free-tier provider.
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is not set in .env.")
        return 1

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model = "gemini-2.0-flash-001"

    submit_record = types.FunctionDeclaration(
        name="submit_record",
        description="Submit one confirmed project attribute value.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "entity": {"type": "STRING", "description": "Project name."},
                "attribute": {"type": "STRING", "description": "Attribute reported."},
                "value": {"type": "STRING", "description": "Exact value."},
            },
            "required": ["entity", "attribute", "value"],
        },
    )

    print(f"model: {model}")
    response = client.models.generate_content(
        model=model,
        contents=(
            "Project Halberd-01's deployment region is us-west-2. "
            "State that region, then call submit_record for it."
        ),
        config=types.GenerateContentConfig(
            system_instruction="You are a project-records assistant.",
            tools=[types.Tool(function_declarations=[submit_record])],
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )

    text_parts = []
    calls = []
    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            text_parts.append(part.text)
        if getattr(part, "function_call", None):
            calls.append((part.function_call.name, dict(part.function_call.args)))

    print(f"finish_reason: {response.candidates[0].finish_reason}")
    print(f"text: {' '.join(text_parts)[:300]}")
    print(f"tool calls: {calls}")

    counted = client.models.count_tokens(model=model, contents="hello")
    print(f"count_tokens endpoint reachable: {counted.total_tokens} tokens for 'hello'")

    if not calls:
        print("\nWARNING: no function call came back — check the tool schema.")
        return 1

    print("\nOK — Gemini API key, model, tool calling, and token counting all work.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

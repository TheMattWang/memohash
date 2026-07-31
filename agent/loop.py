"""Minimal ReAct loop: Thought -> Action -> Observation, over a MemoryBackend.

Deliberately thin. The loop is an instrument, not the subject of the experiment — it
exists to get one query answered through a given memory backend and to hand back
enough transcript to score both metrics from the same run, regardless of which
provider's SDK is actually placing the call.
"""

from . import config
from .tools import TOOLS, system_prompt


def _to_gemini_schema(schema: dict) -> dict:
    """Anthropic-shaped JSON Schema -> Gemini's OpenAPI-subset Schema.

    Gemini wants uppercase type strings and doesn't understand `strict` /
    `additionalProperties` — those are dropped rather than translated, since
    Gemini has no equivalent knob.
    """
    out = {"type": schema["type"].upper()}
    if "description" in schema:
        out["description"] = schema["description"]
    if "properties" in schema:
        out["properties"] = {k: _to_gemini_schema(v) for k, v in schema["properties"].items()}
    if "required" in schema:
        out["required"] = schema["required"]
    return out


def _openai_tools():
    """Anthropic-shaped TOOLS -> OpenAI's function-calling envelope.

    Unlike Gemini, no schema-shape translation is needed: OpenAI's `parameters`
    field is standard JSON Schema — the same lowercase-type shape `input_schema`
    already uses. Only the outer envelope differs.
    """
    return [{"type": "function", "function": {
        "name": t["name"], "description": t["description"], "parameters": t["input_schema"],
    }} for t in TOOLS]


def _gemini_tools():
    from google.genai import types

    decls = [
        types.FunctionDeclaration(
            name=t["name"],
            description=t["description"],
            parameters=_to_gemini_schema(t["input_schema"]),
        )
        for t in TOOLS
    ]
    return [types.Tool(function_declarations=decls)]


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
    """Run one query through `backend` and collect the transcript.

    Dispatches on config.PROVIDER — everything downstream (metrics, runner, tests)
    only ever sees a RunResult, never a provider-specific response shape.
    """
    if config.PROVIDER == "gemini":
        return _run_gemini(backend, client=client, model=model, max_tokens=max_tokens)
    if config.PROVIDER == "openai_compat":
        return _run_openai_compat(backend, client=client, model=model, max_tokens=max_tokens)
    return _run_anthropic(backend, client=client, model=model, max_tokens=max_tokens)


def _run_anthropic(backend, client=None, model: str = None, max_tokens: int = None) -> RunResult:
    import anthropic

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


def _run_openai_compat(backend, client=None, model: str = None, max_tokens: int = None) -> RunResult:
    """Any OpenAI-compatible /v1 server (vLLM behind a Colab tunnel today).

    Backends already build Anthropic-shaped `messages` (role user/assistant, plain
    string content) — that's already valid OpenAI chat-message shape too, no
    translation needed beyond the tool envelope.
    """
    import json

    result = RunResult()
    system = system_prompt(backend.item.attribute)
    messages = list(backend.build_context(system, backend.item.query))

    # Measured before the first call, on exactly the context the model will see.
    result.stats = backend.stats(tools=TOOLS)

    client = client or config.make_client()
    model = model or config.MODEL
    max_tokens = max_tokens or config.MAX_TOKENS
    tools = _openai_tools()

    chat_messages = [{"role": "system", "content": system}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]

    for _ in range(config.MAX_LOOP_ITERATIONS):
        result.iterations += 1
        try:
            response = client.chat.completions.create(
                model=model, messages=chat_messages, tools=tools, max_tokens=max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced on result.error, not raised
            result.error = f"{type(exc).__name__}: {exc}"
            return result

        choice = response.choices[0]
        result.stop_reason = choice.finish_reason
        if response.usage:
            result.usage["input_tokens"] += response.usage.prompt_tokens or 0
            result.usage["output_tokens"] += response.usage.completion_tokens or 0

        message = choice.message
        if message.content:
            result.text_blocks.append(message.content)
        tool_calls = message.tool_calls or []
        for tc in tool_calls:
            result.tool_calls.append({"name": tc.function.name, "input": json.loads(tc.function.arguments)})

        if not tool_calls:
            return result

        chat_messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        })
        for tc in tool_calls:
            chat_messages.append({"role": "tool", "tool_call_id": tc.id, "content": "recorded"})

    return result


def _run_gemini(backend, client=None, model: str = None, max_tokens: int = None) -> RunResult:
    """Gemini/Gemma path. Same RunResult contract as _run_anthropic.

    Backends build Anthropic-shaped `messages` (role user/assistant, plain string
    content — no tool_use blocks; those only ever get appended by the loop itself).
    Translating that into Gemini's `Content(role=, parts=)` shape is therefore just a
    role rename plus string->Part wrapping; the harder translation is the multi-turn
    function-call/function-response exchange, which has no Anthropic equivalent to
    reuse.
    """
    from google.genai import types

    result = RunResult()
    system = system_prompt(backend.item.attribute)
    messages = list(backend.build_context(system, backend.item.query))

    # Measured before the first call, on exactly the context the model will see.
    result.stats = backend.stats(tools=TOOLS)

    client = client or config.make_client()
    model = model or config.MODEL
    max_tokens = max_tokens or config.MAX_TOKENS
    gemini_tools = _gemini_tools()

    contents = [
        types.Content(role="model" if m["role"] == "assistant" else "user",
                      parts=[types.Part.from_text(text=m["content"])])
        for m in messages
    ]

    for _ in range(config.MAX_LOOP_ITERATIONS):
        result.iterations += 1
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    tools=gemini_tools,
                    max_output_tokens=max_tokens,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - surfaced on result.error, not raised
            result.error = f"{type(exc).__name__}: {exc}"
            return result

        candidate = response.candidates[0] if response.candidates else None
        if candidate is None:
            result.error = "no_candidate"
            return result

        result.stop_reason = str(candidate.finish_reason)
        usage = getattr(response, "usage_metadata", None)
        if usage:
            result.usage["input_tokens"] += usage.prompt_token_count or 0
            result.usage["output_tokens"] += usage.candidates_token_count or 0

        parts = candidate.content.parts if candidate.content else []
        function_calls = [p for p in parts if getattr(p, "function_call", None)]
        for p in parts:
            if getattr(p, "text", None):
                result.text_blocks.append(p.text)
        for p in function_calls:
            result.tool_calls.append({"name": p.function_call.name, "input": dict(p.function_call.args)})

        if not function_calls:
            return result

        # Echo the model's turn, then one function_response per call — Gemini's
        # analogue of Anthropic's assistant-turn-then-tool_result-turn pairing.
        contents.append(types.Content(role="model", parts=parts))
        contents.append(types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name=p.function_call.name, response={"result": "recorded"}
                )
                for p in function_calls
            ],
        ))

    return result

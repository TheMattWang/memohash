"""MemoryBackend interface, token counting, and the hash-leak tripwire."""

import re

HEX_RUN = re.compile(r"\b[0-9a-f]{16,}\b")


class HashLeakError(AssertionError):
    """A content hash reached the model's context."""


def flatten_text(system, messages) -> str:
    """Every string that will be sent to the model, concatenated."""
    parts = []
    if isinstance(system, str):
        parts.append(system)
    elif system:
        for block in system:
            parts.append(block.get("text", ""))
    for msg in messages or ():
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        for block in content or ():
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "text" in block:
                    parts.append(str(block["text"]))
                if "content" in block and isinstance(block["content"], str):
                    parts.append(block["content"])
                if "input" in block:
                    parts.append(str(block["input"]))
    return "\n".join(parts)


def assert_no_key_leak(system, messages, keys=()) -> None:
    """Fail loudly if a content hash ended up in context.

    This is a tripwire, not a formality. A hex digest in context is semantically
    inert token soup the model cannot compare or reason over — pure *denominator* in
    the density measure, which inverts the mechanism this whole benchmark rests on.
    And it would do that silently: nothing crashes, the numbers just quietly stop
    meaning what the plot claims. Hence an explicit check on every built context.
    """
    blob = flatten_text(system, messages)
    match = HEX_RUN.search(blob)
    if match:
        raise HashLeakError(
            f"hash-like token {match.group(0)[:24]}... reached context; "
            "only Proposition.text may be injected"
        )
    for key in keys:
        if key and key in blob:
            raise HashLeakError(f"Proposition.key {key[:16]}... reached context")


class TokenCounter:
    """Counts tokens for a built context.

    Uses the Anthropic count_tokens endpoint, because the x-axis is the entire
    experiment and an estimate would put a made-up number on it. The offline
    fallback exists for unit tests and for the knob-calibration search; anything it
    touches is stamped `approximate: True` so it can never silently end up plotted.
    """

    def __init__(self, model: str, client=None, allow_approximate: bool = False):
        self.model = model
        self._client = client
        self.allow_approximate = allow_approximate
        self.approximate = False

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def count(self, system, messages, tools=None) -> int:
        if self.allow_approximate:
            self.approximate = True
            return approximate_tokens(system, messages)
        kwargs = {"model": self.model, "messages": messages}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        return self._get_client().messages.count_tokens(**kwargs).input_tokens

    def count_texts(self, texts) -> int:
        """Token count for a bag of plain strings (used for relevant_tokens)."""
        if not texts:
            return 0
        joined = "\n".join(texts)
        return self.count(None, [{"role": "user", "content": joined}])


def approximate_tokens(system, messages) -> int:
    """Offline estimate. Tests and knob calibration only — never a plotted value."""
    return max(1, len(flatten_text(system, messages)) // 4)


class MemoryBackend:
    """How a condition assembles the context the agent sees at query time.

    Subclasses set `self.injected_targets` during build_context — the target
    propositions actually present in context. Every backend currently guarantees all M
    of them; the field exists so that `relevant_tokens` is *measured* from the built
    context rather than assumed from M, which keeps the density figure honest if a
    future backend does drop targets.

    Density dissociates from context size through M (the number of facts the query
    needs), not through retrieval luck: at a fixed budget, M=8 carries eight times the
    answer-relevant tokens of M=1.
    """

    condition = "base"

    def __init__(self, item, counter: TokenCounter, regime: str = "filler", knob: int = 0):
        self.item = item
        self.counter = counter
        self.regime = regime
        self.knob = knob
        self.turns = []
        self.injected_targets = []
        self.dedup_removed = 0
        self.distinct_entries = 0
        self._last = (None, None)

    def add_turn(self, thought, action, observation) -> None:
        self.turns.append({"thought": thought, "action": action, "observation": observation})

    def distractor_pool(self):
        return self.item.twins if self.regime == "twin" else self.item.filler

    def build_context(self, system_prompt: str, task_prompt: str):
        """Return the `messages` list for the next API call.

        Subclasses implement `_assemble`; this wrapper runs the hash-leak guard so
        every backend is covered by it.
        """
        messages = self._assemble(system_prompt, task_prompt)
        assert_no_key_leak(
            system_prompt,
            messages,
            keys=[p.key for p in self.item.targets],
        )
        self._last = (system_prompt, messages)
        return messages

    def _assemble(self, system_prompt: str, task_prompt: str):
        raise NotImplementedError

    def stats(self, tools=None) -> dict:
        system, messages = self._last
        if messages is None:
            raise RuntimeError("call build_context() before stats()")
        total = self.counter.count(system, messages, tools=tools)
        relevant = self.counter.count_texts([p.text for p in self.injected_targets])
        return {
            "condition": self.condition,
            "regime": self.regime,
            "knob_value": self.knob,
            "m": self.item.m,
            "targets_injected": len(self.injected_targets),
            "total_tokens": total,
            "relevant_tokens": relevant,
            "density": relevant / total if total else 0.0,
            "dedup_removed": self.dedup_removed,
            "distinct_entries": self.distinct_entries,
            "approximate": self.counter.approximate,
        }

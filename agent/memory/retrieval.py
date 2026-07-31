"""Condition B — retrieval injection with duplicates intact.

A short conversation, then a retrieved block of `knob` entries pulled from a
*location-level* index: the same fact appears once per place it was written. The M
target facts are always included — this backend models a retriever that found the
answer, not one that missed it.

That guarantee is deliberate. An earlier version let the retriever miss targets by
chance, which conflated two different things: whether retrieval *found* the answer, and
whether the model could *use* the answer once it was in the window. This benchmark is
about the second. It also had a nastier problem — duplicating a fact both wastes
retrieval slots and multiplies that fact's chances of being drawn, and those effects
very nearly cancel, so the deduplication signal was indistinguishable from noise.

With targets pinned, what B and C actually differ in is the *composition of the noise*:
at the same token budget, B's context holds fewer distinct distractors than C's,
because B spent part of the budget on repeat copies. If accuracy tracks density alone,
that shouldn't matter. If redundant noise turns out to be cheaper than varied noise,
that's a real finding about what deduplication buys — and it lands squarely in H1'
territory rather than H1.
"""

import random

from benchmark.facts import occurrences

from .base import MemoryBackend

PREAMBLE = (
    "Here are the records retrieved from the project knowledge base for this query."
)


class RetrievalBackend(MemoryBackend):
    condition = "retrieval"
    dedup = False

    def _distractor_entries(self):
        """Distractor texts in retrieval order.

        Copies of the same fact sit adjacent, the way similarity-ranked retrieval over
        a corpus with duplicates actually behaves: identical content scores identically,
        so it clusters at one rank rather than scattering through the ranking.
        """
        rng = random.Random(self.item.seed + 7919)
        props = list(self.distractor_pool())
        rng.shuffle(props)
        if self.dedup:
            seen = set()
            unique = []
            for p in props:
                if p.key not in seen:
                    seen.add(p.key)
                    unique.append(p)
            return [(p.text, p) for p in unique]
        return [(p.text, p) for p, _loc in occurrences(props)]

    def _assemble(self, system_prompt, task_prompt):
        rng = random.Random(self.item.seed + 104_729)

        target_entries = [(p.text, p) for p in self.item.targets]
        alias_entries = [(p.text, p) for p in self.item.aliases]
        pinned = target_entries + alias_entries
        self.injected_targets = list(self.item.targets)
        self.injected_aliases = list(self.item.aliases)

        n_distractors = max(0, self.knob - len(pinned))
        entries = pinned + self._distractor_entries()[:n_distractors]
        # Targets are not parked at the top of the block — position within a retrieved
        # chunk is its own effect, and pinning them first would quietly bake in a
        # best-case primacy advantage that a real retriever wouldn't give you.
        rng.shuffle(entries)

        keys = [p.key for _text, p in entries]
        self.dedup_removed = len(keys) - len(set(keys))
        self.distinct_entries = len(set(keys))

        block = "\n".join(f"- {text}" for text, _p in entries)
        return [
            {"role": "user", "content": "I have some questions about our projects."},
            {"role": "assistant", "content": "Sure — go ahead."},
            {"role": "user", "content": f"{PREAMBLE}\n{block}\n\n{task_prompt}"},
        ]

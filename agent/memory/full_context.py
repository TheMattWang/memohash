"""Condition A — organic accumulation.

The target facts are stated once, early, in conversation. Then `knob` filler turns
accumulate. Then the query. Context grows the way it grows in a long chat session:
nothing is retrieved, nothing is deduplicated, everything is appended.

Targets always land here — they were stated outright — so A sits at the high-density
end of any given token budget. That's the point of having it: it's the arrival
mechanism that spends none of its budget on redundant copies of the answer.
"""

import random

from .base import MemoryBackend

# Turns are deliberately paragraph-length rather than one-liners. Real conversation
# turns are, and it keeps the message array a sane size — at the 30k budget, one-line
# turns would need ~900 messages to fill the window.
CHATTER = [
    ("How's the migration tracking against the original estimate?",
     "Roughly on schedule. The data-layer work landed early, which bought back the time "
     "the auth rewrite lost, so the overall date hasn't moved. Nothing on the critical "
     "path is blocked right now, though the two remaining integration tests are flaky "
     "in a way nobody has had time to characterise properly. The estimate assumed we'd "
     "need a second review pass on the schema work and we didn't, which is most of "
     "where the slack came from."),
    ("Did we ever settle the question about the staging environment?",
     "We did — staging mirrors production topology now, minus the read replicas, which "
     "were the expensive part and turned out not to matter for what we were chasing. "
     "That was enough to reproduce the timeout we'd been stuck on for two weeks. The "
     "remaining difference is data volume: staging has about a twentieth of the rows, "
     "so anything that only shows up under real cardinality still won't reproduce."),
    ("Any updates from the vendor call?",
     "They confirmed the rate limits go up next quarter, which removes the main reason "
     "we were considering the batching layer. They're also deprecating the v1 webhook "
     "format, and we have until the end of the year to move off it. The migration looks "
     "mechanical — the payload is a superset — but the signature scheme changed, so the "
     "verification path needs rewriting rather than just re-pointing."),
    ("What came out of the incident review?",
     "Two action items: better alerting on queue depth, and a written runbook for the "
     "failover path. Nobody thought the failover itself was the problem — it worked "
     "exactly as designed. The problem was that it took eleven minutes for anyone to "
     "notice it had happened, and the person on call had never exercised the manual "
     "path. No blame attached; the detection gap was known and deprioritised twice."),
    ("Is the reporting pipeline still falling over on Mondays?",
     "Not since we staggered the batch jobs. The Monday spike is still there — it's "
     "driven by the weekly rollups everyone schedules for the start of the week — but it "
     "doesn't all arrive inside the same ten-minute window any more. The fix was "
     "scheduling, not capacity, which is why the earlier round of instance resizing "
     "didn't help and cost us a month of arguing about it."),
    ("How did the load test go?",
     "Better than expected up to about four times current traffic, then latency goes "
     "non-linear fairly sharply. The bottleneck is connection pooling rather than "
     "compute, so the headroom is cheaper to buy than we assumed. Past that knee the "
     "error rate climbs faster than latency does, which suggests something is timing out "
     "and retrying rather than just queueing."),
    ("Are we still planning the schema change for this release?",
     "It slipped to next release. The backfill would need a maintenance window and there "
     "wasn't one available before the freeze. We could have done it online with a "
     "shadow column, but that's a week of work to save a two-hour window, and the "
     "window exists in three weeks anyway. Nothing downstream is blocked on it."),
    ("Did the documentation rewrite get picked up?",
     "Partly. The getting-started path is done and much shorter, and the drop-off in "
     "support questions on setup was immediate enough to be convincing. The reference "
     "section is still the old generated output, which nobody likes and nobody wants to "
     "own. There's a proposal to generate it from the type definitions instead, which "
     "would be better but depends on annotations that don't exist yet."),
]


class FullContextBackend(MemoryBackend):
    condition = "organic"

    def _assemble(self, system_prompt, task_prompt):
        rng = random.Random(self.item.seed)

        # Then the conversation carries on for `knob` turns. In the twin regime the
        # chatter carries same-attribute facts about other projects, so the dilution
        # is high-similarity rather than merely long.
        twins = list(self.distractor_pool())
        filler = []
        for i in range(self.knob):
            user, assistant = CHATTER[i % len(CHATTER)]
            if self.regime == "twin" and twins:
                extra = twins[i % len(twins)]
                assistant = f"{assistant} For reference: {extra.text}"
            elif self.regime == "filler" and twins:
                extra = twins[i % len(twins)]
                assistant = f"{assistant} Unrelated, but noting: {extra.text}"
            filler.append({"role": "user", "content": f"({i + 1}) {user}"})
            filler.append({"role": "assistant", "content": assistant})

        # The facts arrive as ordinary conversation, not as a retrieved block — and
        # WHERE they land among the filler is randomized, not pinned first. Pinning
        # them first bakes in a primacy advantage: the "lost in the middle" effect
        # is a U-shape — recall near the start or end of context stays strong even
        # at long lengths, and it's facts buried in the middle that actually degrade.
        # Always-first would test the easy, protected position rather than the thing
        # this benchmark (and the NIAH calibration gate specifically) needs to
        # measure. RetrievalBackend already avoids this same mistake for the same
        # reason — see its docstring.
        stated = "  ".join(p.text for p in self.item.targets)
        target_turns = [
            {"role": "user", "content": f"Some context on current projects. {stated}"},
            {"role": "assistant", "content": "Got it — noted."},
        ]

        # The codename->entity link (see Item.aliases in facts.py) lands at its OWN
        # independently randomized position, not next to the target statement. The
        # query only gives the codename, so answering requires combining two
        # separately-located facts rather than matching one literal string — plain
        # position-randomized single-needle retrieval (M=1, no indirection) saturated
        # at recall=1.0 regardless of budget; this is what's meant to actually cost
        # something as the haystack grows.
        alias_stated = "  ".join(p.text for p in self.item.aliases)
        alias_turns = [
            {"role": "user", "content": f"Some context on project codenames. {alias_stated}"},
            {"role": "assistant", "content": "Got it — noted."},
        ]

        segments = sorted(
            [(rng.randint(0, self.knob), target_turns), (rng.randint(0, self.knob), alias_turns)],
            key=lambda s: s[0],
        )
        messages = []
        cursor = 0
        for pos, block in segments:
            messages.extend(filler[cursor * 2: pos * 2])
            messages.extend(block)
            cursor = pos
        messages.extend(filler[cursor * 2:])

        self.injected_targets = list(self.item.targets)
        self.injected_aliases = list(self.item.aliases)
        self.distinct_entries = (
            len(self.item.targets) + len(self.item.aliases) + min(self.knob, len(twins))
        )

        # Turns recorded by the ReAct loop are appended verbatim — naive
        # append-everything is the whole character of this backend.
        for turn in self.turns:
            if turn["observation"]:
                messages.append({"role": "user", "content": str(turn["observation"])})

        messages.append({"role": "user", "content": task_prompt})
        return messages

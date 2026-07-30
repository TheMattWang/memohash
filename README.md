# agent-memory

A benchmark harness for testing what actually governs an LLM agent's ability to use
information sitting in its context window.

## The thesis

External-memory designs — knowledge graphs, vector stores, Obsidian-style retrieval —
are usually pitched as an escape from context-window degradation. They aren't. They
relocate the problem to query time: you still have to decide how much of the store to
pull back into context on each query. Narrow retrieval risks missing what's needed;
broad retrieval recreates the overload the store was supposed to solve.

So the question isn't *whether* to use external memory. It's what determines accuracy
once tokens are in the window.

**H1 (what v1 tests):** accuracy is predicted by the **density of answer-relevant
tokens** in live context — better than by raw context size, and better than by how the
tokens arrived.

**H1′ (the correction we expect to find):** raw density is probably insufficient. A
near-twin distractor token should cost more than an unrelated filler token. If
filler-diluted and twin-diluted contexts at *equal density* score differently, density
needs similarity weighting — and that correction is itself the result.

**H2 (why a builder cares):** if H1 holds, a memory system's value is exactly how much
density it buys per token. That's a design law you can compute against before building.

**H3 (deferred):** graph traversal beats flat span retrieval on multi-hop queries, with
the gap growing in hop count. v1 ships the dedup'd flat-span baseline that could make
traversal unnecessary.

Honest scoping: "noise hurts retrieval" is established. The novel part is the functional
form and its use as a design law, not the direction of the effect.

## What makes this non-vacuous

Three traps were designed around. All three are documented because all three are easy
to fall back into, and each one would have produced a confident wrong answer.

**1. Density has to be able to dissociate from size.** With a fixed number of target
facts and a fixed token budget, `density = relevant_tokens / total_tokens` is pinned by
the budget — the density axis becomes a monotone relabeling of the size axis, and "the
curves collapsed" is true by construction rather than measured.

The fix is a **second sweep axis: M**, the number of facts the query requires
(`M ∈ {1,2,4,8}`). At a fixed context size, M=8 carries eight times the answer-relevant
tokens of M=1, so density varies ~8× at constant size. The grid then contains pairs like
`(1000 tokens, M=1)` and `(8000 tokens, M=8)` — near-identical density, 8× the context.
Whether those two score the same *is* the test of H1.

An earlier design tried to get this variation from a retriever that sometimes *missed*
targets. That was wrong twice over. It conflated retrieval recall with context
degradation — a different experiment — and it put the small-context end on the floor,
which is backwards from the degradation story. It also didn't work: duplicating a fact
both wastes retrieval slots *and* multiplies its chances of being drawn, and those two
effects very nearly cancel, so the deduplication signal was pure noise. Every backend
now guarantees all M targets are present.

**2. The two predictors must be compared symmetrically.** Context size spans 1k–32k and
density spans three orders of magnitude. Fitting accuracy against `log10(size)` but
against *raw* density handicaps density badly enough to invert the verdict — on a
synthetic world where accuracy was a function of density alone, the asymmetric version
confidently reported that size predicted better. Both predictors are log-transformed.
`tests/test_offline.py` validates the analysis against synthetic H1-true and H1-false
worlds precisely so this can't regress.

**3. Hashes must never reach the model.** A hex digest in context is semantically inert
token soup — pure denominator, inverting the mechanism the whole thesis rests on. Hashes
are index infrastructure. Only natural-language proposition text is injected, and a
guard in `agent/memory/base.py` enforces it (a leaked hash would corrupt density
silently rather than crash, so it needs a tripwire).

## Known threat to validity

**M covaries with intrinsic task difficulty.** Eight facts is a harder ask than one,
density aside — so some of what looks like a density effect could be difficulty. Two
things address it: scoring is per-fact, which partly normalizes, and
`runner.residual_check()` reports what the residual from the density fit correlates
with. If it tracks M, difficulty is doing the work the density story is claiming credit
for. If it tracks size, size matters independently and H1 is incomplete. If neither,
density is carrying the variance. This is reported on every run rather than buried.

## Design

```
benchmark/facts.py     synthetic proposition store: entity · attribute · value
                       key  = sha256(normalized text)  — internal identity, never shown
                       id   = short slug               — model-facing handle
                       text = natural language         — the only field that enters context

agent/memory/
  full_context.py      A — organic accumulation: facts stated, then N filler turns
  retrieval.py         B — retrieval injection, duplicates intact
  span_retrieval.py    C — retrieval injection, dedup'd by key

benchmark/metrics.py   recall · actionability · density  (deterministic, no LLM judge)
benchmark/calibrate.py NIAH gate — must pass before sweep results mean anything
benchmark/runner.py    budget-calibrated sweep → results/*.json → plots/ + fit comparison
```

**Two dilution regimes** per condition: `filler` (unrelated attributes) and `twin`
(same attribute, different entity — shares the query's predicate structure, so
retrieving it is a plausible failure). Regime is a categorical proxy for
query-similarity, which keeps an embedding model out of v1.

**What B vs C actually measures.** With targets pinned and budgets matched, B and C have
the *same* density and differ only in the composition of their noise: at 8k tokens, B
carries ~230 distinct distractors and C carries ~557, because B spent the rest of its
budget on repeat copies. If density alone governs accuracy, deduplication buys nothing
at a fixed token budget and the two land on top of each other — which is worth knowing
before building a store around it. If C is *worse*, then varied noise costs more than
redundant noise, density is insufficient, and that's the more interesting result.
Reported as `dedup_comparison` on every run.

**Two metrics** per run, both from the same item:
- **recall** — fraction of the M target values stated correctly. Stating a *twin's*
  value is tracked as contamination, not fuzzy-matched to correct.
- **actionability** — fraction of targets submitted correctly via a `submit_record`
  tool call.

Values are controlled unique tokens, so scoring is exact-match. An LLM judge would add
noise for nothing.

## Falsification criteria

- **H1 supported** if `accuracy ~ log density` fits better than
  `accuracy ~ log total_tokens` across all runs (by R², margin > 0.05), cells at the
  same context size but different M spread *vertically* on the size axis, and everything
  collapses onto one curve on the density axis — with the residual uncorrelated with
  both M and size.
- **H1 fails** if size predicts better, or if the conditions stay separated on the
  density axis. Then arrival mechanism or absolute length matters independently, and the
  residual tells you which.
- **H1′ supported** (expected) if `filler` and `twin` score differently at equal
  density — density then needs similarity weighting, and that correction is the finding.
- **Inconclusive** if the residual tracks M: the density fit is being driven by the
  difficulty confound and the experiment needs a difficulty-matched design.

The two plots are a matched pair. Vertical spread on one axis plus collapse on the other
is the result; either alone proves nothing.

## Cost

The full sweep is 3 conditions × 2 regimes × 6 budgets × 4 M-values × 3 reps = **432
runs** on Haiku 4.5, averaging ~10k input tokens each — roughly $5. `count_tokens` calls
are free. `--quick` is 48 runs. Knob calibration runs entirely offline against the
approximate tokenizer, so it costs nothing.

## Setup

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your ANTHROPIC_API_KEY
```

## Running

```sh
python tests/test_offline.py       # unit checks, no API key needed
python smoke_test.py               # one live tool-calling round trip
python benchmark/calibrate.py      # GATE: must reproduce position degradation
python benchmark/runner.py --quick # pipeline check (1 rep, 3 budgets)
python benchmark/runner.py         # full sweep
```

`calibrate.py` is a gate, not a formality. It runs Condition A at M=1 and checks the
harness reproduces the known needle-in-a-haystack degradation pattern. If the harness
can't recover an established effect, any collapse it shows is an artifact. This is the
reclaimed original idea — the context cliff was the wrong thesis but is the right
control.

## Deferred

H3 / graph traversal · embedding-based similarity and paraphrase matching · real
Obsidian vault validation · compaction fidelity by fact type · compounding state drift.

**Condition D**, which follows directly from the hash invariant: inject propositions as
`(entity)-[REL]->(entity)` triples instead of prose. Density predicts D underperforms C
at equal token count, because structural syntax is denominator rather than numerator.
Cheap to add once C works, and it speaks to how most published KG-for-LLM work packs
its context.

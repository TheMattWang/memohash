# CLAUDE.md — agent-memory

## What this is

A benchmark harness testing whether LLM accuracy is governed by the **density of
answer-relevant tokens** in live context rather than by raw context size or by how the
tokens arrived (organic conversation vs. retrieval injection). Three memory backends,
two dilution regimes, two metrics, plotted against both a size axis and a density axis.

Read `README.md` for the thesis, the falsification criteria, and the two design traps
this benchmark was built to avoid.

## Working-mode rules

**Never let a hash reach the model.** `Proposition.key` and `.locations` are index
infrastructure; only `.text` is injected into context. `agent/memory/base.py::assert_no_key_leak`
guards every built context and there is a test for it. A leaked digest is pure
denominator in the density measure — it would corrupt the central result silently rather
than crash. If you add a backend, route its context through `MemoryBackend.build_context`
so the guard runs.

**Density must stay dissociable from size.** The whole experiment dies if
`relevant_tokens` becomes a constant at a given budget. The dissociation comes from
sweeping **M** (facts the query needs) as a second axis — not from letting the retriever
miss targets, which conflates retrieval recall with context degradation and doesn't work
anyway (duplicating a fact wastes retrieval slots *and* multiplies its draw chances;
those cancel). Keep `M_VALUES` plural, and keep every backend guaranteeing all M targets
land. See README § What makes this non-vacuous.

**Compare the two predictors symmetrically.** `fit_comparison` log-transforms both size
and density. Fitting one on a log axis and the other linearly inverts the verdict —
that's not hypothetical, it happened during the build and the offline suite now pins it
with synthetic H1-true and H1-false worlds. If you change the fit, change it for both
predictors and re-run those two tests.

**Token counts on plotted results must be real.** `count_tokens` (the API endpoint), not
`len/4`. The approximate tokenizer exists for offline tests and for the knob-calibration
search only; anything it touches is stamped `approximate: true`, and `runner.py` refuses
to plot approximate rows. Don't remove that flag to make a test pass.

**Scoring is deterministic on purpose.** Target values are globally unique tokens, so
recall and actionability are exact-match. Do not introduce an LLM judge — it would add
variance to the dependent variable in an experiment about small accuracy differences.

**Report the statistics honestly.** `REPS` per config with mean ± CI. A single run per
point cannot distinguish "the curves collapsed" from "the curves are noisy," which would
make H1 unfalsifiable. If you reduce it for speed, say so in the output (`--quick`
already does).

**Report the confound, don't hide it.** M covaries with task difficulty. `residual_check`
prints what the density fit's residual correlates with on every run. Leave it in the
output even when it's inconvenient — if the residual tracks M, the headline result is
confound-driven and the run is inconclusive, not supportive.

**The calibration gate is load-bearing.** `benchmark/calibrate.py` must pass before
sweep results are trustworthy. Don't skip it to save API calls.

**Model choice.** `agent/config.py::MODEL` is Haiku 4.5 deliberately — the benchmark
needs many runs across many configs, and the agent-under-test doesn't need to be smart,
it needs to be a consistent instrument. Thinking is off for the same reason: adaptive
thinking would let the model compensate for context degradation and confound the thing
being measured. Swap the constant if you want a different instrument, but re-run the
calibration gate afterward — a different model is a different instrument.

## Layout

Flat, no `src/`. `requirements.txt`, not uv/poetry. `results/` and `plots/` are
gitignored — they're regenerable outputs, not artifacts.

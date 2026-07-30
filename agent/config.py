"""Shared configuration for the harness.

Nothing here touches the network at import time — importing this module with no
ANTHROPIC_API_KEY set must succeed (there is a test for that).
"""

import os

from dotenv import load_dotenv

load_dotenv()

# The agent under test. Haiku 4.5 is deliberate: the benchmark needs many runs
# across many configs, and the model's job is to be a consistent instrument, not
# a smart one. Swapping this means re-running benchmark/calibrate.py — a
# different model is a different instrument.
MODEL = "claude-haiku-4-5"

# Thinking stays off. Adaptive thinking would let the model compensate for
# context degradation, confounding the thing being measured. (Haiku 4.5 has no
# `effort` parameter and no adaptive thinking, so "off" is simply the default —
# we just never pass a `thinking` block.)
MAX_TOKENS = 1024
MAX_LOOP_ITERATIONS = 4

# Target context sizes at query time, in tokens. Each condition binary-searches
# its own knob (filler turns for A, retrieved chunk size for B/C) to land near
# each budget, so all conditions cover overlapping ranges on the x-axis. Without
# this, sweeping N and K independently would leave the conditions on disjoint
# ranges and no curve comparison would be possible.
BUDGETS = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000]
QUICK_BUDGETS = [1_000, 4_000, 16_000]

# Seeded repetitions per config. One run per point cannot distinguish "collapsed"
# from "noisy", which would make H1 unfalsifiable.
REPS = 3
QUICK_REPS = 1

# How many facts the query requires. This is the second sweep axis, and it is what
# makes density dissociate from context size: at a fixed budget, M=8 has eight times
# the answer-relevant tokens of M=1, so density varies ~8x at constant size. Sweeping
# budget alone would leave density a monotone relabeling of size, and "the curves
# collapsed" would be true by construction.
#
# The targets are always present in context — every backend guarantees it. An earlier
# design let an imperfect retriever miss them, which turned out to confound retrieval
# recall with context degradation (and put the small-context end on the floor, which is
# backwards). Retrieval recall is a different experiment; this one is about what happens
# once the tokens are in the window.
M_VALUES = [1, 2, 4, 8]
QUICK_M_VALUES = [1, 4]
M_CALIBRATION = 1  # NIAH gate only

# Known threat to validity: M covaries with intrinsic task difficulty — eight facts is
# harder than one regardless of density. Scoring is per-fact, which partly normalizes
# it, and the diagnostic is in runner.residual_check(): if cells at equal density but
# different M agree, difficulty isn't driving the fit; if the residual tracks M, it is.
M_TARGETS = 4  # default for a single ad-hoc run

CONDITIONS = ["organic", "retrieval", "span_retrieval"]
REGIMES = ["filler", "twin"]

STORE_SIZE = 2_000

RESULTS_DIR = "results"
PLOTS_DIR = "plots"


def api_key_present() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))

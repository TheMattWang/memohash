"""Shared configuration for the harness.

Nothing here touches the network at import time — importing this module with no
ANTHROPIC_API_KEY set must succeed (there is a test for that).
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Which SDK/provider backs the agent under test. "anthropic" needs
# ANTHROPIC_API_KEY (billed, no persistent free tier). "gemini" needs
# GEMINI_API_KEY and currently resolves to a Gemma model, because this
# project's Google Cloud project has zero free-tier quota on Gemini-branded
# models (confirmed via a live 429 with limit:0) but working free quota on
# Gemma. Swapping PROVIDER means re-running benchmark/calibrate.py — a
# different model is a different instrument, full stop.
PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic")

# The agent under test. The benchmark needs many runs across many configs, and
# the model's job is to be a consistent instrument, not a smart one.
# "openai_compat" targets any OpenAI-compatible /v1 server — a self-hosted vLLM
# instance (e.g. behind a Colab tunnel) today, could be a local MLX-served endpoint
# later. Model name isn't ours to hardcode since it's whatever got deployed.
_MODELS = {
    "anthropic": "claude-haiku-4-5",
    "gemini": "gemma-4-26b-a4b-it",
    "openai_compat": os.environ.get("OPENAI_COMPAT_MODEL", ""),
}
MODEL = _MODELS[PROVIDER]

# Thinking stays off. Adaptive thinking would let the model compensate for
# context degradation, confounding the thing being measured. (Haiku 4.5 has no
# `effort` parameter and no adaptive thinking, so "off" is simply the default —
# we just never pass a `thinking` block.) Gemma has no separate thinking channel
# either, but it reasons out loud in plain text before answering — that eats the
# same output budget as the answer itself, so it needs more room or it truncates
# before ever reaching the tool call (confirmed live: 1024 cut Gemma off
# mid-reasoning with zero tool calls — a budget artifact, not a capability result).
# openai_compat (Qwen2.5, no visible-reasoning problem) doesn't need Gemma's
# headroom — confirmed live it only ever used ~70-150 output tokens. 4096 was
# needlessly generous and directly caused a real failure: the Colab server's
# --max-model-len covers input+output combined, so at the 32k budget, input
# alone (which can slightly overshoot the target — knob calibration lands
# close-to-or-above, not strictly under) plus a 4096 output allowance blew
# past the ceiling even though the model never needed anywhere near that much.
MAX_TOKENS = {"anthropic": 1024, "gemini": 4096, "openai_compat": 1024}[PROVIDER]
MAX_LOOP_ITERATIONS = 4

# Target context sizes at query time, in tokens. Each condition binary-searches
# its own knob (filler turns for A, retrieved chunk size for B/C) to land near
# each budget, so all conditions cover overlapping ranges on the x-axis. Without
# this, sweeping N and K independently would leave the conditions on disjoint
# ranges and no curve comparison would be possible.
# Top budget is 30_000, not 32_000: confirmed live that Qwen2.5-7B-Instruct-AWQ's
# native max_position_embeddings is 32768 (RoPE — going past it without extrapolation
# risks NaN output, not just an error, so it's a hard ceiling, not a config knob to
# push). 32_000 was too close to that ceiling once output tokens and knob-calibration
# overshoot are added — a 32000-token target landed as high as 32781 on its own,
# already past 32768. 30_000 leaves real margin.
BUDGETS = [1_000, 2_000, 4_000, 8_000, 16_000, 30_000]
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

# M=1 saturated at recall=1.0, zero variance, at every budget from 1000-16000 tokens
# against Qwen2.5-7B-Instruct-AWQ — confirmed live, not a harness bug (traced the
# whole pipeline: filler really sent, twins structurally distinct, errors correctly
# excluded from scoring). Per RULER (NVIDIA): vanilla single-needle NIAH is
# near-solved for modern long-context models; multi-value/multi-query NIAH is what
# actually shows degradation. M=4 is the cheapest fix with the most literature
# support — no new mechanism, just exercising the M-axis the harness already has.
M_CALIBRATION = 4  # NIAH gate — was 1

# Known threat to validity: M covaries with intrinsic task difficulty — eight facts is
# harder than one regardless of density. Scoring is per-fact, which partly normalizes
# it, and the diagnostic is in runner.residual_check(): if cells at equal density but
# different M agree, difficulty isn't driving the fit; if the residual tracks M, it is.
M_TARGETS = 4  # default for a single ad-hoc run

CONDITIONS = ["organic", "retrieval", "span_retrieval"]
REGIMES = ["filler", "twin"]

STORE_SIZE = 2_000

# Overridable so a run on a remote/ephemeral VM (e.g. the Colab CLI's session disk)
# can point these at a mounted Google Drive path instead — VM-local disk disappears
# when the session ends, Drive doesn't.
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
PLOTS_DIR = os.environ.get("PLOTS_DIR", "plots")


_API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def api_key_present() -> bool:
    """For openai_compat there's no real key (a self-hosted vLLM server doesn't
    check one) — the actual precondition is having a base URL to point at.
    """
    if PROVIDER == "openai_compat":
        return bool(os.environ.get("OPENAI_COMPAT_BASE_URL")) and bool(MODEL)
    return bool(os.environ.get(_API_KEY_ENV[PROVIDER]))


def make_client():
    """One client constructor per provider, so callers never branch on PROVIDER."""
    if PROVIDER == "anthropic":
        import anthropic

        return anthropic.Anthropic()
    if PROVIDER == "gemini":
        from google import genai

        return genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    if PROVIDER == "openai_compat":
        from openai import OpenAI

        return OpenAI(
            base_url=os.environ.get("OPENAI_COMPAT_BASE_URL"),
            api_key=os.environ.get("OPENAI_COMPAT_API_KEY", "not-needed"),
        )
    raise ValueError(f"unknown PROVIDER: {PROVIDER!r}")

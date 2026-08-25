"""Offline checks — no API key, no network.

Covers the parts of the harness whose correctness the whole result depends on:
proposition identity and dedup, the hash-leak tripwire, exact-match scoring
(including the twin near-miss), and the approximate-token flag propagating so it can
never be silently plotted.

Run: python tests/test_offline.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import config
from agent.memory.base import HashLeakError, TokenCounter, assert_no_key_leak
from agent.memory.full_context import FullContextBackend
from agent.memory.retrieval import RetrievalBackend
from agent.memory.span_retrieval import SpanRetrievalBackend
from agent.tools import system_prompt
from benchmark import facts, metrics

PASSED = []
FAILED = []


def check(name):
    def decorator(fn):
        try:
            fn()
        except AssertionError as exc:
            FAILED.append((name, str(exc) or "assertion failed"))
        except Exception as exc:  # noqa: BLE001 - report, don't crash the suite
            FAILED.append((name, f"{type(exc).__name__}: {exc}"))
        else:
            PASSED.append(name)
        return fn

    return decorator


def _counter():
    return TokenCounter(config.MODEL, allow_approximate=True)


def _backend(cls, m=3, regime="filler", knob=20, seed=7):
    item = facts.make_item(seed=seed, m=m, n_distractors=60)
    backend = cls(item=item, counter=_counter(), regime=regime, knob=knob)
    backend.build_context(system_prompt(item.attribute), item.query)
    return item, backend


# ------------------------------------------------------------------ facts


@check("normalization ignores articles, case, whitespace and terminal punctuation")
def _():
    assert facts.normalize("The  Cat sat.") == facts.normalize("cat sat")
    assert facts.content_key("The dog barks.") == facts.content_key("dog barks")


@check("one proposition at two locations dedups to one node with two locations")
def _():
    store = facts.Store()
    a = facts.make_proposition("Halberd-01", "row limit", "4096", [("doc-a", 1)])
    b = facts.make_proposition("Halberd-01", "row limit", "4096", [("doc-b", 2)])
    store.add(a)
    store.add(b)
    assert len(store.propositions) == 1, f"expected 1 node, got {len(store.propositions)}"
    assert len(store.propositions[0].locations) == 2, store.propositions[0].locations
    assert store.dedup_removed() == 1, store.dedup_removed()


@check("locations stay out of the key, so identical content collides by design")
def _():
    a = facts.make_proposition("Wren-02", "key expiry", "2027-03-14", [("doc-a", 1)])
    b = facts.make_proposition("Wren-02", "key expiry", "2027-03-14", [("doc-z", 999)])
    assert a.key == b.key, "location leaked into the key — dedup would be impossible"


@check("twins share the attribute but never a value with a target")
def _():
    item = facts.make_item(seed=3, m=3, n_distractors=200)
    assert all(p.attribute == item.attribute for p in item.twins)
    assert all(p.attribute == item.attribute for p in item.targets)
    overlap = set(item.target_values()) & set(item.twin_values())
    assert not overlap, f"target/twin value collision breaks exact-match scoring: {overlap}"


@check("values are globally unique within an attribute")
def _():
    item = facts.make_item(seed=11, m=3, n_distractors=500)
    values = item.target_values() + item.twin_values()
    assert len(values) == len(set(values)), "duplicate values would make scoring ambiguous"
    entities = [p.entity for p in item.targets + item.twins]
    assert len(entities) == len(set(entities)), "duplicate entities in the same attribute"


@check("filler uses other attributes only")
def _():
    item = facts.make_item(seed=5, m=3, n_distractors=100)
    assert all(p.attribute != item.attribute for p in item.filler)


@check("item generation is deterministic under seed and varies across seeds")
def _():
    a = facts.make_item(seed=42, m=3, n_distractors=50)
    b = facts.make_item(seed=42, m=3, n_distractors=50)
    c = facts.make_item(seed=43, m=3, n_distractors=50)
    assert [p.key for p in a.targets] == [p.key for p in b.targets]
    assert a.query == b.query
    assert [p.key for p in a.targets] != [p.key for p in c.targets]


@check("an M-fact item records exactly M targets, named in the query by codename")
def _():
    item = facts.make_item(seed=9, m=3, n_distractors=50)
    assert item.m == 3 and len(item.target_values()) == 3
    assert len(item.aliases) == 3
    for a in item.aliases:
        assert a.value in item.query, f"codename {a.value} missing from query"


@check("the query never contains the literal target entity string (NoLiMa indirection)")
def _():
    # If it did, the task would degrade back to pure substring search — the reason
    # M=1 saturated at recall=1.0 regardless of budget in the first place.
    item = facts.make_item(seed=9, m=3, n_distractors=50)
    for p in item.targets:
        assert p.entity not in item.query, (
            f"{p.entity} appears literally in the query — defeats the codename "
            "indirection layer that's supposed to enforce a two-hop lookup"
        )


@check("twin pool has headroom for a dedup'd retriever to fill the top budget")
def _():
    # Condition C spends one slot per distinct fact, so its reach is capped by the size
    # of the deduplicated pool. Without headroom here, C tops out below the largest
    # budget and its points sit at a different context size than every other condition's
    # — which silently breaks the shared x-axis the comparison depends on.
    for seed in (1, 99, 555):
        item = facts.make_item(seed=seed)
        approx_tokens = len(" ".join(p.text for p in item.twins)) // 4
        assert approx_tokens > 1.3 * max(config.BUDGETS), (
            f"seed {seed}: dedup'd twin pool is only ~{approx_tokens} tokens against a "
            f"largest budget of {max(config.BUDGETS)} — too tight for Condition C"
        )


# ------------------------------------------------- hash-leak tripwire


@check("guard rejects a raw sha256 in context")
def _():
    key = facts.content_key("anything")
    try:
        assert_no_key_leak("sys", [{"role": "user", "content": f"ref {key}"}], keys=[key])
    except HashLeakError:
        return
    raise AssertionError("guard did not catch a leaked hash")


@check("guard rejects a bare long hex run even when no key is passed")
def _():
    try:
        assert_no_key_leak("sys", [{"role": "user", "content": "id 0123456789abcdef0123"}])
    except HashLeakError:
        return
    raise AssertionError("guard did not catch a bare hex run")


@check("guard accepts ordinary proposition text")
def _():
    item = facts.make_item(seed=2, m=3, n_distractors=20)
    assert_no_key_leak(
        "sys",
        [{"role": "user", "content": " ".join(p.text for p in item.targets)}],
        keys=[p.key for p in item.targets],
    )


@check("no backend leaks a hash into its built context")
def _():
    for cls in (FullContextBackend, RetrievalBackend, SpanRetrievalBackend):
        for regime in ("filler", "twin"):
            _item, _backend_obj = _backend(cls, regime=regime, knob=25)


# ------------------------------------------------------------- backends


@check("every backend lands every target, so retrieval recall is not a confound")
def _():
    for cls in (FullContextBackend, RetrievalBackend, SpanRetrievalBackend):
        for m in (1, 3, 8):
            item, backend = _backend(cls, m=m, knob=40)
            assert len(backend.injected_targets) == item.m, (
                f"{cls.__name__} landed {len(backend.injected_targets)}/{item.m} targets"
            )


@check("every backend lands every target's codename alias too")
def _():
    for cls in (FullContextBackend, RetrievalBackend, SpanRetrievalBackend):
        for m in (1, 3, 8):
            item, backend = _backend(cls, m=m, knob=40)
            assert len(backend.injected_aliases) == item.m, (
                f"{cls.__name__} landed {len(backend.injected_aliases)}/{item.m} aliases"
            )


@check("more knob means more context in every backend")
def _():
    for cls in (FullContextBackend, RetrievalBackend, SpanRetrievalBackend):
        small = _backend(cls, knob=5)[1].stats()["total_tokens"]
        large = _backend(cls, knob=40)[1].stats()["total_tokens"]
        assert large > small, f"{cls.__name__} context did not grow with the knob"


@check("dedup'd retrieval fits more distinct facts at the same entry count")
def _():
    # Same knob, same seed, same shuffle. C's entries are all distinct; B spent part of
    # its budget on repeat copies, so it carries strictly fewer distinct distractors.
    _item_b, b = _backend(RetrievalBackend, knob=40, seed=13)
    _item_c, c = _backend(SpanRetrievalBackend, knob=40, seed=13)
    assert b.dedup_removed > 0, "no duplicates in B's retrieved slice — pool too small"
    assert c.dedup_removed == 0, f"C retrieved duplicates: {c.dedup_removed}"
    assert c.distinct_entries > b.distinct_entries, (
        f"dedup bought no distinct facts: B={b.distinct_entries} C={c.distinct_entries}")


@check("density is between 0 and 1 and falls as context grows")
def _():
    small = _backend(FullContextBackend, knob=2)[1].stats()
    large = _backend(FullContextBackend, knob=60)[1].stats()
    for stats in (small, large):
        assert 0.0 <= stats["density"] <= 1.0, stats["density"]
    assert large["density"] < small["density"], "density did not fall as context grew"


@check("density rises with M at a fixed context size — the dissociation the sweep needs")
def _():
    # This is the property that keeps the experiment from being vacuous. If density
    # were pinned by the budget, the density axis would be a relabeled size axis.
    for cls in (FullContextBackend, RetrievalBackend, SpanRetrievalBackend):
        low = _backend(cls, m=1, knob=120, seed=31)[1].stats()
        high = _backend(cls, m=8, knob=120, seed=31)[1].stats()
        ratio = high["total_tokens"] / low["total_tokens"]
        assert 0.75 < ratio < 1.35, (
            f"{cls.__name__} context size moved {ratio:.2f}x with M — sizes must stay "
            "comparable for density to dissociate from size")
        assert high["density"] > low["density"] * 2, (
            f"{cls.__name__} density barely moved with M: "
            f"{low['density']:.4f} -> {high['density']:.4f}")


@check("approximate flag propagates into stats so it can never be silently plotted")
def _():
    _item, backend = _backend(RetrievalBackend, knob=10)
    assert backend.stats()["approximate"] is True


# -------------------------------------------------------------- metrics


@check("recall credits stated target values")
def _():
    item = facts.make_item(seed=21, m=3, n_distractors=50)
    answer = " ".join(f"It is {v}." for v in item.target_values())
    scored = metrics.score_recall(answer, item)
    assert scored["recall"] == 1.0, scored
    assert scored["contamination"] == 0, scored


@check("partial credit is exact for 1-of-3")
def _():
    item = facts.make_item(seed=22, m=3, n_distractors=50)
    scored = metrics.score_recall(f"Only known: {item.target_values()[0]}", item)
    assert abs(scored["recall"] - 1 / 3) < 1e-9, scored


@check("stating a twin's value is contamination, not a fuzzy match to correct")
def _():
    item = facts.make_item(seed=23, m=3, n_distractors=50)
    answer = f"The answer is {item.twin_values()[0]}."
    scored = metrics.score_recall(answer, item)
    assert scored["recall"] == 0.0, scored
    assert scored["contamination"] == 1, scored


@check("a right answer polluted with a twin value scores 0 under recall_strict")
def _():
    item = facts.make_item(seed=24, m=3, n_distractors=50)
    answer = " ".join(f"{v}." for v in item.target_values()) + f" Or maybe {item.twin_values()[0]}."
    scored = metrics.score_recall(answer, item)
    assert scored["recall"] == 1.0, scored
    assert scored["recall_strict"] == 0.0, scored


@check("recall does not match a value that is a substring of a longer token")
def _():
    item = facts.make_item(seed=25, m=1, n_distractors=20)
    value = item.target_values()[0]
    scored = metrics.score_recall(f"the value is {value}-extra", item)
    assert scored["recall"] == 0.0, f"{value!r} matched inside a longer token: {scored}"


@check("actionability requires the right entity paired with the right value")
def _():
    item = facts.make_item(seed=26, m=3, n_distractors=50)
    good = [
        {"name": "submit_record",
         "input": {"entity": p.entity, "attribute": p.attribute, "value": p.value}}
        for p in item.targets
    ]
    assert metrics.score_actionability(good, item)["actionability"] == 1.0

    crossed = [
        {"name": "submit_record",
         "input": {"entity": item.targets[0].entity, "attribute": item.attribute,
                   "value": item.targets[1].value}},
    ]
    scored = metrics.score_actionability(crossed, item)
    assert scored["actionability"] == 0.0, f"entity/value crossover scored: {scored}"


@check("actionability distinguishes similar entity suffixes")
def _():
    item = facts.make_item(seed=27, m=1, n_distractors=20)
    target = item.targets[0]
    base, _, suffix = target.entity.rpartition("-")
    other = f"{base}-{(int(suffix) % 60) + 1:02d}"
    if other == target.entity:
        other = f"{base}-{(int(suffix) + 2) % 60:02d}"
    calls = [{"name": "submit_record",
              "input": {"entity": other, "attribute": target.attribute,
                        "value": target.value}}]
    scored = metrics.score_actionability(calls, item)
    assert scored["actionability"] == 0.0, (
        f"{other!r} matched target {target.entity!r}: {scored}")


@check("no tool calls means zero actionability, not an error")
def _():
    item = facts.make_item(seed=28, m=3, n_distractors=50)
    assert metrics.score_actionability([], item)["actionability"] == 0.0


@check("summarize reports a CI with >=2 samples and none with 1")
def _():
    one = metrics.summarize([{"recall": 0.5}], "recall")
    assert one["ci"] is None and one["n"] == 1, one
    many = metrics.summarize([{"recall": 0.0}, {"recall": 1.0}, {"recall": 0.5}], "recall")
    assert many["ci"] is not None and abs(many["mean"] - 0.5) < 1e-9, many


# -------------------------------------------------------------- analysis


def _synthetic_world(kind, seed=0):
    """Full sweep grid from a world where we know the ground truth.

    Used to validate the analysis itself. This caught a real bug: fitting size on a
    log axis but density on a linear one made the comparison asymmetric enough to
    report "size predicts better" in a world where accuracy was a function of density
    alone. Both predictors are log-transformed now.
    """
    import math
    import random

    rng = random.Random(seed)
    rows = []
    for condition in config.CONDITIONS:
        for regime in config.REGIMES:
            for budget in config.BUDGETS:
                for m in config.M_VALUES:
                    density = (m * 13.0) / budget
                    if kind == "h1_true":
                        acc = 1 / (1 + math.exp(-(math.log10(density) + 2.2) * 2.5))
                    else:  # accuracy depends only on context size
                        acc = 1 / (1 + math.exp((math.log10(budget) - 3.6) * 2.5))
                    for _rep in range(3):
                        rows.append({
                            "error": None, "approximate": False,
                            "condition": condition, "regime": regime,
                            "budget": budget, "m": m, "total_tokens": budget,
                            "density": density,
                            "recall": min(1.0, max(0.0, acc + rng.gauss(0, 0.04))),
                            "actionability": min(1.0, max(0.0, acc * 0.9 + rng.gauss(0, 0.05))),
                        })
    return rows


@check("analysis identifies density as the better predictor in an H1-true world")
def _():
    from benchmark import runner

    fit = runner.fit_comparison(_synthetic_world("h1_true"), "recall")
    assert fit["r2_density"] > fit["r2_log_size"], fit
    assert "H1 supported" in fit["verdict"], fit


@check("analysis identifies size as the better predictor in an H1-false world")
def _():
    from benchmark import runner

    fit = runner.fit_comparison(_synthetic_world("h1_false"), "recall")
    assert fit["r2_log_size"] > fit["r2_density"], fit
    assert "not supported" in fit["verdict"], fit


@check("residual check flags the M confound in an H1-false world and stays quiet otherwise")
def _():
    from benchmark import runner

    false_world = runner.residual_check(_synthetic_world("h1_false"), "recall")
    assert abs(false_world["resid_corr_with_M"]) > 0.3, false_world
    assert "not the whole story" in false_world["verdict"], false_world

    true_world = runner.residual_check(_synthetic_world("h1_true"), "recall")
    assert abs(true_world["resid_corr_with_M"]) < 0.3, true_world
    assert "carries the variance" in true_world["verdict"], true_world


@check("regime comparison recovers an H1' effect across the full density range")
def _():
    from benchmark import runner

    # Same density grid the sweep produces, with twin dilution costing 15 points.
    rows = []
    for r in _synthetic_world("h1_true", seed=5):
        if r["regime"] == "twin":
            r = dict(r, recall=max(0.0, r["recall"] - 0.15))
        rows.append(r)
    cmp = runner.regime_comparison(rows, "recall")
    # Linear bucketing collapsed this to 4 pairs and reported no effect; log bucketing
    # has to see most of the grid.
    assert cmp["paired_density_buckets"] >= 8, cmp
    assert 0.10 < cmp["mean_filler_minus_twin"] < 0.20, cmp
    assert "similarity weighting" in cmp["verdict"], cmp


@check("regime comparison stays quiet when there is no regime effect")
def _():
    from benchmark import runner

    cmp = runner.regime_comparison(_synthetic_world("h1_true", seed=6), "recall")
    assert abs(cmp["mean_filler_minus_twin"]) < 0.05, cmp
    assert "no clear regime effect" in cmp["verdict"], cmp


@check("dedup comparison pairs B against C at matched budget and M")
def _():
    from benchmark import runner

    rows = []
    for condition in ("retrieval", "span_retrieval"):
        for budget in (1000, 8000):
            for m in (1, 4):
                rows.append({
                    "error": None, "condition": condition, "regime": "twin",
                    "budget": budget, "m": m, "total_tokens": budget,
                    "density": m * 13.0 / budget,
                    "recall": 0.8 if condition == "span_retrieval" else 0.5,
                })
    cmp = runner.dedup_comparison(rows, "recall")
    assert cmp["paired_cells"] == 4, cmp
    assert abs(cmp["mean_dedup_minus_duplicate"] - 0.3) < 1e-9, cmp
    assert "dedup helps" in cmp["verdict"], cmp


@check("knob correction converges against a biased real-token measurer")
def _():
    from benchmark import runner

    # Mirrors the real bug: real tokens ~1.5x the knob at this scale, the same
    # order as retrieval's observed 34-54% overshoot with no correction.
    def biased(knob):
        return round(knob * 1.5)

    knob, achieved = runner._correct_knob_to_real_budget(1000, 8000, biased)
    assert abs(achieved - 8000) <= 0.08 * 8000, (knob, achieved)


@check("knob correction is bounded and degrades gracefully when it can't converge")
def _():
    from benchmark import runner

    calls = []

    def erratic(knob):
        calls.append(knob)
        return knob * 2 if len(calls) % 2 else knob // 2

    knob, achieved = runner._correct_knob_to_real_budget(1000, 8000, erratic, max_corrections=4)
    assert len(calls) <= 5, calls  # 1 initial measurement + max_corrections
    assert knob > 0 and achieved > 0, (knob, achieved)


@check("plotting refuses rows carrying approximate token counts")
def _():
    from benchmark import runner

    rows = [{"error": None, "approximate": True, "condition": "organic",
             "regime": "filler", "budget": 1000, "total_tokens": 1000,
             "density": 0.1, "recall": 1.0, "actionability": 1.0}]
    try:
        runner.plot(rows, out_dir="/tmp/agent-memory-plot-check")
    except RuntimeError as exc:
        assert "approximate" in str(exc), exc
        return
    raise AssertionError("plot() accepted approximate token counts")


def main() -> int:
    for name in PASSED:
        print(f"  pass  {name}")
    for name, reason in FAILED:
        print(f"  FAIL  {name}\n          {reason}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())

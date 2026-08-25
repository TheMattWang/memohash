"""Calibration gate — run this before trusting any sweep result.

Condition A at M=config.M_CALIBRATION is a needle-in-a-haystack task: state M facts
(each behind a codename indirection, see benchmark/facts.py), bury them under filler,
then ask for them by codename. The known result is that accuracy degrades as the
haystack grows. If this harness cannot reproduce that, then any collapse the sweep
shows is an artifact of the harness rather than a fact about the model, and the
density result means nothing.

M was 1 (pure single-needle exact-match) until it saturated at recall=1.0, zero
variance, across every budget from 1000-16000 tokens against Qwen2.5-7B-Instruct-AWQ.
Per RULER (NVIDIA): vanilla single-needle NIAH is near-solved for modern long-context
models — multi-value/multi-query NIAH is what actually shows degradation, which is
exactly what raising M does. The codename indirection (facts.py) additionally breaks
literal query/needle string overlap (NoLiMa), so the task can't be solved by pure
substring search regardless of M.

This is the original "does the context cliff exist" idea, reclaimed. It was correctly
rejected as a thesis — it replicates published work and points at nothing to build.
It is exactly right as a control.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import config
from benchmark import metrics, runner

# A pass needs degradation at least this large from the smallest to the largest
# haystack. Small enough to be reachable on an easy 1-hop task, large enough that
# noise alone won't clear it.
MIN_DEGRADATION = 0.15


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=config.REPS)
    parser.add_argument("--regime", default="twin",
                        help="twin dilution degrades faster, so it's the sharper gate")
    parser.add_argument("--parallel", type=int, default=1,
                        help="concurrent requests. Safe to raise for a self-hosted "
                        "server (vLLM batches concurrent requests well) — leave at 1 "
                        "for rate-limited hosted APIs (Anthropic/Gemini), where "
                        "concurrency just trades one kind of throttling for another.")
    args = parser.parse_args()

    if not config.api_key_present():
        print(f"API key for provider={config.PROVIDER!r} is not set — cannot run the gate.")
        return 1

    client = config.make_client()
    budgets = config.BUDGETS
    by_budget = {b: [] for b in budgets}
    jobs = [(budget, rep) for budget in budgets for rep in range(args.reps)]
    total = len(jobs)

    # Path fixed up front and checkpointed after every row — same reasoning as
    # runner.py::sweep(): an unattended run (headless VM, no one watching) can't
    # afford to lose everything to one mid-run disconnect.
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(config.RESULTS_DIR, f"calibrate-{stamp}.json")

    def _checkpoint(verdict="in_progress", degradation=None):
        all_rows = [row for rows in by_budget.values() for row in rows]
        with open(path, "w") as fh:
            json.dump({
                "model": config.MODEL, "provider": config.PROVIDER, "regime": args.regime,
                "reps": args.reps, "budgets": budgets, "min_degradation": MIN_DEGRADATION,
                "total_jobs": total, "degradation": degradation, "verdict": verdict,
                "rows": all_rows,
            }, fh, indent=2)
        return all_rows

    def _run(budget, rep):
        return budget, runner.run_config(
            "organic", args.regime, budget,
            seed=90_000 + 1000 * budget + rep,
            client=client, counter_client=client,
            m=config.M_CALIBRATION,
        )

    print(f"NIAH gate: condition=organic  m={config.M_CALIBRATION}  "
          f"regime={args.regime}  reps={args.reps}  parallel={args.parallel}")

    if args.parallel > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = [pool.submit(_run, b, r) for b, r in jobs]
            for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                budget, row = fut.result()
                by_budget[budget].append(row)
                flag = f" ERROR={row['error']}" if row.get("error") else ""
                print(f"  [{i}/{len(jobs)}] budget={budget:<6} "
                      f"tok={row.get('total_tokens')} recall={row.get('recall')}{flag}")
                _checkpoint()
    else:
        for i, (budget, rep) in enumerate(jobs, 1):
            _, row = _run(budget, rep)
            by_budget[budget].append(row)
            flag = f" ERROR={row['error']}" if row.get("error") else ""
            print(f"  [{i}/{len(jobs)}] budget={budget:<6} "
                  f"tok={row.get('total_tokens')} recall={row.get('recall')}{flag}")
            _checkpoint()

    print()
    for budget in budgets:
        rows = by_budget[budget]
        summary = metrics.summarize([r for r in rows if r.get("error") is None], "recall")
        tokens = [r["total_tokens"] for r in rows if r.get("total_tokens")]
        mean_tokens = sum(tokens) / len(tokens) if tokens else 0
        ci = f" ±{summary['ci']:.3f}" if summary["ci"] is not None else ""
        print(f"  budget={budget:<6} tokens~{mean_tokens:>7.0f}  "
              f"recall={summary['mean']}{ci}  n={summary['n']}")

    def _save(verdict: str, degradation=None):
        rows = _checkpoint(verdict, degradation)
        print(f"\nwrote {path}  ({len(rows)} rows)")

    first = metrics.summarize(
        [r for r in by_budget[budgets[0]] if r.get("error") is None], "recall")
    last = metrics.summarize(
        [r for r in by_budget[budgets[-1]] if r.get("error") is None], "recall")

    if first["mean"] is None or last["mean"] is None:
        print("\nFAIL: not enough successful runs to evaluate the gate.")
        _save("fail_insufficient_runs")
        return 1

    degradation = first["mean"] - last["mean"]
    print(f"\ndegradation {budgets[0]} -> {budgets[-1]} tokens: {degradation:+.3f} "
          f"(need >= {MIN_DEGRADATION:.2f})")

    if degradation >= MIN_DEGRADATION:
        print("PASS — the harness reproduces position/length degradation. "
              "Sweep results are interpretable.")
        _save("pass", degradation)
        return 0

    print(
        "FAIL — the harness does not reproduce a known effect.\n"
        "Do not interpret sweep results yet. Likely causes, in order of probability:\n"
        "  1. The task is too easy at every length — raise the largest budget, or\n"
        "     switch to --regime twin so the distractors are near-neighbours.\n"
        "  2. Filler turns aren't actually diluting — check that calibrate_knob is\n"
        "     reaching the requested budget (print stats()['total_tokens']).\n"
        "  3. The model is retrieving from the last turn regardless of length — check\n"
        "     that the target fact is stated early, not near the query.\n"
    )
    _save("fail_no_degradation", degradation)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

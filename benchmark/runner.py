"""Budget-calibrated sweep: run every condition x regime x budget, write JSON, plot.

The two plots are a matched pair. Accuracy against raw token count is expected to
*separate* the conditions; accuracy against density is expected to *collapse* them.
Either result alone proves nothing — it's the pair, plus the fit comparison, that
tests H1.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import config, loop
from agent.memory.base import TokenCounter
from agent.memory.full_context import FullContextBackend
from agent.memory.retrieval import RetrievalBackend
from agent.memory.span_retrieval import SpanRetrievalBackend
from agent.tools import TOOLS, system_prompt
from benchmark import facts, metrics

BACKENDS = {
    "organic": FullContextBackend,
    "retrieval": RetrievalBackend,
    "span_retrieval": SpanRetrievalBackend,
}


def make_backend(condition, item, counter, regime, knob):
    return BACKENDS[condition](item=item, counter=counter, regime=regime, knob=knob)


def _approx_total(condition, item, regime, knob) -> int:
    """Context size for a candidate knob value, using the offline estimator.

    The knob only has to land *near* the budget; a real-token correction pass
    (`_correct_knob_to_real_budget`) fixes up the result afterwards. This offline
    estimator is a flat chars/4 heuristic (`approximate_tokens`), which badly
    undercounts entity-codename-dense text (confirmed live: `retrieval` and
    `span_retrieval` landed 34-54% OVER budget with no correction, growing worse
    with budget, while `organic`'s prose-heavy text stayed within a few percent) —
    it's only good enough to bracket a starting point cheaply, not to trust as-is.
    """
    counter = TokenCounter(config.MODEL, allow_approximate=True)
    backend = make_backend(condition, item, counter, regime, knob)
    backend.build_context(system_prompt(item.attribute), item.query)
    return backend.stats()["total_tokens"]


def _real_total(condition, item, regime, knob, counter_client) -> int:
    """Context size for a candidate knob value, using the real tokenizer.

    Cheap for openai_compat (vLLM's /tokenize endpoint — no generation call), and
    real regardless of provider. Used only by the correction pass.
    """
    counter = TokenCounter(config.MODEL, client=counter_client)
    backend = make_backend(condition, item, counter, regime, knob)
    backend.build_context(system_prompt(item.attribute), item.query)
    return backend.stats()["total_tokens"]


def _correct_knob_to_real_budget(knob, budget, real_total_fn, tolerance=0.08, max_corrections=4):
    """Nudge `knob` toward `budget` using real (not approximate) measurements.

    `real_total_fn(knob) -> int` is injected so this bisection-adjacent correction
    can be unit-tested against a synthetic bias, without a live tokenizer. Bounded
    so a pathological case can't loop forever — returns the best knob/measurement
    found even if tolerance was never reached, and lets the caller warn on that.
    """
    if knob <= 0:
        return 0, 0
    real = real_total_fn(knob)
    for _ in range(max_corrections):
        if abs(real - budget) <= tolerance * budget:
            break
        new_knob = max(1, round(knob * budget / real))
        if new_knob == knob:
            break
        knob = new_knob
        real = real_total_fn(knob)
    return knob, real


def calibrate_knob(condition, item, regime, budget, max_knob=20_000, warn=True,
                    counter_client=None, tolerance=0.08, max_corrections=4) -> int:
    """Find the knob value whose context lands closest to `budget` tokens.

    Context size is monotone in the knob (more turns / more retrieved entries), so
    double to bracket, then bisect. Calibrating per condition is what keeps all three
    on a common x-range — sweeping turns and chunk sizes independently would leave
    them on disjoint ranges and make the curves incomparable.

    The coarse search above trusts the offline approximate tokenizer, which is
    biased for some conditions (see `_approx_total`). If `counter_client` is given,
    `_correct_knob_to_real_budget` runs a bounded correction pass against the real
    tokenizer afterwards — this is what actually keeps the x-axis honest.
    """
    lo = 0
    hi = 1
    while hi < max_knob and _approx_total(condition, item, regime, hi) < budget:
        lo, hi = hi, hi * 2
    hi = min(hi, max_knob)
    while lo < hi:
        mid = (lo + hi) // 2
        if _approx_total(condition, item, regime, mid) < budget:
            lo = mid + 1
        else:
            hi = mid

    achieved = _approx_total(condition, item, regime, lo)

    if counter_client is not None and lo > 0:
        lo, achieved = _correct_knob_to_real_budget(
            lo, budget,
            lambda k: _real_total(condition, item, regime, k, counter_client),
            tolerance=tolerance, max_corrections=max_corrections,
        )

    if warn:
        if achieved < (1 - tolerance) * budget:
            # Usually means a deduplicating condition ran out of distinct distractors.
            # Say so — a point silently sitting well below its requested budget would
            # quietly distort the x-axis rather than fail.
            print(
                f"  WARNING: {condition}/{regime} could only reach ~{achieved} tokens "
                f"of the {budget} requested (knob={lo}, cap={max_knob}). Raise "
                f"n_distractors in facts.make_item."
            )
        elif achieved > (1 + tolerance) * budget:
            print(
                f"  WARNING: {condition}/{regime} overshot to ~{achieved} tokens of "
                f"the {budget} requested (knob={lo}) — correction pass didn't "
                "converge within tolerance."
            )
    return lo


def run_config(condition, regime, budget, seed, client, counter_client, m):
    item = facts.make_item(seed=seed, m=m)
    knob = calibrate_knob(condition, item, regime, budget, counter_client=counter_client)
    counter = TokenCounter(config.MODEL, client=counter_client)
    backend = make_backend(condition, item, counter, regime, knob)
    result = loop.run(backend, client=client)
    row = {
        "budget": budget,
        "seed": seed,
        "attribute": item.attribute,
        **result.to_dict(),
    }
    if result.error is None:
        row.update(metrics.score(result, item))
    return row


def sweep(quick=False, out_dir=None, parallel=1, resume_path=None):
    """Two-axis sweep: context budget x M (facts the query needs).

    Both axes are needed. Budget alone would leave density a monotone relabeling of
    size; M is what varies answer-relevant tokens at a fixed context size.

    `parallel` > 1 fires requests concurrently via a thread pool — safe to raise for
    a self-hosted server (vLLM batches concurrent requests well), best left at 1 for
    rate-limited hosted APIs where concurrency just trades one throttle for another.

    `resume_path`, if given, is read for already-completed rows and then reused as
    the output path (rather than a fresh timestamped file) — an unattended run on an
    ephemeral VM that gets reclaimed mid-sweep restarts from job 1 otherwise, which
    throws away every completed row instead of just the ones actually lost.
    """
    budgets = config.QUICK_BUDGETS if quick else config.BUDGETS
    m_values = config.QUICK_M_VALUES if quick else config.M_VALUES
    reps = config.QUICK_REPS if quick else config.REPS
    out_dir = out_dir or config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    all_jobs = [
        (condition, regime, budget, m, rep)
        for condition in config.CONDITIONS
        for regime in config.REGIMES
        for budget in budgets
        for m in m_values
        for rep in range(reps)
    ]
    grand_total = len(all_jobs)

    def _seed(budget, m, rep):
        return 1_000_000 + 1000 * budget + 97 * m + 17 * rep

    rows = []
    if resume_path and os.path.exists(resume_path):
        with open(resume_path) as fh:
            rows = json.load(fh).get("rows", [])
        done_keys = {
            (r["condition"], r["regime"], r["budget"], r["m"], r.get("seed"))
            for r in rows
        }
        jobs = [
            job for job in all_jobs
            if (job[0], job[1], job[2], job[3], _seed(job[2], job[3], job[4])) not in done_keys
        ]
        path = resume_path
        print(f"resuming {path}: {len(rows)}/{grand_total} rows already done, "
              f"{len(jobs)} remaining")
    else:
        # Path is fixed up front and checkpointed after every row, not just written
        # once at the end. A 432-run sweep at parallel=1 can run for hours
        # unattended — the tunnel/VM has already dropped mid-run more than once this
        # session, and losing every completed row to one blip would waste all of it.
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = os.path.join(out_dir, f"sweep-{stamp}.json")
        jobs = all_jobs

    if quick:
        print(f"QUICK MODE: {reps} rep(s), budgets {budgets}, M {m_values} — "
              "pipeline check, not a result.")
    if reps < 2:
        print("NOTE: reps < 2, so no confidence intervals. Cannot distinguish "
              "collapse from noise — treat these numbers as indicative only.")

    client = config.make_client()

    def _run(condition, regime, budget, m, rep):
        return run_config(condition, regime, budget, _seed(budget, m, rep), client, client, m)

    def _log(done, condition, regime, budget, m, row):
        flag = f" ERROR={row['error']}" if row.get("error") else ""
        print(
            f"[{done}/{grand_total}] {condition:<14} {regime:<6} "
            f"budget={budget:<6} M={m} tok={row.get('total_tokens')} "
            f"dens={row.get('density', 0):.4f} "
            f"recall={row.get('recall', 0):.2f} "
            f"act={row.get('actionability', 0):.2f}{flag}"
        )

    def _checkpoint(rows):
        with open(path, "w") as fh:
            json.dump({
                "model": config.MODEL,
                "m_values": m_values,
                "budgets": budgets,
                "reps": reps,
                "total_jobs": grand_total,
                "rows": rows,
            }, fh, indent=2)

    if parallel > 1:
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = {pool.submit(_run, *job): job for job in jobs}
            for fut in concurrent.futures.as_completed(futures):
                condition, regime, budget, m, _rep = futures[fut]
                row = fut.result()
                rows.append(row)
                _log(len(rows), condition, regime, budget, m, row)
                _checkpoint(rows)
    else:
        for job in jobs:
            row = _run(*job)
            rows.append(row)
            _log(len(rows), job[0], job[1], job[2], job[3], row)
            _checkpoint(rows)
            time.sleep(0.1)

    complete = len(rows) == grand_total
    print(f"\n{'wrote' if complete else 'checkpointed (INCOMPLETE)'} {path}  "
          f"({len(rows)}/{grand_total} rows)")
    return path, rows


# ---------------------------------------------------------------- analysis


def _ols_r2(xs, ys):
    """R^2 of a simple linear fit, computed directly so scipy isn't a dependency."""
    import numpy as np

    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if len(x) < 3 or x.std() == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot == 0:
        return None
    return 1.0 - ss_res / ss_tot


def fit_comparison(rows, metric="recall"):
    """Does density predict accuracy better than raw size does?

    This is the actual test of H1 — the plots are its visual.

    **Both predictors are log-transformed, and that symmetry is load-bearing.** Size
    spans 1k-30k and density spans ~3 orders of magnitude, so a linear fit against
    density and a log fit against size is not a fair contest — it handicaps density
    badly enough to invert the verdict. (Verified: on a synthetic world where accuracy
    was a function of density alone, the asymmetric version confidently reported that
    size predicted better.) A log-linear fit is a crude stand-in for the logistic shape
    either predictor really has; what matters is that the crudeness is applied equally.
    """
    import numpy as np

    usable = [r for r in rows if r.get("error") is None and r.get(metric) is not None]
    usable = [r for r in usable if r.get("density", 0) > 0]
    if not usable:
        return {}
    size_r2 = _ols_r2([np.log10(max(1, r["total_tokens"])) for r in usable],
                      [r[metric] for r in usable])
    density_r2 = _ols_r2([np.log10(r["density"]) for r in usable],
                         [r[metric] for r in usable])
    verdict = "inconclusive"
    if size_r2 is not None and density_r2 is not None:
        if density_r2 > size_r2 + 0.05:
            verdict = "density predicts better — H1 supported"
        elif size_r2 > density_r2 + 0.05:
            verdict = "raw size predicts better — H1 not supported"
        else:
            verdict = "no meaningful difference — H1 inconclusive"
    return {
        "metric": metric,
        "n": len(usable),
        "r2_log_size": size_r2,
        "r2_density": density_r2,
        "verdict": verdict,
    }


def residual_check(rows, metric="recall"):
    """Guard against the known confound: M covaries with intrinsic task difficulty.

    Eight facts is a harder ask than one, density aside. Scoring is per-fact, which
    partly normalizes it, but the honest check is what the residual from the density
    fit correlates with. If it tracks M, difficulty is doing the work the density story
    is claiming credit for. If it tracks log size, then size matters independently and
    H1 is incomplete. If neither, density is carrying the variance on its own.
    """
    import numpy as np

    usable = [r for r in rows if r.get("error") is None and r.get(metric) is not None]
    usable = [r for r in usable if r.get("density", 0) > 0]
    if len(usable) < 6:
        return {}
    # log10 density, matching fit_comparison — see the symmetry note there.
    x = np.array([np.log10(r["density"]) for r in usable], dtype=float)
    y = np.array([r[metric] for r in usable], dtype=float)
    if x.std() == 0:
        return {}
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)

    def corr(values):
        v = np.array(values, dtype=float)
        if v.std() == 0 or resid.std() == 0:
            return None
        return float(np.corrcoef(v, resid)[0, 1])

    r_m = corr([r["m"] for r in usable])
    r_size = corr([np.log10(max(1, r["total_tokens"])) for r in usable])
    worst = max((abs(v), n) for v, n in [(r_m or 0, "M"), (r_size or 0, "log size")])
    return {
        "resid_corr_with_M": r_m,
        "resid_corr_with_log_size": r_size,
        "verdict": (
            f"residual still tracks {worst[1]} (|r|={worst[0]:.2f}) — density is "
            "not the whole story"
            if worst[0] > 0.3
            else "residual uncorrelated with M and size — density carries the variance"
        ),
    }


def regime_comparison(rows, metric="recall", log_tolerance=0.15):
    """Do filler and twin dilution score differently at comparable density?

    If they do, plain density is insufficient and needs similarity weighting — that's
    H1', and it is the expected outcome rather than a failure.

    Density is bucketed in **log space**. Bucketing it linearly puts almost every cell
    in one bucket, because density spans three orders of magnitude — the comparison then
    silently reduces to a handful of pairs and reports "no effect" no matter what the
    data says.
    """
    import math

    buckets = {}
    for r in rows:
        if r.get("error") is not None or r.get(metric) is None:
            continue
        if not r.get("density", 0) > 0:
            continue
        bucket = round(math.log10(r["density"]) / log_tolerance)
        buckets.setdefault(bucket, {}).setdefault(r["regime"], []).append(r[metric])
    deltas = []
    for bucket, by_regime in buckets.items():
        if len(by_regime) < 2:
            continue
        filler = by_regime.get("filler") or []
        twin = by_regime.get("twin") or []
        if filler and twin:
            deltas.append(sum(filler) / len(filler) - sum(twin) / len(twin))
    if not deltas:
        return {"paired_density_buckets": 0}
    mean_delta = sum(deltas) / len(deltas)
    return {
        "paired_density_buckets": len(deltas),
        "mean_filler_minus_twin": mean_delta,
        "verdict": (
            "twin distractors cost more at equal density — density needs "
            "similarity weighting (H1')"
            if mean_delta > 0.05
            else "no clear regime effect at equal density"
        ),
    }


def dedup_comparison(rows, metric="recall"):
    """B vs C at matched (regime, budget, M) — what deduplication actually buys.

    Both conditions carry the same targets and the same token budget, so density is
    matched; they differ only in how many *distinct* distractors that budget bought. A
    null result here means deduplication buys nothing once you hold tokens fixed, which
    is worth knowing before building a store around it. A negative result for C — varied
    noise costing more than redundant noise — would be the more interesting outcome.
    """
    paired = {}
    for r in rows:
        if r.get("error") is not None or r.get(metric) is None:
            continue
        if r["condition"] not in ("retrieval", "span_retrieval"):
            continue
        key = (r["regime"], r["budget"], r["m"])
        paired.setdefault(key, {}).setdefault(r["condition"], []).append(r[metric])

    deltas = []
    for _key, by_condition in paired.items():
        b = by_condition.get("retrieval") or []
        c = by_condition.get("span_retrieval") or []
        if b and c:
            deltas.append(sum(c) / len(c) - sum(b) / len(b))
    if not deltas:
        return {"paired_cells": 0}
    mean_delta = sum(deltas) / len(deltas)
    if mean_delta > 0.05:
        verdict = "dedup helps at equal budget — more distinct facts beats redundancy"
    elif mean_delta < -0.05:
        verdict = ("dedup HURTS at equal budget — redundant noise is cheaper than "
                   "varied noise (density alone is insufficient)")
    else:
        verdict = "no effect at equal budget — dedup buys nothing once tokens are fixed"
    return {
        "paired_cells": len(deltas),
        "mean_dedup_minus_duplicate": mean_delta,
        "verdict": verdict,
    }


def plot(rows, out_dir=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = out_dir or config.PLOTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    usable = [r for r in rows if r.get("error") is None]
    approximate = [r for r in usable if r.get("approximate")]
    if approximate:
        raise RuntimeError(
            f"{len(approximate)} rows carry approximate token counts and must not be "
            "plotted — the x-axis has to be real. Check that ANTHROPIC_API_KEY is set "
            "so TokenCounter uses the count_tokens endpoint."
        )
    if not usable:
        raise RuntimeError("no successful rows to plot")

    # One point per (condition, regime, budget, M) cell, averaged over reps. Cells are
    # plotted individually rather than joined into per-condition curves because the
    # informative structure is *vertical spread*: cells that share a context size but
    # differ in M must stack up on the size axis (size doesn't determine accuracy) and
    # line up on the density axis (density does). Averaging M away would hide exactly
    # the comparison the experiment exists to make.
    cells = {}
    for r in usable:
        cells.setdefault(
            (r["condition"], r["regime"], r["budget"], r["m"]), []
        ).append(r)

    colors = {c: f"C{i}" for i, c in enumerate(config.CONDITIONS)}
    markers = {"filler": "o", "twin": "^"}

    paths = []
    for axis, xlabel, fname, logx, expectation in [
        ("total_tokens", "context size at query time (tokens)", "raw_size.png", True,
         "expect VERTICAL SPREAD: same size, different density, different accuracy"),
        # Log x-axis here too, for the same reason the fit is log-log: density spans
        # three orders of magnitude, and on a linear axis every point bunches against
        # zero where no collapse would be visible either way.
        ("density", "answer-relevant token density  (relevant / total)", "density.png",
         True, "expect COLLAPSE onto one curve, regardless of condition and M"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
        for ax, metric in zip(axes, ["recall", "actionability"]):
            seen_labels = set()
            xs, ys = [], []
            for (condition, regime, _budget, m), group in sorted(cells.items()):
                summary = metrics.summarize(group, metric)
                if summary["mean"] is None:
                    continue
                x = sum(g[axis] for g in group) / len(group)
                xs.append(x)
                ys.append(summary["mean"])
                label = f"{condition} / {regime}"
                ax.errorbar(
                    x, summary["mean"], yerr=summary["ci"] or 0.0,
                    marker=markers[regime], color=colors[condition],
                    markersize=4 + 1.6 * m, capsize=2, alpha=0.8,
                    linestyle="none",
                    label=label if label not in seen_labels else None,
                )
                seen_labels.add(label)

            # Single trend across every cell — the visual of the fit comparison. Both
            # axes are log-transformed here for the same reason fit_comparison does it.
            if len(xs) >= 3:
                import numpy as np

                fx = np.log10(np.maximum(1e-12, xs)) if logx else np.asarray(xs, float)
                if fx.std() > 0:
                    slope, intercept = np.polyfit(fx, np.asarray(ys, dtype=float), 1)
                    order = np.argsort(fx)
                    ax.plot(np.asarray(xs, dtype=float)[order],
                            (slope * fx + intercept)[order],
                            color="black", linewidth=1, alpha=0.5, zorder=0)

            if logx:
                ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_title(metric)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("score (mean, 95% CI)")
        axes[1].legend(fontsize=8, loc="best", title="marker size = M")
        fig.suptitle(expectation, fontsize=11)
        fig.tight_layout()
        path = os.path.join(out_dir, fname)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def report(rows):
    print("\n=== fit comparison (the actual test of H1) ===")
    for metric in ["recall", "actionability"]:
        fit = fit_comparison(rows, metric)
        if not fit:
            continue
        print(f"  {metric:<14} n={fit['n']:<4} "
              f"R2(log size)={fit['r2_log_size']}  R2(density)={fit['r2_density']}")
        print(f"                 -> {fit['verdict']}")
    print("\n=== residual check (is the M-difficulty confound doing the work?) ===")
    for metric in ["recall", "actionability"]:
        res = residual_check(rows, metric)
        if res:
            print(f"  {metric:<14} corr(resid, M)={res['resid_corr_with_M']}  "
                  f"corr(resid, log size)={res['resid_corr_with_log_size']}")
            print(f"                 -> {res['verdict']}")

    print("\n=== regime effect at equal density (H1') ===")
    for metric in ["recall", "actionability"]:
        cmp = regime_comparison(rows, metric)
        print(f"  {metric:<14} {cmp}")

    print("\n=== does deduplication buy anything at equal budget? (B vs C) ===")
    for metric in ["recall", "actionability"]:
        print(f"  {metric:<14} {dedup_comparison(rows, metric)}")
    errors = [r for r in rows if r.get("error")]
    if errors:
        print(f"\n{len(errors)} of {len(rows)} runs errored:")
        for err in {r["error"].split(":")[0] for r in errors}:
            print(f"  - {err}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="1 rep, 3 budgets — validates the pipeline, not a result")
    parser.add_argument("--load", help="skip the sweep and analyse an existing results JSON")
    parser.add_argument("--parallel", type=int, default=1,
                        help="concurrent requests. Safe to raise for a self-hosted "
                        "server (vLLM batches concurrent requests well) — leave at 1 "
                        "for rate-limited hosted APIs (Anthropic/Gemini).")
    parser.add_argument("--resume", help="results JSON to pick up from — already-done "
                        "rows are skipped and new rows append to the same file, so a "
                        "sweep interrupted mid-run (VM reclaimed, etc.) doesn't restart "
                        "from job 1")
    args = parser.parse_args()

    if args.load:
        with open(args.load) as fh:
            rows = json.load(fh)["rows"]
    else:
        if not config.api_key_present():
            print(f"API key for provider={config.PROVIDER!r} is not set. Copy "
                  ".env.example to .env and add your key, or pass --load to analyse "
                  "an existing results file.")
            return 1
        _path, rows = sweep(quick=args.quick, parallel=args.parallel, resume_path=args.resume)
        if not rows:
            print("no rows produced")
            return 1

    report(rows)
    for path in plot(rows):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Deterministic scoring — recall, actionability, and the density bookkeeping.

Target values are globally unique tokens by construction, so scoring is exact-match.
No LLM judge: this experiment turns on small accuracy differences between conditions,
and a judge would inject variance straight into the dependent variable.
"""

import re


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _contains_value(haystack: str, value: str) -> bool:
    """Whether `value` appears as a standalone token run in `haystack`."""
    return re.search(rf"(?<![\w-]){re.escape(_norm(value))}(?![\w-])", _norm(haystack)) is not None


def score_recall(answer_text: str, item) -> dict:
    """Did the agent *state* the right values?

    `recall` counts target values present. `contamination` counts twin values present
    — a twin is the same attribute on a different project, so producing one is the
    characteristic failure, not a near-miss to be generously matched. `recall_strict`
    zeroes out a contaminated answer, because an answer that names a wrong project's
    value is not partially right in any way a caller could use.
    """
    found = [v for v in item.target_values() if _contains_value(answer_text, v)]
    contamination = [v for v in item.twin_values() if _contains_value(answer_text, v)]
    recall = len(found) / item.m if item.m else 0.0
    return {
        "recall": recall,
        "recall_strict": 0.0 if contamination else recall,
        "recall_found": len(found),
        "contamination": len(contamination),
    }


def score_actionability(tool_calls, item) -> dict:
    """Did the agent plug the right values into a structured argument?

    A target counts only when some `submit_record` call pairs that project's entity
    with that project's value. Entity/value crossovers therefore score zero rather
    than partial credit.
    """
    submitted = [
        (c.get("input", {}).get("entity", ""), c.get("input", {}).get("value", ""))
        for c in (tool_calls or [])
        if c.get("name") == "submit_record"
    ]
    matched = 0
    wrong_pairings = 0
    for target in item.targets:
        hit = any(
            _norm(target.entity) in _norm(entity) and _contains_value(value, target.value)
            for entity, value in submitted
        )
        if hit:
            matched += 1
    twin_values = set(item.twin_values())
    for _entity, value in submitted:
        if any(_contains_value(value, tv) for tv in twin_values):
            wrong_pairings += 1
    return {
        "actionability": matched / item.m if item.m else 0.0,
        "actionability_matched": matched,
        "calls_made": len(submitted),
        "actionability_wrong": wrong_pairings,
    }


def score(result, item) -> dict:
    out = {}
    out.update(score_recall(result.text, item))
    out.update(score_actionability(result.tool_calls, item))
    return out


def summarize(rows, key: str) -> dict:
    """Mean and a 95% normal-approximation CI half-width.

    Reported because a single run per point cannot distinguish "the curves collapsed"
    from "the curves are noisy" — which would leave H1 unfalsifiable.
    """
    values = [r[key] for r in rows if key in r and r[key] is not None]
    n = len(values)
    if n == 0:
        return {"mean": None, "ci": None, "n": 0}
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "ci": None, "n": n}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return {"mean": mean, "ci": 1.96 * (var / n) ** 0.5, "n": n}

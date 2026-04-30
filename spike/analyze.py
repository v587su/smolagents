"""Read steps.jsonl produced by run.py, compute distribution stats, save two
histograms, and write report.md.

Usage: python analyze.py
Inputs: ./steps.jsonl
Outputs: ./hist_lines.png, ./hist_tokens.png, ./report.md
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from typing import Any


HERE = os.path.dirname(os.path.abspath(__file__))
STEPS_PATH = os.path.join(HERE, "steps.jsonl")
LINES_PNG = os.path.join(HERE, "hist_lines.png")
TOKENS_PNG = os.path.join(HERE, "hist_tokens.png")
REPORT_PATH = os.path.join(HERE, "report.md")


def load(path: str) -> tuple[dict[str, Any], list[dict], list[dict]]:
    if not os.path.exists(path):
        sys.exit(
            f"steps.jsonl not found at {path}. Run `python run.py` first."
        )
    meta: dict[str, Any] = {}
    summaries: list[dict] = []
    steps: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            kind = rec.get("_record")
            if kind == "meta":
                meta = rec
            elif kind == "task_summary":
                summaries.append(rec)
            else:
                steps.append(rec)
    if not steps:
        sys.exit(
            "No steps captured in steps.jsonl. Re-run `python run.py` after "
            "verifying credentials and network access."
        )
    return meta, summaries, steps


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def stats(values: list[int]) -> dict[str, float]:
    return {
        "min": min(values),
        "p25": percentile(values, 0.25),
        "median": statistics.median(values),
        "p75": percentile(values, 0.75),
        "p90": percentile(values, 0.90),
        "max": max(values),
        "mean": statistics.mean(values),
    }


def fmt(v: float) -> str:
    if isinstance(v, int) or v == int(v):
        return str(int(v))
    return f"{v:.1f}"


def make_histogram(values: list[int], title: str, xlabel: str, out_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    n_bins = max(8, min(20, len(values)))
    ax.hist(values, bins=n_bins)
    median = statistics.median(values)
    ax.axvline(median, linestyle="--", linewidth=1.5, label=f"median = {fmt(median)}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def find_examples(steps: list[dict]) -> dict[str, dict]:
    """Pick shortest, median-sized (by n_lines), longest steps."""
    by_lines = sorted(steps, key=lambda s: s["n_lines"])
    return {
        "shortest": by_lines[0],
        "median": by_lines[len(by_lines) // 2],
        "longest": by_lines[-1],
    }


def verdict(line_stats: dict[str, float], token_stats: dict[str, float]) -> str:
    median_lines = line_stats["median"]
    median_tokens = token_stats["median"]
    # Thresholds from the spec.
    if median_lines < 5 or median_tokens < 50:
        label = "**No.**"
        reason = (
            f"With a median step of only {fmt(median_lines)} non-blank, "
            f"non-comment lines and {fmt(median_tokens)} tokens, the typical "
            "code block is too small for AST-level chunking to overlap "
            "meaningfully with token streaming."
        )
    elif median_lines > 15 or median_tokens > 150:
        label = "**Yes.**"
        reason = (
            f"With a median step of {fmt(median_lines)} non-blank, "
            f"non-comment lines and {fmt(median_tokens)} tokens, there is "
            "ample code per step for an Eager pipeline to begin executing "
            "early sub-trees while later tokens are still arriving."
        )
    else:
        label = "**Marginal.**"
        reason = (
            f"The median step has {fmt(median_lines)} lines and "
            f"{fmt(median_tokens)} tokens, which sits between the cutoffs in "
            "the spec. Eager-style chunking may help on the upper-quartile "
            "long steps but is unlikely to dominate end-to-end latency."
        )
    p90_signal = (
        f"The p90 step is {fmt(line_stats['p90'])} lines / "
        f"{fmt(token_stats['p90'])} tokens, so the gains would concentrate "
        "in the long tail of multi-line steps rather than the typical case."
    )
    return f"{label} {reason} {p90_signal}"


def render_table(line_stats, char_stats, token_stats) -> str:
    cols = ["min", "p25", "median", "p75", "p90", "max", "mean"]
    header = "| metric | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    rows = []
    for name, s in [
        ("lines", line_stats),
        ("chars", char_stats),
        ("tokens", token_stats),
    ]:
        rows.append("| " + name + " | " + " | ".join(fmt(s[c]) for c in cols) + " |")
    return "\n".join([header, sep] + rows)


def render_examples(examples: dict[str, dict]) -> str:
    out = []
    labels = {
        "shortest": "Shortest step",
        "median": "Median-sized step",
        "longest": "Longest step",
    }
    for key in ("shortest", "median", "longest"):
        s = examples[key]
        out.append(
            f"### {labels[key]} (task {s['task_id']}, step {s['step_index']}) "
            f"— {s['n_lines']} lines, {s['n_tokens']} tokens"
        )
        out.append("")
        out.append("```python")
        out.append(s["code"].rstrip())
        out.append("```")
        out.append("")
    return "\n".join(out)


def render_report(
    meta: dict, summaries: list[dict], steps: list[dict]
) -> str:
    line_stats = stats([s["n_lines"] for s in steps])
    char_stats = stats([s["n_chars"] for s in steps])
    token_stats = stats([s["n_tokens"] for s in steps])

    n_total = len(steps)
    per_task: dict[int, int] = {}
    for s in steps:
        per_task[s["task_id"]] = per_task.get(s["task_id"], 0) + 1
    per_task_str = ", ".join(
        f"task {tid}: {per_task.get(tid, 0)}"
        for tid in sorted({t["task_id"] for t in summaries} | set(per_task))
    )

    short_frac = sum(1 for s in steps if s["n_lines"] < 3) / n_total
    long_frac = sum(1 for s in steps if s["n_lines"] >= 10) / n_total

    examples = find_examples(steps)

    failed = [s for s in summaries if s["status"] != "ok"]
    failure_note = ""
    if failed:
        failure_note = "\n".join(
            f"- task {f['task_id']}: {f['status']}" for f in failed
        )
        failure_note = (
            "\n## Run notes\n\nThe following tasks did not complete cleanly "
            "(their captured steps are still included if any):\n\n"
            + failure_note
            + "\n"
        )

    return f"""# smolagents per-step code-block size — measurement report

## Setup
- smolagents version: {meta.get('smolagents_version', 'unknown')}
- Model: {meta.get('model_id', 'unknown')}
- Token counter: {meta.get('token_counter', 'unknown')}
- Tasks: {len(meta.get('tasks', []))} (listed in run.py)
- Total steps captured: {n_total} ({per_task_str})
- Date run: {meta.get('date', 'unknown')}

## Summary statistics

{render_table(line_stats, char_stats, token_stats)}

- Fraction of steps with n_lines < 3: {short_frac:.0%}
- Fraction of steps with n_lines >= 10: {long_frac:.0%}

## Distributions

![lines histogram](hist_lines.png)

![tokens histogram](hist_tokens.png)

## Examples

{render_examples(examples)}

## Verdict

{verdict(line_stats, token_stats)}
{failure_note}"""


def main() -> int:
    meta, summaries, steps = load(STEPS_PATH)

    make_histogram(
        [s["n_lines"] for s in steps],
        title="Per-step code block size (lines)",
        xlabel="non-blank, non-comment lines per step",
        out_path=LINES_PNG,
    )
    make_histogram(
        [s["n_tokens"] for s in steps],
        title="Per-step code block size (tokens)",
        xlabel="tokens per step (cl100k_base)",
        out_path=TOKENS_PNG,
    )

    report = render_report(meta, summaries, steps)
    with open(REPORT_PATH, "w") as f:
        f.write(report)

    print(f"Wrote {LINES_PNG}")
    print(f"Wrote {TOKENS_PNG}")
    print(f"Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

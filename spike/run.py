"""Run a small fixed set of CodeAgent tasks and capture each step's code block.

Output: steps.jsonl, one JSON record per captured ActionStep with non-empty
code_action.

Model selection:
  - If ANTHROPIC_API_KEY is set: LiteLLMModel("anthropic/claude-sonnet-4-5")
  - Else if HF_TOKEN / HUGGINGFACEHUB_API_TOKEN is set:
        InferenceClientModel("Qwen/Qwen2.5-Coder-32B-Instruct")
  - Else: error out with an informative message.

Override either with the SMOLAGENTS_MODEL_ID env var (interpreted in the
context of whichever provider was selected).

The model id and the smolagents version captured here are written into
steps.jsonl as the first record (a "meta" record) so analyze.py can echo them
back into the report verbatim.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass

import smolagents
from smolagents import CodeAgent, WebSearchTool
from smolagents.memory import ActionStep


TASKS: list[tuple[int, str]] = [
    (
        1,
        "How many seconds would it take for a leopard at full speed to run "
        "through Pont des Arts?",
    ),
    (
        2,
        "Compute the 50th Fibonacci number, then find all its prime factors.",
    ),
    (
        3,
        "Download the CSV at "
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv, "
        "compute the mean of the 'sepal_length' column, and plot a histogram "
        "of that column saving it to /tmp/iris_hist.png.",
    ),
    (
        4,
        "Write and test a function that returns the n-th prime "
        "(1-indexed, so n=1 -> 2). Verify it for n=10, 100, and 1000.",
    ),
    (
        5,
        "Given the string 'abracadabra', count occurrences of each letter, "
        "then return the letters sorted by count descending (ties broken "
        "alphabetically).",
    ),
    (
        6,
        "Implement merge sort from scratch, then sort the list "
        "[5, 2, 8, 1, 9, 3] with it and verify the result against Python's "
        "built-in sorted().",
    ),
]

MAX_STEPS_PER_TASK = 8


def make_model():
    override_id = os.environ.get("SMOLAGENTS_MODEL_ID")
    if os.environ.get("ANTHROPIC_API_KEY"):
        from smolagents import LiteLLMModel

        model_id = override_id or "anthropic/claude-sonnet-4-5"
        return LiteLLMModel(model_id=model_id), model_id

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGINGFACEHUB_API_TOKEN"
    )
    if hf_token:
        from smolagents import InferenceClientModel

        model_id = override_id or "Qwen/Qwen2.5-Coder-32B-Instruct"
        return InferenceClientModel(model_id=model_id, token=hf_token), model_id

    sys.exit(
        "No LLM credentials found. Set ANTHROPIC_API_KEY (preferred) or "
        "HF_TOKEN / HUGGINGFACEHUB_API_TOKEN before running. See README.md."
    )


def count_non_blank_non_comment_lines(code: str) -> int:
    n = 0
    for raw in code.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        n += 1
    return n


def make_token_counter():
    """Return (count_fn, label). Falls back to whitespace-tokens if tiktoken
    is unavailable."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return (lambda s: len(enc.encode(s))), "tiktoken:cl100k_base"
    except Exception as e:  # pragma: no cover - environmental fallback
        print(
            f"[warn] tiktoken unavailable ({e!r}); falling back to whitespace "
            "token count.",
            file=sys.stderr,
        )
        return (lambda s: len(s.split())), "whitespace"


@dataclass
class CapturedStep:
    task_id: int
    step_index: int
    code: str
    n_lines: int
    n_chars: int
    n_tokens: int


def capture_steps(agent: CodeAgent, task_id: int, count_tokens) -> list[CapturedStep]:
    out: list[CapturedStep] = []
    idx = 0
    for step in agent.memory.steps:
        if not isinstance(step, ActionStep):
            continue
        code = step.code_action
        if not code:
            continue
        out.append(
            CapturedStep(
                task_id=task_id,
                step_index=idx,
                code=code,
                n_lines=count_non_blank_non_comment_lines(code),
                n_chars=len(code),
                n_tokens=count_tokens(code),
            )
        )
        idx += 1
    return out


def main() -> int:
    model, model_id = make_model()
    count_tokens, token_label = make_token_counter()

    out_path = os.path.join(os.path.dirname(__file__), "steps.jsonl")
    fail_log: list[dict] = []

    with open(out_path, "w") as out_f:
        meta = {
            "_record": "meta",
            "smolagents_version": smolagents.__version__,
            "model_id": model_id,
            "token_counter": token_label,
            "max_steps_per_task": MAX_STEPS_PER_TASK,
            "date": time.strftime("%Y-%m-%d"),
            "tasks": [{"task_id": tid, "prompt": p} for tid, p in TASKS],
        }
        out_f.write(json.dumps(meta) + "\n")

        for task_id, prompt in TASKS:
            print(f"\n=== Task {task_id}: {prompt[:80]}...", file=sys.stderr)
            agent = CodeAgent(
                tools=[WebSearchTool()],
                model=model,
                max_steps=MAX_STEPS_PER_TASK,
            )
            try:
                agent.run(prompt)
                hit_cap = (
                    sum(
                        1
                        for s in agent.memory.steps
                        if isinstance(s, ActionStep)
                    )
                    >= MAX_STEPS_PER_TASK
                )
                run_status = "ok" if not hit_cap else "hit_max_steps"
            except Exception as e:
                print(f"[task {task_id}] failed: {e!r}", file=sys.stderr)
                run_status = f"error: {type(e).__name__}: {e}"
                fail_log.append({"task_id": task_id, "error": run_status})

            captured = capture_steps(agent, task_id, count_tokens)
            print(
                f"[task {task_id}] status={run_status} captured={len(captured)}",
                file=sys.stderr,
            )
            for c in captured:
                out_f.write(
                    json.dumps(
                        {
                            "task_id": c.task_id,
                            "step_index": c.step_index,
                            "code": c.code,
                            "n_lines": c.n_lines,
                            "n_chars": c.n_chars,
                            "n_tokens": c.n_tokens,
                        }
                    )
                    + "\n"
                )

            out_f.write(
                json.dumps(
                    {
                        "_record": "task_summary",
                        "task_id": task_id,
                        "status": run_status,
                        "captured_steps": len(captured),
                    }
                )
                + "\n"
            )
            out_f.flush()

    print(f"\nWrote {out_path}", file=sys.stderr)
    if fail_log:
        print(f"Failures: {fail_log}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

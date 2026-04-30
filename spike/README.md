# smolagents per-step code-block size — measurement spike

A measurement-only spike that runs `CodeAgent` on six fixed tasks and reports
the distribution of generated code-block sizes per step. The output (a single
`report.md` with two histograms and a few code samples) is intended to inform
whether an "Eager execution" feature — overlapping execution with token
generation — is worth pursuing in smolagents.

This directory does **not** modify smolagents; it installs and uses it as a
library.

## Reproduce

```bash
pip install -r requirements.txt

# Pick a backend by setting one of these env vars:
export ANTHROPIC_API_KEY=...                 # uses anthropic/claude-sonnet-4-5
# or
export HF_TOKEN=...                          # uses Qwen/Qwen2.5-Coder-32B-Instruct

python run.py        # writes steps.jsonl (one JSON record per captured step)
python analyze.py    # writes hist_lines.png, hist_tokens.png, report.md
```

`run.py` runs each of the six tasks in sequence with `max_steps=8`, so total
LLM cost is bounded to roughly 30–50 steps. If a task errors, the failure is
recorded in `steps.jsonl` as a `task_summary` record and the run continues.

To override the model id without changing the script:

```bash
SMOLAGENTS_MODEL_ID=anthropic/claude-opus-4-5 python run.py
```

## What gets captured

For every `ActionStep` in `agent.memory.steps` whose `code_action` is
non-empty, one JSONL record is written with:

- `task_id`, `step_index` — identifiers
- `code` — the parsed Python string (post-parse, pre-execution)
- `n_lines` — non-blank, non-comment line count
- `n_chars` — total character count
- `n_tokens` — token count via `tiktoken`'s `cl100k_base` encoding (proxy;
  not the serving model's tokenizer). If `tiktoken` is unavailable, falls
  back to whitespace-token count and labels the report accordingly.

The first line of `steps.jsonl` is a `_record: "meta"` envelope holding the
smolagents version, model id, token-counter label, and date — `analyze.py`
echoes these into the report verbatim.

## Files

- `run.py` — drives `CodeAgent` over the six tasks, writes `steps.jsonl`
- `analyze.py` — reads `steps.jsonl`, writes `hist_lines.png`,
  `hist_tokens.png`, `report.md`
- `requirements.txt` — pinned floor versions
- `report.md`, `hist_*.png`, `steps.jsonl` — generated; not committed until
  produced from a real run

## Out of scope

This spike does **not** implement Eager execution. It only measures the
input distribution Eager would operate on. See `report.md` (after a run) for
the verdict.

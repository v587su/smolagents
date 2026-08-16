# Single-File Repository Agent Experiment

**Research question:** if an entire software repository is *flattened into one
single file*, does a coding agent (mini-SWE-agent) behave differently — and
perhaps better — than when working on the normal multi-file source tree?

## Design

- **Instances:** 10 SWE-bench *Verified* instances, one per repository
  (django, sympy, sphinx, matplotlib, scikit-learn, astropy, xarray, pytest,
  pylint, requests). Selection prefers single-file gold patches and
  moderate-length problem statements (see `data/selected_instances.json`;
  the dataset copy was obtained from the public mirror
  `OpenAgentsInc/swe-bench-verified` on GitHub since huggingface.co is not
  reachable from this environment).
- **Conditions (within-instance pairing):**
  - `baseline` — repo checked out at `base_commit`, normal multi-file tree.
  - `flat` — same checkout flattened into a single `REPO.flat` file
    (lossless, see `flatten.py`), committed so `git diff` shows only agent
    edits. Binary files stay on disk; all text files live inside `REPO.flat`
    between `########## FILE: <path> ##########` markers, so any file path,
    symbol or code snippet mentioned in the issue can still be located with
    grep (verified per instance by `run_experiment.py verify`).
- **Agent:** mini-swe-agent (`DefaultAgent`, text-based actions, 40-step
  limit), prompts adapted from its swebench config. The two conditions share
  every instruction except the "Repository Layout" section.
- **Model:** DeepSeek V4 Flash via OpenRouter (official DeepSeek provider
  pinned, fallbacks disabled, temperature 0). A claude-CLI backend
  (`claude_cli_model.py`) is available as fallback via
  `SFR_MODEL_BACKEND=claude-cli`.
- **Environment note:** the SWE-bench per-instance docker images are not
  reachable from this sandbox, so agents run on plain checkouts without the
  project's dependencies; both conditions are told the test suite cannot be
  run. Comparison is therefore about *navigation/localization/editing
  behavior* and patch-vs-gold overlap, not official resolved rates.
- **Patch extraction:** baseline = `git diff`; flat = unflatten the agent's
  `REPO.flat` into a worktree at `base_commit`, then `git diff` there — i.e.
  flat-condition patches are mapped back into ordinary multi-file patches.

## Files

| file | purpose |
| --- | --- |
| `flatten.py` | lossless flatten/unflatten (roundtrip-tested) |
| `templates.py` | prompts for both conditions (only repo-layout section differs) |
| `openrouter_model.py` | OpenRouter chat-completions backend for mini-swe-agent |
| `claude_cli_model.py` | fallback backend using `claude -p` as inference engine |
| `run_experiment.py` | task-dir preparation, agent runs, patch extraction |
| `analyze.py` | trajectory metrics + baseline-vs-flat aggregation |
| `select_instances.py` | how the 10 instances were chosen |
| `data/selected_instances.json` | the 10 SWE-bench Verified records |
| `results/` | trajectories, extracted patches, per-run metadata, analysis |

## Reproduce

```bash
pip install mini-swe-agent
export OPENROUTER_API_KEY=...   # not committed
cd experiments/single_file_repo
python run_experiment.py prepare          # clones + flattening + checks
python run_experiment.py run --all --jobs 3
python analyze.py
```

## Metrics (per run; aggregated per condition in `results/analysis_summary.json`)

- steps, wall time, model cost, format errors
- command-category profile: search / read / list / edit / python / git / test / submit
- localization: first step whose command targets the gold-patch file; first
  step whose observation shows gold-patch context lines
- editing: first edit step, edit count, failed edits, command timeouts,
  truncated (>10k char) observations
- patch quality proxies: non-empty patch, touched-file precision/recall vs
  gold patch, changed-line overlap with gold patch
- flat-only: marker-grep usage, attempts to create real files outside `REPO.flat`

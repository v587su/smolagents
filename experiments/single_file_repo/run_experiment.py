"""Runner for the single-file-repo experiment.

For each selected SWE-bench instance, prepares two task directories:
  baseline: repo checked out at base_commit (normal multi-file tree)
  flat:     same checkout, flattened into a single REPO.flat file (committed)
then runs mini-swe-agent (claude CLI backend) on each and saves trajectories
and extracted patches.

Usage:
  python run_experiment.py prepare                 # prepare all task dirs
  python run_experiment.py run --instances iid1,iid2 --conditions baseline,flat
  python run_experiment.py run --all [--jobs 3]
"""

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import flatten as flatten_mod  # noqa: E402
import templates  # noqa: E402

WORKSPACE = Path("/home/user/sfr_workspace")
CLONES = WORKSPACE / "clones"
TASKS = WORKSPACE / "tasks"
RESULTS = HERE / "results"
INSTANCES_FILE = HERE / "data" / "selected_instances.json"

import os

MODEL_BACKEND = os.environ.get("SFR_MODEL_BACKEND", "openrouter")  # "openrouter" | "claude-cli"
MODEL_NAME = os.environ.get(
    "SFR_MODEL_NAME",
    "deepseek/deepseek-v4-flash" if MODEL_BACKEND == "openrouter" else "claude-haiku-4-5-20251001",
)
STEP_LIMIT = 40
COST_LIMIT = 3.0
CMD_TIMEOUT = 60
GIT_ENV = {"GIT_AUTHOR_NAME": "exp", "GIT_AUTHOR_EMAIL": "exp@local",
           "GIT_COMMITTER_NAME": "exp", "GIT_COMMITTER_EMAIL": "exp@local"}


def sh(cmd, cwd=None, check=True, **kw):
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True, **kw)


def load_instances():
    return json.loads(INSTANCES_FILE.read_text())


# --------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------

def prepare_clone(inst) -> Path:
    """Checkout repo at base_commit into CLONES/<instance_id> (cached)."""
    iid, repo, sha = inst["instance_id"], inst["repo"], inst["base_commit"]
    dest = CLONES / iid
    if (dest / ".git").exists() and sh(["git", "rev-parse", "HEAD"], cwd=dest).stdout.strip() == sha:
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    url = f"https://github.com/{repo}.git"
    sh(["git", "init", "-q"], cwd=dest)
    sh(["git", "remote", "add", "origin", url], cwd=dest)
    try:
        sh(["git", "fetch", "-q", "--depth", "1", "origin", sha], cwd=dest, timeout=600)
    except subprocess.CalledProcessError:
        # fallback: full fetch
        sh(["git", "fetch", "-q", "origin"], cwd=dest, timeout=1800)
    sh(["git", "checkout", "-q", sha], cwd=dest)
    # keep the agent offline: no remotes
    sh(["git", "remote", "remove", "origin"], cwd=dest)
    return dest


def prepare_task_dir(inst, condition: str, force=False) -> Path:
    iid = inst["instance_id"]
    task_dir = TASKS / iid / condition / "repo"
    if task_dir.exists():
        if not force:
            return task_dir
        shutil.rmtree(task_dir.parent, ignore_errors=True)
    clone = prepare_clone(inst)
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(clone, task_dir, symlinks=True)
    if condition == "flat":
        info = flatten_mod.flatten(task_dir, task_dir / "REPO.flat", remove_originals=True)
        if info["marker"] != "#" * 10:
            print(f"WARNING: {iid} uses escalated marker {info['marker']}")
        sh(["git", "add", "-A", "-f"], cwd=task_dir)
        sh(["git", "-c", "user.name=exp", "-c", "user.email=exp@local",
            "commit", "-q", "-m", "flatten repository into REPO.flat"], cwd=task_dir)
        (task_dir.parent / "flatten_info.json").write_text(json.dumps(info, indent=1))
    return task_dir


def verify_localizability(inst, task_dir: Path) -> dict:
    """Check that gold-patch file paths are locatable in the flat file."""
    import re
    flat = task_dir / "REPO.flat"
    text = flat.read_text(encoding="utf-8")
    gold_files = re.findall(r"^diff --git a/(\S+)", inst["patch"], re.M)
    missing = [f for f in gold_files if f"FILE: {f} " not in text]
    return {"gold_files": gold_files, "missing_markers": missing}


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

def extract_patch(inst, condition: str, task_dir: Path) -> dict:
    """Extract the agent's patch vs base_commit, in original multi-file terms."""
    out = {"raw_diff": "", "materialized_patch": "", "error": ""}
    try:
        out["raw_diff"] = sh(["git", "diff"], cwd=task_dir).stdout
    except Exception as e:
        out["error"] = f"raw diff failed: {e}"
        return out
    if condition == "baseline":
        out["materialized_patch"] = out["raw_diff"]
        return out
    # flat: unflatten into a worktree at base_commit and diff there
    wt = task_dir.parent / "eval_worktree"
    try:
        shutil.rmtree(wt, ignore_errors=True)
        sh(["git", "worktree", "prune"], cwd=task_dir)
        sh(["git", "worktree", "add", "-f", str(wt), inst["base_commit"]], cwd=task_dir)
        flatten_mod.unflatten(task_dir / "REPO.flat", wt)
        out["materialized_patch"] = sh(["git", "diff"], cwd=wt).stdout
    except Exception as e:
        out["error"] = f"materialize failed: {e}"
    finally:
        shutil.rmtree(wt, ignore_errors=True)
        try:
            sh(["git", "worktree", "prune"], cwd=task_dir)
        except Exception:
            pass
    return out


def run_one(inst, condition: str, force=False) -> dict:
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment

    iid = inst["instance_id"]
    traj_path = RESULTS / "trajectories" / f"{iid}.{condition}.traj.json"
    meta_path = RESULTS / "meta" / f"{iid}.{condition}.json"
    if meta_path.exists() and not force:
        print(f"[skip] {iid}/{condition} already done")
        return json.loads(meta_path.read_text())

    task_dir = prepare_task_dir(inst, condition, force=force)
    # reset any leftover state from previous runs
    sh(["git", "checkout", "-q", "--", "."], cwd=task_dir)
    sh(["git", "clean", "-qfd"], cwd=task_dir)

    if MODEL_BACKEND == "openrouter":
        from openrouter_model import OpenRouterModel

        model = OpenRouterModel(
            model_name=MODEL_NAME,
            observation_template=templates.OBSERVATION_TEMPLATE,
            format_error_template=templates.FORMAT_ERROR_TEMPLATE,
        )
    else:
        from claude_cli_model import ClaudeCliModel

        model = ClaudeCliModel(
            model_name=MODEL_NAME,
            observation_template=templates.OBSERVATION_TEMPLATE,
            format_error_template=templates.FORMAT_ERROR_TEMPLATE,
        )
    env = LocalEnvironment(
        cwd=str(task_dir),
        timeout=CMD_TIMEOUT,
        env={"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R",
             "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1",
             "GIT_PAGER": "cat"},
    )
    instance_template = (
        templates.FLAT_INSTANCE_TEMPLATE if condition == "flat" else templates.BASELINE_INSTANCE_TEMPLATE
    )
    agent = DefaultAgent(
        model, env,
        system_template=templates.SYSTEM_TEMPLATE,
        instance_template=instance_template,
        step_limit=STEP_LIMIT,
        cost_limit=COST_LIMIT,
        output_path=traj_path,
    )
    print(f"[run ] {iid}/{condition} starting")
    t0 = time.time()
    exit_info = {}
    try:
        exit_info = agent.run(task=inst["problem_statement"])
    except Exception as e:
        exit_info = {"exit_status": f"RunnerException:{type(e).__name__}", "submission": "", "error": str(e)}
        agent.save(traj_path)
    duration = time.time() - t0

    patch_info = extract_patch(inst, condition, task_dir)
    (RESULTS / "patches").mkdir(parents=True, exist_ok=True)
    (RESULTS / "patches" / f"{iid}.{condition}.patch").write_text(patch_info["materialized_patch"])

    meta = {
        "instance_id": iid,
        "condition": condition,
        "model": MODEL_NAME,
        "exit_status": exit_info.get("exit_status", ""),
        "n_steps": agent.n_calls,
        "cost_usd": agent.cost,
        "duration_seconds": duration,
        "patch_extraction_error": patch_info["error"],
        "materialized_patch_nonempty": bool(patch_info["materialized_patch"].strip()),
        "submission_nonempty": bool(exit_info.get("submission", "").strip()),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"[done] {iid}/{condition}: {meta['exit_status']} steps={meta['n_steps']} "
          f"cost=${meta['cost_usd']:.3f} dur={duration:.0f}s patch={'Y' if meta['materialized_patch_nonempty'] else 'N'}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "verify"])
    ap.add_argument("--instances", default="")
    ap.add_argument("--conditions", default="baseline,flat")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    instances = load_instances()
    if args.instances:
        want = set(args.instances.split(","))
        instances = [i for i in instances if i["instance_id"] in want]
    conditions = args.conditions.split(",")

    (RESULTS / "trajectories").mkdir(parents=True, exist_ok=True)
    (RESULTS / "meta").mkdir(parents=True, exist_ok=True)

    if args.cmd == "prepare":
        for inst in instances:
            for cond in conditions:
                d = prepare_task_dir(inst, cond, force=args.force)
                print(f"prepared {inst['instance_id']}/{cond} -> {d}")
                if cond == "flat":
                    loc = verify_localizability(inst, d)
                    status = "OK" if not loc["missing_markers"] else f"MISSING {loc['missing_markers']}"
                    print(f"  localizability: {status}")
        return

    if args.cmd == "verify":
        for inst in instances:
            d = prepare_task_dir(inst, "flat")
            loc = verify_localizability(inst, d)
            print(inst["instance_id"], "OK" if not loc["missing_markers"] else loc["missing_markers"])
        return

    jobs = []
    for inst in instances:
        for cond in conditions:
            jobs.append((inst, cond))
    if args.jobs <= 1:
        for inst, cond in jobs:
            run_one(inst, cond, force=args.force)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(run_one, inst, cond, args.force): (inst["instance_id"], cond)
                    for inst, cond in jobs}
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                try:
                    fut.result()
                except Exception as e:
                    print(f"[FAIL] {key}: {e}")


if __name__ == "__main__":
    main()

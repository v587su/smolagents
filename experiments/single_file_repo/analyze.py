"""Analyze trajectories of the single-file-repo experiment.

Produces per-run metrics and a baseline-vs-flat comparison:
- step counts, wall time, cost, exit status, format errors
- command-category profile (search / read / list / edit / python / git / submit)
- localization: first step that touches / views the gold-patch file
- editing: first edit step, edit attempts, failed edits, timeouts, truncations
- patch quality proxies: touched-file precision/recall vs gold patch,
  changed-line overlap within gold files
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
INSTANCES = {i["instance_id"]: i for i in json.loads((HERE / "data" / "selected_instances.json").read_text())}

EDIT_PY_RE = re.compile(r"open\s*\([^)]*['\"]w['\"]|write_text|writelines|\.write\(|fileinput|in_place|shutil\.move|os\.replace")


def split_parts(command: str):
    # split on && / || / ; / | respecting nothing fancy — heuristic
    return [p.strip() for p in re.split(r"&&|\|\||;|\|", command) if p.strip()]


def classify_part(part: str) -> str:
    part = re.sub(r"^cd\s+\S+\s*", "", part)
    tok = part.split()
    if not tok:
        return "other"
    head = tok[0]
    joined = " ".join(tok)
    if head in ("grep", "rg", "egrep", "fgrep", "ag"):
        return "search"
    if head in ("ls", "find", "tree", "wc", "du", "file", "stat", "pwd"):
        return "list"
    if head in ("cat", "head", "tail", "less", "more", "nl"):
        # cat > file is an edit
        if re.search(r">\s*\S", joined) and not re.search(r"\|\s*", joined):
            return "edit"
        return "read"
    if head == "sed":
        return "edit" if re.search(r"-i\b", joined) else "read"
    if head == "awk":
        return "edit" if re.search(r"-i\s+inplace|>\s*\S", joined) else "read"
    if head in ("patch", "ed", "ex"):
        return "edit"
    if head == "perl":
        return "edit" if "-i" in tok else "python"
    if head in ("python", "python3"):
        return "edit" if EDIT_PY_RE.search(part) else "python"
    if head == "git":
        return "git"
    if head in ("pytest", "tox") or "pytest" in joined.split(">")[0]:
        return "test"
    if head == "echo":
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in joined:
            return "submit"
        return "edit" if re.search(r">\s*\S", joined) else "other"
    if re.search(r">\s*\S+\.(py|txt|flat|diff|patch)\b", joined):
        return "edit"
    return "other"


def classify_command(command: str) -> list[str]:
    return sorted({classify_part(p) for p in split_parts(command)})


def gold_info(inst):
    files = re.findall(r"^diff --git a/(\S+)", inst["patch"], re.M)
    # changed line contents (added/removed) for overlap heuristics
    changed = [l[1:].strip() for l in inst["patch"].splitlines()
               if (l.startswith("+") or l.startswith("-"))
               and not l.startswith(("+++", "---")) and len(l[1:].strip()) > 5]
    return files, changed


def parse_patch_files(patch_text: str):
    return re.findall(r"^diff --git a/(\S+)", patch_text, re.M)


def patch_changed_lines(patch_text: str, only_file: str | None = None):
    """Return set of stripped changed-line contents (optionally within one file)."""
    lines, cur = set(), None
    for l in patch_text.splitlines():
        m = re.match(r"^diff --git a/(\S+)", l)
        if m:
            cur = m.group(1)
            continue
        if l.startswith(("+++", "---")):
            continue
        if l.startswith(("+", "-")):
            if only_file is None or cur == only_file:
                s = l[1:].strip()
                if len(s) > 5:
                    lines.add(s)
    return lines


def analyze_run(iid: str, condition: str) -> dict | None:
    traj_path = RESULTS / "trajectories" / f"{iid}.{condition}.traj.json"
    if not traj_path.exists():
        return None
    traj = json.loads(traj_path.read_text())
    inst = INSTANCES[iid]
    gold_files, gold_changed = gold_info(inst)
    gold_basenames = [Path(f).name for f in gold_files]

    msgs = traj["messages"]
    steps = []  # (idx, command, categories, observation, returncode, timeout)
    n_format_errors = 0
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            actions = m.get("extra", {}).get("actions", [])
            if not actions:
                continue
            cmd = actions[0]["command"]
            obs, rc, timed_out, truncated = "", None, False, False
            if i + 1 < len(msgs) and msgs[i + 1].get("role") == "user":
                o = msgs[i + 1]
                obs = o.get("extra", {}).get("raw_output", "") or ""
                rc = o.get("extra", {}).get("returncode")
                exc = o.get("extra", {}).get("exception_info") or ""
                timed_out = "Timeout" in str(exc)
                truncated = "characters elided" in str(o.get("content", ""))
            steps.append(dict(command=cmd, cats=classify_command(cmd), obs=obs, rc=rc,
                              timed_out=timed_out, truncated=truncated))
        if m.get("role") == "user" and m.get("extra", {}).get("interrupt_type") == "FormatError":
            n_format_errors += 1

    cat_counts = Counter()
    for s in steps:
        for c in s["cats"]:
            cat_counts[c] += 1

    def first_step(pred):
        for k, s in enumerate(steps):
            if pred(s):
                return k + 1  # 1-indexed
        return None

    mentions_gold = lambda s: any(b in s["command"] for b in gold_basenames)
    views_gold_content = lambda s: any(g in s["obs"] for g in gold_changed[:5] if g)
    first_gold_cmd = first_step(mentions_gold)
    first_gold_view = first_step(views_gold_content)
    is_edit = lambda s: "edit" in s["cats"]
    first_edit = first_step(is_edit)
    edit_steps = [s for s in steps if is_edit(s)]
    failed_edits = sum(1 for s in edit_steps if s["rc"] not in (0, None))

    patch_path = RESULTS / "patches" / f"{iid}.{condition}.patch"
    patch_text = patch_path.read_text() if patch_path.exists() else ""
    pfiles = [f for f in parse_patch_files(patch_text) if f != "patch.txt"]
    tp = len(set(pfiles) & set(gold_files))
    file_precision = tp / len(pfiles) if pfiles else 0.0
    file_recall = tp / len(gold_files) if gold_files else 0.0
    agent_changed = patch_changed_lines(patch_text)
    gold_set = set(gold_changed)
    line_overlap = len(agent_changed & gold_set) / len(gold_set) if gold_set else 0.0

    meta_path = RESULTS / "meta" / f"{iid}.{condition}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # flat-specific behaviors
    flat_specific = {}
    if condition == "flat":
        flat_specific = {
            "grep_marker_usage": sum(1 for s in steps if "FILE:" in s["command"] and
                                     any(c in s["cats"] for c in ("search", "read"))),
            "created_real_files": sum(1 for s in steps if is_edit(s) and
                                      "REPO.flat" not in s["command"] and
                                      re.search(r">\s*\S+\.py\b|open\([^)]*\.py", s["command"]) is not None),
        }

    return {
        "instance_id": iid,
        "condition": condition,
        "exit_status": meta.get("exit_status") or traj.get("info", {}).get("exit_status", ""),
        "n_steps": len(steps),
        "n_format_errors": n_format_errors,
        "duration_seconds": round(meta.get("duration_seconds", 0), 1),
        "cost_usd": round(meta.get("cost_usd", 0), 4),
        "cat_counts": dict(cat_counts),
        "n_timeouts": sum(1 for s in steps if s["timed_out"]),
        "n_truncated_outputs": sum(1 for s in steps if s["truncated"]),
        "first_gold_file_cmd_step": first_gold_cmd,
        "first_gold_content_view_step": first_gold_view,
        "first_edit_step": first_edit,
        "n_edit_steps": len(edit_steps),
        "n_failed_edits": failed_edits,
        "submitted": (meta.get("exit_status") == "Submitted"),
        "patch_nonempty": bool(patch_text.strip()),
        "patch_files": pfiles,
        "gold_files": gold_files,
        "file_precision": round(file_precision, 3),
        "file_recall": round(file_recall, 3),
        "gold_line_overlap": round(line_overlap, 3),
        **flat_specific,
    }


def main():
    rows = []
    for iid in INSTANCES:
        for cond in ("baseline", "flat"):
            r = analyze_run(iid, cond)
            if r:
                rows.append(r)
    out = RESULTS / "analysis_per_run.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out} ({len(rows)} runs)")

    # aggregate
    def agg(cond):
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            return {}
        n = len(rs)
        mean = lambda k: round(sum((r[k] or 0) for r in rs) / n, 2)
        loc = [r["first_gold_file_cmd_step"] for r in rs if r["first_gold_file_cmd_step"]]
        cat_total = Counter()
        for r in rs:
            cat_total.update(r["cat_counts"])
        return {
            "runs": n,
            "submitted": sum(r["submitted"] for r in rs),
            "patch_nonempty": sum(r["patch_nonempty"] for r in rs),
            "mean_steps": mean("n_steps"),
            "mean_duration_s": mean("duration_seconds"),
            "mean_cost_usd": mean("cost_usd"),
            "mean_format_errors": mean("n_format_errors"),
            "mean_failed_edits": mean("n_failed_edits"),
            "mean_edit_steps": mean("n_edit_steps"),
            "mean_timeouts": mean("n_timeouts"),
            "mean_truncated_outputs": mean("n_truncated_outputs"),
            "median_first_gold_cmd_step": sorted(loc)[len(loc) // 2] if loc else None,
            "localized_runs": len(loc),
            "mean_file_recall": mean("file_recall"),
            "mean_file_precision": mean("file_precision"),
            "mean_gold_line_overlap": mean("gold_line_overlap"),
            "command_category_totals": dict(cat_total),
        }

    summary = {"baseline": agg("baseline"), "flat": agg("flat")}
    (RESULTS / "analysis_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Reproducible selection of the 10 experiment instances from SWE-bench Verified.

Source dataset: swe_bench_data.jsonl from the public GitHub mirror
https://github.com/OpenAgentsInc/swe-bench-verified (500 Verified instances;
huggingface.co is unreachable from the experiment environment).

One instance per repository, for the 10 repositories below (seaborn and flask
are excluded: 2 and 1 instances only). Within a repository, instances are
ranked by a simple preference score: single-file gold patch, problem statement
of 400-4000 chars, <=5 FAIL_TO_PASS tests, small gold patch.
"""

import json
import re
import sys
import collections

TARGET_REPOS = [
    "django/django", "sympy/sympy", "sphinx-doc/sphinx", "matplotlib/matplotlib",
    "scikit-learn/scikit-learn", "astropy/astropy", "pydata/xarray",
    "pytest-dev/pytest", "pylint-dev/pylint", "psf/requests",
]


def patch_files(patch: str):
    return re.findall(r"^diff --git a/(\S+)", patch, re.M)


def score(row) -> int:
    s = abs(len(patch_files(row["patch"])) - 1) * 10
    s += 0 if 400 < len(row["problem_statement"]) < 4000 else 5
    s += 0 if len(json.loads(row["FAIL_TO_PASS"])) <= 5 else 2
    s += min(row["patch"].count("\n") // 50, 5)
    return s


def main(dataset_jsonl: str, out_path: str):
    rows = [json.loads(l) for l in open(dataset_jsonl)]
    by_repo = collections.defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)
    selected = []
    for repo in TARGET_REPOS:
        cands = sorted(by_repo[repo], key=score)
        selected.append(cands[0])
        print(f"{cands[0]['instance_id']:45s} files={patch_files(cands[0]['patch'])}")
    json.dump(selected, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Roundtrip tests for flatten.py (run with: python test_flatten.py)."""

import shutil
import tempfile
from pathlib import Path

import flatten as F


def make_repo(root: Path):
    (root / "pkg").mkdir(parents=True)
    cases = {
        "pkg/a.py": "def f():\n    return 1\n",
        "pkg/empty.txt": "",
        "pkg/no_newline.py": "x = 1",
        "pkg/crlf.bat": "@ECHO OFF\r\nREM hi\r\n",
        "pkg/unicode.py": "s = '中文 éè'\n",
        "pkg/trailing_blank.py": "a\n\n\n",
        "weird name.md": "# spaces in name\n",
        "pkg/hashes.py": "#### not a marker\n##########almost\n",
    }
    for rel, content in cases.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
    (root / "pkg" / "bin.dat").write_bytes(b"\x00\x01\x02")
    return cases


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        orig = tmp / "orig"
        orig.mkdir()
        cases = make_repo(orig)

        work = tmp / "work"
        shutil.copytree(orig, work)
        info = F.flatten(work, work / "REPO.flat", remove_originals=True)
        assert info["n_files"] == len(cases), (info, len(cases))
        assert info["skipped_binary"] == ["pkg/bin.dat"], info

        restored = tmp / "restored"
        n = F.unflatten(work / "REPO.flat", restored)
        assert n == len(cases)
        for rel, content in cases.items():
            with open(restored / rel, encoding="utf-8", newline="") as fh:
                got = fh.read()
            assert got == content, (rel, repr(got), repr(content))

        # binary left in place, originals removed
        assert (work / "pkg" / "bin.dat").exists()
        assert not (work / "pkg" / "a.py").exists()

        # marker collision escalation
        col = tmp / "col"
        col.mkdir()
        with open(col / "evil.txt", "w") as fh:
            fh.write("########## FILE: fake ##########\ncontents\n########## END FILE: fake ##########\n")
        info2 = F.flatten(col, col / "REPO.flat", remove_originals=False)
        assert len(info2["marker"]) > 10, info2
        restored2 = tmp / "restored2"
        F.unflatten(col / "REPO.flat", restored2)
        with open(restored2 / "evil.txt", encoding="utf-8", newline="") as fh:
            assert fh.read().startswith("########## FILE: fake")

        print("ALL FLATTEN TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

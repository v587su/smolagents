"""Flatten a repository into a single file and unflatten it back.

Format of the flat file:

    <preamble documenting the format>
    ########## FILE: path/to/file.py ##########
    <exact file content>
    ########## END FILE: path/to/file.py ##########
    ########## FILE: next/file.py ##########
    ...

Guarantees:
- Lossless roundtrip for all UTF-8-decodable text files (including files
  without a trailing newline, flagged with ``no-final-newline``).
- File paths are preserved verbatim in the markers, so any file path
  mentioned in an issue can still be located with grep.
- Binary / non-UTF-8 files are NOT included in the flat file; they are left
  in place on disk (flatten only removes the files it embedded).
- Marker collision safety: if any file content contains a line that looks
  like a marker, the marker prefix is lengthened until unambiguous.
"""

import argparse
import sys
from pathlib import Path

DEFAULT_MARKER_HASHES = 10
PREAMBLE_TEMPLATE = """\
{m} FLATTENED-REPOSITORY {m}
This single file contains every text file of the repository "{name}".
Each original file appears below between two marker lines:
  {m2} FILE: <original/file/path> {m2}
  <file content>
  {m2} END FILE: <original/file/path> {m2}
A "(no-final-newline)" note on the FILE marker means the original file did
not end with a newline character.
Total files: {count}
{m} END-PREAMBLE {m}
"""


def iter_repo_files(root: Path):
    """Yield repository files (relative paths), skipping .git."""
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(root)
        if rel.parts and rel.parts[0] == ".git":
            continue
        yield rel


def is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def choose_marker(contents: list[str]) -> str:
    """Return a '#'*n prefix such that no content line starts with it followed by ' FILE:' etc."""
    n = DEFAULT_MARKER_HASHES
    while True:
        prefix = "#" * n
        collision = any(
            line.startswith(prefix + " FILE:")
            or line.startswith(prefix + " END FILE:")
            or line.startswith(prefix + " FLATTENED-REPOSITORY")
            or line.startswith(prefix + " END-PREAMBLE")
            for content in contents
            for line in content.split("\n")
        )
        if not collision:
            return prefix
        n += 5


def flatten(root: Path, out_path: Path, remove_originals: bool = False) -> dict:
    root = root.resolve()
    files, contents, skipped = [], [], []
    for rel in iter_repo_files(root):
        if (root / rel).resolve() == out_path.resolve():
            continue
        data = (root / rel).read_bytes()
        if not is_text(data):
            skipped.append(str(rel))
            continue
        files.append(rel)
        contents.append(data.decode("utf-8"))

    m = choose_marker(contents)
    parts = [PREAMBLE_TEMPLATE.format(m=m, m2=m, name=root.name, count=len(files))]
    for rel, content in zip(files, contents):
        flag = "" if (content.endswith("\n") or content == "") else " (no-final-newline)"
        body = content if (content.endswith("\n") or content == "") else content + "\n"
        parts.append(f"{m} FILE: {rel}{flag} {m}\n{body}{m} END FILE: {rel} {m}\n")
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("".join(parts))

    if remove_originals:
        for rel in files:
            (root / rel).unlink()
        # prune now-empty directories
        for d in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
            if d.name == ".git" or ".git" in d.parts:
                continue
            try:
                d.rmdir()
            except OSError:
                pass
    return {"n_files": len(files), "skipped_binary": skipped, "marker": m}


def parse_flat(flat_path: Path):
    """Yield (relpath, content) tuples parsed from a flat file."""
    with open(flat_path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    lines = text.split("\n")
    if not lines or " FLATTENED-REPOSITORY " not in lines[0]:
        raise ValueError("Not a flat repository file (missing preamble)")
    m = lines[0].split(" ")[0]
    file_start = f"{m} FILE: "
    file_end = f"{m} END FILE: "
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(file_start) and line.endswith(" " + m):
            header = line[len(file_start) : -len(" " + m)]
            no_final_nl = header.endswith(" (no-final-newline)")
            relpath = header[: -len(" (no-final-newline)")] if no_final_nl else header
            j = i + 1
            body_lines = []
            expected_end_prefix = file_end
            while j < len(lines) and not (
                lines[j].startswith(expected_end_prefix) and lines[j].endswith(" " + m)
            ):
                body_lines.append(lines[j])
                j += 1
            if j >= len(lines):
                raise ValueError(f"Missing END FILE marker for {relpath}")
            end_path = lines[j][len(file_end) : -len(" " + m)]
            if end_path != relpath:
                raise ValueError(f"Marker mismatch: FILE {relpath!r} vs END FILE {end_path!r}")
            content = "\n".join(body_lines)
            if not no_final_nl:
                content = content + "\n" if body_lines else ""
            yield relpath, content
            i = j + 1
        else:
            i += 1


def unflatten(flat_path: Path, dest_root: Path) -> int:
    n = 0
    for relpath, content in parse_flat(flat_path):
        target = dest_root / relpath
        if not target.resolve().is_relative_to(dest_root.resolve()):
            raise ValueError(f"Refusing to write outside destination: {relpath}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flatten")
    f.add_argument("root", type=Path)
    f.add_argument("out", type=Path)
    f.add_argument("--remove-originals", action="store_true")
    u = sub.add_parser("unflatten")
    u.add_argument("flat", type=Path)
    u.add_argument("dest", type=Path)
    args = ap.parse_args()
    if args.cmd == "flatten":
        info = flatten(args.root, args.out, remove_originals=args.remove_originals)
        print(f"flattened {info['n_files']} files -> {args.out} "
              f"(skipped {len(info['skipped_binary'])} binary files)")
    else:
        n = unflatten(args.flat, args.dest)
        print(f"restored {n} files -> {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

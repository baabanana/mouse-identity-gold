#!/usr/bin/env python3
"""Verify a release package (standard library only).

    python3 verify_release.py <package dir> [--extract-to <new dir>]

1. Every file named in <package dir>/SHA256SUMS exists and has that sha256.
2. With --extract-to: the tar is extracted safely (regular files and directories only; no absolute paths, no `..`,
   no links) and every extracted file is checked against MANIFEST.sha256 (missing, extra or changed files fail).
Exit 0 when everything matches, 1 otherwise. Never writes into the package directory.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path, PurePosixPath


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(path: Path) -> list[tuple[str, str]]:
    entries = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        digest, sep, name = line.partition("  ")
        if not sep or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"{path.name} line {n}: {line!r}")
        if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            raise ValueError(f"{path.name} line {n}: unsafe name {name!r}")
        entries.append((digest, name))
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path)
    parser.add_argument("--extract-to", type=Path)
    args = parser.parse_args()
    errors = []
    for digest, name in read_sums(args.package / "SHA256SUMS"):
        path = args.package / name
        if not path.is_file():
            errors.append(f"missing: {name}")
        elif sha256(path) != digest:
            errors.append(f"sha256 differs: {name}")
    tars = sorted(args.package.glob("*.tar"))
    if args.extract_to and not errors:
        if args.extract_to.exists():
            errors.append(f"{args.extract_to} exists")
        elif len(tars) != 1:
            errors.append(f"expected one tar, found {len(tars)}")
        else:
            args.extract_to.mkdir(parents=True)
            with tarfile.open(tars[0], "r:") as tf:
                for member in tf:
                    parts = PurePosixPath(member.name).parts
                    if PurePosixPath(member.name).is_absolute() or ".." in parts or not (member.isfile() or member.isdir()):
                        errors.append(f"unsafe tar member: {member.name!r}")
                        continue
                    tf.extract(member, args.extract_to, set_attrs=False)
            wanted = dict((name, digest) for digest, name in read_sums(args.package / "MANIFEST.sha256"))
            found = {p.relative_to(args.extract_to).as_posix() for p in args.extract_to.rglob("*") if p.is_file()}
            for name in sorted(set(wanted) - found):
                errors.append(f"missing in tar: {name}")
            for name in sorted(found - set(wanted)):
                errors.append(f"not in MANIFEST.sha256: {name}")
            for name in sorted(found & set(wanted)):
                if sha256(args.extract_to / name) != wanted[name]:
                    errors.append(f"sha256 differs in tar: {name}")
    for line in errors:
        print("FAIL", line)
    print("ok" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

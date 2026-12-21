"""Audit every locked third-party Python package in uv.lock with pip-audit."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

_NORMALIZE_RE = re.compile(r"[-_.]+")


def _normalize_name(name: str) -> str:
    return _NORMALIZE_RE.sub("-", name).lower()


def _extract_batches(lockfile: Path) -> list[list[str]]:
    with lockfile.open("rb") as f:
        data = tomllib.load(f)

    versions_by_pkg: dict[str, set[str]] = defaultdict(set)
    for pkg in data.get("package", []):
        version = pkg.get("version")
        source = pkg.get("source", {})
        if not version or "editable" in source or "virtual" in source:
            continue
        versions_by_pkg[_normalize_name(pkg["name"])].add(version)

    sorted_versions = {
        name: sorted(versions) for name, versions in sorted(versions_by_pkg.items())
    }
    max_batches = max((len(v) for v in sorted_versions.values()), default=0)
    batches: list[list[str]] = []
    for idx in range(max_batches):
        batch = [
            f"{name}=={versions[idx]}"
            for name, versions in sorted_versions.items()
            if idx < len(versions)
        ]
        if batch:
            batches.append(batch)
    return batches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit all packages and versions locked in uv.lock via pip-audit"
    )
    parser.add_argument(
        "--lockfile",
        type=Path,
        default=Path("uv.lock"),
        help="Path to uv.lock (default: uv.lock)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print requirement batches without running pip-audit",
    )
    args = parser.parse_args(argv)

    batches = _extract_batches(args.lockfile)
    if not batches:
        print(f"No third-party packages found in {args.lockfile}")
        return 0

    total = sum(len(batch) for batch in batches)
    print(
        f"Auditing {total} locked package version(s) from {args.lockfile} "
        f"across {len(batches)} batch(es)"
    )

    if args.dry_run:
        for i, batch in enumerate(batches, start=1):
            print(f"--- batch {i} ({len(batch)}) ---")
            for req in batch:
                print(req)
        return 0

    exit_code = 0
    with tempfile.TemporaryDirectory(prefix="uv-lock-audit-") as tmpdir:
        for i, batch in enumerate(batches, start=1):
            req_file = Path(tmpdir) / f"requirements-batch-{i}.txt"
            req_file.write_text("\n".join(batch) + "\n", encoding="utf-8")
            print(
                f"::group::pip-audit batch {i}/{len(batches)} ({len(batch)} packages)"
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip_audit",
                    "--no-deps",
                    "--disable-pip",
                    "-r",
                    str(req_file),
                ],
                check=False,
            )
            print("::endgroup::")
            if proc.returncode != 0:
                exit_code = proc.returncode
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

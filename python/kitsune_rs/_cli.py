"""Python console-script wrapper (`kitsune` / `python -m kitsune_rs`)."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from ._kitsune_rs import _run_cli


def main(argv: Sequence[str] | None = None) -> int:
    """Invoke the shared native Rust ``kitsune`` CLI."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run_cli(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

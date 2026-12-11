"""Module entrypoint for `python -m agia`."""

from __future__ import annotations

import importlib
import sys


def main() -> int:
    """Invoke the AGIA CLI entrypoint."""
    cli_module = importlib.import_module("agia.cli.main")
    return int(cli_module.main())


if __name__ == "__main__":
    sys.exit(main())

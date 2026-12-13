"""python -m tools.representative_data [fetch|normalize|build]"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.representative_data",
        description="Fetch/normalize the 12 representative external data sources.",
    )
    parser.add_argument(
        "command",
        choices=("fetch", "normalize", "materialize", "build"),
        help="fetch raw files, normalize pools, materialize label files, or build all",
    )
    parser.add_argument("--force", action="store_true", help="Re-download on fetch/build")
    args = parser.parse_args(argv)

    if args.command in ("fetch", "build"):
        from .fetch import fetch_all

        fetch_all(force=args.force)
    if args.command in ("normalize", "build"):
        from .normalize import normalize_all

        normalize_all()
    elif args.command == "materialize":
        from .materialize_labels import materialize_all

        materialize_all()


if __name__ == "__main__":
    main()

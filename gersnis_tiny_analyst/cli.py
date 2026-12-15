"""Thin optional CLI.  The library API is the priority."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import i18n
from .cleaner import AutoCleaner
from .exceptions import GersnisError
from .models import CleaningPlan


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gersnis-tiny", description=i18n.t("cli_desc"))
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help=i18n.t("cli_analyze"))
    p_analyze.add_argument("file")

    p_clean = sub.add_parser("clean", help=i18n.t("cli_clean"))
    p_clean.add_argument("file")
    p_clean.add_argument("--out", required=True, help=i18n.t("cli_out"))
    p_clean.add_argument("--plan", help=i18n.t("cli_plan"))
    p_clean.add_argument(
        "--yes-safe-defaults",
        action="store_true",
        help=i18n.t("cli_yes"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cleaner = AutoCleaner(args.file)
        if args.command == "analyze":
            print(cleaner.analyze())
            return 0
        if args.plan:
            cleaner.apply_plan(CleaningPlan.from_json(Path(args.plan)))
        elif args.yes_safe_defaults:
            cleaner.auto(policy="conservative", approve=True)
        else:
            cleaner.interactive()
        preview = cleaner.preview()
        print(preview)
        if args.plan or args.yes_safe_defaults:
            cleaner.clean()
        else:
            answer = input("Execute this plan? [y/N]: ").strip().lower()
            if answer not in {"y", "yes", "o", "oui"}:
                print("Aborted. No data was modified.")
                return 0
            cleaner.clean()
        cleaner.save(args.out)
        print(i18n.t("cli_saved", path=args.out))
        return 0
    except GersnisError as exc:
        print(f"Error: {exc}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

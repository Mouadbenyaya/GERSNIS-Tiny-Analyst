"""End-to-end GERSNIS Tiny Analyst workflow on the messy customer fixture.

Run from the repository root:
    python examples/quickstart.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from gersnis_tiny_analyst import AutoCleaner

FIXTURE = "tests/data/messy_customers.csv"


def main() -> None:
    cleaner = AutoCleaner(FIXTURE, key_columns=[["email"]])

    profile = cleaner.analyze()
    print(f"[analyze] {profile.rows} rows x {profile.columns} columns, "
          f"{len(profile.issues)} issue(s), encoding={profile.encoding}, sep={profile.sep!r}")

    # Non-interactive: conservative policy never drops rows or imputes.
    plan = cleaner.auto(policy="conservative", approve=True)
    print(f"[plan] {len(plan.steps)} step(s), destructive={len(plan.destructive_steps)}")
    print(plan.to_dataframe().to_string(index=False))

    preview = cleaner.preview()
    print(f"[preview] {preview}")

    cleaned = cleaner.clean()
    print(f"[clean] {cleaner.df.shape} -> {cleaned.shape} (original untouched)")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cleaned.csv"
        cleaner.save(out)
        dropped = Path(tmp) / "dropped.csv"
        cleaner.save_dropped_rows(dropped)
        report = cleaner.report()
        print(f"[save] cleaned={out.stat().st_size} bytes, dropped={dropped.stat().st_size} bytes")
        print(f"[report] json={len(report.to_json())} chars, "
              f"markdown={len(report.to_markdown())} chars, html={len(report.to_html())} chars")

    print(f"[codegen] {len(cleaner.to_code())} chars of standalone pandas code")


if __name__ == "__main__":
    main()

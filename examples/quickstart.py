"""End-to-end GERSNIS Tiny Analyst workflow on the messy customer fixture.

Run from anywhere:
    python examples/quickstart.py

What it shows:
    1. analyze()  - profile the data and detect issues (read-only)
    2. auto()     - build a conservative plan (safe actions only)
    3. preview()  - simulate the plan without touching the original data
    4. clean()    - execute the approved plan on a copy
    5. save() / save_dropped_rows() / report() / to_code()
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from gersnis_tiny_analyst import AutoCleaner

# The fixture ships with the project; resolve it from this file so the
# example works from any working directory (and from an installed package).
FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "data" / "messy_customers.csv"


def main() -> None:
    # "email" is used for key-based duplicate detection (same customer twice).
    cleaner = AutoCleaner(FIXTURE, key_columns=[["email"]])

    # 1. Analyze: encoding/delimiter detection + detected issues.
    profile = cleaner.analyze()
    print(
        f"[analyze] {profile.rows} rows x {profile.columns} columns, "
        f"{len(profile.issues)} issue(s), encoding={profile.encoding}, sep={profile.sep!r}"
    )

    # 2. Plan: conservative policy = only safe, non-destructive actions.
    #    approve=True is our explicit approval (nothing else marks a plan approved).
    plan = cleaner.auto(policy="conservative", approve=True)
    print(f"[plan] {len(plan.steps)} step(s), destructive={len(plan.destructive_steps)}")
    print(plan.to_dataframe().to_string(index=False))

    # 3. Preview: exactly what the plan would do; no data is modified.
    preview = cleaner.preview()
    print(f"[preview] {preview}")

    # 4. Clean: executes on a private copy; cleaner.df is never touched.
    cleaned = cleaner.clean()
    print(f"[clean] {cleaner.df.shape} -> {cleaned.shape} (original untouched)")

    # 5. Outputs.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cleaned.csv"
        cleaner.save(out)
        dropped = Path(tmp) / "dropped.csv"
        cleaner.save_dropped_rows(dropped)
        report = cleaner.report()
        print(
            f"[save] cleaned={out.stat().st_size} bytes, dropped={dropped.stat().st_size} bytes"
        )
        print(
            f"[report] json={len(report.to_json())} chars, "
            f"markdown={len(report.to_markdown())} chars, html={len(report.to_html())} chars"
        )

    # 6. Equivalent standalone pandas script, pastable into a pipeline.
    print(f"[codegen] {len(cleaner.to_code())} chars of standalone pandas code")


if __name__ == "__main__":
    main()

"""Monthly refresh: build a plan once, replay it on next month's file.

Run from anywhere:
    python examples/replay_plan.py

The plan is saved as JSON and replayed on a second file with the same schema.
Replaying warns about a changed file (content refresh), about new issues the
plan does not cover, and refuses if the schema is no longer compatible.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

from gersnis_tiny_analyst import AutoCleaner, CleaningPlan

DATA = Path(__file__).resolve().parent.parent / "tests" / "data"


def main() -> None:
    # Month 1: build and approve a plan, then persist it.
    january = AutoCleaner(DATA / "messy_customers.csv", key_columns=[["email"]])
    january.auto(policy="conservative", approve=True)

    with tempfile.TemporaryDirectory() as tmp:
        plan_path = Path(tmp) / "plan.json"
        january.plan.to_json(plan_path)
        print(f"[save plan] {plan_path.stat().st_size} bytes")

        # Month 2: same schema, new data.
        plan = CleaningPlan.from_json(plan_path)
        february = AutoCleaner(DATA / "messy_customers_next_month.csv", key_columns=[["email"]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            february.apply_plan(plan)
        for warning in caught:
            print(f"[warn] {warning.message}")

        # Preview then clean, exactly like the first month.
        preview = february.preview()
        print(f"[preview] rows {preview.rows_before} -> {preview.rows_after}")
        cleaned = february.clean()
        print(f"[clean] {cleaned.shape} (original untouched)")

        # strict=True refuses structural incompatibilities only; a refreshed
        # file with the same schema is still accepted.
        february.apply_plan(plan, strict=True)
        print("[strict] compatible schema accepted")


if __name__ == "__main__":
    main()

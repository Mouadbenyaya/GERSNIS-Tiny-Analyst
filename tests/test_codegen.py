"""Code generation tests: every strategy branch, and equivalence with clean()."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from gersnis_tiny_analyst import AutoCleaner, CleaningPlan, PlanStep
from gersnis_tiny_analyst.codegen import to_code
from gersnis_tiny_analyst.executor import execute_plan
from gersnis_tiny_analyst.utils import DEFAULT_DISGUISED_TOKENS

DATA = Path(__file__).parent / "data"


def full_plan(cleaner: AutoCleaner) -> CleaningPlan:
    """A plan exercising every strategy branch of the code generator."""
    return CleaningPlan(
        source_columns=cleaner.df.columns.tolist(),
        source_path=str(DATA / "messy_customers.csv"),
        encoding="cp1252",
        sep=";",
        steps=[
            PlanStep(id="s1", column="country", issue="whitespace", strategy="strip", approved=True),
            PlanStep(id="s2", column="full_name", issue="whitespace", strategy="collapse_spaces", approved=True),
            PlanStep(
                id="s3",
                column="age",
                issue="disguised_missing",
                strategy="disguised_to_na",
                parameters={"tokens": list(DEFAULT_DISGUISED_TOKENS)},
                approved=True,
            ),
            PlanStep(
                id="s4",
                column="country",
                issue="text_variants",
                strategy="canonical_merge",
                parameters={"groups": [{"key": "france", "canonical": "France"}]},
                approved=True,
                destructive=True,
            ),
            PlanStep(
                id="s5",
                column="age",
                issue="numeric_as_text",
                strategy="convert_int",
                parameters={"decimal": ",", "thousands": "."},
                approved=True,
            ),
            PlanStep(
                id="s6",
                column="monthly_spend",
                issue="numeric_as_text",
                strategy="convert_float",
                parameters={"decimal": ",", "thousands": "."},
                approved=True,
            ),
            PlanStep(id="s7", column="segment", issue="mixed_types", strategy="convert_string", approved=True),
            PlanStep(
                id="s8",
                column="notes",
                issue="missing",
                strategy="impute",
                parameters={"method": "constant", "value": "Unknown", "indicator": "notes_was_missing"},
                approved=True,
                destructive=True,
            ),
            PlanStep(
                id="s9",
                column="monthly_spend",
                issue="missing",
                strategy="drop_rows",
                parameters={"reason": "missing:monthly_spend", "column": "monthly_spend"},
                approved=True,
                destructive=True,
            ),
            PlanStep(
                id="s10",
                column=None,
                issue="exact_duplicates",
                strategy="dedupe",
                parameters={"subset": None, "keep": "first", "reason": "duplicate:exact"},
                approved=True,
                destructive=True,
            ),
            PlanStep(id="s11", column="city", issue="constant", strategy="skip", approved=True),
        ],
    )


class TestCodegen:
    def test_every_strategy_branch_is_emitted(self):
        cleaner = AutoCleaner(str(DATA / "messy_customers.csv"))
        code = to_code(full_plan(cleaner))
        for call in [
            "_strip(",
            "_collapse(",
            "_disguised(",
            "_canonical(",
            "to='int'",
            "to='float'",
            "astype('string')",
            "_impute(",
            "_drop_rows(",
            "_dedupe(",
            "# skipped:",
        ]:
            assert call in code, call
        assert "import pandas as pd" in code
        assert "gersnis_tiny_analyst" not in code  # standalone: no library import

    def test_generated_code_is_equivalent_to_executor(self):
        cleaner = AutoCleaner(str(DATA / "messy_customers.csv"))
        plan = full_plan(cleaner)
        expected = execute_plan(cleaner.df, plan, require_approval=True).df
        namespace: dict = {}
        exec(compile(to_code(plan), "generated_clean.py", "exec"), namespace)
        actual = namespace["clean"](cleaner.df)
        pd.testing.assert_frame_equal(expected, actual)

    def test_generated_script_runs_standalone(self, tmp_path, monkeypatch):
        cleaner = AutoCleaner(str(DATA / "messy_customers.csv"))
        code = to_code(full_plan(cleaner))
        monkeypatch.chdir(tmp_path)
        namespace = {"__name__": "__main__"}
        exec(compile(code, "generated_clean.py", "exec"), namespace)
        out = tmp_path / "cleaned.csv"
        assert out.exists()
        written = pd.read_csv(out, sep=";", dtype=str, keep_default_na=False)
        assert len(written) > 0
        assert "notes_was_missing" in written.columns

    def test_unsupported_strategy_raises_at_runtime(self):
        plan = CleaningPlan(
            source_columns=["x"],
            steps=[PlanStep(id="bad", column="x", issue="x", strategy="bogus", approved=True)],
        )
        namespace: dict = {}
        exec(compile(to_code(plan), "generated_clean.py", "exec"), namespace)
        with pytest.raises(NotImplementedError):
            namespace["clean"](pd.DataFrame({"x": ["1"]}))

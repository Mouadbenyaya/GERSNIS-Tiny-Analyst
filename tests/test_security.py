"""Security matrix: every path that can execute a CleaningPlan.

Requirements verified here:
* no unapproved operation is ever executed;
* the original frame is never modified;
* no partial output is presented as a valid result;
* the executor itself enforces the controls (not only cleaner.py).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

from gersnis_tiny_analyst import AutoCleaner, CleaningPlan, PlanStep
from gersnis_tiny_analyst import strategies
from gersnis_tiny_analyst.exceptions import (
    ApprovalError,
    ExecutionError,
    PlanError,
)
from gersnis_tiny_analyst.executor import execute_plan

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "messy_customers.csv"


def make_plan(approved: bool, destructive_flag: bool = True) -> CleaningPlan:
    """A real destructive step (exact-duplicate removal) on the fixture."""
    step = PlanStep(
        id="exact_duplicates:__all__",
        column=None,
        issue="exact_duplicates",
        strategy="dedupe",
        parameters={"subset": None, "keep": "first", "reason": "duplicate:exact"},
        expected_affected_rows=3,
        destructive=destructive_flag,
        approved=approved,
    )
    return CleaningPlan(source_columns=["customer_id", "email"], steps=[step])


def cleaner_with(plan: CleaningPlan | None = None) -> AutoCleaner:
    cleaner = AutoCleaner(str(FIXTURE))
    cleaner.analyze()
    cleaner.plan = plan
    return cleaner


def constructed_plan(step: PlanStep) -> CleaningPlan:
    """A plan built without Pydantic validation (attack simulation)."""
    return CleaningPlan.model_construct(
        version="0.1.0",
        created_at="2026-01-01T00:00:00+00:00",
        source_columns=["x"],
        source_path=None,
        source_sha256=None,
        source_size=None,
        source_rows=None,
        source_dtypes={},
        schema_signature=None,
        encoding=None,
        sep=None,
        decimal=None,
        language="en",
        steps=[step],
        notes=[],
    )


def smuggled_step(approved: bool, destructive_flag: bool = False) -> PlanStep:
    return PlanStep.model_construct(
        id="s",
        column=None,
        issue="exact_duplicates",
        strategy="dedupe",
        parameters={"subset": None, "keep": "first"},
        expected_affected_rows=1,
        destructive=destructive_flag,
        approved=approved,
        reason="",
    )


class TestCase1UnapprovedPlan:
    def test_clean_refuses(self):
        cleaner = cleaner_with(make_plan(approved=False))
        with pytest.raises(ApprovalError):
            cleaner.clean()
        assert cleaner.cleaned_df is None

    def test_executor_refuses(self):
        with pytest.raises(ApprovalError):
            execute_plan(cleaner_with().df, make_plan(approved=False), require_approval=True)


class TestCase2ApprovedPlan:
    def test_executes_and_is_recorded(self):
        cleaner = cleaner_with(make_plan(approved=True))
        result = cleaner.clean()
        assert len(result) == len(cleaner.df) - 3
        assert cleaner.cleaned_df is not None

    def test_original_untouched(self):
        cleaner = cleaner_with(make_plan(approved=True))
        original = cleaner.df.copy(deep=True)
        cleaner.clean()
        pd.testing.assert_frame_equal(original, cleaner.df)


class TestCase3PlanFromJson:
    def test_unapproved_json_plan_stays_refused(self, tmp_path):
        path = tmp_path / "plan.json"
        make_plan(approved=False).to_json(path)
        plan = CleaningPlan.from_json(path)
        cleaner = cleaner_with(plan)
        with pytest.raises(ApprovalError):
            cleaner.clean()

    def test_approved_json_plan_replays(self, tmp_path):
        path = tmp_path / "plan.json"
        make_plan(approved=True).to_json(path)
        plan = CleaningPlan.from_json(path)
        cleaner = cleaner_with(plan)
        assert len(cleaner.clean()) == len(cleaner.df) - 3


class TestCase4ModelConstruct:
    def test_smuggled_destructive_step_refused_by_executor(self):
        plan = constructed_plan(smuggled_step(approved=True, destructive_flag=False))
        df = pd.DataFrame({"x": [1, 1, 2]})
        with pytest.raises(PlanError, match="destructive"):
            execute_plan(df, plan, require_approval=True)
        # The frame was never touched.
        assert df["x"].tolist() == [1, 1, 2]

    def test_smuggled_destructive_step_refused_by_clean(self):
        cleaner = cleaner_with(constructed_plan(smuggled_step(approved=True, destructive_flag=False)))
        with pytest.raises(PlanError):
            cleaner.clean()
        assert cleaner.cleaned_df is None

    def test_model_construct_unapproved_refused(self):
        plan = constructed_plan(smuggled_step(approved=False, destructive_flag=True))
        with pytest.raises(ApprovalError):
            execute_plan(pd.DataFrame({"x": [1, 1]}), plan, require_approval=True)


class TestCase5UnapprovedDestructiveStep:
    def test_executor_refuses_destructive_unapproved(self):
        with pytest.raises(ApprovalError):
            execute_plan(cleaner_with().df, make_plan(approved=False), require_approval=True)


class TestCase6DirectExecutorCall:
    def test_require_approval_defaults_to_true(self):
        signature = inspect.signature(execute_plan)
        assert signature.parameters["require_approval"].default is True

    def test_preview_is_a_simulation_not_a_cleaned_result(self):
        cleaner = cleaner_with(make_plan(approved=False))
        preview = cleaner.preview()  # allowed: no mutation, no valid result
        assert len(preview.result.df) == len(cleaner.df) - 3
        assert cleaner.cleaned_df is None
        assert cleaner.dropped_rows is None
        pd.testing.assert_frame_equal(
            cleaner.df.drop_duplicates(keep="first"), preview.result.df
        )


class TestCase7CleanAfterSuccess:
    def test_failed_second_clean_discards_previous_result(self, monkeypatch):
        cleaner = cleaner_with(make_plan(approved=True))
        cleaner.clean()
        assert cleaner.cleaned_df is not None

        # Replace the plan with a valid one that will fail at execution.
        cleaner.plan = CleaningPlan(
            source_columns=cleaner.profile.column_names,
            steps=[
                PlanStep(
                    id="whitespace:country",
                    column="country",
                    issue="whitespace",
                    strategy="strip",
                    approved=True,
                )
            ],
        )

        def boom(df, column):
            raise RuntimeError("injected failure")

        monkeypatch.setattr(strategies, "strip_text", boom)
        with pytest.raises(ExecutionError):
            cleaner.clean()
        assert cleaner.cleaned_df is None


class TestCase8ExecutionFailure:
    def test_failure_is_identified_and_leaves_nothing(self, monkeypatch):
        cleaner = AutoCleaner(str(FIXTURE))
        cleaner.auto(policy="conservative", approve=True)
        original = cleaner.df.copy(deep=True)

        def boom(df, column):
            raise RuntimeError("injected failure")

        monkeypatch.setattr(strategies, "strip_text", boom)
        with pytest.raises(ExecutionError) as excinfo:
            cleaner.clean()
        assert excinfo.value.step_index is not None
        assert excinfo.value.strategy == "strip"
        assert cleaner.cleaned_df is None
        assert cleaner.dropped_rows is None
        pd.testing.assert_frame_equal(original, cleaner.df)

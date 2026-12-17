"""Planner decision paths that the main suite does not exercise."""

from __future__ import annotations

import pandas as pd

from gersnis_tiny_analyst import AutoCleaner


def step_by_id(plan, step_id):
    return next(s for s in plan.steps if s.id == step_id)


class TestPlannerPaths:
    def test_custom_canonical_value_from_answer(self):
        df = pd.DataFrame({"country": ["France", "FRANCE", "France", "Germany"]})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(
            answers={
                "text_variants:country": {"choice": "canonical", "value": "MyCountry"},
                "__confirm_destructive__": True,
            }
        )
        step = next(s for s in plan.steps if s.strategy == "canonical_merge")
        assert step.parameters["groups"][0]["canonical"] == "MyCountry"
        cleaned = cleaner.clean()
        assert "MyCountry" in cleaned["country"].tolist()

    def test_invalid_answer_key_falls_back_to_skip(self):
        df = pd.DataFrame({"name": [" a ", " b ", "c", "d"]})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(answers={"whitespace:name": "not-an-option"})
        assert step_by_id(plan, "whitespace:name").strategy == "skip"
        assert any("Invalid choice" in note for note in plan.notes)

    def test_mixed_types_to_string(self):
        df = pd.DataFrame({"code": ["1", "2", "abc", "def", "ghi", "jkl"]})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(answers={"mixed_types:code": "to_string"})
        assert step_by_id(plan, "mixed_types:code").strategy == "convert_string"
        cleaned = cleaner.clean()
        assert str(cleaned["code"].dtype) == "string"

    def test_drop_rows_for_missing(self):
        df = pd.DataFrame({"x": ["1", None, "3", "4"]})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(
            answers={"missing:x": "drop_rows", "__confirm_destructive__": True}
        )
        step = step_by_id(plan, "missing:x")
        assert step.strategy == "drop_rows"
        cleaned = cleaner.clean()
        assert len(cleaned) == 3
        dropped = cleaner.dropped_rows
        assert len(dropped) == 1
        assert dropped["_drop_reason"].tolist() == ["missing:x"]

    def test_duplicates_remove_first_executes(self):
        df = pd.DataFrame({"a": ["1", "1", "2"], "b": ["x", "x", "y"]})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(
            answers={"exact_duplicates:__all__": "remove_first", "__confirm_destructive__": True}
        )
        step = step_by_id(plan, "exact_duplicates:__all__")
        assert step.strategy == "dedupe"
        cleaned = cleaner.clean()
        assert len(cleaned) == 2
        assert cleaner.dropped_rows["_drop_reason"].tolist() == ["duplicate:exact"]

    def test_numeric_imputation_on_text_parses_values(self):
        # Repeated values keep the column out of the ID-like heuristic.
        df = pd.DataFrame({"x": ["1", "?", "3", "3", "4", "4", "5", "5"]})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(
            answers={"missing:x": "median", "__confirm_destructive__": True}
        )
        step = step_by_id(plan, "missing:x")
        assert step.strategy == "impute"
        assert step.destructive
        cleaned = cleaner.clean()
        assert cleaned["x"].isna().sum() == 0
        # median of [1, 3, 3, 4, 4, 5, 5] is 4.0
        assert 4.0 in cleaned["x"].tolist()

    def test_indicator_name_collision_is_suffixed(self):
        df = pd.DataFrame({"age": [1.0, None, 3.0, 4.0], "age_was_missing": ["old"] * 4})
        cleaner = AutoCleaner(df)
        plan = cleaner.interactive(
            answers={
                "missing:age": "median",
                "__add_indicators__": True,
                "__confirm_destructive__": True,
            }
        )
        step = step_by_id(plan, "missing:age")
        assert step.parameters["indicator"] == "age_was_missing_1"
        cleaned = cleaner.clean()
        assert "age_was_missing_1" in cleaned.columns

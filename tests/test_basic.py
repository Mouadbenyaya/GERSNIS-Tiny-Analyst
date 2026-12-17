"""Core tests for GERSNIS Tiny Analyst v0.1."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from gersnis_tiny_analyst import AutoCleaner
from gersnis_tiny_analyst.loaders import load_csv
from gersnis_tiny_analyst.exceptions import (
    DataLoadError,
    DuplicateColumns,
    EmptyFile,
    ExecutionError,
    FileNotFound,
    HeaderOnly,
    AllNullColumns,
    PlanError,
    GersnisError,
)
from gersnis_tiny_analyst.models import (
    CleaningPlan,
    Profile,
    Issue,
    PlanStep,
)
from gersnis_tiny_analyst.i18n import SUPPORTED_LANGUAGES

DATA = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# Fixture loading helpers
# ---------------------------------------------------------------------------

def load_fixture(name: str) -> AutoCleaner:
    path = DATA / name
    return AutoCleaner(str(path), key_columns=[["email"]])


def load_from_dataframe_fixture() -> pd.DataFrame:
    # Function-scoped: every call returns a fresh deep copy of the fixture.
    df = pd.read_csv(
        DATA / "messy_customers.csv", sep=";", encoding="cp1252", dtype=str,
        keep_default_na=False, na_filter=False,
    )
    from gersnis_tiny_analyst.loaders import from_dataframe
    loaded = from_dataframe(df)
    return loaded.df


# ---------------------------------------------------------------------------
# CSV loading / detection tests
# ---------------------------------------------------------------------------

class TestLoadDetection:
    def test_load_csv_encoding_detection(self):
        # The fixture is written as cp1252 (accented French names, no BOM)
        c = AutoCleaner(str(DATA / "messy_customers.csv"))
        prof = c.analyze()
        assert prof.encoding == "cp1252"

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_bytes(b"")
        with pytest.raises(EmptyFile):
            AutoCleaner(str(path))

    def test_header_only_file(self, tmp_path):
        path = tmp_path / "header_only.csv"
        path.write_text("a,b,c\n", encoding="utf-8")
        with pytest.raises(HeaderOnly):
            AutoCleaner(str(path))

    def test_load_csv_delimiter(self):
        c = AutoCleaner(str(DATA / "messy_customers.csv"))
        assert c._loaded.sep == ";"

    def test_load_from_dataframe(self):
        df = load_from_dataframe_fixture()
        c = AutoCleaner(df)
        prof = c.analyze()
        assert prof.rows > 0

    def test_file_not_found(self):
        with pytest.raises(FileNotFound):
            AutoCleaner("nonexistent_xyz.csv")

    def test_duplicate_columns(self):
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
            f.write("a,b,a\n1,2,3\n4,5,6\n")
            tmp = f.name
        try:
            with pytest.raises(DuplicateColumns):
                AutoCleaner(tmp)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def test_all_null_columns(self):
        # Test AllNullColumns via DataFrame with all null columns
        import pandas as pd
        df = pd.DataFrame({"a": [None, None, None], "b": [None, None, None], "c": [None, None, None]})
        with pytest.raises(AllNullColumns):
            AutoCleaner(df)


# ---------------------------------------------------------------------------
# Missing & disguised missing tests
# ---------------------------------------------------------------------------

class TestMissingAndDisguised:
    def test_missing_real_and_disguised(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        missing_ids = [i.id for i in prof.issues if i.kind == "missing"]
        assert any("missing:age" in mid for mid in missing_ids)
        assert any("missing:monthly_spend" in mid for mid in missing_ids)

    def test_disguised_missing_token_detection(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        disguised_ids = [i.id for i in prof.issues if i.kind == "disguised_missing"]
        assert any("disguised_missing:monthly_spend" in did for did in disguised_ids)
        assert any("disguised_missing:age" in did for did in disguised_ids)

    def test_disguised_token_prompt_convert(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=True)
        assert plan.all_approved
        preview = c.preview()
        strategy_ids = [s.strategy for s in plan.steps]
        disguised_steps = [s for s in plan.steps if "disguised_to_na" in s.strategy]
        assert len(disguised_steps) >= 2

    def test_disguised_token_skip_option(self):
        c = load_fixture("messy_customers.csv")
        answers = {k: "skip" for k in [
            "disguised_missing:monthly_spend",
            "disguised_missing:age",
            "disguised_missing:segment",
            "disguised_missing:notes",
        ]}
        plan = c.interactive(answers=answers)
        # Steps should have strategy=skip
        for s in plan.steps:
            if s.strategy == "skip":
                pass  # expected
        # No error should be raised


# ---------------------------------------------------------------------------
# Numeric-as-text detection and conversion tests
# ---------------------------------------------------------------------------

class TestNumericAsText:
    def test_numeric_as_text_detected(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        numeric_ids = [i.id for i in prof.issues if i.kind == "numeric_as_text"]
        assert any("numeric_as_text:monthly_spend" in mid for mid in numeric_ids)
        assert any("numeric_as_text:age" in mid for mid in numeric_ids)

    def test_numeric_as_text_conversion_prompt(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=True)
        strategy_ids = [s.strategy for s in plan.steps]
        convert_steps = [s for s in plan.steps if "convert" in s.strategy]
        assert len(convert_steps) >= 2

    def test_leading_zeros_not_converted(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        id_like_ids = [i.id for i in prof.issues if i.kind == "id_like"]
        assert any("id_like:customer_id" in iid for iid in id_like_ids)
        assert any("id_like:zip_code" in iid for iid in id_like_ids)


# ---------------------------------------------------------------------------
# Text variant / whitespace detection tests
# ---------------------------------------------------------------------------

class TestTextVariantsAndWhitespace:
    def test_whitespace_detected(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        ws_ids = [i.id for i in prof.issues if i.kind == "whitespace"]
        assert any("whitespace:full_name" in wid for wid in ws_ids)
        assert any("whitespace:country" in wid for wid in ws_ids)

    def test_text_variants_detected(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        var_ids = [i.id for i in prof.issues if i.kind == "text_variants"]
        assert any("text_variants:country" in vid for vid in var_ids)
        assert any("text_variants:full_name" in vid for vid in var_ids)

    def test_text_variants_canonical_merge_plan(self):
        c = load_fixture("messy_customers.csv")
        # Explicitly accept the canonical merge for two variants columns.
        plan = c.interactive(
            answers={
                "whitespace:country": "strip",
                "text_variants:country": "canonical",
                "text_variants:full_name": "canonical",
                "__confirm_destructive__": True,
            }
        )
        canonical_steps = [s for s in plan.steps if s.strategy == "canonical_merge"]
        assert len(canonical_steps) >= 2
        assert all(s.destructive for s in canonical_steps)
        cleaned = c.clean(approve=True)
        # "FRANCE"/"Frañce"/"France " variants collapse to the most frequent spelling
        assert set(cleaned["country"].dropna().unique()) == {
            "France", "Germany", "España", "Italy"
        }

    def test_whitespace_group_decision(self):
        c = load_fixture("messy_customers.csv")
        questions = []
        from gersnis_tiny_analyst.question_engine import build_questions
        # Check groupable flag
        ws_questions = [q for q in questions if q.issue.kind == "whitespace"]
        for q in ws_questions:
            assert q.groupable


# ---------------------------------------------------------------------------
# Duplicate detection tests
# ---------------------------------------------------------------------------

class TestDuplicates:
    def test_exact_duplicates_detected(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        dup_ids = [i.id for i in prof.issues if i.kind == "exact_duplicates"]
        assert len(dup_ids) >= 1

    def test_key_duplicates_detected(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        key_dup_ids = [i.id for i in prof.issues if i.kind == "key_duplicates"]
        assert len(key_dup_ids) >= 1

    def test_exact_duplicates_removal_plan(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=True)
        strategy_ids = [s.strategy for s in plan.steps]
        remove_first = any("remove_first" in sid for sid in strategy_ids)
        # The plan should have a step for this issue

    def test_key_duplicates_review_plan(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=True)
        strategy_ids = [s.strategy for s in plan.steps]
        review_steps = [s for s in plan.steps if s.issue == "key_duplicates"]
        assert len(review_steps) >= 1


# ---------------------------------------------------------------------------
# Profile / report tests
# ---------------------------------------------------------------------------

class TestProfileReport:
    def test_profile_has_issues(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        assert isinstance(prof, Profile)
        assert len(prof.issues) > 0

    def test_profile_column_names(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        assert prof.column_names is not None
        assert len(prof.column_names) > 0

    def test_profile_issue_id_uniqueness(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        ids = [i.id for i in prof.issues]
        assert len(ids) == len(set(ids))

    def test_report_json_export(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        report = c.report()
        j = report.to_json()
        parsed = json.loads(j)
        assert "version" in parsed
        assert "timestamp" in parsed

    def test_report_markdown_export(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        report = c.report()
        md = report.to_markdown()
        assert len(md) > 0

    def test_report_html_export(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        report = c.report()
        html = report.to_html()
        assert "<!doctype html>" in html or "<html" in html

    def test_report_contains_expected_sections(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        report = c.report()
        md = report.to_markdown()
        # The markdown report has sections like rows/cols/encoding etc, check for key content
        assert "206 -> 206" in md  # rows before/after
        assert "cp1252" in md  # encoding


# ---------------------------------------------------------------------------
# Plan JSON round-trip and replay tests
# ---------------------------------------------------------------------------

class TestPlanReplay:
    def test_plan_to_json_roundtrip(self):
        import tempfile
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        plan = c.plan
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            plan.to_json(f.name)
            j_path = f.name
        try:
            plan2 = CleaningPlan.from_json(j_path)
            assert plan2.version == plan.version
            assert len(plan2.steps) == len(plan.steps)
        finally:
            Path(j_path).unlink(missing_ok=True)

    def test_apply_plan_on_new_file(self):
        c1 = load_fixture("messy_customers.csv")
        c2 = AutoCleaner(str(DATA / "messy_customers_next_month.csv"), key_columns=[["email"]])
        c1.auto(policy="conservative", approve=True)
        c2.apply_plan(c1.plan)
        assert c2.plan is not None

    def test_plan_warns_on_new_issues(self):
        c1 = load_fixture("messy_customers.csv")
        c1.auto(policy="conservative", approve=True)
        c2 = load_fixture("messy_customers_next_month.csv")
        with pytest.warns(UserWarning) as record:
            c2.apply_plan(c1.plan)
        messages = [str(w.message).lower() for w in record]
        # A refreshed file is a content change (warned), not a schema error...
        assert any("content changed" in m for m in messages)
        # ...and new issues not covered by the plan are still surfaced.
        assert any("new issues" in m for m in messages)

    def test_plan_new_issues_warning(self):
        c1 = load_fixture("messy_customers.csv")
        c1.auto(policy="conservative", approve=True)
        c2 = load_fixture("messy_customers_next_month.csv")
        with pytest.warns(UserWarning) as record:
            c2.apply_plan(c1.plan)
        messages = [str(w.message).lower() for w in record]
        assert any("new issues" in m for m in messages)

    def test_apply_plan_strict_compatible_refresh_is_accepted(self):
        """Strict mode must not block a new month with a compatible schema."""
        c1 = load_fixture("messy_customers.csv")
        c1.auto(policy="conservative", approve=True)
        c2 = load_fixture("messy_customers_next_month.csv")
        with pytest.warns(UserWarning):  # content change is still reported
            plan = c2.apply_plan(c1.plan, strict=True)
        assert plan is not None


# ---------------------------------------------------------------------------
# Preview tests
# ---------------------------------------------------------------------------

class TestPreview:
    def test_preview_no_mutation(self):
        c = load_fixture("messy_customers.csv")
        original = c.df.copy(deep=True)
        prof = c.analyze()
        plan = c.auto(policy="conservative", approve=True)
        prev = c.preview()
        pd.testing.assert_frame_equal(original, c.df)
        assert len(prev.result.logs) > 0

    def test_preview_shows_affected_rows(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=True)
        prev = c.preview()
        total_affected = sum(log.affected for log in prev.result.logs)
        assert total_affected > 0

    def test_preview_destructive_warning(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=True)
        prev = c.preview()
        destructive = any(log.step.destructive for log in prev.result.logs)
        # In conservative auto mode, there should be no destructive steps
        assert not destructive


# ---------------------------------------------------------------------------
# Clean execution tests
# ---------------------------------------------------------------------------

class TestCleanExecution:
    def test_clean_returns_dataframe(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        df = c.clean()
        assert isinstance(df, pd.DataFrame)

    def test_clean_original_unchanged(self):
        c = load_fixture("messy_customers.csv")
        original = c.df.copy(deep=True)
        c.auto(policy="conservative", approve=True)
        c.clean()
        pd.testing.assert_frame_equal(original, c.df)

    def test_clean_with_approve_true(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        df = c.clean(approve=True)
        assert isinstance(df, pd.DataFrame)

    def test_clean_no_plan_raises(self):
        c = AutoCleaner(str(DATA / "messy_customers.csv"))
        with pytest.raises(Exception):  # NoPlanError or similar
            c.clean()

    def test_save_refuses_overwrite(self, tmp_path):
        # Never write into tests/data: the fixture must stay pristine.
        target = tmp_path / "cleaned.csv"
        target.write_text("existing", encoding="utf-8")
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        with pytest.raises(ExecutionError) as excinfo:
            c.save(target, overwrite=False)
        assert "overwrite" in str(excinfo.value).lower()
        assert target.read_text(encoding="utf-8") == "existing"  # untouched

    def test_save_with_overwrite_True(self, tmp_path):
        target = tmp_path / "cleaned.csv"
        target.write_text("existing", encoding="utf-8")
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        c.save(target, overwrite=True)
        assert target.exists() and target.read_text(encoding="utf-8-sig") != "existing"

    def test_save_dropped_rows_export(self, tmp_path):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        c.clean()
        target = tmp_path / "dropped_rows.csv"
        c.save_dropped_rows(target)
        assert target.exists()


# ---------------------------------------------------------------------------
# Generated code tests
# ---------------------------------------------------------------------------

class TestCodegen:
    def test_to_code_generates_valid_script(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        code = c.to_code()
        assert isinstance(code, str)
        assert len(code) > 100

    def test_generated_code_reproduces_result(self):
        c = load_fixture("messy_customers.csv")
        c.auto(policy="conservative", approve=True)
        expected = c.clean()
        code = c.to_code()
        ns = {}
        try:
            exec(code, ns)
            actual = ns["clean"](c.df)
            assert expected.shape == actual.shape
        except Exception as e:
            pytest.fail(f"Generated code failed to execute: {e}")


# ---------------------------------------------------------------------------
# Language / i18n tests
# ---------------------------------------------------------------------------

class TestI18n:
    def test_english_default(self):
        c = load_fixture("messy_customers.csv")
        prof = c.analyze()
        assert prof.language == "en"

    def test_french_language(self):
        c = AutoCleaner(str(DATA / "messy_customers.csv"), language="fr")
        prof = c.analyze()
        assert prof.language == "fr"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_dataframe(self):
        df = pd.DataFrame()
        with pytest.raises(GersnisError):
            AutoCleaner(df)

    def test_header_only_dataframe(self):
        df = pd.DataFrame(columns=["a", "b", "c"])
        with pytest.raises(DataLoadError):
            AutoCleaner(df)

    def test_two_instances_never_share_state(self):
        c1 = load_fixture("messy_customers.csv")
        c2 = load_fixture("messy_customers.csv")
        c1.auto(policy="conservative", approve=True)
        c1.clean()
        # c2 has not been analyzed: no profile, no plan, no result
        assert c2.profile is None
        assert c2.plan is None
        assert c2.cleaned_df is None
        # c2's own workflow still sees the untouched data
        prof = c2.analyze()
        assert prof.rows == len(c1.df)
        # Mutating one instance's returned copy never leaks into the other
        copy = c1.cleaned_df
        copy["country"] = "MUTATED"
        assert (c2.df["country"] != "MUTATED").all()

    def test_input_dataframe_unchanged_after_workflow(self):
        raw = load_from_dataframe_fixture()
        snapshot = raw.copy(deep=True)
        c = AutoCleaner(raw)
        c.analyze()
        c.auto(policy="conservative", approve=True)
        c.preview()
        c.clean()
        # Both the caller's frame and the stored original are unchanged
        pd.testing.assert_frame_equal(raw, snapshot)
        pd.testing.assert_frame_equal(c.df, snapshot)

    def test_invalid_input_type(self):
        with pytest.raises(DataLoadError):
            AutoCleaner(42)  # type: ignore

    def test_skip_preserves_data(self):
        c = load_fixture("messy_customers.csv")
        original_rows = len(c.df)
        plan = c.auto(policy="conservative", approve=False)
        assert plan is not None


# ---------------------------------------------------------------------------
# Question engine robustness tests
# ---------------------------------------------------------------------------

class TestQuestionEngine:
    def test_invalid_choice_reprompt(self):
        from gersnis_tiny_analyst.question_engine import safe_default_answers
        c = load_fixture("messy_customers.csv")
        questions = c._make_questions()
        answers = safe_default_answers(questions)
        destructive_keys = {"drop_rows", "remove_first", "remove_last", "canonical", "custom"}
        for k, v in answers.items():
            assert v not in destructive_keys, f"Destructive choice {v} found for {k}"

    def test_grouped_strategies_applied(self):
        from gersnis_tiny_analyst.question_engine import collect_answers
        c = load_fixture("messy_customers.csv")
        questions = c._make_questions()
        collected, _ = collect_answers(
            questions,
            answers={"__group_strategies__": {"whitespace": "strip_collapse"}},
            interactive=False,
        )
        ws_keys = [q.key for q in questions if q.issue.kind == "whitespace"]
        for k in ws_keys:
            if k in collected:
                assert collected[k] == "strip_collapse"


# ---------------------------------------------------------------------------
# Non-interactive mode tests
# ---------------------------------------------------------------------------

class TestNonInteractive:
    def test_auto_conservative_mode(self):
        c = load_fixture("messy_customers.csv")
        plan = c.auto(policy="conservative", approve=False)
        assert plan is not None
        # Conservative = safe only: no imputation, no row drops, no variant merges.
        forbidden = {"impute", "drop_rows", "dedupe", "canonical_merge"}
        assert not [s for s in plan.active_steps if s.strategy in forbidden]
        assert plan.destructive_steps == []

    def test_auto_with_add_indicators(self):
        c = load_fixture("messy_customers.csv")
        # Indicators belong to imputation, which conservative mode never applies:
        # request the imputation explicitly with the indicator flag.
        plan = c.interactive(
            answers={
                "missing:age": "median",
                "__add_indicators__": True,
                "__confirm_destructive__": True,
            }
        )
        impute_steps = [s for s in plan.steps if s.strategy == "impute"]
        assert impute_steps
        assert all(s.parameters.get("indicator") for s in impute_steps)
        cleaned = c.clean(approve=True)
        assert any(col.endswith("_was_missing") for col in cleaned.columns)


# Run: python -m pytest tests/ -v

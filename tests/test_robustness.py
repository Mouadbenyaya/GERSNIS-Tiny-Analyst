"""Robustness tests: schema drift, idempotency, fingerprints, plan validation,
transactional execution, malformed CSV, unicode and empty-frame limits."""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from gersnis_tiny_analyst import AutoCleaner, CleaningPlan, PlanStep
from gersnis_tiny_analyst import strategies
from gersnis_tiny_analyst.exceptions import (
    ApprovalError,
    DataLoadError,
    DuplicateColumns,
    ExecutionError,
    GersnisError,
    PlanError,
)
from gersnis_tiny_analyst.executor import execute_plan
from gersnis_tiny_analyst.utils import file_sha256, normalize_key, schema_signature

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "messy_customers.csv"


def fixture_cleaner() -> AutoCleaner:
    return AutoCleaner(str(FIXTURE), key_columns=[["email"]])


def fixture_df() -> pd.DataFrame:
    from gersnis_tiny_analyst.loaders import load_csv

    return load_csv(FIXTURE).df


def saved_plan() -> CleaningPlan:
    cleaner = fixture_cleaner()
    cleaner.auto(policy="conservative", approve=True)
    return cleaner.plan


# ---------------------------------------------------------------------------
# A. Schema validation & drift
# ---------------------------------------------------------------------------

class TestSchemaDrift:
    def test_missing_column_always_refused(self):
        plan = saved_plan()
        df = fixture_df().drop(columns=["notes"])
        cleaner = AutoCleaner(df)
        with pytest.raises(PlanError, match="notes"):
            cleaner.apply_plan(plan)

    def test_extra_column_is_not_an_error(self):
        plan = saved_plan()
        df = fixture_df()
        df["loyalty_points"] = "7"
        cleaner = AutoCleaner(df)
        with pytest.warns(UserWarning, match="New columns"):
            cleaner.apply_plan(plan)

    def test_extra_column_is_not_an_error_even_in_strict_mode(self):
        plan = saved_plan()
        df = fixture_df()
        df["loyalty_points"] = "7"
        cleaner = AutoCleaner(df)
        with pytest.warns(UserWarning, match="New columns"):
            result = cleaner.apply_plan(plan, strict=True)
        assert result is not None

    def test_dtype_change_warns_without_strict(self):
        source = AutoCleaner(pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}))
        plan = source.auto(policy="conservative", approve=True)
        renewed = AutoCleaner(pd.DataFrame({"x": ["1", "2", "3"], "y": ["a", "b", "c"]}))
        with pytest.warns(UserWarning):
            renewed.apply_plan(plan)

    def test_dtype_change_refused_in_strict_mode(self):
        source = AutoCleaner(pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}))
        plan = source.auto(policy="conservative", approve=True)
        renewed = AutoCleaner(pd.DataFrame({"x": ["1", "2", "3"], "y": ["a", "b", "c"]}))
        with pytest.raises(PlanError, match="Strict mode"):
            renewed.apply_plan(plan, strict=True)

    def test_schema_signature_stable_across_refresh(self):
        c1 = fixture_cleaner()
        c2 = AutoCleaner(str(DATA / "messy_customers_next_month.csv"), key_columns=[["email"]])
        assert c1.schema_signature == c2.schema_signature

    def test_schema_signature_differs_when_schema_differs(self):
        c1 = fixture_cleaner()
        c2 = AutoCleaner(fixture_df().drop(columns=["notes"]))
        assert c1.schema_signature != c2.schema_signature

    def test_schema_signature_ignores_data(self):
        sig = lambda cols, dt: schema_signature(cols, dt)  # noqa: E731
        assert sig(["a", "b"], {"a": "string", "b": "Int64"}) == sig(
            ["b", "a"], {"a": "string", "b": "Int64"}
        )
        assert sig(["a"], {"a": "string"}) != sig(["a"], {"a": "Int64"})


# ---------------------------------------------------------------------------
# B. Idempotency
# ---------------------------------------------------------------------------

class TestIdempotency:
    def test_plan_is_idempotent_on_its_own_output(self):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        first = cleaner.clean()
        second = execute_plan(first, cleaner.plan, require_approval=True).df
        pd.testing.assert_frame_equal(first, second)

    def test_strip_is_idempotent(self):
        df = pd.DataFrame({"x": [" a ", "b  ", " c"]})
        strategies.strip_text(df, "x")
        info = strategies.strip_text(df, "x")
        assert info["affected"] == 0
        assert df["x"].tolist() == ["a", "b", "c"]

    def test_collapse_is_idempotent(self):
        df = pd.DataFrame({"x": ["a   b", " c  d "]})
        strategies.collapse_spaces(df, "x")
        info = strategies.collapse_spaces(df, "x")
        assert info["affected"] == 0

    def test_disguised_conversion_is_idempotent(self):
        df = pd.DataFrame({"x": ["N/A", "1", "?"]})
        strategies.disguised_to_na(df, "x", ["N/A", "?"])
        info = strategies.disguised_to_na(df, "x", ["N/A", "?"])
        assert info["affected"] == 0

    def test_canonical_merge_is_idempotent(self):
        df = pd.DataFrame({"x": ["France", "FRANCE", "france"]})
        groups = [{"key": "france", "canonical": "France"}]
        strategies.canonical_merge(df, "x", groups)
        info = strategies.canonical_merge(df, "x", groups)
        assert info["affected"] == 0
        assert df["x"].tolist() == ["France"] * 3

    def test_type_conversion_is_idempotent(self):
        for to in ("int", "float"):
            df = pd.DataFrame({"x": ["1", "2", "3"]})
            strategies.convert_numeric(df, "x", to=to)
            once = df.copy()
            strategies.convert_numeric(df, "x", to=to)
            pd.testing.assert_frame_equal(once, df)

    def test_impute_is_idempotent(self):
        for method in ("median", "mode", "constant"):
            df = pd.DataFrame({"x": [1.0, None, 3.0]})
            strategies.impute(df, "x", method=method, value="Unknown")
            once = df.copy()
            info = strategies.impute(df, "x", method=method, value="Unknown")
            assert info["affected"] == 0
            pd.testing.assert_frame_equal(once, df)

    def test_dedupe_is_idempotent(self):
        df = pd.DataFrame({"x": [1, 1, 2]})
        kept, _ = strategies.dedupe(df, subset=None, keep="first", reason="duplicate")
        kept2, dropped2 = strategies.dedupe(kept, subset=None, keep="first", reason="duplicate")
        assert len(dropped2) == 0
        pd.testing.assert_frame_equal(kept, kept2)


# ---------------------------------------------------------------------------
# D. Source integrity & fingerprinting
# ---------------------------------------------------------------------------

class TestFingerprint:
    def test_plan_records_source_hash(self):
        plan = saved_plan()
        assert plan.source_sha256 == file_sha256(FIXTURE)
        assert plan.source_size == FIXTURE.stat().st_size
        assert plan.source_rows == 206
        assert plan.schema_signature is not None

    def test_same_file_emits_no_content_change_warning(self):
        plan = saved_plan()
        cleaner = fixture_cleaner()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cleaner.apply_plan(plan)
        assert not [w for w in caught if "content changed" in str(w.message).lower()]

    def test_changed_file_warns_but_still_runs(self, tmp_path):
        plan = saved_plan()
        text = FIXTURE.read_text(encoding="cp1252")
        modified = text.replace("user1@example.com", "someone.else@example.com", 1)
        assert modified != text
        target = tmp_path / "customers.csv"
        target.write_text(modified, encoding="cp1252")

        cleaner = AutoCleaner(str(target), key_columns=[["email"]])
        with pytest.warns(UserWarning, match="content changed"):
            cleaner.apply_plan(plan)
        # Content change alone is a refresh, not a schema error: strict passes.
        with pytest.warns(UserWarning, match="content changed"):
            cleaner.apply_plan(plan, strict=True)

    def test_fingerprint_survives_json_roundtrip(self, tmp_path):
        plan = saved_plan()
        path = tmp_path / "plan.json"
        plan.to_json(path)
        reloaded = CleaningPlan.from_json(path)
        assert reloaded.source_sha256 == plan.source_sha256
        assert reloaded.schema_signature == plan.schema_signature
        assert reloaded.source_dtypes == plan.source_dtypes

    def test_dataframe_source_has_no_file_hash(self):
        cleaner = AutoCleaner(pd.DataFrame({"x": [" a ", "b"]}))
        plan = cleaner.auto(policy="conservative", approve=True)
        assert plan.source_sha256 is None
        assert plan.source_path is None
        assert plan.schema_signature is not None


# ---------------------------------------------------------------------------
# E. CleaningPlan reliability
# ---------------------------------------------------------------------------

def step(**kwargs) -> PlanStep:
    base = dict(id="s", column="x", issue="missing", strategy="impute",
                parameters={"method": "median"}, approved=True, destructive=True)
    base.update(kwargs)
    return PlanStep(**base)


class TestPlanValidation:
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(strategy="bogus"), "Unknown strategy"),
            (dict(strategy="impute", column=None), "requires a column"),
            (dict(parameters={"method": "mediann"}), "impute requires method"),
            (dict(strategy="dedupe", parameters={"keep": "middle"}, destructive=True), "keep"),
            (dict(strategy="convert_int", destructive=False, parameters={"decimal": ";"}), "decimal"),
            (dict(destructive=False), "must be flagged destructive"),
        ],
    )
    def test_invalid_steps_are_rejected(self, kwargs, match):
        with pytest.raises(ValidationError, match=match):
            step(**kwargs)

    def test_destructive_cannot_be_smuggled_as_safe(self):
        with pytest.raises(ValidationError):
            PlanStep(id="d", column=None, issue="exact_duplicates",
                     strategy="dedupe", parameters={"keep": "first"}, destructive=False)

    def _plan(self, steps) -> CleaningPlan:
        return CleaningPlan(source_columns=["x", "y"], steps=steps)

    def test_strategy_issue_mismatch_rejected(self):
        plan = self._plan([
            PlanStep(id="a", column="x", issue="missing", strategy="strip", approved=True),
        ])
        with pytest.raises(PlanError, match="does not match issue"):
            plan.check()

    def test_double_impute_rejected(self):
        plan = self._plan([step(id="a"), step(id="b")])
        with pytest.raises(PlanError, match="imputed twice"):
            plan.check()

    def test_impute_and_drop_on_same_column_rejected(self):
        plan = self._plan([
            step(id="a"),
            step(id="b", strategy="drop_rows", issue="missing", parameters={}),
        ])
        with pytest.raises(PlanError, match="impute and drop"):
            plan.check()

    def test_contradictory_conversions_rejected(self):
        plan = self._plan([
            PlanStep(id="a", column="x", issue="numeric_as_text", strategy="convert_int", approved=True),
            PlanStep(id="b", column="x", issue="numeric_as_text", strategy="convert_float", approved=True),
        ])
        with pytest.raises(PlanError, match="contradictory conversions"):
            plan.check()

    def test_duplicate_step_rejected(self):
        plan = self._plan([
            step(id="a"),
            step(id="b"),
        ])
        with pytest.raises(PlanError):
            plan.check()

    def test_step_column_must_exist_in_data(self):
        plan = self._plan([step(id="a", column="unknown")])
        with pytest.raises(PlanError, match="not in the data"):
            plan.check(df=pd.DataFrame({"x": [1]}))

    def test_dedupe_subset_must_exist(self):
        plan = self._plan([
            PlanStep(id="a", column=None, issue="exact_duplicates", strategy="dedupe",
                     parameters={"subset": ["ghost"], "keep": "first"}, approved=True,
                     destructive=True),
        ])
        with pytest.raises(PlanError, match="dedupe subset"):
            plan.check(df=pd.DataFrame({"x": [1]}))

    def test_unapproved_plan_cannot_be_cleaned(self):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=False)
        with pytest.raises(ApprovalError):
            cleaner.clean()

    def test_unapproved_destructive_step_never_executes(self):
        plan = self._plan([step(id="a")])
        plan.steps[0].approved = False
        with pytest.raises(Exception):  # executor refuses
            execute_plan(pd.DataFrame({"x": [1.0, None]}), plan, require_approval=True)


# ---------------------------------------------------------------------------
# F. Transactional execution
# ---------------------------------------------------------------------------

class TestTransactional:
    def test_failed_step_keeps_original_and_no_result(self, monkeypatch):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        original = cleaner.df.copy(deep=True)

        def boom(df, column):
            raise RuntimeError("injected failure")

        monkeypatch.setattr(strategies, "strip_text", boom)
        with pytest.raises(ExecutionError) as excinfo:
            cleaner.clean()
        error = excinfo.value
        assert error.step_index is not None
        assert error.strategy == "strip"
        assert error.column is not None
        assert "injected failure" in str(error)
        # No partial result, no cleaned frame, original intact.
        assert cleaner.cleaned_df is None
        assert cleaner.dropped_rows is None
        pd.testing.assert_frame_equal(original, cleaner.df)

    def test_failed_run_discards_previous_result(self, monkeypatch):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        cleaner.clean()
        assert cleaner.cleaned_df is not None

        def boom(df, column):
            raise RuntimeError("injected failure")

        monkeypatch.setattr(strategies, "strip_text", boom)
        with pytest.raises(ExecutionError):
            cleaner.clean()
        assert cleaner.cleaned_df is None  # stale result is not served

    def test_preview_matches_clean(self):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        preview = cleaner.preview()
        cleaned = cleaner.clean()
        pd.testing.assert_frame_equal(preview.result.df, cleaned)


# ---------------------------------------------------------------------------
# Malformed CSV
# ---------------------------------------------------------------------------

class TestMalformedCsv:
    def test_ragged_row_with_extra_fields_is_a_clear_error(self, tmp_path):
        path = tmp_path / "ragged.csv"
        path.write_text("a,b,c\n1,2,3\n4,5,6,7\n", encoding="utf-8")
        with pytest.raises(DataLoadError, match="Malformed CSV"):
            AutoCleaner(str(path))

    def test_unclosed_quote_is_a_clear_error(self, tmp_path):
        path = tmp_path / "quote.csv"
        path.write_text('a,b,c\n"1,2,3\n4,5,6\n', encoding="utf-8")
        with pytest.raises(DataLoadError, match="Malformed CSV"):
            AutoCleaner(str(path))

    def test_short_rows_are_padded_with_empty_values(self, tmp_path):
        path = tmp_path / "short.csv"
        path.write_text("a,b,c\n1,2\n4,5,6\n", encoding="utf-8")
        cleaner = AutoCleaner(str(path))
        assert cleaner.df.shape == (2, 3)
        assert cleaner.df["c"].tolist() == ["", "6"]

    def test_single_column_file(self, tmp_path):
        path = tmp_path / "one.csv"
        path.write_text("a\n1\n2\n", encoding="utf-8")
        assert AutoCleaner(str(path)).df.shape == (2, 1)

    def test_bom_and_crlf(self, tmp_path):
        path = tmp_path / "bom.csv"
        path.write_bytes("\ufeffa;b\r\n1;2\r\n".encode("utf-8"))
        cleaner = AutoCleaner(str(path))
        assert cleaner.df.columns.tolist() == ["a", "b"]
        assert cleaner.df.shape == (1, 2)

    def test_wrong_sep_override_is_honest(self, tmp_path):
        # Explicit override wins over detection: one column named 'a;b'.
        path = tmp_path / "semi.csv"
        path.write_text("a;b\n1;2\n", encoding="utf-8")
        cleaner = AutoCleaner(str(path), sep=",")
        assert cleaner.df.columns.tolist() == ["a;b"]


# ---------------------------------------------------------------------------
# Unicode & European encodings
# ---------------------------------------------------------------------------

class TestUnicode:
    def test_latin1_only_bytes(self, tmp_path):
        from gersnis_tiny_analyst.loaders import detect_encoding

        path = tmp_path / "latin1.csv"
        # 0x81 is undefined in cp1252 (and invalid in utf-8) but valid in latin-1.
        content = "name;city\nAndré;Besançon\n".encode("latin-1") + b"x;\x81\n"
        path.write_bytes(content)
        with pytest.raises(UnicodeDecodeError):
            content.decode("cp1252")
        assert detect_encoding(path) == "latin-1"

    def test_cp1252_accents(self):
        cleaner = fixture_cleaner()
        assert cleaner._loaded.encoding == "cp1252"
        assert "José Dubois" in cleaner.df["full_name"].tolist()

    def test_combining_accents_are_folded_together(self):
        keys = normalize_key(pd.Series(["é", "e\u0301", "É", "E\u0301"]))
        assert keys.nunique() == 1
        assert keys.iloc[0] == "e"

    def test_normalize_key_matches_reference_implementation(self):
        def reference(s: pd.Series) -> pd.Series:
            text = s.astype("string").str.strip()
            text = text.str.replace(r"\s+", " ", regex=True)
            text = text.str.normalize("NFKD")
            marks = "[" + chr(0x300) + "-" + chr(0x36F) + "]"
            text = text.str.replace(marks, "", regex=True)
            return text.str.casefold()

        values = pd.Series(
            ["Straße", "STRASSE", "İstanbul", "istanbul", "ǅungla", "ﬃ",
             "Frañce", " france  ", "FRANCE", "café ☕", "CAFÉ  ☕"]
        )
        pd.testing.assert_series_equal(
            normalize_key(values).reset_index(drop=True),
            reference(values).reset_index(drop=True),
        )

    def test_emoji_and_unicode_column_names(self):
        df = pd.DataFrame({"prénom": [" José "], "vile ☕": ["Paris"]})
        cleaner = AutoCleaner(df)
        cleaned = cleaner.clean(approve=True) if cleaner.auto(approve=True).steps else cleaner.df
        assert list(cleaned.columns) == ["prénom", "vile ☕"]
        assert cleaned["prénom"].tolist() == ["José"]


# ---------------------------------------------------------------------------
# Empty / boundary DataFrames
# ---------------------------------------------------------------------------

class TestEmptyFrames:
    def test_no_columns(self):
        with pytest.raises(GersnisError):
            AutoCleaner(pd.DataFrame())

    def test_columns_but_no_rows(self):
        with pytest.raises(GersnisError):
            AutoCleaner(pd.DataFrame(columns=["a", "b"]))

    def test_single_row(self):
        cleaner = AutoCleaner(pd.DataFrame({"a": [" 1 "], "b": ["x"]}))
        assert cleaner.analyze().rows == 1

    def test_duplicate_columns_dataframe(self):
        df = pd.DataFrame([[1, 2, 3]], columns=["a", "a", "b"])
        with pytest.raises(DuplicateColumns):
            AutoCleaner(df)

    def test_one_all_null_column_is_allowed_if_others_have_data(self):
        df = pd.DataFrame({"a": [None, None], "b": ["1", "2"]})
        cleaner = AutoCleaner(df)
        assert cleaner.analyze().issues  # constant/missing reported, no crash

    def test_constant_numeric_text_column_does_not_crash_analysis(self):
        # Regression: skew() of a constant column returns pd.NA on recent
        # pandas versions; float(pd.NA) used to raise TypeError.
        df = pd.DataFrame(
            {"loyalty_points": ["7"] * 10, "id": [f"{i:03d}" for i in range(10)]}
        )
        cleaner = AutoCleaner(df)
        profile = cleaner.analyze()
        assert any(i.kind == "constant" and i.column == "loyalty_points" for i in profile.issues)


# ---------------------------------------------------------------------------
# Public API error paths and interactive branches
# ---------------------------------------------------------------------------

class TestErrorPaths:
    def test_save_before_clean(self, tmp_path):
        cleaner = fixture_cleaner()
        with pytest.raises(ExecutionError, match="clean"):
            cleaner.save(tmp_path / "out.csv")

    def test_save_dropped_rows_before_clean(self, tmp_path):
        cleaner = fixture_cleaner()
        with pytest.raises(ExecutionError):
            cleaner.save_dropped_rows(tmp_path / "dropped.csv")

    def test_save_dropped_rows_refuses_overwrite(self, tmp_path):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        cleaner.clean()
        target = tmp_path / "dropped.csv"
        target.write_text("existing", encoding="utf-8")
        with pytest.raises(ExecutionError, match="overwrite"):
            cleaner.save_dropped_rows(target)

    def test_report_before_clean(self):
        cleaner = fixture_cleaner()
        with pytest.raises(ExecutionError):
            cleaner.report()

    def test_to_code_before_plan(self):
        from gersnis_tiny_analyst.exceptions import NoPlanError

        cleaner = fixture_cleaner()
        with pytest.raises(NoPlanError):
            cleaner.to_code()

    def test_invalid_language(self):
        with pytest.raises(GersnisError):
            AutoCleaner(str(FIXTURE), language="xx")

    def test_invalid_policy(self):
        cleaner = fixture_cleaner()
        with pytest.raises(GersnisError):
            cleaner.auto(policy="aggressive")

    def test_interactive_with_no_issues(self):
        messages: list[str] = []
        names = ["Alice", "Bob", "Cara", "Dan", "Eve", "Finn"]
        cleaner = AutoCleaner(pd.DataFrame({"name": names, "city": names}))
        plan = cleaner.interactive(output_fn=messages.append)
        assert plan.steps == []
        assert any("No issues" in m for m in messages)

    def test_interactive_indicator_prompt(self):
        df = pd.DataFrame(
            {"age": [1.0, None, 3.0, 3.0, 4.0, 4.0, 5.0], "id": list("abcdefg")}
        )
        cleaner = AutoCleaner(df)
        replies = iter(["n", "", "y", "y"])  # defaults?, median, confirm, indicator
        plan = cleaner.interactive(input_fn=lambda prompt: next(replies))
        step = next(s for s in plan.steps if s.strategy == "impute")
        assert step.parameters["indicator"] == "age_was_missing"
        cleaned = cleaner.clean()
        assert "age_was_missing" in cleaned.columns

    def test_auto_add_indicators_flag(self):
        cleaner = fixture_cleaner()
        plan = cleaner.auto(policy="conservative", add_indicators=True)
        assert plan is not None

    def test_apply_plan_missing_column_from_source_columns(self):
        plan = saved_plan()
        ghost = plan.model_copy(deep=True)
        ghost.source_columns = ghost.source_columns + ["ghost_column"]
        cleaner = fixture_cleaner()
        with pytest.warns(UserWarning, match="ghost_column"):
            with pytest.raises(PlanError, match="ghost_column"):
                cleaner.apply_plan(ghost)

    def test_apply_plan_warns_on_row_count_change(self):
        plan = saved_plan()
        truncated = fixture_df().head(20)
        cleaner = AutoCleaner(truncated)
        with pytest.warns(UserWarning, match="Row count changed"):
            cleaner.apply_plan(plan)

    def test_apply_plan_warns_when_target_column_changed(self):
        plan = saved_plan()
        df = fixture_df()
        df["age"] = "not a number"
        cleaner = AutoCleaner(df)
        with pytest.warns(UserWarning, match="significantly changed"):
            cleaner.apply_plan(plan)

    def test_strict_refuses_when_target_column_changed(self):
        plan = saved_plan()
        df = fixture_df()
        df["age"] = "not a number"
        cleaner = AutoCleaner(df)
        with pytest.raises(PlanError, match="Strict mode"):
            cleaner.apply_plan(plan, strict=True)

    def test_warnings_property_after_clean(self):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        cleaner.clean()
        assert isinstance(cleaner.warnings, list)

    def test_preview_properties(self):
        cleaner = fixture_cleaner()
        cleaner.auto(policy="conservative", approve=True)
        preview = cleaner.preview()
        assert preview.rows_before == len(cleaner.df)
        assert preview.rows_after == len(preview.result.df)
        assert isinstance(preview.dropped_rows, pd.DataFrame)

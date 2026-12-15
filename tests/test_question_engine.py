"""Focused tests for the question engine.

Required behavior:
* every option that imputes, drops rows or merges variants is destructive;
* safe_default_answers never selects a destructive option;
* invalid input re-prompts (bounded retries) and then skips safely.
"""

from __future__ import annotations

import pandas as pd
import pytest

from gersnis_tiny_analyst import AutoCleaner
from gersnis_tiny_analyst.exceptions import GersnisError
from gersnis_tiny_analyst.question_engine import (
    Question,
    build_questions,
    collect_answers,
    safe_default_answers,
)

DESTRUCTIVE_KEYS = {
    "mean",
    "median",
    "mode",
    "constant",
    "drop_rows",
    "remove_first",
    "remove_last",
    "canonical",
    "custom",
}


AGE = ["12", "?", "30", "30", "40", "40", "50", "50"]


def make_questions() -> list[Question]:
    df = pd.DataFrame(
        {
            "age": AGE,
            "segment": ["Retail", "retail", "N/A", "RETAIL", "Retail", "Retail", "Retail", "Retail"],
            "name": ["  a  b ", "a b", "c", "d", "e", "f", "g", "h"],
        }
    )
    cleaner = AutoCleaner(df)
    profile = cleaner.analyze()
    return build_questions(profile)


class TestDestructiveFlags:
    def test_every_imputing_dropping_merging_option_is_destructive(self):
        questions = make_questions()
        seen = set()
        for question in questions:
            for option in question.options:
                if option.key in DESTRUCTIVE_KEYS:
                    seen.add(option.key)
                    assert option.destructive, (
                        f"{question.key}: option {option.key!r} must be destructive"
                    )
        # The fixture must actually exercise these option families.
        assert {"median", "constant", "canonical"} <= seen

    def test_non_destructive_options_are_not_flagged(self):
        questions = make_questions()
        for question in questions:
            for option in question.options:
                if option.key in {"strip", "strip_collapse", "disguised_to_na", "leave", "skip"}:
                    assert not option.destructive

    def test_safe_default_answers_never_select_destructive(self):
        questions = make_questions()
        answers = safe_default_answers(questions)
        by_key = {q.key: q for q in questions}
        for key, choice in answers.items():
            option = next(o for o in by_key[key].options if o.key == choice)
            assert not option.destructive, f"safe default {choice!r} for {key} is destructive"

    def test_safe_default_answers_skip_destructive_defaults(self):
        # A missing column recommends median (destructive): it must be omitted.
        questions = make_questions()
        missing_questions = [q for q in questions if q.issue.kind == "missing"]
        assert missing_questions
        answers = safe_default_answers(questions)
        for question in missing_questions:
            if question.default_key in DESTRUCTIVE_KEYS:
                assert question.key not in answers


class TestInvalidInput:
    def test_invalid_input_reprompts_then_skips_safely(self):
        # A single whitespace question keeps the script simple.
        df = pd.DataFrame({"name": [" a ", " b ", "c", "d"]})
        cleaner = AutoCleaner(df)
        questions = build_questions(cleaner.analyze())
        name_questions = [q for q in questions if q.issue.column == "name"]
        assert name_questions
        questions = name_questions[:1]

        prompts: list[str] = []
        replies = iter(["n", "bogus", "bogus", "bogus", "bogus"])  # n = decline defaults
        collected, interrupted = collect_answers(
            questions,
            input_fn=lambda prompt: next(replies),
            output_fn=prompts.append,
            interactive=True,
            max_retries=3,
        )
        assert not interrupted
        assert collected[questions[0].key] == "skip"
        assert sum("Invalid choice" in p for p in prompts) == 4
        assert any("Too many invalid answers" in p for p in prompts)

    def test_valid_answer_after_invalid_is_accepted(self):
        df = pd.DataFrame({"name": [" a ", " b ", "c", "d"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.column == "name"][:1]
        replies = iter(["n", "bogus", "strip", "n"])  # defaults?, invalid, valid, group?
        collected, interrupted = collect_answers(
            questions,
            input_fn=lambda prompt: next(replies),
            output_fn=lambda msg: None,
            interactive=True,
            max_retries=3,
        )
        assert not interrupted
        assert collected[questions[0].key] == "strip"

    def test_keyboard_interrupt_keeps_partial_answers(self):
        df = pd.DataFrame({"name": [" a ", " b ", "c", "d"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.column == "name"][:1]
        calls = iter(["n"])

        def interrupting(prompt: str) -> str:
            try:
                return next(calls)
            except StopIteration:
                raise KeyboardInterrupt

        collected, interrupted = collect_answers(
            questions,
            input_fn=interrupting,
            output_fn=lambda msg: None,
            interactive=True,
        )
        assert interrupted
        # Nothing was recorded for the interrupted question, nothing crashed.
        assert collected.get(questions[0].key) is None

    def test_destructive_choice_requires_confirmation(self):
        df = pd.DataFrame({"age": AGE})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "missing"][:1]
        assert questions and questions[0].default_key in DESTRUCTIVE_KEYS
        # choose the destructive default, then refuse the confirmation
        replies = iter(["n", "", "n", "n"])
        collected, _ = collect_answers(
            questions,
            input_fn=lambda prompt: next(replies),
            output_fn=lambda msg: None,
            interactive=True,
        )
        assert collected[questions[0].key] == "skip"

    def test_destructive_choice_confirmed(self):
        df = pd.DataFrame({"age": AGE})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "missing"][:1]
        replies = iter(["n", "", "y"])
        collected, _ = collect_answers(
            questions,
            input_fn=lambda prompt: next(replies),
            output_fn=lambda msg: None,
            interactive=True,
        )
        assert collected[questions[0].key] == questions[0].default_key

    def test_answers_as_callable(self):
        questions = make_questions()
        collected, _ = collect_answers(
            questions,
            answers=lambda question: "skip",
            interactive=False,
        )
        assert all(v == "skip" for v in collected.values())

    def test_bad_answers_type_raises(self):
        questions = make_questions()
        with pytest.raises(GersnisError):
            collect_answers(questions, answers=42, interactive=False)  # type: ignore[arg-type]

    def test_accept_safe_defaults_shortcut(self):
        df = pd.DataFrame({"name": [" a ", "b", "c", "d"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.column == "name"][:1]
        collected, _ = collect_answers(
            questions,
            input_fn=lambda prompt: "y",  # accept safe defaults
            output_fn=lambda msg: None,
            interactive=True,
        )
        assert collected[questions[0].key] == "strip"

    def test_skip_list_short_circuits_question(self):
        questions = make_questions()
        key = questions[0].key
        collected, _ = collect_answers(
            questions, answers={"__skip__": [key]}, interactive=False
        )
        assert collected[key] == "skip"

    def test_warnings_are_displayed(self):
        df = pd.DataFrame({"notes": [""] * 9 + ["kept"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "missing"]
        assert questions and questions[0].warnings
        output: list[str] = []
        replies = iter(["n", "skip"])
        collect_answers(
            questions[:1],
            input_fn=lambda prompt: next(replies),
            output_fn=output.append,
            interactive=True,
        )
        assert any(w in m for m in output for w in questions[0].warnings)

    def test_keyboard_interrupt_at_defaults_prompt(self):
        questions = make_questions()
        calls = {"n": 0}

        def flaky(prompt: str) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise KeyboardInterrupt
            return "skip"

        collected, interrupted = collect_answers(
            questions, input_fn=flaky, output_fn=lambda msg: None, interactive=True
        )
        assert not interrupted
        assert collected

    def test_grouped_whitespace_decision_from_prompt(self):
        df = pd.DataFrame(
            {"a": [" x ", "y", "z", "w"], "b": [" q ", "r", "s", "t"]}
        )
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "whitespace"]
        assert len(questions) >= 2
        replies = iter(["n", "strip", "y"])
        collected, _ = collect_answers(
            questions[:2],
            input_fn=lambda prompt: next(replies),
            output_fn=lambda msg: None,
            interactive=True,
        )
        assert collected[questions[0].key] == "strip"
        assert collected[questions[1].key] == "strip"

    def test_keyboard_interrupt_at_group_prompt(self):
        df = pd.DataFrame(
            {"a": [" x ", "y", "z", "w"], "b": [" q ", "r", "s", "t"]}
        )
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "whitespace"]
        replies = iter(["n", "strip"])
        calls = {"n": 0}

        def flaky(prompt: str) -> str:
            calls["n"] += 1
            if calls["n"] == 3:  # group prompt
                raise KeyboardInterrupt
            if calls["n"] == 4:  # second question
                return "skip"
            return next(replies)

        collected, _ = collect_answers(
            questions[:2], input_fn=flaky, output_fn=lambda msg: None, interactive=True
        )
        assert collected[questions[0].key] == "strip"
        assert collected[questions[1].key] == "skip"

    def test_keyboard_interrupt_at_destructive_confirmation(self):
        df = pd.DataFrame({"age": AGE})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "missing"][:1]
        replies = iter(["n", ""])  # decline defaults, accept destructive default choice

        def flaky(prompt: str) -> str:
            try:
                return next(replies)
            except StopIteration:
                raise KeyboardInterrupt  # at the confirmation prompt

        collected, _ = collect_answers(
            questions, input_fn=flaky, output_fn=lambda msg: None, interactive=True
        )
        # An interrupted confirmation counts as "no": the destructive step is skipped.
        assert collected[questions[0].key] == "skip"

    def test_keyboard_interrupt_at_custom_value(self):
        df = pd.DataFrame({"country": ["France", "FRANCE", "France", "Germany"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "text_variants"][:1]
        replies = iter(["n", "custom"])

        def flaky(prompt: str) -> str:
            try:
                return next(replies)
            except StopIteration:
                raise KeyboardInterrupt

        collected, interrupted = collect_answers(
            questions, input_fn=flaky, output_fn=lambda msg: None, interactive=True
        )
        assert interrupted
        assert collected[questions[0].key] == "custom"

    def test_programmatic_destructive_answers_downgraded_without_confirmation(self):
        df = pd.DataFrame({"age": AGE})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "missing"][:1]
        key = questions[0].key
        assert questions[0].default_key in DESTRUCTIVE_KEYS
        collected, _ = collect_answers(
            questions,
            answers={key: questions[0].default_key, "__confirm_destructive__": False},
            interactive=False,
        )
        assert collected[key] == "skip"

    def test_mixed_types_question_offers_text_conversion(self):
        df = pd.DataFrame({"code": ["1", "2", "abc", "def", "ghi", "jkl"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "mixed_types"]
        assert questions
        assert [o.key for o in questions[0].options] == ["leave", "to_string", "skip"]

    def test_unknown_issue_kind_falls_back_safely(self):
        from gersnis_tiny_analyst.models import Issue, Profile

        profile = Profile(
            rows=1,
            columns=1,
            column_names=["x"],
            issues=[Issue(id="weird:x", kind="weird", column="x", actionable=True)],
        )
        questions = build_questions(profile)
        assert len(questions) == 1
        assert [o.key for o in questions[0].options] == ["leave", "skip"]

    def test_custom_canonical_value(self):
        df = pd.DataFrame({"country": ["France", "FRANCE", "France", "Germany"]})
        cleaner = AutoCleaner(df)
        questions = [q for q in build_questions(cleaner.analyze()) if q.issue.kind == "text_variants"][:1]
        assert questions
        replies = iter(["n", "custom", "MyCanonical", "y"])
        collected, _ = collect_answers(
            questions,
            input_fn=lambda prompt: next(replies),
            output_fn=lambda msg: None,
            interactive=True,
        )
        assert collected[questions[0].key] == {"choice": "canonical", "value": "MyCanonical"}

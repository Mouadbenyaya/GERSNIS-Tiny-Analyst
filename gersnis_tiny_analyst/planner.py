"""Turn collected answers into a validated :class:`CleaningPlan`."""

from __future__ import annotations

from typing import Any

from . import i18n
from .models import CleaningPlan, Issue, PlanStep, Profile
from .question_engine import Question, _parse_answer
from .utils import schema_signature

# Deterministic execution order.  Rationale (also in executor/codegen/report):
#   0 strip/collapse  -> stable text before token matching
#   1 disguised->NA   -> hidden missing values become real missing values
#   2 text normalize  -> canonical spellings before any value-based handling
#   3 type conversion -> only approved conversions, on clean text
#   4 missing / drop  -> imputation or row removal on final values
#   5 duplicates      -> last, because earlier steps can change row equality
#   6 skipped         -> recorded but never executed
OP_ORDER = {
    "strip": 0,
    "collapse_spaces": 0,
    "disguised_to_na": 1,
    "canonical_merge": 2,
    "case": 2,
    "convert_int": 3,
    "convert_float": 3,
    "convert_string": 3,
    "impute": 4,
    "drop_rows": 4,
    "dedupe": 5,
    "skip": 6,
}


def _reason(issue: Issue, choice: str, lang: str) -> str:
    text = i18n.t(issue.reason_key or "reason_safe_default", lang)
    if issue.recommended and choice != issue.recommended:
        text = f"{text}; {i18n.t('reason_manual', lang)}"
    return text


def _indicator_name(col: str, existing: list[str]) -> str:
    base = f"{col}_was_missing"
    name = base
    i = 1
    while name in existing:
        name = f"{base}_{i}"
        i += 1
    return name


def build_plan(
    profile: Profile,
    answers: dict[str, Any],
    *,
    issues: list[Issue] | None = None,
    questions: list[Question] | None = None,
    disguised_tokens,
    constant_value: str = "Unknown",
    language: str = "en",
    source_path: str | None = None,
    source_sha256: str | None = None,
    source_size: int | None = None,
    encoding: str | None = None,
    sep: str | None = None,
    decimal: str = ".",
) -> CleaningPlan:
    """Build a step-by-step plan from answers (no data is touched)."""
    lang = language
    source_issues = issues if issues is not None else profile.issues
    by_id = {q.key: q for q in (questions or [])}
    steps: list[PlanStep] = []
    notes: list[str] = []

    for issue in source_issues:
        if not issue.actionable:
            continue
        raw = answers.get(issue.id, "skip")
        choice, meta = _parse_answer(raw)
        question = by_id.get(issue.id)
        valid = {o.key for o in question.options} if question else {"skip"}
        if choice not in valid:
            notes.append(
                i18n.t("q_invalid", lang, value=choice, options=", ".join(sorted(valid)))
            )
            choice = "skip"
        q = question
        recommended = q.default_key if q else (issue.recommended or "skip")
        reason = _reason(issue, choice, lang)
        destructive = bool(
            q and any(o.key == choice and o.destructive for o in q.options)
        )
        parameters: dict[str, Any] = {}
        strategy = "skip"
        extra_steps: list[PlanStep] = []

        if choice in {"skip", "leave", "review"}:
            strategy = "skip"
        elif issue.kind == "disguised_missing" and choice == "convert":
            strategy = "disguised_to_na"
            parameters = {"tokens": list(disguised_tokens)}
        elif issue.kind == "whitespace" and choice in {"strip", "strip_collapse"}:
            strategy = "strip"
            if choice == "strip_collapse":
                extra_steps.append(
                    PlanStep(
                        id=f"{issue.id}:collapse",
                        column=issue.column,
                        issue=issue.kind,
                        strategy="collapse_spaces",
                        parameters={},
                        expected_affected_rows=issue.details.get("multiple_internal", issue.count),
                        destructive=False,
                        approved=False,
                        reason=reason,
                    )
                )
        elif issue.kind == "text_variants" and choice in {"canonical", "custom"}:
            strategy = "canonical_merge"
            groups = [dict(g) for g in issue.details.get("groups", [])]
            # The interactive "custom" prompt returns {"choice": "canonical",
            # "value": ...}: honor the value for both spellings.
            custom = meta.get("value")
            if custom is None and choice == "custom" and q is not None:
                custom = q.custom_value
            if custom and groups:
                groups[0]["canonical"] = str(custom)
            parameters = {"groups": groups}
        elif issue.kind == "numeric_as_text" and choice in {"convert_int", "convert_float"}:
            strategy = choice
            parameters = {
                "decimal": issue.details.get("decimal", decimal),
                "thousands": issue.details.get("thousands"),
            }
        elif issue.kind == "mixed_types" and choice == "to_string":
            strategy = "convert_string"
        elif issue.kind == "missing":
            if choice == "drop_rows":
                strategy = "drop_rows"
                parameters = {"reason": f"missing:{issue.column}", "column": issue.column}
            elif choice in {"mean", "median", "mode", "constant"}:
                strategy = "impute"
                parameters = {
                    "method": choice,
                    "value": meta.get("value", constant_value) if choice == "constant" else None,
                    "indicator": _indicator_name(str(issue.column), profile.column_names)
                    if meta.get("indicator") or bool(meta.get("add_indicator"))
                    else None,
                }
                if not issue.details.get("numeric_capable") and choice in {"mean", "median"}:
                    notes.append(
                        i18n.t(
                            "warn_type_conversion_skipped",
                            lang,
                            column=issue.column,
                        )
                    )
                    strategy = "skip"
        elif issue.kind in {"exact_duplicates", "key_duplicates"} and choice in {
            "remove_first",
            "remove_last",
        }:
            strategy = "dedupe"
            subset = issue.details.get("columns") if issue.kind == "key_duplicates" else None
            parameters = {
                "subset": subset,
                "keep": "first" if choice == "remove_first" else "last",
                "reason": "duplicate:" + (",".join(subset) if subset else "exact"),
            }

        steps.append(
            PlanStep(
                id=issue.id,
                column=issue.column,
                issue=issue.kind,
                strategy=strategy,
                parameters=parameters,
                expected_affected_rows=issue.count,
                destructive=destructive,
                # Never pre-approved: approval is an explicit act (see
                # AutoCleaner.interactive / auto(approve=True) / clean(approve=True)).
                approved=False,
                reason=reason,
            )
        )
        steps.extend(extra_steps)

    # Downgrade numeric imputation if the column will not actually be converted.
    converted = {
        s.column for s in steps if s.strategy in {"convert_int", "convert_float"} and not s.is_skip
    }
    for step in steps:
        if step.strategy == "impute" and step.parameters.get("method") in {"mean", "median"}:
            issue = next((i for i in source_issues if i.id == step.id), None)
            if (
                issue is not None
                and not issue.details.get("numeric_capable", False)
                and step.column not in converted
            ):
                notes.append(
                    i18n.t("warn_type_conversion_skipped", lang, column=step.column)
                )
                step.strategy = "skip"
                step.destructive = False

    add_indicators = bool(answers.get("__add_indicators__", False))
    if add_indicators:
        for step in steps:
            if step.strategy == "impute" and not step.parameters.get("indicator"):
                step.parameters["indicator"] = _indicator_name(
                    str(step.column), profile.column_names
                )

    steps.sort(key=lambda s: (OP_ORDER.get(s.strategy, 9), s.id))
    return CleaningPlan(
        source_columns=profile.column_names,
        source_path=source_path,
        source_sha256=source_sha256,
        source_size=source_size,
        source_rows=profile.rows,
        source_dtypes=dict(profile.dtypes),
        schema_signature=schema_signature(profile.column_names, profile.dtypes),
        encoding=encoding,
        sep=sep,
        decimal=decimal,
        language=lang,
        steps=steps,
        notes=notes,
    )

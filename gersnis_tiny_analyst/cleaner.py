"""Public API: :class:`AutoCleaner` orchestrates the whole workflow.

Analyze → Ask → Plan → Preview → Clean → Report.

The input frame is stored once as ``self._original`` and is never written to.
Every operation runs on a private copy produced by :mod:`executor`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from . import codegen, i18n
from .detector import detect_issues
from .exceptions import (
    ApprovalError,
    DataLoadError,
    ExecutionError,
    GersnisError,
    NoPlanError,
    PlanError,
)
from .executor import ExecutionResult, execute_plan
from .loaders import LoadedData, from_dataframe, load_csv
from .models import CleaningPlan, Profile
from .planner import build_plan
from .question_engine import Question, build_questions, collect_answers, safe_default_answers
from .report import Report
from .utils import DEFAULT_DISGUISED_TOKENS, parse_numeric_series, schema_signature

__all__ = ["AutoCleaner", "Preview"]


@dataclass
class Preview:
    """Read-only view of what an approved plan would do."""

    plan: CleaningPlan
    result: ExecutionResult
    language: str = "en"

    @property
    def rows_before(self) -> int:
        return self.result.logs[0].before_rows if self.result.logs else len(self.result.df)

    @property
    def rows_after(self) -> int:
        return len(self.result.df)

    @property
    def dropped_rows(self) -> pd.DataFrame:
        return self.result.dropped

    def __str__(self) -> str:  # pragma: no cover - presentation only
        lang = self.language
        t = lambda k, **kw: i18n.t(k, lang, **kw)  # noqa: E731
        lines = [t("prev_title"), "=" * len(t("prev_title"))]
        if not self.plan.active_steps:
            lines.append(t("prev_no_steps"))
        for log in self.result.logs:
            step = log.step
            flag = t("prev_destructive") if step.destructive else t("prev_safe")
            lines.append(
                f"{log.index:>2}. [{flag}] {step.strategy} on {step.column or '(dataset)'} "
                f"— {log.affected} row(s) ({t('rep_affected')}: {step.expected_affected_rows})"
            )
            if log.before_example is not None or log.after_example is not None:
                lines.append(
                    "    "
                    + t(
                        "prev_before_after",
                        column=step.column,
                        before=log.before_example,
                        after=log.after_example,
                    )
                )
        dropped = len(self.result.dropped)
        lines.append(
            t("prev_dropped", n=dropped, pct=dropped / max(self.rows_before, 1))
        )
        if self.result.warnings:
            lines.append(t("prev_warnings", items="; ".join(self.result.warnings)))
        return "\n".join(lines)


class AutoCleaner:
    """Interactive, human-in-the-loop cleaning of a CSV or DataFrame.

    Parameters
    ----------
    source:
        Path to a CSV file or a pandas DataFrame.
    encoding, sep, decimal:
        Optional loader overrides.  When omitted they are auto-detected and
        stored in the profile/report.
    disguised_tokens:
        Tokens treated as missing *only after explicit approval*.  Matching is
        case- and surrounding-space-insensitive.
    key_columns:
        Optional iterable of column-name sequences, e.g. ``[["email"]]``, for
        key-based duplicate detection.
    language:
        ``"en"`` (default) or ``"fr"``.
    constant_value:
        Default constant offered for categorical imputation.
    """

    def __init__(
        self,
        source: str | Path | pd.DataFrame,
        *,
        encoding: str | None = None,
        sep: str | None = None,
        decimal: str | None = None,
        disguised_tokens=DEFAULT_DISGUISED_TOKENS,
        key_columns=None,
        language: str = "en",
        constant_value: str = "Unknown",
        max_examples: int = 5,
    ) -> None:
        if language not in i18n.SUPPORTED_LANGUAGES:
            raise GersnisError(i18n.t("err_invalid_language", "en", language=language))
        self.language = language
        self.disguised_tokens = tuple(disguised_tokens)
        self.key_columns = [list(cols) for cols in (key_columns or [])]
        self.constant_value = constant_value
        self.max_examples = max_examples
        self._loaded: LoadedData
        if isinstance(source, pd.DataFrame):
            self._loaded = from_dataframe(
                source,
                decimal=decimal,
                disguised_tokens=self.disguised_tokens,
            )
        elif isinstance(source, (str, Path)):
            self._loaded = load_csv(
                source,
                encoding=encoding,
                sep=sep,
                decimal=decimal,
                disguised_tokens=self.disguised_tokens,
            )
        else:
            raise DataLoadError(
                i18n.t("err_invalid_input_type", language, type=type(source).__name__)
            )
        self._original = self._loaded.df  # private; never mutated
        self.profile: Profile | None = None
        self.plan: CleaningPlan | None = None
        self._questions: list[Question] | None = None
        self._result: ExecutionResult | None = None
        self._report: Report | None = None

    # ----- introspection ----------------------------------------------------
    @property
    def df(self) -> pd.DataFrame:
        """A defensive copy of the original, unmodified data."""
        return self._original.copy(deep=True)

    @property
    def cleaned_df(self) -> pd.DataFrame | None:
        return None if self._result is None else self._result.df.copy(deep=True)

    @property
    def dropped_rows(self) -> pd.DataFrame | None:
        return None if self._result is None else self._result.dropped.copy(deep=True)

    @property
    def warnings(self) -> list[str]:
        return list(self._result.warnings) if self._result is not None else []

    # ----- workflow ---------------------------------------------------------
    def analyze(self) -> Profile:
        """Profile the data and detect issues (read-only)."""
        from .detector import build_profile

        self.profile = build_profile(
            self._original,
            source=self._loaded.source,
            encoding=self._loaded.encoding,
            sep=self._loaded.sep,
            decimal=self._loaded.decimal,
            thousands=self._loaded.thousands,
            disguised_tokens=self.disguised_tokens,
            key_columns=self.key_columns,
            language=self.language,
        )
        self.plan = None
        self._questions = None
        self._result = None
        self._report = None
        return self.profile

    def _ensure_profile(self) -> Profile:
        return self.analyze() if self.profile is None else self.profile

    def _make_questions(self) -> list[Question]:
        profile = self._ensure_profile()
        self._questions = build_questions(
            profile,
            language=self.language,
            constant_value=self.constant_value,
        )
        return self._questions

    def _make_plan(self, answers: dict[str, Any], questions: list[Question]) -> CleaningPlan:
        plan = build_plan(
            self._ensure_profile(),
            answers,
            issues=self.profile.issues if self.profile else None,
            questions=questions,
            disguised_tokens=self.disguised_tokens,
            constant_value=self.constant_value,
            language=self.language,
            source_path=self._loaded.source if self._loaded.from_csv else None,
            source_sha256=self._loaded.sha256,
            source_size=self._loaded.size,
            encoding=self._loaded.encoding,
            sep=self._loaded.sep,
            decimal=self._loaded.decimal,
        )
        self.plan = plan
        self._result = None
        self._report = None
        self._questions = questions
        return plan

    def interactive(
        self,
        answers: dict[str, Any] | Callable[[Question], Any] | None = None,
        *,
        input_fn: Callable[[str], str] | None = None,
        output_fn: Callable[[str], None] | None = None,
        max_retries: int = 3,
    ) -> CleaningPlan:
        """Ask only about detected issues and build the plan (no execution).

        With ``answers`` supplied, no prompts are shown: this is the
        non-interactive mode used by tests, CI and scheduled jobs.
        """
        questions = self._make_questions()
        if not questions:
            if output_fn:
                output_fn(i18n.t("err_no_issues", self.language))
            return self._make_plan({}, questions)
        collected, interrupted = collect_answers(
            questions,
            answers=answers,
            input_fn=input_fn,
            output_fn=output_fn,
            language=self.language,
            max_retries=max_retries,
            interactive=answers is None,
        )
        impute_choices = {"mean", "median", "mode", "constant"}
        needs_indicators = any(
            (isinstance(v, dict) and v.get("choice") in impute_choices)
            or (isinstance(v, str) and v in impute_choices)
            for k, v in collected.items()
            if k.startswith("missing:")
        )
        if needs_indicators and answers is None and not interrupted:
            emit = output_fn or print
            ask = input_fn or input
            try:
                reply = ask(i18n.t("q_indicator_prompt", self.language)).strip().lower()
            except (KeyboardInterrupt, EOFError):
                reply = "n"
            collected["__add_indicators__"] = reply in {"y", "yes", "o", "oui"}
        elif isinstance(answers, dict) and "__add_indicators__" in answers:
            collected["__add_indicators__"] = answers["__add_indicators__"]
        plan = self._make_plan(collected, questions)
        # Every step was explicitly answered (destructive ones confirmed) in
        # this dialogue, which is the explicit approval clean() requires.
        plan.approve()
        return plan

    def auto(
        self,
        policy: str = "conservative",
        *,
        approve: bool = False,
        add_indicators: bool = False,
    ) -> CleaningPlan:
        """Build a conservative, non-destructive plan without asking questions.

        ``approve=True`` marks the plan as explicitly approved.  Even then the
        analyst is expected to inspect :meth:`preview` before :meth:`clean`.
        """
        if policy != "conservative":
            raise GersnisError(i18n.t("err_invalid_policy", self.language, policy=policy))
        questions = self._make_questions()
        answers = safe_default_answers(questions)
        if add_indicators:
            answers["__add_indicators__"] = True
        plan = self._make_plan(answers, questions)
        if approve:
            plan.approve()
        return plan

    @property
    def schema_signature(self) -> str:
        """Fingerprint of the current schema (column names + dtypes)."""
        profile = self._ensure_profile()
        return schema_signature(profile.column_names, profile.dtypes)

    def _target_risks(self, plan: CleaningPlan) -> list[str]:
        """Columns whose characteristics changed enough to break their step."""
        risks: list[str] = []
        for step in plan.active_steps:
            if step.column is None or step.column not in self._original.columns:
                continue
            s = self._original[step.column]
            if step.strategy in {"convert_int", "convert_float"} or (
                step.strategy == "impute"
                and step.parameters.get("method") in {"mean", "median"}
            ):
                parsed = parse_numeric_series(
                    s, decimal=self._loaded.decimal, thousands=self._loaded.thousands
                )
                ratio = float(parsed.notna().sum()) / max(int(s.notna().sum()), 1)
                if ratio < 0.5:
                    risks.append(
                        i18n.t(
                            "warn_column_changed",
                            self.language,
                            column=step.column,
                            detail=f"numeric ratio {ratio:.0%}",
                        )
                    )
        return risks

    def apply_plan(
        self,
        plan: CleaningPlan,
        *,
        warn: bool = True,
        strict: bool = False,
    ) -> CleaningPlan:
        """Replay a saved plan on the current data.

        The plan's *schema* must be compatible with the current data; its
        *content* may legitimately differ (monthly refresh).  With
        ``strict=True`` any structural incompatibility raises
        :class:`PlanError`; otherwise it is only warned about.  Missing
        columns always raise (the plan cannot run).  Extra columns are never
        an error, strict or not.
        """
        profile = self._ensure_profile()
        plan.check(df=self._original)

        plan_cols = plan.source_columns or profile.column_names
        missing = [c for c in plan_cols if c not in profile.column_names]
        if missing:
            message = i18n.t("err_plan_missing_columns", self.language, columns=", ".join(missing))
            if warn:
                warnings.warn(message, UserWarning, stacklevel=2)
            raise PlanError(message)

        extra = [c for c in profile.column_names if c not in plan.source_columns]
        type_changes = [
            f"{col}: {plan.source_dtypes.get(col)} -> {profile.dtypes.get(col)}"
            for col in plan.source_columns
            if plan.source_dtypes.get(col)
            and profile.dtypes.get(col)
            and plan.source_dtypes[col] != profile.dtypes[col]
        ]
        schema_changed = (
            plan.schema_signature is not None
            and plan.schema_signature != self.schema_signature
        )
        source_changed = bool(
            plan.source_sha256
            and self._loaded.sha256
            and plan.source_sha256 != self._loaded.sha256
        )
        rows_changed = plan.source_rows is not None and plan.source_rows != profile.rows
        covered = {s.id.split(":collapse")[0] for s in plan.steps}
        new_issues = [
            f"{i.kind}:{i.column or ''}"
            for i in profile.issues
            if i.actionable and i.id not in covered
        ]
        risks = self._target_risks(plan)

        # Strict mode only refuses *structural* incompatibilities, never a
        # refreshed file with new content but a compatible schema.
        if strict and (type_changes or risks):
            message = i18n.t(
                "err_schema_incompatible",
                self.language,
                details="; ".join(type_changes + risks),
            )
            raise PlanError(message)

        if warn:
            if source_changed:
                warnings.warn(
                    i18n.t("warn_source_changed", self.language, path=self._loaded.source),
                    UserWarning,
                    stacklevel=2,
                )
            if rows_changed and not source_changed:
                warnings.warn(
                    i18n.t(
                        "warn_rows_changed",
                        self.language,
                        expected=plan.source_rows,
                        actual=profile.rows,
                    ),
                    UserWarning,
                    stacklevel=2,
                )
            if extra:
                warnings.warn(
                    i18n.t("warn_extra_columns", self.language, columns=", ".join(extra)),
                    UserWarning,
                    stacklevel=2,
                )
            if schema_changed and (type_changes or extra or missing):
                warnings.warn(
                    i18n.t("warn_schema_changed", self.language),
                    UserWarning,
                    stacklevel=2,
                )
            for risk in risks:
                warnings.warn(risk, UserWarning, stacklevel=2)
            if new_issues:
                warnings.warn(
                    i18n.t("warn_new_issues", self.language, issues=", ".join(new_issues)),
                    UserWarning,
                    stacklevel=2,
                )
        self.plan = plan.model_copy(deep=True)
        self._result = None
        self._report = None
        return self.plan

    def preview(self) -> Preview:
        """Simulate the plan on a copy; never modifies the original."""
        if self.plan is None:
            raise NoPlanError(i18n.t("err_no_plan", self.language))
        result = execute_plan(
            self._original, self.plan, language=self.language, require_approval=False
        )
        return Preview(plan=self.plan, result=result, language=self.language)

    def clean(self, approve: bool = False) -> pd.DataFrame:
        """Execute the approved plan on a copy and return the cleaned frame.

        Transactional: if any step fails, :class:`ExecutionError` is raised,
        the original data is intact and no cleaned result is kept (a previous
        result is discarded rather than served stale).
        """
        if self.plan is None:
            raise NoPlanError(i18n.t("err_no_plan", self.language))
        if approve:
            self.plan.approve()
        if not self.plan.all_approved:
            raise ApprovalError(i18n.t("err_approval_required", self.language))
        self.plan.check(df=self._original)
        # Drop any previous result *before* executing: a failed run must never
        # leave a stale or half-cleaned frame available as a valid result.
        self._result = None
        self._report = None
        result = execute_plan(
            self._original, self.plan, language=self.language, require_approval=True
        )
        self._result = result
        return result.df.copy(deep=True)

    # ----- outputs ----------------------------------------------------------
    def save(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
        encoding: str = "utf-8-sig",
        sep: str | None = None,
    ) -> Path:
        """Save the cleaned frame; refuse to overwrite unless asked to.

        Parameters
        ----------
        path:
            Destination file.
        overwrite:
            Must be ``True`` to replace an existing file; there is never an
            interactive confirmation.
        encoding:
            Output encoding.  Defaults to ``"utf-8-sig"`` so Excel on Windows
            (and French Excel in particular) opens accented text correctly;
            pass ``"utf-8"`` for pipelines that must not see a BOM.
        sep:
            Output delimiter; defaults to the delimiter detected on input.
        """
        if self._result is None:
            raise ExecutionError("No cleaned result yet: call clean() first.")
        p = Path(path)
        if p.exists() and not overwrite:
            raise ExecutionError(i18n.t("err_overwrite_refused", self.language, path=p))
        p.parent.mkdir(parents=True, exist_ok=True)
        self._result.df.to_csv(
            p,
            index=False,
            encoding=encoding,
            sep=sep or self._loaded.sep or ",",
        )
        return p

    def save_dropped_rows(
        self, path: str | Path, *, overwrite: bool = False, encoding: str = "utf-8-sig"
    ) -> Path:
        """Export every removed row with its ``_drop_reason`` (nothing lost)."""
        if self._result is None:
            raise ExecutionError(i18n.t("err_no_dropped", self.language))
        p = Path(path)
        if p.exists() and not overwrite:
            raise ExecutionError(i18n.t("err_overwrite_refused", self.language, path=p))
        p.parent.mkdir(parents=True, exist_ok=True)
        dropped = self._result.dropped
        if dropped.empty:
            columns = list(self._original.columns) + ["_drop_reason"]
            dropped = pd.DataFrame(columns=columns)
        dropped.to_csv(p, index=False, encoding=encoding, sep=self._loaded.sep or ",")
        return p

    def report(self) -> Report:
        """Build and cache the printable/exportable cleaning report."""
        if self.profile is None:
            self.analyze()
        if self._result is None or self.plan is None:
            raise ExecutionError("No cleaning result yet: call clean() first.")
        self._report = Report.build(
            profile=self.profile,
            result=self._result,
            plan=self.plan,
            language=self.language,
        )
        return self._report

    def to_code(self) -> str:
        """Generate an equivalent standalone pandas script for the current plan."""
        if self.plan is None:
            raise NoPlanError(i18n.t("err_no_plan", self.language))
        return codegen.to_code(self.plan)

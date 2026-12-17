"""All-or-nothing execution of an approved plan on a defensive copy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import i18n
from .exceptions import ApprovalError, ExecutionError, PlanError
from .models import DESTRUCTIVE_STRATEGIES, CleaningPlan, PlanStep
from .planner import OP_ORDER
from . import strategies

DROP_COLUMN = "_drop_reason"


@dataclass
class StepLog:
    index: int
    step: PlanStep
    before_rows: int
    after_rows: int
    before_missing: int
    after_missing: int
    affected: int
    status: str  # applied | skipped | error
    before_example: Any = None
    after_example: Any = None
    message: str = ""
    error: str = ""


@dataclass
class ExecutionResult:
    df: pd.DataFrame
    logs: list[StepLog] = field(default_factory=list)
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)
    dropped_counts: dict[str, int] = field(default_factory=dict)
    normalized_counts: dict[str, int] = field(default_factory=dict)
    disguised_converted: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _column_missing(work: pd.DataFrame, column: str | None) -> int:
    """Missing count scoped to the step's column (no whole-frame scan)."""
    if column is None or column not in work.columns:
        return 0
    return int(work[column].isna().sum())


def execute_plan(
    df: pd.DataFrame,
    plan: CleaningPlan,
    *,
    language: str = "en",
    require_approval: bool = True,
) -> ExecutionResult:
    """Execute ``plan`` on ``df.copy()``; never mutate the caller's frame.

    A failing step raises :class:`ExecutionError`.  Because everything happens
    on a private copy, the original is guaranteed intact even on failure.
    """
    lang = language
    work = df.copy(deep=True)
    result = ExecutionResult(df=work)
    dropped_parts: list[pd.DataFrame] = []

    ordered = sorted(enumerate(plan.steps), key=lambda pair: (OP_ORDER.get(pair[1].strategy, 9), pair[0]))
    for log_index, (_, step) in enumerate(ordered, start=1):
        before_rows = len(work)
        before_missing = _column_missing(work, step.column)
        if step.is_skip:
            result.logs.append(
                StepLog(
                    log_index,
                    step,
                    before_rows,
                    before_rows,
                    before_missing,
                    before_missing,
                    0,
                    "skipped",
                    message=i18n.t("rep_step_skipped", lang, reason=step.reason or "skip"),
                )
            )
            continue
        # Fail closed even if a caller bypassed Pydantic validation
        # (model_construct): a destructive strategy must be flagged as such,
        # and must be approved before anything is executed.
        if step.strategy in DESTRUCTIVE_STRATEGIES and not step.destructive:
            raise PlanError(
                i18n.t(
                    "err_destructive_unflagged",
                    lang,
                    index=log_index,
                    strategy=step.strategy,
                    column=step.column or "",
                )
            )
        if require_approval and not step.approved:
            raise ApprovalError(
                i18n.t("err_not_approved", lang, index=log_index)
            )
        params = step.parameters
        column = step.column
        try:
            info: dict[str, Any] = {"affected": 0}
            if column is not None and column not in work.columns:
                raise KeyError(column)
            if step.strategy == "strip":
                info = strategies.strip_text(work, column)
                result.normalized_counts[column] = result.normalized_counts.get(column, 0) + info["affected"]
            elif step.strategy == "collapse_spaces":
                info = strategies.collapse_spaces(work, column)
                result.normalized_counts[column] = result.normalized_counts.get(column, 0) + info["affected"]
            elif step.strategy == "disguised_to_na":
                info = strategies.disguised_to_na(work, column, params.get("tokens", []))
                result.disguised_converted[column] = (
                    result.disguised_converted.get(column, 0) + info["affected"]
                )
            elif step.strategy == "canonical_merge":
                info = strategies.canonical_merge(work, column, params.get("groups", []))
                result.normalized_counts[column] = result.normalized_counts.get(column, 0) + info["affected"]
            elif step.strategy in {"convert_int", "convert_float"}:
                info = strategies.convert_numeric(
                    work,
                    column,
                    to="int" if step.strategy == "convert_int" else "float",
                    decimal=params.get("decimal", "."),
                    thousands=params.get("thousands"),
                )
            elif step.strategy == "convert_string":
                info = strategies.convert_string(work, column)
            elif step.strategy == "impute":
                info = strategies.impute(
                    work,
                    column,
                    method=params.get("method", "median"),
                    value=params.get("value"),
                    indicator=params.get("indicator"),
                )
            elif step.strategy == "drop_rows":
                work, dropped = strategies.drop_rows(
                    work, column, params.get("reason", f"missing:{column}")
                )
                dropped_parts.append(dropped)
                info = {"affected": len(dropped), "before": None, "after": None}
            elif step.strategy == "dedupe":
                work, dropped = strategies.dedupe(
                    work,
                    subset=params.get("subset"),
                    keep=params.get("keep", "first"),
                    reason=params.get("reason", "duplicate"),
                )
                dropped_parts.append(dropped)
                info = {"affected": len(dropped), "before": None, "after": None}
            else:  # pragma: no cover - validated by planner
                raise ValueError(i18n.t("err_unsupported_strategy", lang, strategy=step.strategy))
        except Exception as exc:  # noqa: BLE001 - intentional all-or-nothing boundary
            raise ExecutionError(
                i18n.t(
                    "err_step_failed",
                    lang,
                    index=log_index,
                    strategy=step.strategy,
                    column=column,
                    error=exc,
                ),
                original_exception=exc,
                step_index=log_index,
                strategy=step.strategy,
                column=column,
            ) from exc

        after_rows = len(work)
        result.logs.append(
            StepLog(
                log_index,
                step,
                before_rows,
                after_rows,
                before_missing,
                _column_missing(work, step.column),
                int(info.get("affected", 0)),
                "applied",
                before_example=info.get("before"),
                after_example=info.get("after"),
                error="",
            )
        )
        if step.destructive:
            result.warnings.append(
                i18n.t(
                    "warn_destructive",
                    lang,
                    column=column or "",
                    detail=f"{step.strategy}: {info.get('affected', 0)} row(s)",
                )
            )

    if dropped_parts:
        result.dropped = pd.concat(dropped_parts, ignore_index=True)
        counts: dict[str, int] = {}
        if DROP_COLUMN in result.dropped.columns:
            counts = {
                str(k): int(v)
                for k, v in result.dropped[DROP_COLUMN].value_counts().items()
            }
        result.dropped_counts = counts
    result.df = work
    return result

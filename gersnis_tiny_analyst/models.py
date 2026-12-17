"""Pydantic models: detected issues, profiles and cleaning plans.

Pydantic v2 validation gives us a stable, serializable plan format for the
"save the plan, replay it next month" workflow, without any global state.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import i18n
from .exceptions import PlanError

__version__ = "0.1.0"

KNOWN_STRATEGIES = frozenset(
    {
        "skip",
        "strip",
        "collapse_spaces",
        "disguised_to_na",
        "canonical_merge",
        "convert_int",
        "convert_float",
        "convert_string",
        "impute",
        "drop_rows",
        "dedupe",
    }
)
# Which detected issue each strategy is allowed to answer (None = any).
STRATEGY_ISSUES: dict[str, frozenset[str] | None] = {
    "skip": None,
    "strip": frozenset({"whitespace"}),
    "collapse_spaces": frozenset({"whitespace"}),
    "disguised_to_na": frozenset({"disguised_missing"}),
    "canonical_merge": frozenset({"text_variants"}),
    "convert_int": frozenset({"numeric_as_text"}),
    "convert_float": frozenset({"numeric_as_text"}),
    "convert_string": frozenset({"mixed_types"}),
    "impute": frozenset({"missing"}),
    "drop_rows": frozenset({"missing"}),
    "dedupe": frozenset({"exact_duplicates", "key_duplicates"}),
}
DESTRUCTIVE_STRATEGIES = frozenset({"impute", "drop_rows", "dedupe", "canonical_merge"})
IMPUTATION_METHODS = frozenset({"mean", "median", "mode", "constant"})
CONVERSION_STRATEGIES = frozenset({"convert_int", "convert_float", "convert_string"})


class Issue(BaseModel):
    """One detected data-quality issue.

    ``id`` is stable and used as the answer key in the question engine, e.g.
    ``"missing:age"`` or ``"exact_duplicates::"``.  ``details`` carries opaque,
    issue-specific data (text variant groups, duplicate examples, skew, ...).
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    column: str | None = None
    count: int = 0
    pct: float = 0.0
    examples: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    severity: Literal["info", "warning"] = "info"
    actionable: bool = True
    recommended: str | None = None
    reason_key: str | None = None
    destructive: bool = False

    @field_validator("pct")
    @classmethod
    def _clamp_pct(cls, v: float) -> float:
        return min(1.0, max(0.0, float(v)))


class Profile(BaseModel):
    """Result of :meth:`AutoCleaner.analyze` (profile + detected issues)."""

    model_config = ConfigDict(extra="forbid")

    rows: int
    columns: int
    column_names: list[str]
    dtypes: dict[str, str] = Field(default_factory=dict)
    missing_counts: dict[str, int] = Field(default_factory=dict)
    disguised_counts: dict[str, int] = Field(default_factory=dict)
    encoding: str | None = None
    sep: str | None = None
    decimal: str | None = None
    source: str | None = None
    issues: list[Issue] = Field(default_factory=list)
    language: str = "en"

    def issues_of(self, kind: str) -> list[Issue]:
        return [i for i in self.issues if i.kind == kind]

    def issue_ids(self) -> set[str]:
        return {i.id for i in self.issues if i.actionable}

    def __str__(self) -> str:  # pragma: no cover - presentation only
        lang = self.language
        lines = [
            "GERSNIS Tiny Analyst — dataset profile",
            f"  {i18n.t('rep_source', lang)}: {self.source or 'DataFrame'}",
            f"  rows: {self.rows:,} | columns: {self.columns:,}",
        ]
        if self.encoding:
            lines.append(f"  {i18n.t('load_detect', lang).format(
                encoding=self.encoding, sep=self.sep, decimal=self.decimal
            )}")
        lines.append(f"  {len(self.issues)} issue(s) detected:")
        for issue in self.issues:
            mark = "!" if issue.severity == "warning" else "-"
            label = i18n.t(f"kind_{issue.kind}", lang)
            col = issue.column or ""
            lines.append(
                f"    {mark} [{issue.kind}] {col} — {label}: "
                f"{issue.count:,} ({issue.pct:.1%})"
            )
            for example in issue.examples[:3]:
                lines.append(f"        {example}")
        return "\n".join(lines)


class PlanStep(BaseModel):
    """A single approved (or skipped) cleaning operation."""

    model_config = ConfigDict(extra="forbid")

    id: str
    column: str | None = None
    issue: str
    strategy: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    expected_affected_rows: int = 0
    destructive: bool = False
    approved: bool = False
    reason: str = ""

    @property
    def is_skip(self) -> bool:
        return self.strategy == "skip"

    @model_validator(mode="after")
    def _validate_step(self) -> "PlanStep":
        """Reject impossible steps at construction (and on JSON load)."""
        if self.strategy not in KNOWN_STRATEGIES:
            raise ValueError(f"Unknown strategy: {self.strategy!r}")
        if self.strategy not in {"skip", "dedupe"} and not self.column:
            raise ValueError(f"Strategy {self.strategy!r} requires a column")
        if self.strategy == "impute":
            method = self.parameters.get("method")
            if method not in IMPUTATION_METHODS:
                raise ValueError(
                    f"impute requires method in {sorted(IMPUTATION_METHODS)}, got {method!r}"
                )
        if self.strategy in {"convert_int", "convert_float"}:
            decimal = self.parameters.get("decimal", ".")
            if decimal not in {".", ","}:
                raise ValueError(f"decimal must be '.' or ',', got {decimal!r}")
        if self.strategy == "dedupe":
            keep = self.parameters.get("keep", "first")
            if keep not in {"first", "last"}:
                raise ValueError(f"dedupe keep must be 'first' or 'last', got {keep!r}")
        if self.strategy in DESTRUCTIVE_STRATEGIES and not self.destructive:
            raise ValueError(
                f"Strategy {self.strategy!r} is destructive and must be flagged destructive"
            )
        return self


class CleaningPlan(BaseModel):
    """Serializable, replayable sequence of :class:`PlanStep` objects."""

    model_config = ConfigDict(extra="forbid")

    version: str = __version__
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    source_columns: list[str] = Field(default_factory=list)
    source_path: str | None = None
    # Identity of the exact source file (content) ...
    source_sha256: str | None = None
    source_size: int | None = None
    source_rows: int | None = None
    # ... versus the compatibility of its structure (schema).
    source_dtypes: dict[str, str] = Field(default_factory=dict)
    schema_signature: str | None = None
    encoding: str | None = None
    sep: str | None = None
    decimal: str | None = None
    language: str = "en"
    steps: list[PlanStep] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def active_steps(self) -> list[PlanStep]:
        return [s for s in self.steps if not s.is_skip]

    @property
    def destructive_steps(self) -> list[PlanStep]:
        return [s for s in self.active_steps if s.destructive]

    @property
    def safe_steps(self) -> list[PlanStep]:
        return [s for s in self.active_steps if not s.destructive]

    @property
    def all_approved(self) -> bool:
        return all(s.approved for s in self.active_steps)

    def approve(self) -> None:
        """Mark every active step as approved (explicit opt-in only)."""
        for step in self.active_steps:
            step.approved = True

    def check(self, df: pd.DataFrame | None = None) -> None:
        """Validate the plan's internal consistency before execution.

        Raises :class:`PlanError` listing every problem found: strategy/issue
        mismatch, duplicated or contradictory steps, columns that do not exist
        (in ``source_columns`` or in ``df`` when supplied), invalid dedupe
        subsets.  Approval is *not* checked here: previews run unapproved
        plans; the executor enforces approval for real runs.
        """
        problems: list[str] = []
        seen: dict[tuple, int] = {}
        imputed: set[str] = set()
        dropped: set[str] = set()
        conversions: dict[str, str] = {}
        for n, step in enumerate(self.steps, start=1):
            if step.is_skip:
                continue
            family = STRATEGY_ISSUES.get(step.strategy)
            if family is not None and step.issue not in family:
                problems.append(
                    f"step {n}: strategy {step.strategy!r} does not match issue {step.issue!r}"
                )
            if step.strategy in DESTRUCTIVE_STRATEGIES and not step.destructive:
                problems.append(
                    f"step {n}: destructive strategy {step.strategy!r} is not flagged destructive"
                )
            signature = (
                step.column,
                step.strategy,
                repr(sorted(step.parameters.items())),
            )
            if signature in seen:
                problems.append(f"step {n}: duplicates step {seen[signature]}")
            else:
                seen[signature] = n
            if step.column is not None:
                if self.source_columns and step.column not in self.source_columns:
                    problems.append(
                        f"step {n}: column {step.column!r} is not part of the plan's schema"
                    )
                if df is not None and step.column not in df.columns:
                    problems.append(f"step {n}: column {step.column!r} is not in the data")
            if step.strategy == "impute":
                if step.column in imputed:
                    problems.append(f"step {n}: column {step.column!r} is imputed twice")
                imputed.add(str(step.column))
            if step.strategy == "drop_rows":
                dropped.add(str(step.column))
            if step.strategy in CONVERSION_STRATEGIES:
                previous = conversions.get(str(step.column))
                if previous is not None and previous != step.strategy:
                    problems.append(
                        f"step {n}: contradictory conversions on {step.column!r} "
                        f"({previous} then {step.strategy})"
                    )
                conversions[str(step.column)] = step.strategy
            if step.strategy == "dedupe":
                for col in step.parameters.get("subset") or []:
                    if df is not None and col not in df.columns:
                        problems.append(
                            f"step {n}: dedupe subset column {col!r} is not in the data"
                        )
        overlap = imputed & dropped
        if overlap:
            problems.append(
                "steps both impute and drop rows on: " + ", ".join(sorted(overlap))
            )
        if problems:
            raise PlanError("Invalid cleaning plan: " + "; ".join(problems))

    def to_dataframe(self) -> pd.DataFrame:
        """Return an inspectable table of the plan (one row per step)."""
        columns = [
            "step",
            "column",
            "issue",
            "strategy",
            "expected_affected_rows",
            "destructive",
            "approved",
            "reason",
        ]
        if not self.steps:
            return pd.DataFrame(columns=columns)
        rows = []
        for n, s in enumerate(self.steps, start=1):
            rows.append(
                {
                    "step": n,
                    "column": s.column or "",
                    "issue": s.issue,
                    "strategy": s.strategy,
                    "expected_affected_rows": s.expected_affected_rows,
                    "destructive": s.destructive,
                    "approved": s.approved,
                    "reason": s.reason,
                }
            )
        return pd.DataFrame(rows, columns=columns)

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize to JSON; write to ``path`` when given and always return text."""
        text = self.model_dump_json(indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, path: str | Path) -> "CleaningPlan":
        """Load a plan previously written by :meth:`to_json`."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def __str__(self) -> str:  # pragma: no cover - presentation only
        lang = self.language
        lines = [
            "GERSNIS Tiny Analyst — cleaning plan",
            f"  created_at: {self.created_at}",
            f"  columns: {len(self.source_columns)} | steps: {len(self.steps)}"
            f" | destructive: {len(self.destructive_steps)}",
        ]
        lines.append(self.to_dataframe().to_string(index=False))
        return "\n".join(lines)


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain Python for JSON export."""
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    return str(value)


def dumps(value: Any) -> str:
    """json.dumps with a numpy-safe default and stable key order."""
    return json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True)

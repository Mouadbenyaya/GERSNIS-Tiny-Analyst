"""Printable and exportable cleaning report (JSON / Markdown / HTML).

HTML is intentionally self-contained: no CDN, no template engine, no extra
dependency.  Every value is HTML-escaped before insertion.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import i18n
from .executor import ExecutionResult
from .models import CleaningPlan, Profile, __version__, dumps


@dataclass
class Report:
    version: str = __version__
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    source: str = "DataFrame"
    encoding: str | None = None
    sep: str | None = None
    decimal: str | None = None
    language: str = "en"
    rows_before: int = 0
    rows_after: int = 0
    cols_before: int = 0
    cols_after: int = 0
    missing_before: dict[str, int] = field(default_factory=dict)
    missing_after: dict[str, int] = field(default_factory=dict)
    disguised_converted: dict[str, int] = field(default_factory=dict)
    duplicates_removed: int = 0
    text_normalized: dict[str, int] = field(default_factory=dict)
    operations_applied: list[dict[str, Any]] = field(default_factory=list)
    operations_skipped: list[dict[str, Any]] = field(default_factory=list)
    dropped_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        *,
        profile: Profile,
        result: ExecutionResult,
        plan: CleaningPlan,
        language: str = "en",
    ) -> "Report":
        lang = language
        rows_before = profile.rows
        rows_after = len(result.df)
        missing_before = {
            col: int(profile.missing_counts.get(col, 0))
            + int(profile.disguised_counts.get(col, 0))
            for col in profile.column_names
        }
        missing_after = {
            col: int(result.df[col].isna().sum())
            for col in result.df.columns
            if col in profile.column_names
        }
        applied = [
            {
                "step": log.index,
                "column": log.step.column or "",
                "issue": log.step.issue,
                "strategy": log.step.strategy,
                "affected": log.affected,
                "destructive": log.step.destructive,
                "before_example": log.before_example,
                "after_example": log.after_example,
                "rows_before": log.before_rows,
                "rows_after": log.after_rows,
            }
            for log in result.logs
            if log.status == "applied"
        ]
        skipped = [
            {
                "step": log.index,
                "column": log.step.column or "",
                "issue": log.step.issue,
                "strategy": log.step.strategy,
                "reason": log.message or i18n.t("rep_step_skipped", lang, reason="skip"),
            }
            for log in result.logs
            if log.status == "skipped"
        ]
        dup_removed = sum(
            v for k, v in result.dropped_counts.items() if k.startswith("duplicate")
        )
        return cls(
            source=profile.source or "DataFrame",
            encoding=profile.encoding,
            sep=profile.sep,
            decimal=profile.decimal,
            language=lang,
            rows_before=rows_before,
            rows_after=rows_after,
            cols_before=profile.columns,
            cols_after=len(result.df.columns),
            missing_before=missing_before,
            missing_after=missing_after,
            disguised_converted=dict(result.disguised_converted),
            duplicates_removed=dup_removed,
            text_normalized=dict(result.normalized_counts),
            operations_applied=applied,
            operations_skipped=skipped,
            dropped_counts=dict(result.dropped_counts),
            warnings=list(result.warnings) + list(plan.notes),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "timestamp": self.timestamp,
            "source": self.source,
            "language": self.language,
            "encoding": self.encoding,
            "sep": self.sep,
            "decimal": self.decimal,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "cols_before": self.cols_before,
            "cols_after": self.cols_after,
            "missing_before": self.missing_before,
            "missing_after": self.missing_after,
            "disguised_converted": self.disguised_converted,
            "duplicates_removed": self.duplicates_removed,
            "text_normalized": self.text_normalized,
            "operations_applied": self.operations_applied,
            "operations_skipped": self.operations_skipped,
            "dropped_counts": self.dropped_counts,
            "warnings": self.warnings,
        }

    def to_json(self) -> str:
        return dumps(self.to_dict())

    def to_markdown(self) -> str:
        lang = self.language
        t = lambda k, **kw: i18n.t(k, lang, **kw)  # noqa: E731
        lines = [f"# {t('rep_title')}", ""]
        lines += [
            f"- {t('rep_source')}: `{self.source}`",
            f"- {t('rep_encoding')}: `{self.encoding}`",
            f"- {t('rep_sep')}: `{self.sep}`",
            f"- {t('rep_decimal')}: `{self.decimal}`",
            f"- {t('rep_rows')}: **{self.rows_before} -> {self.rows_after}**",
            f"- {t('rep_cols')}: **{self.cols_before} -> {self.cols_after}**",
            f"- {t('rep_version')}: {self.version}",
            f"- {t('rep_timestamp')}: {self.timestamp}",
            "",
            f"## {t('rep_per_column')}",
            "",
            f"| column | {t('rep_before')} | {t('rep_after')} |",
            "| --- | ---: | ---: |",
        ]
        for col in self.missing_before:
            lines.append(
                f"| `{col}` | {self.missing_before[col]} | {self.missing_after.get(col, 0)} |"
            )
        lines += [
            "",
            f"## {t('rep_ops')} — {t('rep_applied')}",
            "",
            "| # | column | strategy | affected | destructive |",
            "| ---: | --- | --- | ---: | --- |",
        ]
        for op in self.operations_applied:
            lines.append(
                f"| {op['step']} | `{op['column']}` | `{op['strategy']}` | "
                f"{op['affected']} | {op['destructive']} |"
            )
        if not self.operations_applied:
            lines.append(f"| — | — | _{t('rep_no_ops')}_ | 0 | — |")
        lines += ["", f"### {t('rep_skipped')}", ""]
        for op in self.operations_skipped:
            lines.append(f"- `{op['column']}` / `{op['strategy']}`: {op['reason']}")
        lines += [
            "",
            f"## {t('rep_dropped')}",
            "",
            "| reason | rows |",
            "| --- | ---: |",
        ]
        for reason, count in self.dropped_counts.items():
            lines.append(f"| `{reason}` | {count} |")
        lines += [
            "",
            f"- {t('rep_disguised')}: {self.disguised_converted or t('rep_none')}",
            f"- {t('rep_duplicates_removed')}: {self.duplicates_removed}",
            f"- {t('rep_text_norm')}: {self.text_normalized or t('rep_none')}",
            "",
            f"## {t('rep_warnings')}",
            "",
        ]
        lines += [f"- {w}" for w in self.warnings] or [f"- _{t('rep_none')}_"]
        return "\n".join(lines)

    def to_html(self) -> str:
        lang = self.language
        t = lambda k, **kw: i18n.t(k, lang, **kw)  # noqa: E731
        esc = html.escape
        css = (
            "body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:2rem;color:#1f2937}"
            "h1{font-size:1.5rem}h2{margin-top:2rem;font-size:1.15rem}"
            "table{border-collapse:collapse;width:100%;max-width:60rem}"
            "th,td{border:1px solid #d1d5db;padding:.35rem .6rem;text-align:left}"
            "th{background:#f3f4f6}code{background:#f3f4f6;padding:.1rem .3rem}"
            "li{margin:.2rem 0}.warn{color:#b45309}"
        )
        parts = [
            "<!doctype html>",
            '<html lang="' + esc(lang) + '"><head><meta charset="utf-8">',
            f"<title>{esc(t('rep_title'))}</title><style>{css}</style></head><body>",
            f"<h1>{esc(t('rep_title'))}</h1>",
            "<ul>",
            f"<li>{esc(t('rep_source'))}: <code>{esc(str(self.source))}</code></li>",
            f"<li>{esc(t('rep_encoding'))}: <code>{esc(str(self.encoding))}</code></li>",
            f"<li>{esc(t('rep_sep'))}: <code>{esc(str(self.sep))}</code></li>",
            f"<li>{esc(t('rep_rows'))}: <b>{self.rows_before} -> {self.rows_after}</b></li>",
            f"<li>{esc(t('rep_cols'))}: <b>{self.cols_before} -> {self.cols_after}</b></li>",
            f"<li>{esc(t('rep_version'))}: {esc(self.version)} · "
            f"{esc(t('rep_timestamp'))}: {esc(self.timestamp)}</li>",
            "</ul>",
            f"<h2>{esc(t('rep_per_column'))}</h2><table><tr><th>column</th>"
            f"<th>{esc(t('rep_before'))}</th><th>{esc(t('rep_after'))}</th></tr>",
        ]
        for col, before in self.missing_before.items():
            parts.append(
                f"<tr><td><code>{esc(str(col))}</code></td><td>{before}</td>"
                f"<td>{self.missing_after.get(col, 0)}</td></tr>"
            )
        parts.append("</table>")
        parts.append(
            f"<h2>{esc(t('rep_ops'))} — {esc(t('rep_applied'))}</h2>"
            "<table><tr><th>#</th><th>column</th><th>strategy</th><th>affected</th>"
            "<th>destructive</th></tr>"
        )
        for op in self.operations_applied:
            parts.append(
                f"<tr><td>{op['step']}</td><td><code>{esc(str(op['column']))}</code></td>"
                f"<td><code>{esc(str(op['strategy']))}</code></td><td>{op['affected']}</td>"
                f"<td>{op['destructive']}</td></tr>"
            )
        parts.append("</table>")
        parts.append(f"<h2>{esc(t('rep_warnings'))}</h2><ul>")
        for warning in self.warnings:
            parts.append(f'<li class="warn">{esc(str(warning))}</li>')
        if not self.warnings:
            parts.append(f"<li><i>{esc(t('rep_none'))}</i></li>")
        parts.append("</ul></body></html>")
        return "\n".join(parts)

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return self.to_markdown()

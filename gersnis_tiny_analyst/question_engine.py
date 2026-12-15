"""Question engine: ask only when an issue exists, minimize analyst fatigue.

Supports terminal and Jupyter (plain ``input()``/``print()``), injectable I/O
for tests, grouped decisions, invalid-answer retries and safe Ctrl-C handling.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import i18n
from .exceptions import GersnisError
from .models import Issue, Profile

SKIP_KEYS = {"skip", "leave", "review"}
DESTRUCTIVE_KEYS = {"drop_rows", "remove_first", "remove_last", "canonical", "custom"}
GROUPABLE_KINDS = {"whitespace"}
MAX_RETRIES = 3


@dataclass
class Option:
    key: str
    label: str
    destructive: bool = False


@dataclass
class Question:
    issue: Issue
    title: str
    options: list[Option]
    recommended: str
    reason: str = ""
    examples: list[str] = field(default_factory=list)
    groupable: bool = False
    custom_value: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return self.issue.id

    @property
    def default_key(self) -> str:
        return self.recommended if self.recommended in {o.key for o in self.options} else "skip"

    def option_labels(self) -> str:
        return ", ".join(o.key for o in self.options)


def _opt(key: str, lang: str, value: str | None = None) -> Option:
    return Option(key=key, label=i18n.t(f"opt_{key}", lang, value=value or ""))


def build_questions(
    profile: Profile,
    *,
    language: str = "en",
    constant_value: str = "Unknown",
) -> list[Question]:
    """Translate detected issues into questions with rule-based defaults."""
    lang = language
    questions: list[Question] = []
    for issue in profile.issues:
        if not issue.actionable:
            continue
        title = i18n.t(
            "q_header",
            lang,
            column=issue.column or i18n.t("rep_none", lang),
            kind=i18n.t(f"kind_{issue.kind}", lang, keys=issue.details.get("columns", "")),
            count=issue.count,
            pct=issue.pct,
        )
        reason = i18n.t(issue.reason_key or "reason_safe_default", lang)
        if issue.kind == "missing":
            details = issue.details
            id_like = bool(details.get("id_like"))
            mostly = bool(details.get("mostly_missing"))
            numeric = bool(details.get("numeric_capable"))
            options = [_opt("leave", lang)]
            if not id_like and not mostly:
                # Imputation writes invented values into the data: always flagged
                # destructive, so conservative mode never applies it silently.
                if numeric:
                    options += [
                        Option("median", i18n.t("opt_median", lang), True),
                        Option("mean", i18n.t("opt_mean", lang), True),
                        Option("mode", i18n.t("opt_mode", lang), True),
                    ]
                else:
                    options.append(Option("mode", i18n.t("opt_mode", lang), True))
                options.append(
                    Option("constant", i18n.t("opt_constant", lang, value=constant_value), True)
                )
                options.append(Option("drop_rows", i18n.t("opt_drop_rows", lang), True))
            options.append(Option("skip", i18n.t("q_skip", lang)))
            warnings = []
            if mostly:
                warnings.append(
                    i18n.t("warn_mostly_missing", lang, column=issue.column, pct=issue.pct)
                )
            if details.get("skew") is not None and abs(float(details["skew"])) > 1.0:
                warnings.append(i18n.t("warn_skew", lang))
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=options,
                    recommended=issue.recommended or "leave",
                    reason=reason,
                    examples=issue.examples,
                    warnings=warnings,
                )
            )
        elif issue.kind == "disguised_missing":
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[_opt("convert", lang), _opt("leave", lang), Option("skip", i18n.t("q_skip", lang))],
                    recommended="convert",
                    reason=reason,
                    examples=issue.examples,
                )
            )
        elif issue.kind == "whitespace":
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[
                        _opt("strip", lang),
                        _opt("strip_collapse", lang),
                        _opt("leave", lang),
                        Option("skip", i18n.t("q_skip", lang)),
                    ],
                    recommended=issue.recommended or "strip",
                    reason=reason,
                    examples=issue.examples,
                    groupable=True,
                )
            )
        elif issue.kind == "text_variants":
            groups = issue.details.get("groups", [])
            canonical = groups[0].get("canonical", "") if groups else ""
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[
                        Option("canonical", i18n.t("opt_canonical", lang, value=canonical), True),
                        Option("custom", i18n.t("opt_custom", lang), True),
                        _opt("leave", lang),
                        Option("skip", i18n.t("q_skip", lang)),
                    ],
                    recommended="canonical",
                    reason=reason,
                    examples=issue.examples,
                    custom_value=canonical,
                )
            )
        elif issue.kind == "numeric_as_text":
            proposed = issue.details.get("proposed_dtype", "Float64")
            key = "convert_int" if proposed == "Int64" else "convert_float"
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[
                        _opt(key, lang),
                        _opt("leave", lang),
                        Option("skip", i18n.t("q_skip", lang)),
                    ],
                    recommended=key,
                    reason=reason,
                    examples=issue.examples,
                )
            )
        elif issue.kind == "mixed_types":
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[
                        _opt("leave", lang),
                        _opt("to_string", lang),
                        Option("skip", i18n.t("q_skip", lang)),
                    ],
                    recommended="leave",
                    reason=reason,
                    examples=issue.examples,
                )
            )
        elif issue.kind == "exact_duplicates":
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[
                        Option("remove_first", i18n.t("opt_remove_first", lang), True),
                        Option("remove_last", i18n.t("opt_remove_last", lang), True),
                        _opt("leave", lang),
                        Option("skip", i18n.t("q_skip", lang)),
                    ],
                    recommended="remove_first",
                    reason=reason,
                    examples=issue.examples,
                )
            )
        elif issue.kind == "key_duplicates":
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[
                        _opt("review", lang),
                        Option("remove_first", i18n.t("opt_remove_first", lang), True),
                        Option("remove_last", i18n.t("opt_remove_last", lang), True),
                        Option("skip", i18n.t("q_skip", lang)),
                    ],
                    recommended="review",
                    reason=reason,
                    examples=issue.examples,
                )
            )
        else:  # pragma: no cover - future issue kinds fall back safely
            questions.append(
                Question(
                    issue=issue,
                    title=title,
                    options=[_opt("leave", lang), Option("skip", i18n.t("q_skip", lang))],
                    recommended="leave",
                    examples=issue.examples,
                )
            )
    return questions


def safe_default_answers(questions: list[Question]) -> dict[str, Any]:
    """Recommended choices for non-destructive issues; destructive ones skipped.

    This is what ``auto(policy="conservative")`` and ``--yes-safe-defaults``
    use.  Nothing here drops rows, imputes values or merges text variants.
    """
    destructive_keys = {"drop_rows", "remove_first", "remove_last", "canonical", "custom"}
    answers: dict[str, Any] = {}
    for q in questions:
        # Skip questions whose default is destructive
        if q.default_key in destructive_keys:
            continue
        option = next((o for o in q.options if o.key == q.default_key), None)
        if option is not None and not option.destructive:
            answers[q.key] = q.default_key
    return answers


def _parse_answer(value: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(value, dict):
        choice = str(value.get("choice", "skip"))
        meta = {k: v for k, v in value.items() if k != "choice"}
        return choice, meta
    return str(value), {}


def collect_answers(
    questions: list[Question],
    *,
    answers: dict[str, Any] | Callable[[Question], Any] | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    language: str = "en",
    max_retries: int = MAX_RETRIES,
    interactive: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Collect answers; returns (answers, interrupted).

    ``answers`` may be a dict keyed by :attr:`Question.key` or a callable.
    Grouped flags in the dict:

    * ``__accept_safe_defaults__`` — apply all non-destructive recommendations
    * ``__group_strategies__`` — ``{issue_kind: choice}`` applied to all matches
    * ``__skip__`` — list of issue ids to skip
    * ``__confirm_destructive__`` — grouped confirmation of destructive totals
    * ``__add_indicators__`` — add missing-indicator columns for imputations
    """
    lang = language
    emit = output_fn or print
    ask = input_fn or input
    if answers is not None and not isinstance(answers, (dict, Callable)):  # noqa: UP038
        raise GersnisError(i18n.t("err_bad_answers", lang))
    supplied: dict[str, Any] = dict(answers) if isinstance(answers, dict) else {}
    if callable(answers):
        for q in questions:
            supplied[q.key] = answers(q)

    result: dict[str, Any] = {}
    groups: dict[str, str] = dict(supplied.get("__group_strategies__", {}) or {})
    skipped = set(supplied.get("__skip__", []) or [])
    accepted_defaults = bool(supplied.get("__accept_safe_defaults__", False))

    if interactive and answers is None:
        emit(i18n.t("q_defaults_prompt", lang) + " ")
        try:
            reply = ask("").strip().lower()
        except (KeyboardInterrupt, EOFError):
            reply = "n"
        accepted_defaults = reply in {"y", "yes", "o", "oui", ""}
        emit(
            i18n.t("q_defaults_yes" if accepted_defaults else "q_defaults_no", lang)
        )
    if accepted_defaults:
        result.update(safe_default_answers(questions))

    interrupted = False
    for q in questions:
        key = q.key
        if key in skipped:
            result[key] = "skip"
            continue
        if key in supplied:
            result[key] = supplied[key]
        elif q.issue.kind in groups:
            result[key] = groups[q.issue.kind]
        elif key in result:
            continue  # already set by safe defaults
        elif not interactive:
            result[key] = "skip"
        else:
            # --- interactive question with retries -------------------------
            emit("")
            emit(q.title)
            if q.warnings:
                for warning in q.warnings:
                    emit("  ! " + warning)
            if q.examples:
                emit(i18n.t("q_examples", lang, examples=", ".join(q.examples[:5])))
            emit(
                i18n.t(
                    "q_recommended",
                    lang,
                    label=q.recommended,
                    reason=q.reason or i18n.t("reason_safe_default", lang),
                )
            )
            chosen = None
            for attempt in range(max_retries + 1):
                try:
                    raw = ask(
                        i18n.t("q_prompt", lang, default=q.default_key)
                    ).strip()
                except (KeyboardInterrupt, EOFError):
                    emit(i18n.t("q_interrupt", lang))
                    interrupted = True
                    break
                if not raw:
                    raw = q.default_key
                if raw in {o.key for o in q.options}:
                    chosen = raw
                    break
                emit(
                    i18n.t(
                        "q_invalid",
                        lang,
                        value=raw,
                        options=q.option_labels(),
                    )
                )
            if interrupted:
                break
            if chosen is None:
                emit(i18n.t("q_retries", lang, n=max_retries))
                chosen = "skip"
            result[key] = chosen

            if q.custom_value and chosen == "custom":
                try:
                    custom = ask(i18n.t("q_custom_value_prompt", lang)).strip()
                    result[key] = {"choice": "canonical", "value": custom or q.custom_value}
                except (KeyboardInterrupt, EOFError):
                    emit(i18n.t("q_interrupt", lang))
                    interrupted = True
                    break

            if q.groupable and chosen in {"strip", "strip_collapse"}:
                try:
                    reply = ask(
                        i18n.t(
                            "q_group_prompt",
                            lang,
                            label=next(o.label for o in q.options if o.key == chosen),
                            n=sum(1 for x in questions if x.issue.kind == q.issue.kind) - 1,
                        )
                    ).strip().lower()
                except (KeyboardInterrupt, EOFError):
                    reply = "n"
                if reply in {"y", "yes", "o", "oui", ""}:
                    groups[q.issue.kind] = chosen
                    for other in questions:
                        if other.issue.kind == q.issue.kind and other.key != key:
                            result[other.key] = chosen

            option = next((o for o in q.options if o.key == chosen), None)
            if option is not None and option.destructive:
                try:
                    reply = ask(
                        i18n.t(
                            "q_confirm_destructive",
                            lang,
                            detail=f"{q.issue.count} rows / {q.issue.details.get('n_groups', 1)} groups",
                        )
                    ).strip().lower()
                except (KeyboardInterrupt, EOFError):
                    reply = "n"
                if reply not in {"y", "yes", "o", "oui"}:
                    result[key] = "skip"

    # Grouped destructive confirmation for answers supplied programmatically.
    if not interactive and not supplied.get("__confirm_destructive__", True):
        for q in questions:
            choice, _ = _parse_answer(result.get(q.key, "skip"))
            option = next((o for o in q.options if o.key == choice), None)
            if option is not None and option.destructive:
                result[q.key] = "skip"

    if not interrupted:
        destructive = sum(
            1
            for q in questions
            if any(
                o.key == _parse_answer(result.get(q.key, "skip"))[0] and o.destructive
                for o in q.options
            )
        )
        emit(
            i18n.t("q_done", lang, n=len(result), d=destructive)
        )
    return result, interrupted

"""Deterministic issue detection (no ML, no fuzzy matching, no external API).

Rules are precise and deliberately conservative: a hint is *reported*, and an
action is only proposed through the question engine after explicit approval.
"""

from __future__ import annotations

import re

import pandas as pd

from .models import Issue, Profile
from .utils import (
    canonical_value,
    disguised_mask,
    example_values,
    fmt_example,
    has_leading_zeros,
    is_text_series,
    normalize_key,
    parse_numeric_series,
    safe_pct,
)

ID_TOKENS = {
    "id", "zip", "postal", "postcode", "phone", "tel", "telephone",
    "code", "ref", "reference", "uuid", "ssn", "num", "numero", "n",
    "siret", "insee", "ean", "isbn",
}
MOSTLY_MISSING_THRESHOLD = 0.40
SKEW_THRESHOLD = 1.0


def _id_like(s: pd.Series, name: str, nunique_present: int | None = None) -> bool:
    normalized = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(name)).lower()
    tokens = set(re.split(r"[^a-z0-9]+", normalized))
    if tokens & ID_TOKENS:
        return True
    present = int(s.notna().sum())
    if present >= 5:
        if nunique_present is None:
            nunique_present = int(s.nunique(dropna=True))
        return float(nunique_present) / present > 0.95
    return False


def _recommend_missing(
    *, id_like: bool, numeric_capable: bool, pct: float, skew: float | None
) -> tuple[str, str, bool]:
    """Return (strategy, reason_key, warning) with rule-based reasoning."""
    if id_like:
        return "leave", "reason_id_like", False
    if pct > MOSTLY_MISSING_THRESHOLD:
        return "leave", "reason_mostly_missing", True
    if numeric_capable:
        if skew is not None and abs(skew) > SKEW_THRESHOLD:
            return "median", "reason_numeric_high_skew", True
        return "median", "reason_numeric_low_skew", False
    if pct <= 0.05:
        return "leave", "reason_categorical_low", False
    return "constant", "reason_categorical_mid", False


def _whitespace_issue(
    s: pd.Series, col: str, present: pd.Series, n: int, limit: int
) -> Issue | None:
    text = s.astype("string")
    trimmed = text.str.strip()
    lead_trail = present & (text != trimmed).fillna(False)
    multi = present & text.str.contains(r"\s{2,}", na=False).fillna(False)
    mask = (lead_trail | multi).fillna(False)
    count = int(mask.sum())
    if count == 0:
        return None
    recommended = "strip_collapse" if int(multi.sum()) else "strip"
    return Issue(
        id=f"whitespace:{col}",
        kind="whitespace",
        column=col,
        count=count,
        pct=safe_pct(count, n),
        examples=example_values(s, mask, limit),
        details={
            "leading_trailing": int(lead_trail.sum()),
            "multiple_internal": int(multi.sum()),
        },
        recommended=recommended,
        reason_key="reason_whitespace",
    )


def _variant_issue(
    s: pd.Series, col: str, present: pd.Series, n: int, limit: int
) -> Issue | None:
    if int(present.sum()) < 2:
        return None
    values = s.where(present).astype("string").str.strip()
    keys = normalize_key(values)
    tmp = pd.DataFrame({"key": keys[present], "value": values[present]})
    if tmp.empty:
        return None
    grouped = tmp.groupby("key", sort=False, dropna=True)
    sizes = grouped.size()
    nunique = grouped["value"].nunique()
    bad = nunique[nunique > 1].index
    if len(bad) == 0:
        return None
    affected = int(sizes.loc[bad].sum())
    ordered = sorted(bad, key=lambda k: (-int(sizes.loc[k]), str(k)))[:10]
    groups = []
    examples: list[str] = []
    for key in ordered:
        sub = tmp.loc[tmp["key"] == key]
        vc = sub["value"].value_counts()
        variants = [
            {"value": str(v), "count": int(c)}
            for v, c in vc.items()
        ][:8]
        canonical = str(canonical_value(sub["value"]))
        groups.append(
            {
                "key": str(key),
                "canonical": canonical,
                "total": int(len(sub)),
                "variants": variants,
            }
        )
        for variant in variants[:3]:
            examples.append(f"{variant['value']!r} x{variant['count']}")
    return Issue(
        id=f"text_variants:{col}",
        kind="text_variants",
        column=col,
        count=affected,
        pct=safe_pct(affected, n),
        examples=examples[:limit],
        details={"groups": groups, "n_groups": int(len(bad))},
        recommended="canonical",
        reason_key="reason_variants",
        destructive=True,
    )


def _duplicate_issues(df: pd.DataFrame, key_columns, n: int, limit: int) -> list[Issue]:
    issues: list[Issue] = []
    mask = df.duplicated(keep="first")
    count = int(mask.sum())
    if count:
        preview_cols = list(df.columns)[:4]
        rows = df.loc[mask, preview_cols].head(limit)
        examples = [
            " | ".join(fmt_example(v, 20) for v in row)
            for row in rows.itertuples(index=False, name=None)
        ]
        n_groups = int(df.loc[mask].drop_duplicates().shape[0])
        issues.append(
            Issue(
                id="exact_duplicates:__all__",
                kind="exact_duplicates",
                column=None,
                count=count,
                pct=safe_pct(count, n),
                examples=examples,
                details={"n_groups": n_groups, "keep_options": ["first", "last"]},
                recommended="remove_first",
                reason_key="reason_duplicates",
                destructive=True,
            )
        )
    for idx, cols in enumerate(key_columns or []):
        cols = list(cols)
        missing_cols = [c for c in cols if c not in df.columns]
        if missing_cols:
            continue  # reported by apply_plan / explicit validation elsewhere
        mask = df.duplicated(subset=cols, keep="first")
        count = int(mask.sum())
        if not count:
            continue
        rows = df.loc[mask, cols].head(limit)
        examples = [
            " | ".join(fmt_example(v, 20) for v in row)
            for row in rows.itertuples(index=False, name=None)
        ]
        keys_label = ", ".join(cols)
        issues.append(
            Issue(
                id=f"key_duplicates:{idx}:" + ",".join(cols),
                kind="key_duplicates",
                column=None,
                count=count,
                pct=safe_pct(count, n),
                examples=examples,
                details={
                    "columns": cols,
                    "n_groups": int(df.loc[mask, cols].drop_duplicates().shape[0]),
                    "keep_options": ["first", "last"],
                },
                recommended="review",
                reason_key="reason_key_dup_review",
                destructive=False,
            )
        )
    return issues


def detect_issues(
    df: pd.DataFrame,
    *,
    disguised_tokens,
    decimal: str = ".",
    thousands: str | None = None,
    key_columns=None,
    max_examples: int = 5,
) -> list[Issue]:
    """Run every v0.1 detector and return a stable, ordered issue list."""
    n = len(df)
    issues: list[Issue] = []
    for col in df.columns:
        s = df[col]
        # Every full-column computation happens exactly once per column here
        # and is reused below (masks and numeric parsing cost O(n) each).
        hidden = disguised_mask(s, disguised_tokens)
        present = s.notna() & ~hidden
        missing_mask = s.isna() | hidden
        total_missing = int(missing_mask.sum())
        nunique_present = int(s.nunique(dropna=True))
        is_id = _id_like(s, col, nunique_present)
        text = is_text_series(s)
        if text:
            # Cheap vectorized necessary condition before the expensive parse:
            # a value can only be numeric if it is made of digits, separators,
            # signs and exponent characters.  Avoids parsing 1M-row name/email
            # columns five times for nothing.
            looks_numeric = bool(
                s[present]
                .astype("string")
                .str.fullmatch(r"[-+]?[\d\s.,eE]+", na=False)
                .any()
            )
            if looks_numeric:
                parsed = parse_numeric_series(
                    s.where(present), decimal=decimal, thousands=thousands
                )
            else:
                parsed = pd.Series(pd.NA, index=s.index, dtype="Float64")
            numeric_capable = int(parsed.notna().sum()) > 2
            skew_value = (
                parsed.dropna().skew()
                if numeric_capable and len(parsed.dropna()) > 2
                else None
            )
            # skew() returns pd.NA (not NaN) on some pandas versions for
            # constant input; float(pd.NA) would raise TypeError.
            skew = (
                float(skew_value) if skew_value is not None and pd.notna(skew_value) else 0.0
            )
            ratio = float(parsed.notna().sum()) / max(int(present.sum()), 1)
        else:
            parsed = pd.to_numeric(s, errors="coerce")
            numeric_capable = pd.api.types.is_numeric_dtype(s)
            skew = float(parsed.dropna().skew()) if len(parsed.dropna()) > 2 else 0.0
            if pd.isna(skew):
                skew = 0.0
            ratio = 0.0

        if total_missing:
            pct = safe_pct(total_missing, n)
            strategy, reason_key, warning = _recommend_missing(
                id_like=is_id,
                numeric_capable=numeric_capable,
                pct=pct,
                skew=skew,
            )
            token_examples = sorted({fmt_example(v) for v in s[hidden].head(max_examples)})
            issues.append(
                Issue(
                    id=f"missing:{col}",
                    kind="missing",
                    column=str(col),
                    count=total_missing,
                    pct=pct,
                    examples=token_examples or ["<real NaN>"],
                    details={
                        "real_missing": int(s.isna().sum()),
                        "disguised_missing": int(hidden.sum()),
                        "numeric_capable": bool(numeric_capable),
                        "id_like": bool(is_id),
                        "skew": skew,
                        "mostly_missing": bool(pct > MOSTLY_MISSING_THRESHOLD),
                        "dtype": str(s.dtype),
                    },
                    recommended=strategy,
                    reason_key=reason_key,
                    severity="warning" if warning else "info",
                    destructive=strategy in {"drop_rows"},
                )
            )
        hidden_count = int(hidden.sum())
        if hidden_count:
            token_examples = sorted({fmt_example(v) for v in s[hidden].head(max_examples)})
            issues.append(
                Issue(
                    id=f"disguised_missing:{col}",
                    kind="disguised_missing",
                    column=str(col),
                    count=hidden_count,
                    pct=safe_pct(hidden_count, n),
                    examples=token_examples,
                    details={"tokens": token_examples},
                    recommended="convert",
                    reason_key="reason_disguised",
                )
            )
        if text:
            ws = _whitespace_issue(s, str(col), present, n, max_examples)
            if ws is not None:
                issues.append(ws)
            variants = _variant_issue(s, str(col), present, n, max_examples)
            if variants is not None:
                issues.append(variants)

        if not pd.api.types.is_numeric_dtype(s) and text:
            if ratio >= 0.8:
                leading = has_leading_zeros(s)
                if is_id or leading:
                    issues.append(
                        Issue(
                            id=f"id_like:{col}",
                            kind="id_like",
                            column=str(col),
                            count=leading or int(s.notna().sum()),
                            pct=safe_pct(int(s.notna().sum()), n),
                            examples=example_values(s, None, max_examples),
                            details={
                                "leading_zeros": leading,
                                "name_or_uniqueness": True,
                                "numeric_ratio": ratio,
                            },
                            recommended="leave",
                            reason_key="reason_leading_zeros" if leading else "reason_id_like",
                            actionable=False,
                        )
                    )
                else:
                    parsed = parsed.dropna()
                    all_int = bool((parsed % 1 == 0).all())
                    issues.append(
                        Issue(
                            id=f"numeric_as_text:{col}",
                            kind="numeric_as_text",
                            column=str(col),
                            count=int(parsed.notna().sum()),
                            pct=safe_pct(int(parsed.notna().sum()), n),
                            examples=example_values(s, None, max_examples),
                            details={
                                "ratio": ratio,
                                "leading_zeros": leading,
                                "proposed_dtype": "Int64" if all_int else "Float64",
                                "decimal": decimal,
                                "thousands": thousands,
                            },
                            recommended="convert_int" if all_int else "convert_float",
                            reason_key="reason_numeric_text",
                        )
                    )
            elif ratio >= 0.2:
                issues.append(
                    Issue(
                        id=f"mixed_types:{col}",
                        kind="mixed_types",
                        column=str(col),
                        count=int(s.notna().sum()),
                        pct=safe_pct(int(s.notna().sum()), n),
                        examples=example_values(s, None, max_examples),
                        details={"numeric_ratio": ratio},
                        recommended="leave",
                        reason_key="reason_mixed",
                    )
                )
        elif is_id and int(s.notna().sum()) >= 1:
            issues.append(
                Issue(
                    id=f"id_like:{col}",
                    kind="id_like",
                    column=str(col),
                    count=int(s.notna().sum()),
                    pct=safe_pct(int(s.notna().sum()), n),
                    examples=example_values(s, None, max_examples),
                    details={"leading_zeros": 0, "name_or_uniqueness": True},
                    recommended="leave",
                    reason_key="reason_id_like",
                    actionable=False,
                )
            )
        nunique_all = nunique_present + (1 if bool(s.isna().any()) else 0)
        if nunique_all <= 1:
            issues.append(
                Issue(
                    id=f"constant:{col}",
                    kind="constant",
                    column=str(col),
                    count=n,
                    pct=1.0,
                    examples=example_values(s, None, min(max_examples, 2)),
                    details={"value": fmt_example(s.iloc[0])},
                    recommended="leave",
                    reason_key="reason_constant",
                    actionable=False,
                )
            )

    issues.extend(_duplicate_issues(df, key_columns, n, max_examples))
    return issues


def build_profile(
    df: pd.DataFrame,
    *,
    source: str,
    encoding: str | None,
    sep: str | None,
    decimal: str,
    thousands: str | None,
    disguised_tokens,
    key_columns=None,
    language: str = "en",
) -> Profile:
    """Build a :class:`Profile` including issues and missing-value statistics."""
    issues = detect_issues(
        df,
        disguised_tokens=disguised_tokens,
        decimal=decimal,
        thousands=thousands,
        key_columns=key_columns,
    )
    # Reuse the detection pass instead of scanning every column again.
    hidden = {str(c): 0 for c in df.columns}
    for issue in issues:
        if issue.kind == "disguised_missing" and issue.column is not None:
            hidden[str(issue.column)] = issue.count
    return Profile(
        rows=len(df),
        columns=len(df.columns),
        column_names=[str(c) for c in df.columns],
        dtypes={str(c): str(df[c].dtype) for c in df.columns},
        missing_counts={str(c): int(df[c].isna().sum()) for c in df.columns},
        disguised_counts=hidden,
        encoding=encoding,
        sep=sep,
        decimal=decimal,
        source=source,
        issues=issues,
        language=language,
    )

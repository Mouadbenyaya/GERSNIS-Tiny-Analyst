"""Pure, vectorized cleaning operations.

Every function works on a DataFrame passed by the executor (already a copy).
No row-wise ``apply``/``iterrows`` is used; all operations are pandas/numpy
vectorized so a 1M-row frame stays fast.  Each function returns a small info
dict (counts + before/after examples) used by preview and the report.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .utils import (
    as_nullable_int,
    canonical_value,
    disguised_mask,
    fmt_example,
    normalize_key,
    parse_numeric_series,
)


def strip_text(df: pd.DataFrame, column: str) -> dict[str, Any]:
    s = df[column]
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return {"affected": 0, "before": None, "after": None}
    before = s.iloc[0] if len(s) else None
    # combine_first keeps every non-string value intact (ints, dates, ...):
    # stripping must never turn a value into NaN.
    stripped = s.str.strip()
    changed = stripped.ne(s).fillna(False) & stripped.notna()
    df[column] = stripped.combine_first(s)
    after = df[column].iloc[0] if len(df) else None
    return {
        "affected": int(changed.sum()),
        "before": fmt_example(before) if before is not None else None,
        "after": fmt_example(after) if after is not None else None,
    }


def collapse_spaces(df: pd.DataFrame, column: str) -> dict[str, Any]:
    s = df[column]
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return {"affected": 0, "before": None, "after": None}
    collapsed = s.str.replace(r"\s+", " ", regex=True)
    changed = collapsed.ne(s).fillna(False) & collapsed.notna()
    before = s.iloc[0] if len(s) else None
    df[column] = collapsed.combine_first(s) if s.dtype == object else collapsed
    return {
        "affected": int(changed.sum()),
        "before": fmt_example(before) if before is not None else None,
        "after": fmt_example(df[column].iloc[0]) if len(df) else None,
    }


def disguised_to_na(df: pd.DataFrame, column: str, tokens) -> dict[str, Any]:
    s = df[column]
    mask = disguised_mask(s, tokens)
    example = s[mask].iloc[0] if mask.any() else None
    df.loc[mask, column] = pd.NA
    return {
        "affected": int(mask.sum()),
        "before": fmt_example(example) if example is not None else None,
        "after": "NaN",
    }


def canonical_merge(df: pd.DataFrame, column: str, groups: list[dict]) -> dict[str, Any]:
    s = df[column]
    keys = normalize_key(s)
    total = 0
    before = None
    for group in groups:
        canonical = str(group.get("canonical", ""))
        key = str(group.get("key", ""))
        if not key:  # pragma: no cover - defensive
            key = normalize_key(pd.Series([canonical])).iloc[0]
        mask = (
            keys.eq(key)
            & s.notna()
            & s.astype("string").ne(canonical).fillna(False)
        )
        if total == 0 and mask.any() and before is None:
            before = s[mask].iloc[0]
        total += int(mask.sum())
        df.loc[mask, column] = canonical
    return {
        "affected": total,
        "groups": len(groups),
        "before": fmt_example(before) if before is not None else None,
        "after": fmt_example(df.loc[df[column].notna(), column].iloc[0])
        if df[column].notna().any()
        else None,
    }


def convert_numeric(
    df: pd.DataFrame,
    column: str,
    *,
    to: str = "float",
    decimal: str = ".",
    thousands: str | None = None,
) -> dict[str, Any]:
    s = df[column]
    parsed = parse_numeric_series(s, decimal=decimal, thousands=thousands)
    before = s.dropna().iloc[0] if s.notna().any() else None
    if to == "int":
        df[column] = as_nullable_int(parsed)
        dtype = str(df[column].dtype)
    else:
        df[column] = pd.to_numeric(parsed, errors="coerce").astype("Float64")
        dtype = "Float64"
    return {
        "affected": int(parsed.notna().sum()),
        "dtype": dtype,
        "before": fmt_example(before) if before is not None else None,
        "after": fmt_example(df[column].dropna().iloc[0])
        if df[column].notna().any()
        else None,
    }


def convert_string(df: pd.DataFrame, column: str) -> dict[str, Any]:
    s = df[column]
    before = s.dropna().iloc[0] if s.notna().any() else None
    df[column] = s.astype("string")
    return {
        "affected": int(s.notna().sum()),
        "dtype": "string",
        "before": fmt_example(before) if before is not None else None,
        "after": fmt_example(df[column].dropna().iloc[0])
        if df[column].notna().any()
        else None,
    }


def impute(
    df: pd.DataFrame,
    column: str,
    *,
    method: str,
    value: Any = None,
    indicator: str | None = None,
) -> dict[str, Any]:
    s = df[column]
    mask = s.isna()
    count = int(mask.sum())
    numeric_method = method in {"mean", "median"}
    numeric = pd.to_numeric(s, errors="coerce") if numeric_method else None
    if numeric_method:
        fill = numeric.median() if method == "median" else numeric.mean()
        if pd.isna(fill):
            fill = 0
        new = numeric.astype("Float64").fillna(float(fill))
        df[column] = new
    elif method == "mode":
        modes = s.dropna().mode()
        fill = modes.iloc[0] if len(modes) else (value if value is not None else "Unknown")
        df[column] = s.fillna(fill)
    elif method == "constant":
        fill = value if value is not None else "Unknown"
        # A string fill on a numeric column upcasts to object anyway; casting
        # explicitly avoids pandas' "incompatible fill value" future error.
        if not isinstance(fill, (int, float)) and not pd.api.types.is_object_dtype(s):
            s = s.astype(object)
        df[column] = s.fillna(fill)
    else:  # pragma: no cover - guarded by planner
        raise ValueError(f"Unknown imputation method: {method}")
    if indicator:
        df[indicator] = mask.astype("int8")
    return {
        "affected": count,
        "method": method,
        "fill": fmt_example(fill if numeric_method else (modes.iloc[0] if method == "mode" and len(modes) else value)),
        "indicator": indicator,
    }


def drop_rows(df: pd.DataFrame, column: str, reason: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    # .loc boolean indexing already returns new objects: no extra .copy() needed.
    mask = df[column].isna()
    dropped = df.loc[mask].assign(_drop_reason=reason)
    return df.loc[~mask], dropped


def dedupe(
    df: pd.DataFrame, *, subset: list[str] | None, keep: str, reason: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = df.duplicated(subset=subset, keep=keep)
    dropped = df.loc[mask].assign(_drop_reason=reason)
    return df.loc[~mask], dropped

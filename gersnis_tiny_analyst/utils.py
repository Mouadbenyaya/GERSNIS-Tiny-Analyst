"""Small, dependency-free helpers shared by the detector and the executor."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Arrow-backed string arrays (pandas 3.x) use RE2, which rejects "\\u" escapes
# and look-around.  Build the combining-mark class from real characters instead.
_COMBINING_MARKS = "[" + "\u0300" + "-" + "\u036f" + "]"

DEFAULT_DISGUISED_TOKENS = (
    "",
    " ",
    "N/A",
    "NA",
    "n/a",
    "null",
    "NULL",
    "none",
    "-",
    "?",
    "nan",
)


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks (no full-file copy in memory)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schema_signature(columns, dtypes: dict[str, str]) -> str:
    """Stable fingerprint of the *schema* (column names + dtypes), not the data.

    Two monthly exports with identical structure share the same signature even
    when their rows differ, which is exactly what plan replay needs.
    """
    payload = {str(c): str(dtypes.get(str(c), dtypes.get(c, ""))) for c in columns}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def missing_token_set(tokens) -> set[str]:
    """Normalize the configurable token list once (case/space insensitive)."""
    return {str(tok).strip().casefold() for tok in tokens}


def fold_case(text: pd.Series) -> pd.Series:
    """Unicode case folding with a vectorized fast path.

    ``casefold`` is element-wise (a Python loop in pandas) while ``lower`` is a
    C++ kernel.  For ASCII strings the two are identical, so we lower
    everything and only run the exact casefold on the non-ASCII values.
    """
    lowered = text.str.lower()
    non_ascii = lowered.str.contains(r"[^\x00-\x7f]", na=False).fillna(False)
    if bool(non_ascii.any()):
        subset = lowered[non_ascii]
        unique = pd.unique(subset)
        folded = pd.Series(unique, dtype="string").str.casefold()
        mapping = dict(zip(unique.tolist(), folded.tolist()))
        lowered = lowered.mask(non_ascii, subset.map(mapping))
    return lowered


def disguised_mask(s: pd.Series, tokens) -> pd.Series:
    """Boolean mask of *disguised* missing tokens (real NaN is excluded).

    The comparison is case- and surrounding-space-insensitive, so ``" N/A "``,
    ``"n/a"`` and ``"NA"`` are all caught by the configured token list.
    """
    normalized = missing_token_set(tokens)
    if not normalized or pd.api.types.is_numeric_dtype(s):
        return pd.Series(False, index=s.index)
    text = fold_case(s.astype("string").str.strip())
    return s.notna() & text.isin(list(normalized)).fillna(False)


def _normalize_text(text: pd.Series) -> pd.Series:
    text = text.str.strip()
    text = text.str.replace(r"\s+", " ", regex=True)
    # Accent folding is only meaningful for non-ASCII text; skip two passes
    # over 1M rows for plain ASCII columns.
    if bool(text.str.contains(r"[^\x00-\x7f]", na=False).any()):
        text = text.str.normalize("NFKD").str.replace(_COMBINING_MARKS, "", regex=True)
    return fold_case(text)


def normalize_key(s: pd.Series) -> pd.Series:
    """Casefold + strip + collapse spaces + remove accents (deterministic).

    This is *only* used to group candidate variants.  It never merges words:
    two different words keep different keys.  Unicode NFKD plus removal of
    combining marks folds ``"Frañce"`` to ``"france"``.  The element-wise ops
    run on unique values only, then ``factorize`` + a vectorized take expands
    them back (no Python-level per-row mapping).
    """
    text = s.astype("string")
    present = text.dropna()
    if present.empty:
        return text
    unique = pd.unique(present)
    if len(unique) == len(present):
        return _normalize_text(text)
    codes, uniques = pd.factorize(text)
    normalized = _normalize_text(pd.Series(uniques, dtype="string")).to_numpy()
    taken = normalized[np.clip(codes, 0, None)]
    out = pd.Series(taken, index=text.index)
    out[codes < 0] = pd.NA
    return out.astype("string")


def parse_numeric_series(
    s: pd.Series, decimal: str = ".", thousands: str | None = None
) -> pd.Series:
    """Vectorized numeric parsing that understands decimal commas.

    Leading zeros are preserved by the loader; conversion only happens on an
    explicitly approved step, and ID-like columns are excluded before this is
    ever proposed.
    """
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    text = s.astype("string").str.strip()
    if thousands:
        text = text.str.replace(re.escape(thousands), "", regex=True)
    # French/European exports sometimes use a plain space as thousands mark.
    # (No look-around: RE2 in Arrow-backed string arrays does not support it.)
    text = text.str.replace(r"\s+", "", regex=True)
    if decimal == ",":
        text = text.str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def has_leading_zeros(s: pd.Series) -> int:
    """Count non-missing textual values with a meaningful leading zero."""
    if pd.api.types.is_numeric_dtype(s):
        return 0
    text = s.astype("string").str.strip()
    mask = text.str.match(r"^0\d+$", na=False)
    return int(mask.sum())


def fmt_example(value, max_len: int = 36) -> str:
    """Short, single-line representation for question/preview examples."""
    text = repr(value)
    text = text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


def example_values(s: pd.Series, mask: pd.Series | None = None, limit: int = 5) -> list[str]:
    """Up to ``limit`` representative values (never the full column)."""
    work = s if mask is None else s[mask]
    work = work.dropna().head(limit)
    return [fmt_example(v) for v in work.tolist()]


def safe_pct(n: int, total: int) -> float:
    return float(n) / total if total else 0.0


def is_text_series(s: pd.Series) -> bool:
    """True for string/object columns that can safely receive .str operations."""
    dtype = s.dtype
    if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return False
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return False
    return pd.api.types.is_string_dtype(dtype) or dtype == object


def as_nullable_int(s: pd.Series) -> pd.Series:
    """Best-effort nullable integer conversion, preserving NA."""
    numeric = pd.to_numeric(s, errors="coerce")
    if (numeric.dropna() % 1 != 0).any():
        return numeric.astype("Float64")
    return numeric.astype("Int64")


def dedupe_keep(s: pd.Series, keep: str) -> pd.Index:
    """Indices selected by a keep rule (helper used by tests/codegen docs)."""
    return s.index[~s.duplicated(keep=keep)]


def value_counts_map(s: pd.Series) -> dict:
    counts = s.value_counts(dropna=True)
    return {k: int(v) for k, v in counts.items()}


def _is_scalar_nan(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False


def canonical_value(values: pd.Series) -> object:
    """Most frequent non-missing value; ties broken deterministically."""
    counts = values.dropna().value_counts()
    if counts.empty:  # pragma: no cover - guarded by detector
        return ""
    top = counts.max()
    candidates = sorted(str(v) for v in counts[counts == top].index)
    return candidates[0]


def empty_bool(index: pd.Index) -> pd.Series:
    return pd.Series(False, index=index, dtype=bool)

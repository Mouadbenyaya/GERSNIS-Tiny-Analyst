"""Robust CSV loading: encoding, delimiter and decimal detection.

Every CSV is first read as **strings** with NA filtering disabled.  This is a
deliberate conservative choice: it keeps leading zeros in IDs, zip codes and
phone numbers, and it lets the detector see the original disguised-missing
tokens instead of an interpretation imposed by pandas.
"""

from __future__ import annotations

import codecs
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .exceptions import (
    AllNullColumns,
    DataLoadError,
    DuplicateColumns,
    EmptyFile,
    FileNotFound,
    HeaderOnly,
)
from .utils import DEFAULT_DISGUISED_TOKENS, disguised_mask, file_sha256

ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
SEPARATORS = (",", ";", "\t", "|")
SAMPLE_BYTES = 65_536

_DECIMAL_PATTERNS = {
    ",": re.compile(r"^-?\d{1,3}(?:\.\d{3})+,\d+$|^-?\d+,\d+$"),
    ".": re.compile(r"^-?\d{1,3}(?:,\d{3})+\.\d+$|^-?\d+\.\d+$"),
}


@dataclass
class LoadedData:
    """Raw frame plus the detection decisions needed by the report/codegen."""

    df: pd.DataFrame
    source: str
    encoding: str | None = None
    sep: str | None = None
    decimal: str = "."
    from_csv: bool = False
    sha256: str | None = None
    size: int | None = None

    @property
    def thousands(self) -> str | None:
        return "," if self.decimal == "." else ("." if self.decimal == "," else None)


def detect_encoding(path: Path) -> str:
    """Try utf-8, utf-8-sig, cp1252 and latin-1 (in that order) on a byte sample."""
    sample = path.read_bytes()[:SAMPLE_BYTES]
    if not sample:
        raise EmptyFile(f"Empty file: {path}")
    order = ENCODINGS
    if sample.startswith(codecs.BOM_UTF8):
        order = ("utf-8-sig",) + tuple(e for e in ENCODINGS if e != "utf-8-sig")
    for encoding in order:
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"  # latin-1 can decode every byte; unreachable in practice


def _first_text_line(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, newline="") as handle:
        for line in handle:
            if line.strip():
                return line
    return ""


def detect_sep(sample_text: str) -> str:
    """Detect the CSV delimiter with csv.Sniffer and a conservative fallback."""
    try:
        dialect = csv.Sniffer().sniff(sample_text[:8192], delimiters="".join(SEPARATORS))
        if dialect.delimiter in SEPARATORS:
            return dialect.delimiter
    except csv.Error:
        pass
    lines = [line for line in sample_text.splitlines()[:50] if line.strip()]
    if not lines:
        return ","
    scores = {}
    for sep in SEPARATORS:
        counts = [line.count(sep) for line in lines]
        scores[sep] = (min(counts), sum(counts))
    best = max(SEPARATORS, key=lambda s: scores[s])
    return best if scores[best][0] > 0 else ","


def detect_decimal(df: pd.DataFrame) -> str:
    """Infer '.' vs ',' from unambiguous decimal-number patterns."""
    counts = {".": 0, ",": 0}
    for values in df.head(20_000).itertuples(index=False, name=None):
        for value in values:
            if not isinstance(value, str):
                continue
            text = value.strip()
            for candidate, pattern in _DECIMAL_PATTERNS.items():
                if pattern.match(text):
                    counts[candidate] += 1
    if counts[","] > counts["."]:
        return ","
    return "."


def _header_names(path: Path, encoding: str, sep: str) -> list[str]:
    line = _first_text_line(path, encoding)
    if not line:
        raise EmptyFile(f"Empty file: {path}")
    try:
        return next(csv.reader([line], delimiter=sep))
    except csv.Error as exc:  # pragma: no cover - defensive
        raise DataLoadError(f"Could not parse CSV header: {exc}") from exc


def _validate(df: pd.DataFrame, *, source: str, tokens) -> None:
    if df.empty or len(df.columns) == 0:
        raise EmptyFile(f"The dataset has no usable rows or columns: {source}")
    duplicates = sorted({str(c) for c in df.columns if list(df.columns).count(c) > 1})
    if duplicates:
        raise DuplicateColumns(
            "Duplicate column names are not supported: " + ", ".join(duplicates)
        )
    all_missing = []
    for col in df.columns:
        s = df[col]
        if int(s.notna().sum()) == 0 and int(disguised_mask(s, tokens).sum()) == 0:
            all_missing.append(str(col))
    if len(all_missing) == len(df.columns):
        raise AllNullColumns(all_missing)


def load_csv(
    path: str | Path,
    *,
    encoding: str | None = None,
    sep: str | None = None,
    decimal: str | None = None,
    disguised_tokens=DEFAULT_DISGUISED_TOKENS,
) -> LoadedData:
    """Load a CSV with auto-detected encoding/delimiter/decimal separator."""
    p = Path(path)
    if not p.exists():
        raise FileNotFound(f"File not found: {p}")
    if not p.is_file():
        raise DataLoadError(f"Not a file: {p}")
    if p.stat().st_size == 0:
        raise EmptyFile(f"Empty file: {p}")

    chosen_encoding = encoding or detect_encoding(p)
    sample = p.read_bytes()[:SAMPLE_BYTES].decode(chosen_encoding, errors="replace")
    chosen_sep = sep or detect_sep(sample)
    header = _header_names(p, chosen_encoding, chosen_sep)

    dupes = sorted({name for name in header if header.count(name) > 1})
    if dupes:
        raise DuplicateColumns("Duplicate column names are not supported: " + ", ".join(dupes))

    try:
        df = pd.read_csv(
            p,
            sep=chosen_sep,
            encoding=chosen_encoding,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            names=header,
            skiprows=1,
        )
    except pd.errors.EmptyDataError as exc:
        raise EmptyFile(f"Empty file: {p}") from exc
    except pd.errors.ParserError as exc:
        raise DataLoadError(
            f"Malformed CSV {p} (delimiter {chosen_sep!r}): {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise DataLoadError(f"Could not decode {p} as {chosen_encoding}: {exc}") from exc

    if df.empty:
        raise HeaderOnly(f"Header-only file (no data rows): {p}")
    _validate(df, source=str(p), tokens=disguised_tokens)
    chosen_decimal = decimal or detect_decimal(df)
    return LoadedData(
        df=df,
        source=str(p),
        encoding=chosen_encoding,
        sep=chosen_sep,
        decimal=chosen_decimal,
        from_csv=True,
        sha256=file_sha256(p),
        size=p.stat().st_size,
    )


def from_dataframe(
    df: pd.DataFrame,
    *,
    decimal: str | None = None,
    disguised_tokens=DEFAULT_DISGUISED_TOKENS,
) -> LoadedData:
    """Wrap a user DataFrame in a defensive deep copy and validate it."""
    if not isinstance(df, pd.DataFrame):
        raise DataLoadError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    copy = df.copy(deep=True)
    _validate(copy, source="DataFrame", tokens=disguised_tokens)
    return LoadedData(
        df=copy,
        source="DataFrame",
        encoding=None,
        sep=None,
        decimal=decimal or ".",
        from_csv=False,
    )

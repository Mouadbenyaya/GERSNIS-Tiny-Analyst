# GERSNIS Tiny Analyst v0.1

Lightweight Python library for **interactive, human-in-the-loop dataset cleaning**.

Workflow: **Analyze → Ask → Plan → Preview → Clean → Report**

It is a library (plus a thin CLI), not a SaaS, web app or chatbot.
**No LLM, no ML, no external API**: deterministic rules only.

Core principle: **no destructive change without explicit approval, and the original data is never modified.**

## Features

- CSV loading with automatic encoding (`utf-8`, `utf-8-sig`, `cp1252`, `latin-1`) and delimiter (`, ; \t |`) detection; decimal-comma detection
- Leading zeros preserved: ID / zip / phone-like columns are never converted to numbers
- Detection: missing values, disguised-missing tokens (`N/A`, `?`, `-`, empty, ...), exact and key-based duplicates, whitespace and case/accent/space text variants, numbers stored as text, mixed types, constant and ID-like columns
- Question engine that asks only about real issues, shows count / %, 3–5 examples, a recommended default with a one-line reason, and a skip option
- Grouped decisions ("apply to all columns with this issue"), safe-defaults shortcut, imputation indicator columns, invalid-answer retries, Ctrl-C safety
- Pydantic `CleaningPlan`: inspectable (`to_dataframe()`), serializable (`to_json` / `from_json`), replayable on next month's file (`apply_plan`)
- Preview without mutation; all-or-nothing execution on a deep copy; per-step before/after logging
- Report exportable to JSON, Markdown and self-contained HTML
- `to_code()`: standalone pandas script equivalent to the approved plan
- `save_dropped_rows()`: every removed row exported with its reason
- English by default, French via `language="fr"`

## Install

```bash
pip install -e .
# with the optional CLI extra (Rich)
pip install -e .[cli]
# development tools (pytest, coverage, nbformat)
pip install -e .[dev]
```

Requires Python 3.10+, pandas, numpy and pydantic v2.

## 5-minute quick start on the messy customer example

`tests/data/messy_customers.csv` is a deliberately dirty 206-row export:
semicolon separator, cp1252 accents, decimal commas, disguised missing tokens,
whitespace/case/accent variants, exact and key duplicates, leading-zero IDs,
numbers stored as text, an almost-empty column.

```python
from gersnis_tiny_analyst import AutoCleaner

cleaner = AutoCleaner("tests/data/messy_customers.csv", key_columns=[["email"]])
profile = cleaner.analyze()          # profile + detected issues
print(profile)

plan = cleaner.interactive()         # asks questions, builds the plan
preview = cleaner.preview()          # no mutation
result = cleaner.clean()             # runs approved operations on a copy
cleaner.save("cleaned.csv")          # refuses to overwrite unless overwrite=True
report = cleaner.report()            # object + printable + exportable
```

In a notebook, just call the methods in separate cells: `plan.to_dataframe()` is
a readable table, `preview` prints the operations, and the report renders with
`report.to_html()`.

Non-interactive (tests, CI, scheduled jobs) with explicit approval:

```python
plan = cleaner.auto(policy="conservative")   # safe actions only, no prompts
plan = cleaner.auto(policy="conservative", approve=True)  # explicit approval
cleaner.preview()
cleaner.clean()
```

`conservative` only proposes non-destructive actions (whitespace cleanup,
token-to-missing conversion, type conversion). It never drops rows, imputes
values or merges text variants.

## Saved plan replay for monthly refresh

```python
from gersnis_tiny_analyst import AutoCleaner, CleaningPlan

# Month 1: build and save the plan
cleaner = AutoCleaner("customers_january.csv")
cleaner.auto(policy="conservative", approve=True)
cleaner.plan.to_json("plan.json")

# Month 2: replay it on the new file
plan = CleaningPlan.from_json("plan.json")
cleaner = AutoCleaner("customers_february.csv")
cleaner.apply_plan(plan)   # warns about missing columns and uncovered new issues
cleaner.preview()
cleaner.clean()
```

## Generated pandas code

```python
code = cleaner.to_code()
open("clean_customers.py", "w").write(code)
```

The generated script imports only pandas and reproduces the same result as
executing the plan (covered by the test suite).

## Reports

```python
report = cleaner.report()
report.to_json()       # machine-readable
report.to_markdown()   # terminal / notebook / docs
report.to_html()       # self-contained HTML, no extra dependency
```

Sections: rows/columns before/after, per-column missing counts, converted
disguised tokens, duplicates removed, normalized text counts, applied vs
skipped operations with reasons, rows dropped by reason, warnings, detected
encoding/delimiter, library version and timestamp.

## CLI

```bash
gersnis-tiny analyze file.csv
gersnis-tiny clean file.csv --out cleaned.csv [--plan plan.json] [--yes-safe-defaults]
```

## Supported operations

| Area | Operations |
| --- | --- |
| Missing | mean, median, mode, constant, drop rows, leave |
| Duplicates | remove exact or by key subset, keep first/last |
| Text | strip, collapse spaces, canonical-variant merge (case/accent/space groups) |
| Types | approved conversion to nullable integer / decimal / string |

Execution order is fixed and documented: strip → disguised-missing → text
normalization → approved type conversion → missing-value handling → duplicates.
Earlier steps run first so later destructive steps see final values.

## Architecture

```
gersnis_tiny_analyst/
├── cleaner.py         # AutoCleaner: the public API
├── loaders.py         # encoding/delimiter/decimal detection, validation
├── detector.py        # deterministic issue detection
├── question_engine.py # questions, options, answers, retries
├── planner.py         # answers -> CleaningPlan
├── strategies.py      # vectorized operations
├── executor.py        # all-or-nothing execution on a copy
├── report.py          # JSON / Markdown / HTML report
├── codegen.py         # standalone pandas script
├── models.py          # Pydantic Issue / PlanStep / CleaningPlan / Profile
├── exceptions.py      # custom exception hierarchy
└── i18n.py            # all user strings (en / fr)
```

## Performance

Measured on a Windows machine with Python 3.14 / pandas 3.0:

- `tests/test_performance.py` (marked `slow`): **1,000,050 rows × 20 columns →
  analyze + plan + preview + clean in ~23 s** (24 issues, 20 steps; 22.6-54.6 s
  observed across runs depending on machine load), run with
  `python -m pytest -m slow -q -s`. The test asserts < 60 s (or < 120 s when
  line coverage instrumentation is active).

All operations are vectorized pandas; there is no row-wise `apply`. Each
per-column mask/parse runs once per column and is reused by the detectors, and
case folding uses the C++ `lower` kernel with exact `casefold` applied only to
non-ASCII values.

## Saving files: utf-8-sig vs utf-8

`cleaner.save(path, encoding="utf-8-sig")` is the default: the BOM makes
Excel (including French Excel with accented text) open the file correctly.
Pass `encoding="utf-8"` when the output feeds a pipeline that must not see a
BOM (databases, most CLIs, Spark, etc.). `save()` never prompts: it raises
unless `overwrite=True` is passed explicitly.

## Tests

```bash
python -m pytest -q
python -m pytest -m slow -q -s
python -m pytest --cov=gersnis_tiny_analyst --cov-report=term-missing
```

Current result: **105 passed** (91% line coverage), including a 1M-row
performance smoke test.

## Conservative engineering decisions

- CSVs are read as strings (`dtype=str`, `keep_default_na=False`) so leading
  zeros survive and pandas never imposes its own NA interpretation.
- Disguised-missing tokens are only converted to missing after approval;
  token matching is case- and space-insensitive.
- Text variants are grouped by casefold + strip + accent folding only. No fuzzy
  or semantic matching: different words are never merged.
- ID-like columns are excluded from numeric conversion and imputation.
- Imputation and variant merging are flagged destructive; conservative mode
  never applies them, and an indicator column can be added for imputations.
- A file whose columns are all empty is a hard error (`AllNullColumns`).
- `save()` always raises unless `overwrite=True`; it never prompts.

## Known limitations (v0.1)

- No ML/anomaly detection, no outlier handling
- No fuzzy/semantic variant suggestions
- No Excel, Polars or database connectors
- No date parsing
- No web UI
- CLI is intentionally minimal

## Roadmap (prioritized v0.2 ideas)

1. Excel input (`.xlsx`) and multi-sheet selection
2. Fuzzy variant suggestions (proposal only, always human-confirmed)
3. Date/period column parsing and normalization
4. Outlier review (IQR / z-score) with preview, never auto-removal
5. Polars backend for very large files
6. Cross-file plan drift report (schema changes between monthly refreshes)
7. Rich-based terminal UI as an optional extra

## Contributing

Issues and pull requests are welcome. Run `python -m pytest -q` before
submitting; new detectors need a fixture row and a test that covers both the
detection and the proposed action.

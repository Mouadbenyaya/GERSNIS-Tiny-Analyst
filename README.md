# GERSNIS Tiny Analyst

**A Smart, Deterministic Python Data Cleaning Assistant with Human Approval.**

`gersnis-tiny-analyst` is a lightweight Python library (plus a thin CLI) for
interactive, human-in-the-loop dataset cleaning with pandas.
Workflow: **Analyze → Question → Plan → Preview → Approve → Clean → Report.**

No LLM, no machine learning, no external API: every decision is a transparent,
deterministic rule you can explain to a manager or an auditor.

---

## The problem it solves

Real-world CSV exports (Excel, CRMs, ERPs, French/European systems) are messy in
predictable ways: disguised missing values (`N/A`, `?`, empty strings), decimal
commas and thousands separators, inconsistent casing and accents, duplicates,
numbers stored as text, and IDs with leading zeros. One-off cleaning scripts are
not reproducible, silently destroy data, and cannot be justified afterwards.

GERSNIS Tiny Analyst turns that work into an explicit, reviewable process:
detect the issues, ask only when something was found, build a structured plan,
preview it, require approval, execute it transactionally, and produce a report
plus an equivalent pandas script.

## The workflow

```
Analyze → Question → Plan → Preview → Approve → Clean → Report
analyze()  interactive()  plan  preview()  approve  clean()  report()/to_code()
```

## Key features

- CSV loading with automatic encoding (`utf-8`, `utf-8-sig`, `cp1252`, `latin-1`)
  and delimiter (`, ; \t |`) detection, plus decimal-comma detection.
- Leading zeros preserved: ID, zip and phone-like columns are never converted
  to numbers.
- Detection of missing and *disguised* missing values, exact and key-based
  duplicates, whitespace/case/accent text variants, numbers stored as text,
  mixed types, constant and ID-like columns.
- An interactive question engine that asks only about real issues, shows
  counts, percentages and examples, recommends a default with a reason, groups
  decisions across columns, and never offers mean/median on IDs.
- A Pydantic `CleaningPlan`: inspectable, serializable, replayable.
- Preview without mutation, transactional execution on a copy.
- Reports as JSON, Markdown and self-contained HTML.
- Standalone pandas code generation (`to_code()`).
- Non-interactive mode for tests, CI and scheduled jobs.
- English by default, French with `language="fr"`.

## Safety principles

| Principle | How it is enforced |
|---|---|
| Human-in-the-loop | Every step comes from an explicit answer; destructive options are confirmed; `clean()` refuses an unapproved plan (`ApprovalError`). |
| Data integrity | The input is deep-copied on load and never written; `AutoCleaner.df` returns a defensive copy; tests assert deep equality after analyze/preview/clean. |
| Deterministic processing | Rule-based detectors and a fixed execution order (strip → disguised missing → text normalization → type conversion → missing handling → duplicates). |
| Transactional execution | All steps run on a private copy; any failure raises `ExecutionError` identifying the step, discards the result, and leaves the original intact. |
| Explicit approval | Planner never pre-approves steps; `auto(...)`/`apply_plan(...)` do not approve implicitly; the executor re-checks each step. |
| No LLM required | No network calls, no models; only pandas/numpy/pydantic. |

## Installation

Python 3.10+ is required.

```bash
# from the project directory (editable, for development)
pip install -e .

# with the optional CLI/Rich extra
pip install -e .[cli]

# development tools (pytest, coverage)
pip install -e .[dev]

# from a built wheel or sdist
pip install dist/gersnis_tiny_analyst-0.1.0-py3-none-any.whl
pip install dist/gersnis_tiny_analyst-0.1.0.tar.gz
```

Use a clean virtual environment if an older copy of the package is installed
somewhere else on the machine: an installed copy can shadow the local source
depending on the current directory.

## Quick start

```python
from gersnis_tiny_analyst import AutoCleaner

cleaner = AutoCleaner("customers.csv")     # or AutoCleaner(df), or with key_columns=[["email"]]
profile = cleaner.analyze()                 # profile + detected issues
plan    = cleaner.interactive()             # asks questions, builds the plan
preview = cleaner.preview()                 # no mutation
result  = cleaner.clean()                   # runs approved operations on a copy
cleaner.save("cleaned.csv")                 # refuses to overwrite unless overwrite=True
report  = cleaner.report()                  # object + printable + exportable
```

Non-interactive (tests, CI, scheduled jobs) with explicit approval:

```python
plan = cleaner.auto(policy="conservative")            # safe actions only, no prompts
plan = cleaner.auto(policy="conservative", approve=True)  # explicit approval
cleaner.preview()
cleaner.clean()
```

The conservative policy only proposes non-destructive actions (whitespace
cleanup, disguised-missing conversion, type conversion). It never drops rows,
imputes values or merges text variants.

## The example CSV

`tests/data/messy_customers.csv` is a 206-row export stored as **cp1252** with
a **semicolon** separator (accents, decimal commas, disguised missing values,
text variants, duplicates, leading-zero IDs). Excerpt:

```
customer_id;email;full_name;country;city;monthly_spend;age;segment;zip_code;external_ref;notes
001000;user1@example.com;  josé dubois  ;france ;Paris;N/A;;N/A;47932;REF-00001;
001001;user2@example.com;Élodie Moreau;France;Lyon;237 116,64;55;Retail;54811;REF-00002;review pending
001002;user3@example.com;François Bernard;France;Marseille;985,11;22;Retail;55643;REF-00003;review pending
001003;user4@example.com;Anaïs Martín;France;Bordeaux;2316 199,15;21;Retail;51994;REF-00004;review pending
```

Every reader decision made on this file is reported: detected encoding,
delimiter and decimal separator.

## Issue detection

Each issue carries a stable id (for answers), a count and percentage, examples,
and a recommendation with a reason:

- **missing values** – real NaN plus disguised tokens (`""`, `" "`, `N/A`, `NA`,
  `n/a`, `null`, `NULL`, `none`, `-`, `?`, `nan`; the list is configurable). The
  token match is case- and space-insensitive.
- **disguised missing** – the hidden tokens themselves, reported separately;
  converting them to missing requires approval.
- **exact duplicates** and **key duplicates** (on columns you choose, with
  `keep="first"|"last"`).
- **whitespace** – leading/trailing and multiple internal spaces.
- **text variants** – values that differ only by case, accents or surrounding
  spaces, grouped by casefold + strip + accent folding. The most frequent
  spelling is proposed as canonical. No fuzzy or semantic matching: different
  words are never merged.
- **numbers stored as text**, **mixed types**, **constant columns**, **ID-like
  columns** (high uniqueness or ID-ish names) – hints only, never auto-applied.

## Interactive questions

Each question shows the column, the count and percentage, 3–5 examples, a
marked recommended default with a one-line reason, and a `skip` option:

```
Column 'monthly_spend' | missing values | affected: 28 (13.6%)
  Examples: 'N/A'
  Recommended: median — numeric column, strongly skewed: median resists outliers
  Your choice [median]:
```

- Grouped decisions: apply one choice to all columns with the same issue.
- "Accept all recommended safe defaults" is offered first; destructive actions
  (dropping rows, imputing, merging variants) are always confirmed.
- Imputation can add an indicator column (`age_was_missing`).
- Invalid input is re-asked (max 3 retries, then safely skipped); Ctrl-C keeps
  the original data and the plan built so far.
- Works in a terminal and in Jupyter (plain `input()`/`print()`).

## Building a CleaningPlan

```python
from gersnis_tiny_analyst import AutoCleaner

cleaner = AutoCleaner(df)
cleaner.auto(policy="conservative")
plan = cleaner.plan

plan.to_dataframe()        # inspectable table, one row per step
plan.to_json("plan.json")  # serialize
print(plan.destructive_steps)  # rows/drops/merges that need care
```

Each step records: column, issue, strategy, parameters, expected affected rows,
`destructive`, `approved` and a reason.

Plans are validated before execution: unknown strategies, missing columns,
invalid parameters (`keep`, `method`, `decimal`), destructive strategies not
flagged destructive, duplicated steps and contradictions (double imputation,
impute + drop on the same column, conflicting conversions) are rejected with a
`PlanError`.

## Explicit approval

- The planner **never** marks a step approved.
- `auto(policy="conservative")` leaves the plan unapproved; `auto(..., approve=True)`
  approves it explicitly.
- `interactive()` approves the plan at the end of the dialogue, because every
  step was answered (destructive ones confirmed).
- `clean()` raises `ApprovalError` if any active step is not approved;
  `clean(approve=True)` is the explicit escape hatch.
- The executor itself re-checks approval for every step, even when called
  directly.

## Preview and clean

`preview()` executes the plan on a copy and returns operations, affected
rows/values, before/after examples, rows that would be lost (count and
percentage) and warnings for destructive steps. Nothing is modified.

`clean()` executes the approved plan on a copy and returns the cleaned frame;
the logs record before/after counts per step. On failure it raises
`ExecutionError` naming the step, keeps the original data, and leaves no
cleaned result (a previous result is discarded rather than served stale).

## Applying a saved plan (monthly refresh)

```python
from gersnis_tiny_analyst import AutoCleaner, CleaningPlan

# Month 1
cleaner = AutoCleaner("customers_january.csv")
cleaner.auto(policy="conservative", approve=True)
cleaner.plan.to_json("plan.json")

# Month 2
plan = CleaningPlan.from_json("plan.json")
cleaner = AutoCleaner("customers_february.csv")
cleaner.apply_plan(plan)              # warns: content changed, new issues, extra columns
cleaner.apply_plan(plan, strict=True) # refuses structural incompatibilities
cleaner.preview()
cleaner.clean()
```

Every plan records the identity of the exact source file (`source_sha256`,
`source_size`, `source_rows`) **and** the compatibility of its structure
(`source_dtypes`, `schema_signature`). A new month with the same schema is
accepted with a warning; a changed schema is reported, and in strict mode
refused. Missing columns always raise; extra columns are never an error.

## Reports

```python
report = cleaner.report()
print(report.to_markdown())
report.to_json()   # machine-readable
report.to_html()   # self-contained HTML, no extra dependency
```

Content: rows/columns before and after, missing counts per column, converted
disguised tokens, duplicates removed, normalized text counts, applied vs
skipped operations with reasons, rows dropped by reason, warnings, detected
encoding/delimiter, library version and timestamp.

## Generated pandas code

```python
code = cleaner.to_code()
open("clean_customers.py", "w").write(code)
```

The generated script imports only pandas (the small helper functions are
included), and reproduces the same result as executing the plan. It is covered
by an equivalence test (`assert_frame_equal` between the executor output and
the generated code output).

## Error handling

All library errors derive from `gersnis_tiny_analyst.exceptions.GersnisError`:

| Exception | When |
|---|---|
| `FileNotFound` | input path does not exist |
| `EmptyFile`, `HeaderOnly` | no data at all / header without rows |
| `DuplicateColumns` | duplicate column names |
| `AllNullColumns` | every column is empty |
| `DataLoadError` | malformed CSV, undecodable file, bad input type |
| `PlanError` | invalid plan or incompatible schema in strict mode |
| `ApprovalError` | executing an unapproved plan/step |
| `NoPlanError` | preview/clean/save called before a plan exists |
| `ExecutionError` | a step failed; carries the step index, strategy, column |

## CLI

```bash
gersnis-tiny analyze file.csv
gersnis-tiny clean file.csv --out cleaned.csv [--plan plan.json] [--yes-safe-defaults]
```

The CLI is an optional extra (`pip install -e .[cli]`); the library API is the
priority.

## Performance and memory

On a Windows machine with Python 3.14 / pandas 3.0:

- 1,000,050 rows × 20 columns: analyze + plan + preview + clean in **~23 s**
  (22.6–54.6 s observed depending on machine load; the slow test asserts a
  60 s bound, or 120 s under coverage instrumentation).
- Memory (tracemalloc): a 255.5 MB input peaks at **324.9 MB (1.3×)**. RSS
  measurement with psutil shows ~1 GB peak for the same workload, dominated by
  transient string intermediates, and ~780 MB retained after `clean()` (the
  original, the cleaned result, and the copy returned to the caller).

All operations are vectorized pandas; there is no row-wise `apply`.

## Known limitations (v0.1)

- No ML/anomaly detection, no outlier handling.
- No fuzzy or semantic variant suggestions.
- No Excel, Polars or database connectors; CSV in, CSV out.
- No date parsing.
- No web UI; the CLI is minimal.
- Encoding detection is heuristic (cp1252 vs latin-1 can be ambiguous).
- `preview()` then `clean()` executes the plan twice (memory cost, by design).
- Text variant grouping uses casefold + accent folding only; regional
  spellings (`Germany` vs `Allemagne`) are never merged.
- The test suite runs on the pandas version installed locally; no CI matrix is
  configured in this repository.

## Complete end-to-end example

```python
import warnings
from gersnis_tiny_analyst import AutoCleaner, CleaningPlan

cleaner = AutoCleaner("customers.csv", key_columns=[["email"]], language="en")

# 1. Analyze
profile = cleaner.analyze()
print(profile)                      # printable profile with issues

# 2. Build and approve a conservative plan (or use interactive() for Q&A)
plan = cleaner.auto(policy="conservative", approve=True)

# 3. Preview, then execute
print(cleaner.preview())
cleaned = cleaner.clean()

# 4. Save outputs
cleaner.save("cleaned.csv", overwrite=False)
cleaner.save_dropped_rows("dropped.csv", overwrite=False)
report = cleaner.report()
open("report.md", "w", encoding="utf-8").write(report.to_markdown())
open("clean_customers.py", "w", encoding="utf-8").write(cleaning_code := cleaner.to_code())

# 5. Next month: replay
plan.to_json("plan.json")
next_cleaner = AutoCleaner("customers_next_month.csv", key_columns=[["email"]])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    next_cleaner.apply_plan(CleaningPlan.from_json("plan.json"), strict=True)
next_cleaner.preview()
next_cleaner.clean()
```

See `examples/quickstart.py` and `examples/replay_plan.py` for runnable versions.

## Project layout

```
gersnis_tiny_analyst/
├── cleaner.py          # AutoCleaner: the public API
├── loaders.py          # encoding/delimiter/decimal detection, validation, fingerprints
├── detector.py         # deterministic issue detection
├── question_engine.py  # questions, options, answers, retries
├── planner.py          # answers -> CleaningPlan
├── strategies.py       # vectorized operations
├── executor.py         # all-or-nothing execution on a copy
├── report.py           # JSON / Markdown / HTML report
├── codegen.py          # standalone pandas script
├── models.py           # Pydantic Issue / PlanStep / CleaningPlan / Profile
├── exceptions.py       # custom exception hierarchy
└── i18n.py             # all user strings (en / fr)
```

## Tests

```bash
python -m pytest -q                 # full suite (includes the slow 1M-row test)
python -m pytest -m "not slow" -q    # fast suite
python -m pytest --cov=gersnis_tiny_analyst --cov-report=term-missing
```

Current result: **216 passed** (96% line coverage), including a 1M-row
performance smoke test. Test data lives in `tests/data/` and is never written
to by the suite (all outputs go to pytest's `tmp_path`).

## License

MIT. See [LICENSE](LICENSE).

## Contributing

Issues and pull requests are welcome. Run `python -m pytest -q` before
submitting; new detectors need a fixture row and a test that covers both the
detection and the proposed action. Keep the public API stable and never weaken
a safety check.

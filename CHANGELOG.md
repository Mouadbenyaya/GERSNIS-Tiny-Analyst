# Changelog

All notable changes to this project are documented here.
Format inspired by [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-12-16

First public release of GERSNIS Tiny Analyst.

### Added

- `AutoCleaner` public API: `analyze()`, `interactive()`, `auto()`,
  `apply_plan()`, `preview()`, `clean()`, `report()`, `to_code()`, `save()`,
  `save_dropped_rows()`.
- CSV loading with automatic encoding (`utf-8`, `utf-8-sig`, `cp1252`,
  `latin-1`) and delimiter (`, ; \t |`) detection, plus decimal-comma handling.
- Deterministic issue detection: missing and disguised-missing values, exact
  and key-based duplicates, whitespace/case/accent text variants, numbers
  stored as text, mixed types, constant and ID-like columns.
- Interactive question engine with grouped decisions, recommended defaults with
  reasons, retries on invalid input, Ctrl-C safety, indicator columns, and
  English/French messages.
- Pydantic `CleaningPlan` with per-step validation, contradiction detection,
  JSON serialization, and schema/source fingerprints for replay.
- `apply_plan()` with schema drift detection and an optional strict mode.
- All-or-nothing execution on a defensive copy, with step-level error
  identification.
- Reports exportable as JSON, Markdown and self-contained HTML.
- Standalone pandas script generation equivalent to the approved plan.
- Thin CLI (`gersnis-tiny analyze|clean`).
- Test suite (215 tests, 96% line coverage) including a 1M-row performance
  smoke test and 1M-row memory measurements.

### Security

- A destructive strategy smuggled into a plan without the `destructive` flag is
  refused by the executor itself (fail-closed).
- Plans are never pre-approved by the planner; unapproved execution raises
  `ApprovalError`.
- The original data is never modified; test coverage asserts deep equality
  after every workflow stage.

### Known limitations

- No ML/anomaly detection, no outlier handling, no fuzzy matching.
- No Excel, Polars or database connectors; CSV in, CSV out.
- No date parsing, no web UI.

"""Performance smoke test: 1M rows x 20 columns, marked slow.

Run with:  python -m pytest -m slow -q -s
The measured time is printed and asserted against a generous bound so the
test stays meaningful without being flaky on slower machines.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from gersnis_tiny_analyst import AutoCleaner

ROWS = 1_000_000
COLS = 20
# Measured 22.6-54.6 s across runs on the development machine (wall-clock
# varies with machine load). 60 s is the tightest bound that is not flaky here
# while still catching a real degradation: an accidental O(n^2) path once
# pushed this past 800 s.
BUDGET_SECONDS = 60.0
# Line coverage roughly triples wall-clock time; that overhead is not a
# performance regression, so instrumented runs get their own documented bound.
COVERAGE_BUDGET_SECONDS = 120.0


def _budget() -> float:
    import sys

    return COVERAGE_BUDGET_SECONDS if "coverage" in sys.modules else BUDGET_SECONDS


def _make_frame(rows: int = ROWS, cols: int = COLS) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, pd.Series] = {}
    data["customer_id"] = pd.Series(
        [f"{i + 100000:08d}" for i in range(rows)], dtype="string"
    )
    data["email"] = pd.Series(
        [f"user{i}@example.com" for i in range(rows)], dtype="string"
    )
    first = np.array(["José", "Élodie", "François", "Anaïs", "Luc", "Marie", "Théo", "Inès", "Paul", "Céline"])
    last = np.array(["Dubois", "Martín", "Lemoine", "García", "Bernard", "Petit", "Robert", "Moreau", "Étienne", "Faure"])
    idx = rng.integers(0, len(first), rows)
    names = first[idx] + " " + last[idx]
    whitespace = rng.random(rows) < 0.05
    names = np.where(whitespace, "  " + names + "  ", names)
    data["full_name"] = pd.Series(names, dtype="string")
    countries = np.array(["France", "Germany", "España", "Italy"])
    cvals = countries[rng.integers(0, 4, rows)].astype(object)
    cvals[rng.random(rows) < 0.05] = "FRANCE"
    cvals[rng.random(rows) < 0.05] = "spain"
    data["country"] = pd.Series(cvals, dtype="string")
    data["city"] = pd.Series(
        np.array(["Paris", "Lyon", "Marseille", "Bordeaux", "Lille"])[rng.integers(0, 5, rows)],
        dtype="string",
    )
    spend = rng.uniform(0, 5000, rows).round(2)
    spend_text = pd.Series(
        [f"{v:,.2f}".replace(",", " ").replace(".", ",") for v in spend[: 200_000]],
        dtype="string",
    )
    full = pd.concat([spend_text, pd.Series([f"{v:.2f}" for v in spend[200_000:]])], ignore_index=True)
    missing = rng.random(rows) < 0.03
    full[missing] = "N/A"
    data["monthly_spend"] = full.astype("string")
    ages = rng.integers(18, 80, rows).astype(str)
    ages[rng.random(rows) < 0.05] = "?"
    data["age"] = pd.Series(ages, dtype="string")
    segments = np.array(["Retail", "Wholesale", "online"])
    svals = segments[rng.integers(0, 3, rows)].astype(object)
    svals[rng.random(rows) < 0.05] = "RETAIL"
    data["segment"] = pd.Series(svals, dtype="string")
    zips = np.array([f"{z:05d}" for z in range(rows)])
    data["zip_code"] = pd.Series(zips, dtype="string")
    data["notes"] = pd.Series(
        np.where(rng.random(rows) < 0.9, "", "follow up"), dtype="string"
    )
    for n in range(10):
        if n % 3 == 0:
            data[f"metric_{n}"] = pd.Series(rng.integers(0, 1000, rows), dtype="Int64")
        elif n % 3 == 1:
            data[f"metric_{n}"] = pd.Series(rng.random(rows), dtype="float64")
        else:
            data[f"metric_{n}"] = pd.Series(
                np.where(rng.random(rows) < 0.1, "N/A", np.array(["alpha", "beta", "gamma"])[rng.integers(0, 3, rows)]),
                dtype="string",
            )
    df = pd.DataFrame(data)
    # A few exact duplicate rows
    df = pd.concat([df, df.iloc[:50]], ignore_index=True)
    return df


def test_memory_peak_is_bounded():
    """Peak Python allocations stay within a small multiple of the input."""
    import tracemalloc

    df = _make_frame(rows=50_000)
    in_bytes = int(df.memory_usage(deep=True).sum())
    tracemalloc.start()
    try:
        cleaner = AutoCleaner(df)
        cleaner.analyze()
        cleaner.auto(policy="conservative", approve=True)
        cleaner.preview()
        cleaner.clean()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(
        f"\nMEM: peak {peak / 1e6:.1f} MB for {in_bytes / 1e6:.1f} MB input "
        f"({peak / in_bytes:.1f}x)"
    )
    assert peak < 4 * in_bytes


@pytest.mark.slow
def test_one_million_rows_twenty_columns():
    df = _make_frame()
    assert df.shape[0] >= ROWS and df.shape[1] == COLS

    start = time.perf_counter()
    cleaner = AutoCleaner(df, key_columns=[["email"]])
    profile = cleaner.analyze()
    plan = cleaner.auto(policy="conservative", approve=True)
    cleaner.preview()
    cleaned = cleaner.clean()
    elapsed = time.perf_counter() - start

    print(
        f"\nPERF: {df.shape[0]:,} rows x {df.shape[1]} columns -> "
        f"analyze+plan+preview+clean in {elapsed:.2f}s "
        f"({len(profile.issues)} issues, {len(plan.steps)} steps, "
        f"result {cleaned.shape[0]:,} rows)"
    )
    assert elapsed < _budget(), f"too slow: {elapsed:.1f}s >= {_budget()}s"

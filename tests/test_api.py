"""Public API compatibility snapshot for AutoCleaner.

These tests fail if a documented public method or parameter disappears or is
renamed, which is how v0.1 compatibility is guaranteed across changes.
"""

from __future__ import annotations

import inspect

import pytest

from gersnis_tiny_analyst import AutoCleaner

EXPECTED_METHODS = {
    "analyze": set(),
    "interactive": {"answers", "input_fn", "output_fn", "max_retries"},
    "auto": {"policy", "approve", "add_indicators"},
    "apply_plan": {"plan", "warn", "strict"},
    "preview": set(),
    "clean": {"approve"},
    "report": set(),
    "to_code": set(),
    "save": {"path", "overwrite", "encoding", "sep"},
    "save_dropped_rows": {"path", "overwrite", "encoding"},
}

EXPECTED_INIT = {
    "source",
    "encoding",
    "sep",
    "decimal",
    "disguised_tokens",
    "key_columns",
    "language",
    "constant_value",
    "max_examples",
}


def test_init_parameters():
    params = set(inspect.signature(AutoCleaner.__init__).parameters) - {"self"}
    assert EXPECTED_INIT <= params


@pytest.mark.parametrize("method, expected", sorted(EXPECTED_METHODS.items()))
def test_public_methods(method, expected):
    assert hasattr(AutoCleaner, method)
    params = set(inspect.signature(getattr(AutoCleaner, method)).parameters) - {"self"}
    assert expected <= params, f"{method} lost parameters: {expected - params}"


def test_public_properties():
    for name in ("df", "cleaned_df", "dropped_rows", "warnings", "schema_signature"):
        assert isinstance(getattr(AutoCleaner, name, None), property), name


def test_public_attributes():
    import pandas as pd

    cleaner = AutoCleaner(pd.DataFrame({"x": [" a ", "b"]}))
    assert hasattr(cleaner, "plan")
    assert hasattr(cleaner, "profile")

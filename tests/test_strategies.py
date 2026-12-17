"""Unit tests for the vectorized cleaning operations in strategies.py."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from gersnis_tiny_analyst import strategies


class TestStrip:
    def test_strip_string_column(self):
        df = pd.DataFrame({"x": [" a ", "b", " c"]})
        info = strategies.strip_text(df, "x")
        assert df["x"].tolist() == ["a", "b", "c"]
        assert info["affected"] == 2

    def test_strip_numeric_column_is_noop(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        info = strategies.strip_text(df, "x")
        assert info["affected"] == 0
        assert df["x"].tolist() == [1, 2, 3]

    def test_strip_mixed_object_keeps_non_strings(self):
        df = pd.DataFrame({"x": pd.Series([" a ", 5, None], dtype=object)})
        strategies.strip_text(df, "x")
        # The integer must never be turned into NaN by stripping.
        assert df["x"].tolist()[0] == "a"
        assert df["x"].tolist()[1] == 5
        assert df["x"].isna().tolist() == [False, False, True]

    def test_strip_datetime_column_is_noop(self):
        df = pd.DataFrame({"x": pd.to_datetime(["2024-01-01", "2024-01-02"])})
        info = strategies.strip_text(df, "x")
        assert info["affected"] == 0


class TestCollapse:
    def test_collapse_spaces(self):
        df = pd.DataFrame({"x": ["a   b", " c  d ", "ok"]})
        info = strategies.collapse_spaces(df, "x")
        assert df["x"].tolist() == ["a b", " c d ", "ok"]
        assert info["affected"] == 2

    def test_collapse_numeric_column_is_noop(self):
        df = pd.DataFrame({"x": [1.5, 2.5]})
        info = strategies.collapse_spaces(df, "x")
        assert info["affected"] == 0


class TestDisguised:
    def test_disguised_to_na(self):
        df = pd.DataFrame({"x": ["N/A", "1", "?", "ok"]})
        info = strategies.disguised_to_na(df, "x", ["N/A", "?"])
        assert df["x"].isna().tolist() == [True, False, True, False]
        assert info["affected"] == 2


class TestCanonicalMerge:
    def test_canonical_merge(self):
        df = pd.DataFrame({"country": ["France", "FRANCE", "france ", "Germany"]})
        groups = [{"key": "france", "canonical": "France"}]
        info = strategies.canonical_merge(df, "country", groups)
        assert df["country"].tolist() == ["France", "France", "France", "Germany"]
        assert info["affected"] == 2
        assert info["groups"] == 1


class TestConvert:
    def test_convert_int(self):
        df = pd.DataFrame({"x": ["1", "2", "N/A"]})
        info = strategies.convert_numeric(df, "x", to="int")
        assert str(df["x"].dtype) == "Int64"
        assert info["affected"] == 2

    def test_convert_float_with_decimal_comma(self):
        df = pd.DataFrame({"x": ["1,50", "2,25", ""]})
        info = strategies.convert_numeric(df, "x", to="float", decimal=",")
        assert str(df["x"].dtype) == "Float64"
        assert df["x"].tolist()[0] == 1.5
        assert info["affected"] == 2

    def test_convert_string(self):
        df = pd.DataFrame({"x": [1, 2, None]})
        info = strategies.convert_string(df, "x")
        assert str(df["x"].dtype) == "string"
        assert info["dtype"] == "string"
        assert info["affected"] == 2


class TestImpute:
    def test_impute_median(self):
        df = pd.DataFrame({"x": [1.0, None, 3.0, 10.0]})
        info = strategies.impute(df, "x", method="median")
        assert df["x"].tolist()[1] == 3.0
        assert info["affected"] == 1

    def test_impute_median_all_missing_uses_zero(self):
        df = pd.DataFrame({"x": [None, None]})
        info = strategies.impute(df, "x", method="median")
        assert df["x"].tolist() == [0.0, 0.0]

    def test_impute_mode(self):
        df = pd.DataFrame({"x": ["a", "a", "b", None]})
        info = strategies.impute(df, "x", method="mode")
        assert df["x"].tolist()[-1] == "a"
        assert info["fill"] == "'a'"

    def test_impute_mode_all_missing_falls_back(self):
        df = pd.DataFrame({"x": [None, None]})
        strategies.impute(df, "x", method="mode")
        assert df["x"].tolist() == ["Unknown", "Unknown"]

    def test_impute_constant_on_numeric_column_is_future_proof(self):
        # Regression: a string fill on a float column used to rely on pandas'
        # implicit upcast, which is deprecated and will become an error.
        df = pd.DataFrame({"x": [1.0, None, 3.0]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            strategies.impute(df, "x", method="constant", value="Unknown")
        assert not [
            w for w in caught
            if "fill value" in str(w.message) or "Pandas4" in type(w.message).__name__
        ]
        assert df["x"].tolist() == [1.0, "Unknown", 3.0]

    def test_impute_constant_with_indicator(self):
        df = pd.DataFrame({"x": ["a", None, None]})
        info = strategies.impute(
            df, "x", method="constant", value="Unknown", indicator="x_was_missing"
        )
        assert df["x"].tolist() == ["a", "Unknown", "Unknown"]
        assert df["x_was_missing"].tolist() == [0, 1, 1]
        assert info["indicator"] == "x_was_missing"


class TestRowOperations:
    def test_drop_rows(self):
        df = pd.DataFrame({"x": [1, None, 3, None], "y": ["a", "b", "c", "d"]})
        kept, dropped = strategies.drop_rows(df, "x", "missing:x")
        assert kept["y"].tolist() == ["a", "c"]
        assert dropped["y"].tolist() == ["b", "d"]
        assert dropped["_drop_reason"].tolist() == ["missing:x", "missing:x"]
        # The input frame is untouched.
        assert len(df) == 4

    def test_dedupe_exact(self):
        df = pd.DataFrame({"x": [1, 1, 2], "y": ["a", "a", "b"]})
        kept, dropped = strategies.dedupe(df, subset=None, keep="first", reason="duplicate:exact")
        assert kept["y"].tolist() == ["a", "b"]
        assert dropped["_drop_reason"].tolist() == ["duplicate:exact"]

    def test_dedupe_by_key_keep_last(self):
        df = pd.DataFrame({"id": [1, 1, 2], "v": ["old", "new", "only"]})
        kept, dropped = strategies.dedupe(df, subset=["id"], keep="last", reason="duplicate:id")
        assert kept["v"].tolist() == ["new", "only"]
        assert len(dropped) == 1

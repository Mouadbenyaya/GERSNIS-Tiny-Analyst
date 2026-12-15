"""cProfile driver for the 1M x 20 workflow (development helper).

Run:  python tests/profile_run.py
"""

from __future__ import annotations

import cProfile
import pstats
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gersnis_tiny_analyst import AutoCleaner  # noqa: E402
from test_performance import _make_frame  # noqa: E402


def run() -> None:
    df = _make_frame()
    cleaner = AutoCleaner(df, key_columns=[["email"]])
    cleaner.analyze()
    cleaner.auto(policy="conservative", approve=True)
    cleaner.preview()
    cleaner.clean()


if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    run()
    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative").print_stats(15)

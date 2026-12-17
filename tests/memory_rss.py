"""Real RSS measurement (psutil) for the 1M x 20 workflow.

Each scenario runs in its own subprocess so measurements are not polluted by
previous ones.  Run:  python tests/memory_rss.py
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

SCENARIOS = ("analyze", "preview", "clean", "preview_then_clean", "save_dropped_rows")


def _run_scenario(name: str) -> None:
    import psutil

    from gersnis_tiny_analyst import AutoCleaner
    from test_performance import _make_frame

    proc = psutil.Process(os.getpid())
    rss = lambda: proc.memory_info().rss / 1e6  # noqa: E731

    df = _make_frame()
    rows, cols = df.shape
    df_mb = df.memory_usage(deep=True).sum() / 1e6
    baseline = rss()
    peak = {"value": baseline}
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            peak["value"] = max(peak["value"], rss())
            time.sleep(0.02)

    watcher = threading.Thread(target=poll, daemon=True)
    watcher.start()
    try:
        cleaner = AutoCleaner(df)
        del df
        cleaner.analyze()
        if name == "save_dropped_rows":
            plan = cleaner.interactive(
                answers={"exact_duplicates:__all__": "remove_first",
                         "__confirm_destructive__": True}
            )
            cleaner.clean()
            target = Path(tempfile.mkdtemp()) / "dropped.csv"
            cleaner.save_dropped_rows(target)
            extra = f"dropped file: {target.stat().st_size / 1e6:.1f} MB"
        else:
            cleaner.auto(policy="conservative", approve=True)
            if name == "analyze":
                pass
            elif name == "preview":
                cleaner.preview()
            elif name == "clean":
                cleaner.clean()
            elif name == "preview_then_clean":
                cleaner.preview()
                cleaner.clean()
            extra = ""
        after = rss()
    finally:
        stop.set()
        watcher.join()
    gc.collect()
    final = rss()
    print(
        f"{name:18s} rows={rows:>9,} cols={cols:>2} df={df_mb:6.1f}MB "
        f"baseline={baseline:6.1f}MB after={after:6.1f}MB "
        f"peak={peak['value']:6.1f}MB final={final:6.1f}MB {extra}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS)
    args = parser.parse_args(argv)
    if args.scenario:
        _run_scenario(args.scenario)
        return 0
    print(f"input/df size measured after generation; 1M x 20 frame per scenario\n")
    for scenario in SCENARIOS:
        subprocess.run(
            [sys.executable, str(Path(__file__)), "--scenario", scenario],
            check=True,
            cwd=HERE.parent,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

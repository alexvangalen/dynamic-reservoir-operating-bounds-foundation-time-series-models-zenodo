"""ResOpsUS outflow validation pipeline.

This package keeps the direct ResOpsUS observed-outflow benchmark separate from
the earlier Chronos/RF experiments while reusing the same local data folders.
"""

from .catalog import build_candidate_catalog


def run_benchmark(*args, **kwargs):
    """Lazy import wrapper for the benchmark runner."""
    from .runner import run_benchmark as _run_benchmark

    return _run_benchmark(*args, **kwargs)

__all__ = ["build_candidate_catalog", "run_benchmark"]

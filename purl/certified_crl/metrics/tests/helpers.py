"""Shared fixtures: the worked example of the specification and warning capture."""

from __future__ import annotations

import warnings

import numpy as np

NAN = np.nan
# R[k, i]: return on task i after training through task k (the specification's worked example).
EXAMPLE = np.array([[90.0, NAN, NAN],
                    [75.0, 85.0, NAN],
                    [60.0, 80.0, 95.0]])
EXAMPLE_THRESHOLDS = np.array([70.0, 75.0, NAN])


def caught(fn, *args, **kwargs):
    """Call ``fn`` and return ``(result, [warning categories])``."""
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [w.category for w in log]

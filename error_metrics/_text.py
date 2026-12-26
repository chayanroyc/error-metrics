"""Small private helpers shared by the printed results: read-only copies, percent text and table cell styles."""

import math
from types import MappingProxyType

import numpy as np

# Styles of the cells in the tables for Jupyter, which moves a cell without a side of its own to the right.
_TEXT_CELL = "text-align:left"
_NUMBER_CELL = "text-align:right;font-variant-numeric:tabular-nums"  # digits of equal width


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _pct(p: float) -> str:
    if p <= 0:
        return "0%"
    if p < 0.005:
        return "<1%"
    if 0.995 <= p < 1:
        return ">99%"
    return f"{int(math.floor(100 * p + 0.5))}%"


def _number(value, decimals: int = 2) -> str:
    """One value of a printout as text.

    Floats print with ``decimals`` decimals. A value of 1e6 or more, and a nonzero value that would
    print as zero, use 4 significant digits (``1.235e+06``, ``3.457e-05``). Zero prints as 0.00
    without a minus sign. NaN prints as ``nan`` and infinities as ``inf`` and ``-inf``. Integers
    (counts) and other values print as they are.
    """
    if isinstance(value, (bool, str)) or value is None:
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if v == 0:
        return f"{0.0:.{decimals}f}"
    if abs(v) >= 1e6 or round(v, decimals) == 0:
        return f"{v:.4g}"
    return f"{v:.{decimals}f}"

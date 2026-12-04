"""Shared check for numbers that a user passes in (private module)."""

import decimal
import numbers

import numpy as np


def is_real_number(x) -> bool:
    """True for int, float, Fraction, NumPy integer and floating scalars and Decimal.

    False for bool, np.bool_, complex, arrays (also 0-d), strings and None.
    """
    if isinstance(x, (bool, np.bool_)):
        return False
    return isinstance(x, (numbers.Real, decimal.Decimal))


def to_float(x):
    """Return float(x), or None when the number cannot be converted.

    None covers a Decimal signaling NaN, a Fraction or int too large for a float, and
    similar. The caller raises its own error type and message.
    """
    try:
        return float(x)
    except (TypeError, ValueError, OverflowError, ArithmeticError):
        return None

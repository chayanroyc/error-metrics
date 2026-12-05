"""Finite-pair masks and per-point argument cutting, shared by core and ranking."""

import numpy as np


def unmask(values):
    """Return ``values`` with every masked entry of a NumPy masked array turned into NaN.

    Masked entries count as missing, exactly like NaN. Integer and float masked arrays become
    float arrays (the cast comes before the fill, because an integer array cannot hold NaN).
    Other input is returned unchanged, so a mask of False changes nothing. A masked array of
    another dtype (boolean, string, object) with no masked entry goes through unchanged, as
    plain arrays do. An object array with masked entries is cast to float when it can be. Any
    other non-numeric array with masked entries raises ValueError, because a masked entry
    there cannot be marked as missing.
    """
    if not isinstance(values, np.ma.MaskedArray):
        return values
    if values.dtype.kind in "iuf":
        return values.astype(float).filled(np.nan)
    if not np.ma.getmaskarray(values).any():
        return values.data
    if values.dtype.kind == "O":
        try:
            return values.astype(float).filled(np.nan)
        except (TypeError, ValueError):
            pass
    raise ValueError(f"a masked array of dtype {values.dtype} has masked entries, which cannot be "
                     f"marked as missing; pass numbers, or remove the masked entries.")


def as_float(values):
    """``np.asarray(values, dtype=float)`` with masked entries turned into NaN."""
    if isinstance(values, np.ma.MaskedArray):
        return values.astype(float).filled(np.nan)
    return np.asarray(values, dtype=float)


def finite_mask(*arrays):
    """Boolean mask of the positions where every array is finite."""
    mask = np.isfinite(arrays[0])
    for arr in arrays[1:]:
        mask = mask & np.isfinite(arr)
    return mask


def cut_by_mask(values, mask, on_mismatch=None):
    """Ravel ``values`` and keep the positions where ``mask`` is True. No dtype conversion.

    ``values`` must have ``mask.size`` entries. Otherwise ``on_mismatch(size)`` is called
    and the exception it returns is raised (ValueError with a generic text if it is None).
    """
    arr = np.asarray(unmask(values))
    if arr.size != mask.size:
        if on_mismatch is not None:
            raise on_mismatch(arr.size)
        raise ValueError(f"expected {mask.size} values but got {arr.size}.")
    return arr.ravel()[mask.ravel()]

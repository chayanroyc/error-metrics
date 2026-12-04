"""Finite-pair masks and per-point argument cutting, shared by core and ranking."""

import numpy as np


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
    arr = np.asarray(values)
    if arr.size != mask.size:
        if on_mismatch is not None:
            raise on_mismatch(arr.size)
        raise ValueError(f"expected {mask.size} values but got {arr.size}.")
    return arr.ravel()[mask.ravel()]

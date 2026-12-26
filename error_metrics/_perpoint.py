"""Per-point array arguments of metrics (the climatology of INE), cut to the pairs that are kept.

Shared by ``rank``, ``grouped_metrics`` and the intervals of ``get_metrics``. A per-point argument is an array with one value per
observation, listed in the registry facts as ``per_point``. When pairs are removed or grouped, the array must
follow the pairs.
"""

import numpy as np

from ._pairs import _fits, check_labels_aligned, unmask
from ._registry import _spec
from ._resample import _check_per_point_shape


def per_point_arrays(params, bases, shape=None):
    """(base, key, value) for every per-point argument of ``bases`` that ``params`` gives as an array.

    A number (ndim 0) and an entry that is not a dict are skipped. With ``shape`` (the shape of the
    observations) every array is checked against it. Raises ValueError for an array whose shape is another
    arrangement of the same number of values.
    """
    found = []
    for base in bases:
        entry = (params or {}).get(base)
        if not isinstance(entry, dict):
            continue
        for key in _spec(base).per_point:
            value = entry.get(key)
            if value is None or np.ndim(value) == 0:
                continue
            if shape is not None:
                _check_per_point_shape(value, shape, f"{base} {key}")
            found.append((base, key, value))
    return found


def check_per_point_labels(params, bases, observations):
    """Raise ValueError when a per-point array carries other labels (pandas, xarray) than ``observations``, as the data must not."""
    for base in bases:
        entry = (params or {}).get(base)
        for key in _spec(base).per_point if isinstance(entry, dict) else ():
            value = entry.get(key)
            # A list has no labels, one number fits every observation, and a wrong shape gets its own message later.
            if getattr(value, "ndim", 0) and _fits(value.shape, observations):
                check_labels_aligned(observations, value, f"{base} {key}", name=key, gaps=False)


def cut_at(value, index, size, base, key):
    """Ravel ``value`` and take the positions ``index`` (an integer array, a boolean mask or None for all).

    No dtype conversion: complex, boolean and string weights must reach the core validation unchanged.
    ``value`` must have ``size`` entries, else ValueError names the argument.
    """
    arr = np.asarray(unmask(value))
    if arr.size != size:
        raise ValueError(f"{base} {key} has {arr.size} values but there are {size} observations; "
                         f"pass one {key} value per observation.")
    arr = arr.ravel()
    return arr if index is None else arr[index]


def cut_per_point(params, bases, shape, index, size):
    """``params`` with every per-point array of ``bases`` replaced by its values at ``index``.

    The other entries are untouched, and ``params`` itself is returned when there is nothing to cut.
    """
    out = params
    for base, key, value in per_point_arrays(params, bases, shape):
        cut = cut_at(value, index, size, base, key)
        out = {**out, base: {**out[base], key: cut}}
    return out


def put_at(params, found, index):
    """``params`` for one draw or group: every array of ``found`` is put back with its values at ``index``.

    ``found`` is the list of ``per_point_arrays`` with each array flat and already cut to the pairs that ``index``
    (an integer array or a slice) counts. ``params`` is not changed, and is returned itself when ``found`` is empty.
    """
    if not found:
        return params
    out = {base: dict(entry) if isinstance(entry, dict) else entry for base, entry in params.items()}
    for base, key, value in found:
        out[base][key] = value[index]
    return out

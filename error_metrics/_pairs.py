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


def check_same_shape(obs_shape, other_shape, label):
    """Raise ValueError unless ``other_shape`` equals ``obs_shape``. ``label`` names the other input."""
    if tuple(other_shape) != tuple(obs_shape):
        raise ValueError(f"{label} has shape {tuple(other_shape)} but the observations have shape "
                         f"{tuple(obs_shape)}.")


def _labels_equal(a, b):
    """True when two label sequences hold the same labels in the same order (NaN equals NaN)."""
    equals = getattr(a, "equals", None)
    if callable(equals):
        try:
            return bool(equals(b))
        except Exception:
            pass
    try:
        x, y = np.asarray(a), np.asarray(b)
        if x.shape != y.shape:
            return False
        return bool(np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y))
    except Exception:
        return False


def _pandas_index(x):
    """The ``index`` of a pandas Series or DataFrame, found by duck typing, else None.

    A list, tuple or range has an ``index`` method, so a callable is not an index.
    """
    index = getattr(x, "index", None)
    if index is None or callable(index) or not hasattr(index, "__len__"):
        return None
    return index


def _is_data_array(x):
    """True for an object with ``dims`` and ``coords`` (an xarray DataArray), found by duck typing."""
    return hasattr(x, "dims") and hasattr(x, "coords")


def check_labels_aligned(obs, other, who):
    """Raise ValueError when two labelled inputs would be paired against their labels.

    ``obs`` and ``other`` are the inputs as the user passed them, ``who`` names the second one in a
    message (for example "the predictions" or "candidate 'x'"). Nothing is aligned silently.

    * pandas (both have an ``index``): the indexes must be equal, same labels in the same order. A
      DataFrame pair must also have equal ``columns``.
    * xarray (both have ``dims`` and ``coords``): the dims must be equal in the same order, and the
      coordinate values of every dimension that both carry must be equal.
    * Only one input has labels, or neither: nothing is checked and the data pair by position.
    """
    a, b = _pandas_index(obs), _pandas_index(other)
    if a is not None and b is not None:
        if not _labels_equal(a, b):
            raise ValueError(f"the indexes of the observations and {who} differ; align them first, "
                             f"e.g. pred = pred.reindex(obs.index).")
        ca, cb = getattr(obs, "columns", None), getattr(other, "columns", None)
        if ca is not None and cb is not None and not _labels_equal(ca, cb):
            raise ValueError(f"the columns of the observations and {who} differ; align them first, "
                             f"e.g. pred = pred[obs.columns].")
    if _is_data_array(obs) and _is_data_array(other):
        da, db = tuple(obs.dims), tuple(other.dims)
        if da != db:
            raise ValueError(f"the observations have dimensions {da} but {who} has dimensions {db}; "
                             f"transpose first, e.g. pred = pred.transpose(*obs.dims).")
        for dim in da:
            if dim in obs.coords and dim in other.coords and not _labels_equal(
                    np.asarray(obs.coords[dim]), np.asarray(other.coords[dim])):
                raise ValueError(f"the coordinate {dim!r} differs between the observations and {who}; "
                                 f"align them first, e.g. pred = pred.reindex_like(obs).")

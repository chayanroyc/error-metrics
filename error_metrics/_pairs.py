"""Finite-pair masks and per-point argument cutting, shared by core and ranking."""

from datetime import datetime, timezone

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


class _ZoneMismatch(Exception):
    """Exactly one of two time labels has a time zone. ``naive`` is 0 or 1, the label without one."""

    def __init__(self, naive):
        super().__init__(naive)
        self.naive, self.level = naive, None


def _to_datetime64(x):
    """A datetime.datetime as numpy datetime64, in UTC when it has a time zone."""
    if hasattr(x, "to_datetime64"):  # a pandas Timestamp keeps its own resolution
        return x.to_datetime64()
    if x.utcoffset() is not None:
        x = x.astimezone(timezone.utc).replace(tzinfo=None)
    return np.datetime64(x)


def _as_times(v):
    """``(aware, values)`` for time labels, ``(None, None)`` for a mix of both, else None.

    ``values`` is a datetime64 or timedelta64 array, in UTC when ``aware`` is True. A pandas index
    with a time zone has ``tz`` and ``tz_convert``. An object array counts as times when every entry
    is a ``datetime.datetime`` or NaT. It is a mix when some entries have a zone and some have none.
    Strings are not parsed.
    """
    if getattr(v, "tz", None) is not None and callable(getattr(v, "tz_convert", None)):
        return True, np.asarray(v.tz_convert(None))
    arr = np.asarray(v)
    if getattr(getattr(v, "dtype", None), "kind", arr.dtype.kind) != arr.dtype.kind:
        return None  # a categorical index holding times
    if arr.dtype.kind in "mM":
        return False, arr
    if arr.dtype.kind != "O" or not arr.size:
        return None
    aware, values = set(), []
    for x in arr.ravel():
        if not isinstance(x, datetime):
            return None
        if x != x:  # NaT
            values.append(np.datetime64("NaT", "s"))
        else:
            aware.add(x.utcoffset() is not None)
            values.append(_to_datetime64(x))
    if len(aware) > 1:
        return None, None
    return (aware.pop(), np.array(values).reshape(arr.shape)) if aware else None  # all NaT: no zone to read


def _same_times(x, y):
    """True when two datetime64 (or two timedelta64) arrays hold equal times, NaT equal to NaT.

    The finer array is cut to the unit of the coarser one, and the cut values must cast back to the
    original, so a truncated time never equals a coarser one and nothing is cast to a finer unit
    (which could overflow).
    """
    if x.shape != y.shape or x.dtype.kind != y.dtype.kind:
        return False
    if not np.can_cast(x.dtype, y.dtype):
        x, y = y, x
    if np.can_cast(x.dtype, y.dtype):
        cut = y.astype(x.dtype)
        same = (cut == x) & (cut.astype(y.dtype) == y)
    else:  # units that neither contains the other, such as weeks and months
        common = np.promote_types(x.dtype, y.dtype)
        same = x.astype(common) == y.astype(common)
    return bool(np.all(same | (np.isnat(x) & np.isnat(y))))


def _labels_equal(a, b):
    """True when two label sequences hold the same labels in the same order (NaN equals NaN).

    Time labels (datetime64, timedelta64, or datetimes with a time zone) compare as times:

    * both with a time zone: equal when the instants are equal, whatever the zones;
    * neither with one: equal when the times are equal, whatever the stored unit;
    * one with and one without: ``_ZoneMismatch``, even when the clock times match.

    A MultiIndex follows the rule level by level. All other labels compare as the object's
    ``equals`` says, else as NumPy arrays.
    """
    verdict = None
    equals = getattr(a, "equals", None)
    if callable(equals):
        try:
            verdict = bool(equals(b))
        except Exception:
            pass
    if verdict:
        return True
    n = getattr(a, "nlevels", 1)
    if n > 1 and getattr(b, "nlevels", 1) == n:
        same = []
        for k in range(n):
            try:
                same.append(_labels_equal(a.get_level_values(k), b.get_level_values(k)))
            except _ZoneMismatch as err:
                err.level = k
                raise
        return all(same)
    try:
        ta, tb = _as_times(a), _as_times(b)
    except Exception:
        return False
    if ta is not None and tb is not None:
        if ta[0] is None or tb[0] is None:  # a mix of aware and naive times equals only itself
            return ta[0] is None and tb[0] is None and _array_equal(a, b)
        if ta[0] != tb[0] and ta[1].dtype.kind == tb[1].dtype.kind:
            raise _ZoneMismatch(int(ta[0]))
        try:
            return _same_times(ta[1], tb[1])
        except (TypeError, OverflowError):  # units without a common one, such as timedeltas in weeks and months
            return False
    if verdict is not None:
        return verdict
    return _array_equal(a, b)


def _array_equal(a, b):
    """True when ``np.asarray`` of both holds equal values (NaN equals NaN); False when that fails."""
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


def _dim_labels(x, dim):
    """The labels of coordinate ``dim``: xarray's pandas index when there is one (it keeps the time zone), else an array."""
    try:
        return x.indexes[dim]
    except Exception:
        return np.asarray(x.coords[dim])


def _pandas_fix(attr):
    """The code that gives a pandas index (``attr`` is "index" or "columns") a time zone, or one MultiIndex level of it."""
    def fix(var, level):
        if level is None:  # DatetimeIndex() first: an index of datetime objects has no tz_localize
            return f"{var}.{attr} = pd.DatetimeIndex({var}.{attr}).tz_localize('UTC')"
        return f"{var}.{attr} = {var}.{attr}.set_levels({var}.{attr}.levels[{level}].tz_localize('UTC'), level={level})"
    return fix


def _xarray_fix(dim):
    """The code that gives an xarray coordinate a time zone. A coordinate has no ``tz_localize``."""
    return lambda var, level: None if level is not None else (
        f"{var} = {var}.assign_coords({{{dim!r}: pd.DatetimeIndex({var}.indexes[{dim!r}]).tz_localize('UTC')}})")


def _same_labels(a, b, noun, who, fix):
    """``_labels_equal``, with a ValueError when only one of the two time labels has a time zone.

    ``noun`` names the labels in the message and ``fix(var, level)`` gives the code that sets the zone.
    """
    try:
        return _labels_equal(a, b)
    except _ZoneMismatch as err:
        var, owner, other = ("obs", "the observations", who) if err.naive == 0 else ("pred", who, "the observations")
        where = f"the {noun}" if err.level is None else f"level {err.level} of the {noun}"
        code = fix(var, err.level)
        hint = f"Set the zone the clock times are in, for example {code}" if code else (
            "Set the zone of that level with tz_localize before you build the DataArray")
        raise ValueError(f"{where} of {owner} has no time zone, but {where} of {other} has one. "
                         f"The times cannot be compared. {hint}.") from None


def check_labels_aligned(obs, other, who):
    """Raise ValueError when two labelled inputs would be paired against their labels.

    ``obs`` and ``other`` are the inputs as the user passed them, ``who`` names the second one in a
    message (for example "the predictions" or "candidate 'x'"). Nothing is aligned silently.

    * pandas (both have an ``index``): the indexes must be equal, same labels in the same order. A
      DataFrame pair must also have equal ``columns``.
    * xarray (both have ``dims`` and ``coords``): the dims must be equal in the same order, and the
      coordinate values of every dimension that both carry must be equal.
    * Time labels (index, columns or coordinate) are equal when the times are equal, whatever the
      stored unit. With a time zone on both, equal instants are equal in any zones. With a time zone
      on only one, a ValueError says which input has none, even when the clock times match.
    * Only one input has labels, or neither: nothing is checked and the data pair by position.
    """
    a, b = _pandas_index(obs), _pandas_index(other)
    if a is not None and b is not None:
        if not _same_labels(a, b, "index", who, _pandas_fix("index")):
            raise ValueError(f"the indexes of the observations and {who} differ; align them first, "
                             f"e.g. pred = pred.reindex(obs.index).")
        ca, cb = getattr(obs, "columns", None), getattr(other, "columns", None)
        if ca is not None and cb is not None and not _same_labels(ca, cb, "column index", who, _pandas_fix("columns")):
            raise ValueError(f"the columns of the observations and {who} differ; align them first, "
                             f"e.g. pred = pred[obs.columns].")
    if _is_data_array(obs) and _is_data_array(other):
        da, db = tuple(obs.dims), tuple(other.dims)
        if da != db:
            raise ValueError(f"the observations have dimensions {da} but {who} has dimensions {db}; "
                             f"transpose first, e.g. pred = pred.transpose(*obs.dims).")
        for dim in da:
            if dim in obs.coords and dim in other.coords and not _same_labels(
                    _dim_labels(obs, dim), _dim_labels(other, dim), f"coordinate {dim!r}", who, _xarray_fix(dim)):
                raise ValueError(f"the coordinate {dim!r} differs between the observations and {who}; "
                                 f"align them first, e.g. pred = pred.reindex_like(obs).")

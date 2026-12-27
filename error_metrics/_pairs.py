"""Finite-pair masks and per-point argument cutting, shared by core and ranking."""

from datetime import datetime, timezone

import numpy as np

from ._helpers import _ArgumentError


def plain_numbers(values):
    """pandas data with nullable number columns (Int64, Float64) as a float array, with pd.NA as NaN.

    Older pandas versions turn such columns into an object array or raise at a missing value, and every version
    does so for a DataFrame that also has float64 columns. Other input is returned unchanged.
    """
    if not (hasattr(values, "to_numpy") and hasattr(values, "isna")):  # not pandas
        return values
    dtypes = [values.dtype] if hasattr(values, "dtype") else list(values.dtypes)
    if all(isinstance(d, np.dtype) for d in dtypes) or any(getattr(d, "kind", "O") not in tuple("iuf") for d in dtypes):
        return values
    return values.to_numpy(dtype=float, na_value=np.nan)


def unmask(values):
    """Return ``values`` with every masked entry of a NumPy masked array turned into NaN.

    Masked entries count as missing, exactly like NaN. Integer and float masked arrays become
    float arrays (the cast comes before the fill, because an integer array cannot hold NaN).
    Nullable pandas numbers go through ``plain_numbers``. Other input is returned unchanged, so a
    mask of False changes nothing. A masked array of
    another dtype (boolean, string, object) with no masked entry goes through unchanged, as
    plain arrays do. An object array with masked entries is cast to float when it can be. Any
    other non-numeric array with masked entries raises ValueError, because a masked entry
    there cannot be marked as missing.
    """
    if not isinstance(values, np.ma.MaskedArray):
        return plain_numbers(values)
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
    """``np.asarray(values, dtype=float)`` with masked entries and missing nullable pandas values turned into NaN."""
    if isinstance(values, np.ma.MaskedArray):
        return values.astype(float).filled(np.nan)
    return np.asarray(plain_numbers(values), dtype=float)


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


def as_point_weights(point_weights, observations, shape):
    """``point_weights`` as a flat float array with one value per observation.

    ``point_weights`` has the shape of the observations (``shape``), or is 1-D with one value per
    observation. A masked entry becomes NaN. A single number, a boolean, complex, string or object
    array and a wrong size raise ``_ArgumentError``. Two labelled inputs (pandas, xarray) must carry
    equal labels, as for the candidates of ``rank``; with labels on one side only, the values pair
    by position. The values are checked by ``weight_keep_mask``. The weight at a pair that is dropped
    because its prediction or observation is not finite is ignored, whatever its value.
    """
    message = "point_weights must be an array of finite, non-negative real numbers"
    try:
        raw = np.asarray(unmask(point_weights))
    except (TypeError, ValueError) as exc:
        raise _ArgumentError(message + f". {exc}") from None
    if raw.ndim == 0:
        raise _ArgumentError("point_weights is a single number. A constant weight is the same as "
                             "point_weights=None, pass None.")
    if raw.dtype.kind not in "iuf":
        raise _ArgumentError(message + f"; {raw.dtype} values are not accepted.")
    shape = tuple(shape)
    size = int(np.prod(shape, dtype=np.int64))
    if raw.shape != shape and not (raw.ndim == 1 and raw.size == size):
        raise _ArgumentError(f"point_weights has shape {raw.shape}, but the observations have shape {shape}. "
                             f"Pass an array of that shape, or a 1-D array with {size} values.")
    check_labels_aligned(observations, point_weights, "point_weights", name="point_weights", gaps=False)
    return raw.astype(float).ravel()


def weight_keep_mask(weights, finite):
    """The mask of the pairs to keep: finite pairs whose normalised weight is above 0.

    ``weights`` is the flat array from ``as_point_weights`` and ``finite`` the mask of the pairs with a
    finite prediction and observation (and, in ``rank``, finite candidates). A weight must be finite and
    not negative at every finite pair. The weight at any other pair is ignored, whatever its value (NaN,
    infinite or negative). Raises ``_ArgumentError`` when a weight at a finite pair is NaN, infinite or
    negative, or when every weight at the finite pairs is 0. With no finite pair the mask is all False and
    the caller reports it.

    A weight counts as 0 when it is 0, or when its share of the total, after division by the largest
    weight and by the sum (see ``normalised_weights``), is too small to store. Such a pair would carry
    weight 0 in the stored weights, so it is dropped here, and the pair counts, the notes and the gaps
    agree with the weights that the metrics use.
    """
    at = weights[finite]
    if at.size == 0:
        return finite
    if not np.all(np.isfinite(at)):
        raise _ArgumentError("point_weights has a NaN or infinite value at a pair that has a finite prediction "
                             "and observation. Give every such pair a finite weight.")
    if np.any(at < 0):
        raise _ArgumentError("point_weights has a negative value. A weight must be 0 or more.")
    top = at.max()
    if not top > 0:
        raise _ArgumentError("point_weights are 0 at every pair that has a finite prediction and observation, "
                             "so no pair is left.")
    with np.errstate(under="ignore", invalid="ignore"):
        scaled = np.where(finite, weights / top, 0.0)
        return finite & (scaled / scaled.sum() > 0)


def normalised_weights(kept):
    """``kept`` divided by its maximum and then by the sum of that, or None when all values are equal.

    ``kept`` holds the finite, positive weights of the kept pairs. Equal weights are the unweighted
    case, so None tells the caller to use the plain code path. The division by the maximum comes first,
    so the sum cannot overflow.
    """
    if kept.size == 0 or kept.min() == kept.max():
        return None
    scaled = kept / kept.max()
    return scaled / scaled.sum()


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


def _labels_without_index(coordinate):
    """The labels of an xarray coordinate that has no index, as an array. ``np.asarray`` alone drops the time zone."""
    try:
        index = coordinate.to_index()
        if getattr(index, "tz", None) is not None:
            return np.array(index, dtype=object)
    except Exception:
        pass
    return np.array(coordinate)


def _dim_labels(x, dim):
    """The labels of coordinate ``dim``: xarray's pandas index when there is one (it keeps the time zone), else an array."""
    try:
        return x.indexes[dim]
    except Exception:
        labels = x.coords[dim]
        return labels if isinstance(labels, np.ndarray) else _labels_without_index(labels)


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
        f"{var} = {var}.assign_coords({{{dim!r}: pd.DatetimeIndex({var}[{dim!r}].to_index()).tz_localize('UTC')}})")


def _same_labels(a, b, noun, who, fix, name="pred"):
    """``_labels_equal``, with a ValueError when only one of the two time labels has a time zone.

    ``noun`` names the labels in the message and ``fix(var, level)`` gives the code that sets the zone.
    """
    try:
        return _labels_equal(a, b)
    except _ZoneMismatch as err:
        var, owner, other = ("obs", "the observations", who) if err.naive == 0 else (name, who, "the observations")
        where = f"the {noun}" if err.level is None else f"level {err.level} of the {noun}"
        code = fix(var, err.level)
        hint = f"Set the zone the clock times are in, for example {code}" if code else (
            "Set the zone of that level with tz_localize before you build the DataArray")
        raise ValueError(f"{where} of {owner} has no time zone, but {where} of {other} has one. "
                         f"The times cannot be compared. {hint}.") from None


def _fits(shape, obs, columns=False):
    """True when an input of this shape can hold one value per observation (or, with ``columns``, one row)."""
    want = getattr(obs, "shape", getattr(obs, "data_shape", None))
    if want is None:
        return True
    want, shape = tuple(want), tuple(shape)
    return shape == want or shape == (int(np.prod(want)),) or (columns and len(shape) == 2 and shape[:1] == want)


def _works(change, obs, columns=False):
    """True when the code that a message is about to suggest runs and gives an input that fits the observations."""
    try:
        return _fits(np.shape(change()), obs, columns)
    except Exception:
        return False


def _found(obs_labels, labels):
    """For each label of the observations, whether ``labels`` has it; None when labels repeat or cannot be looked up."""
    try:
        if obs_labels.is_unique and labels.is_unique and obs_labels.nlevels == labels.nlevels:
            return labels.get_indexer(obs_labels) >= 0
    except Exception:
        pass
    return None


def _align_message(text, pairs, who, code, change, obs, by_position, columns=False, gaps=True):
    """``text`` and what to do about it. ``code`` is suggested only when it was tried and pairs by label.

    ``pairs`` holds the (observations, ``who``) labels that differ, and ``change`` does what ``code`` says. ``gaps``
    is False when every observation needs a value. Labels that go with ``by_position`` (groups, blocks, near) may have
    none in common, because the text then also gives the other way out.
    """
    found = [_found(a, b) for a, b in pairs]
    if all(f is not None for f in found):
        if all(f.all() or (f.any() and gaps) or (by_position and not f.any()) for f in found) and _works(change, obs, columns):
            return f"{text}; align them first, e.g. {code}{by_position}."
        partly = [f for f in found if f.any() and not f.all()]
        if partly and not gaps:
            return (f"{text}. {int((~partly[0]).sum())} of the {partly[0].size} labels of the observations are missing in {who}. "
                    f"Give one value for every observation{by_position}.")
    for a, b in pairs:
        for labels, owner in ((b, who), (a, "the observations")):
            if getattr(labels, "is_unique", None) is False:
                return (f"{text}. The labels repeat in {owner}, so they cannot be matched one to one. Use labels that do not "
                        f"repeat, such as (place, time) pairs{by_position}.")
    return f"{text}. Give both the same labels in the same order{by_position}."


def _dimensions_message(obs, other, who, name, by_position, columns):
    """The error text for two inputs with different dimensions. It suggests code only when one answer is possible.

    ``by_position`` is the text on ``to_numpy()``, or "". It is used only when the order of the dimensions agrees.
    ``columns`` is True when the second of two dimensions may hold the columns of each point (an (n, d) item of ``near``).
    """
    da, db = tuple(obs.dims), tuple(other.dims)
    text = f"the observations have dimensions {da} but {who} {'have' if who.endswith('s') else 'has'} dimensions {db}"
    columns = columns and len(db) == 2
    dots = ", ..." if columns else ""
    if set(da) == set(db) or (columns and da[0] in db):
        return f"{text}; transpose first, e.g. {name} = {name}.transpose(*obs.dims{dots})."
    if len(db) == 1 and len(da) > 1 and _fits(np.shape(other), obs):  # one value per point of a grid
        return f"{text}. The dimensions must be the same, or, to pair by position, pass {name}.to_numpy()."
    if columns:  # the points are along the dimension as long as the observations
        old, new = [d for d, size in zip(db, other.shape) if size == np.shape(obs)[0]], da
    else:
        old, new = [d for d in db if d not in da], [d for d in da if d not in db]
    if len(da) == len(db) - columns and len(old) == len(new) == 1:
        old, new = (str(d) if isinstance(d, str) else d for d in (old[0], new[0]))  # a NumPy string prints as np.str_('t')
        change = "swap_dims" if new in other.coords else "rename"  # rename refuses a name that is taken
        in_order = tuple(new if d == old else d for d in db)[:len(da)] == da
        order = "" if in_order else f".transpose(*obs.dims{dots})"
        if _works(lambda: getattr(other, change)({old: new}).transpose(*da, *([...] if columns else [])), obs, columns):
            # Labels from swap_dims may show another order, so there is no way out by position then.
            end = by_position if in_order and change == "rename" else ""
            return (f"{text}. If {old!r} is the same dimension as {new!r}, use its name, "
                    f"e.g. {name} = {name}.{change}({{{old!r}: {new!r}}}){order}{end}.")
    return f"{text}. The dimensions must be the same."


def check_labels_aligned(obs, other, who, name="pred", labels=False, columns=False, gaps=True):
    """Raise ValueError when two labelled inputs would be paired against their labels.

    ``obs`` and ``other`` are the inputs as the user passed them, ``who`` names the second one in a
    message (for example "the predictions" or "candidate 'x'"). ``name`` is the variable the hints use for the second input.
    ``labels`` is True when the second input is a set of labels (``groups``, ``blocks``): the hints then also name the
    by-position way out, ``name.to_numpy()``, because reindexing labels that have another kind of index gives all NaN.
    ``columns`` is True when an xarray input may have a second dimension with the columns of each point, as an (n, d)
    item of ``near`` does. ``gaps`` is False when every observation needs a value, as for weights, groups and blocks.
    Nothing is aligned silently.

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
    if not ((a is not None and b is not None) or (_is_data_array(obs) and _is_data_array(other))):
        return
    by_position = f", or, to pair by position, pass {name}.to_numpy()" if labels and _fits(np.shape(other), obs, columns) else ""
    if a is not None and b is not None:
        ca, cb = getattr(obs, "columns", None), getattr(other, "columns", None)
        if not _same_labels(a, b, "index", who, _pandas_fix("index"), name):
            text = f"the indexes of the observations and {who} differ"
            if ca is not None and cb is None and len(ca) > 1:  # one value per cell of a table
                fits = f". To pair by position, row by row, pass {name}.to_numpy()" if _fits(np.shape(other), obs) else ""
                raise ValueError(f"{text}, and labels of rows and columns cannot be matched to one index{fits}.")
            raise ValueError(_align_message(text, [(a, b)], who, f"{name} = {name}.reindex(obs.index)", lambda: other.reindex(a), obs, by_position, columns, gaps))
        if ca is not None and cb is not None and not _same_labels(ca, cb, "column index", who, _pandas_fix("columns"), name):
            raise ValueError(_align_message(f"the columns of the observations and {who} differ", [(ca, cb)], who,
                                            f"{name} = {name}[obs.columns]", lambda: other[ca], obs, by_position, gaps=False))
    if _is_data_array(obs) and _is_data_array(other):
        da, db = tuple(obs.dims), tuple(other.dims)
        if da != db and not (columns and len(db) == 2 and db[:1] == da):
            raise ValueError(_dimensions_message(obs, other, who, name, by_position, columns))
        pairs = {dim: (_dim_labels(obs, dim), _dim_labels(other, dim)) for dim in da if dim in obs.coords and dim in other.coords}
        differ = [dim for dim, (a, b) in pairs.items() if not _same_labels(a, b, f"coordinate {dim!r}", who, _xarray_fix(dim), name)]
        if differ:  # reindex_like aligns every dimension, so all of them must match by label
            raise ValueError(_align_message(
                f"the coordinate {differ[0]!r} differs between the observations and {who}", [pairs[dim] for dim in differ], who,
                f"{name} = {name}.reindex_like(obs)", lambda: other.reindex({dim: pairs[dim][0] for dim in differ}), obs, by_position, columns, gaps))


class _LabelView:
    """The labels ``check_labels_aligned`` reads from its first input, without the data.

    It has only the attributes that were present on the input: ``index`` and ``columns`` (pandas),
    ``dims``, ``coords`` and ``indexes`` (xarray), and ``data_shape``. A pandas Series therefore has no ``columns``.
    """

    def __init__(self, **labels):
        self.__dict__.update(labels)


def label_view(obj):
    """A small stand-in for ``obj`` that ``check_labels_aligned`` treats as ``obj``, or None when ``obj`` has no labels.

    It keeps the labels the check reads and none of the values, so an object that holds it pickles at the size of
    the labels. pandas indexes are immutable and are kept as they are. For xarray, ``dims`` is a tuple, ``indexes``
    holds the pandas index of each indexed dimension that has a coordinate, and ``coords`` holds that index or, for a
    coordinate without an index, a copy of its values.
    """
    index = _pandas_index(obj)
    is_array = _is_data_array(obj)
    if index is None and not is_array:
        return None
    labels = {}
    if index is not None:
        labels["index"] = index
        columns = getattr(obj, "columns", None)
        if columns is not None:
            labels["columns"] = columns
    if is_array:
        dims, coords, indexes = tuple(obj.dims), {}, {}
        for dim in dims:
            if dim in obj.coords:
                try:
                    indexes[dim] = coords[dim] = obj.indexes[dim]
                except Exception:
                    coords[dim] = _labels_without_index(obj.coords[dim])
        labels.update(dims=dims, coords=coords, indexes=indexes)
    if hasattr(obj, "shape"):
        labels["data_shape"] = tuple(obj.shape)
    return _LabelView(**labels)

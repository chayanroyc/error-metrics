"""The ``near`` argument of ``error_sources``: metadata of the points, and the order of the points in time.

``read_near`` turns each item (numbers, datetimes, labels or coordinates) into positions that a distance can
be taken between. ``time_grid`` puts the rows in order of (place, time) and leaves empty rows at every break,
so that a shift of ``k`` rows is a shift of ``k`` real time steps.
"""

import datetime
import math
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from ._pairs import check_labels_aligned, plain_numbers

_WHOLE_STEP = 0.01   # a gap is a whole number of steps if it is within 1% of one step of it
_RARELY = 3          # values repeat when there are at most n / 3 distinct values


@dataclass(frozen=True)
class NearItem:
    """One item of ``near``, one row per point.

    ``kind`` is "number", "time", "label" or "coords". ``x`` holds the positions the distance is taken between:
    the value, the integer code of a label, the columns of a coordinate item, or the 3-D unit vector of a
    latitude and longitude. ``key`` holds the columns that identify a place or a cell (``x`` itself, except for
    latitude and longitude, where it is the pair in degrees). ``missing`` marks the points without a value.
    """

    name: str
    kind: str
    x: np.ndarray
    key: np.ndarray
    missing: np.ndarray
    sphere: bool = False


def repeats(distinct: int, n: int) -> bool:
    """True when the values repeat: at most n / 3 distinct values."""
    return distinct * _RARELY <= n


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return value != value
    return type(value).__name__ in ("NAType", "NaTType")


def _datetime_array(values):
    """An object array of datetime objects as datetime64[ns] (UTC for aware times, NaT for missing)."""
    out = np.empty(values.size, dtype="datetime64[ns]")
    for i, v in enumerate(values.tolist()):
        if _is_missing(v):
            out[i] = np.datetime64("NaT", "ns")
            continue
        if isinstance(v, datetime.datetime) and v.tzinfo is not None:
            v = v.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        out[i] = v.to_datetime64() if hasattr(v, "to_datetime64") else np.datetime64(v, "ns")
    return out


def _data(value):
    """(array, mask) of one input; the mask is None unless the input is a masked array."""
    if isinstance(value, np.ma.MaskedArray):
        return np.asarray(value.data), np.ma.getmaskarray(value)
    return np.asarray(value), None


def _classify(arr: np.ndarray, label: bool = False):
    """(kind, array) of a 1-D array: datetimes, numbers, or labels (all of an array that is a pandas Categorical)."""
    if label:
        return "label", arr
    if arr.dtype.kind == "M":
        return "time", arr
    if arr.dtype.kind in "iufm":
        return "number", arr
    if arr.dtype.kind == "O":
        present = [v for v in arr.tolist() if not _is_missing(v)]
        if present and all(isinstance(v, datetime.date) for v in present):
            return "time", _datetime_array(arr)
        if present and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in present):
            return "number", np.array([math.nan if _is_missing(v) else float(v) for v in arr.tolist()])
    return "label", arr


def _from_smallest(ticks: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """Differences from the smallest value of the points that are not missing, as floats.

    The subtraction is done on integers of any size (int64 and uint64 included), so large values that differ
    by little keep their differences.
    """
    if ticks.dtype.kind == "u":
        order = ticks.astype(np.uint64)
    else:
        order = ticks.astype(np.int64).view(np.uint64) ^ np.uint64(1 << 63)
    present = ~missing
    low = order[present].min() if present.any() else np.uint64(0)
    return (np.where(present, order, low) - low).astype(float)


def _one_column(name, kind, arr, masked):
    """(x, missing) of a number, datetime or label column; ``masked`` marks the points hidden by a mask (or None)."""
    if kind == "time" or (kind == "number" and arr.dtype.kind in "iumM"):
        nat = np.isnat(arr) if arr.dtype.kind in "Mm" else np.zeros(arr.size, dtype=bool)
        missing = nat if masked is None else nat | masked
        return _from_smallest(arr.astype(np.int64) if arr.dtype.kind in "Mm" else arr, missing)[:, None], missing
    if kind == "number":
        arr = arr.astype(float)
        missing = ~np.isfinite(arr) if masked is None else ~np.isfinite(arr) | masked
        return np.where(missing, 0.0, arr)[:, None], missing
    missing = np.array([_is_missing(v) for v in arr.tolist()], dtype=bool)
    if masked is not None:
        missing |= masked
    present = arr[~missing]
    try:
        codes = np.zeros(arr.size, dtype=float)
        if present.size:
            codes[~missing] = np.unique(present, return_inverse=True)[1].ravel()
    except TypeError:
        raise ValueError(f"near[{name!r}] has labels of mixed types that cannot be compared; "
                         "give labels of one type, for example all strings.") from None
    return codes[:, None], missing


def _coordinates(name, columns, n):
    """((n, d) float array, mask of the points with a missing or masked coordinate) from a list of 1-D columns."""
    out, hidden = [], np.zeros(n, dtype=bool)
    for c in columns:
        c, mask = _data(plain_numbers(c))
        if c.ndim != 1 or c.size != n:
            raise ValueError(f"near[{name!r}] must give {n} values for each coordinate, one per point.")
        if c.dtype.kind not in "iuf":
            raise ValueError(f"near[{name!r}] has coordinates that are not numbers; pass numbers, or labels as a single array.")
        out.append(c.astype(float))
        if mask is not None:
            hidden |= mask
    coords = np.stack(out, axis=1)
    missing = hidden | ~np.isfinite(coords).all(axis=1)
    return np.where(missing[:, None], 0.0, coords), missing


def _read_item(name, value, n) -> NearItem:
    if isinstance(value, Mapping):
        if set(value) != {"lat", "lon"}:
            raise ValueError(f"near[{name!r}] is a mapping, so it must have exactly the keys 'lat' and 'lon' (degrees), got {sorted(map(str, value))}.")
        deg, missing = _coordinates(name, [value["lat"], value["lon"]], n)
        if np.abs(deg[:, 0]).max() > 90:
            raise ValueError(f"near[{name!r}] has a latitude outside -90 to 90 degrees; give 'lat' in degrees.")
        lat, lon = np.radians(deg[:, 0]), np.radians(deg[:, 1])
        unit = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
        return NearItem(name, "coords", unit, deg, missing, sphere=True)
    if isinstance(value, tuple) and value and all(np.ndim(c) >= 1 for c in value):
        coords, missing = _coordinates(name, value, n)
        return NearItem(name, "number" if coords.shape[1] == 1 else "coords", coords, coords, missing)
    try:
        arr, mask = _data(plain_numbers(value) if np.ndim(value) == 2 else value)
        ragged = isinstance(value, (list, tuple)) and arr.dtype == object and any(isinstance(v, (list, tuple, np.ndarray)) for v in arr.ravel())
    except (TypeError, ValueError):
        ragged = True
    if ragged:  # rows of different lengths: NumPy before 1.24 makes an object array of them
        raise ValueError(f"near[{name!r}] could not be read as one value per point.")
    if arr.ndim == 0 or arr.shape[0] != n:
        got = "a single value" if arr.ndim == 0 else f"{arr.shape[0]} values"
        raise ValueError(f"near[{name!r}] must have one value per point ({n}), got {got}.")
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError(f"near[{name!r}] has no columns; (n, d) coordinates need at least one.")
        columns = [np.ma.masked_array(arr[:, c], mask[:, c]) if mask is not None else arr[:, c] for c in range(arr.shape[1])]
        coords, missing = _coordinates(name, columns, n)
        return NearItem(name, "number" if coords.shape[1] == 1 else "coords", coords, coords, missing)
    if arr.ndim != 1:
        raise ValueError(f"near[{name!r}] must be 1-D, or (n, d) coordinates, got {arr.ndim} dimensions.")
    kind, arr = _classify(arr, label=str(getattr(value, "dtype", "")) == "category")
    x, missing = _one_column(name, kind, arr, mask)
    return NearItem(name, kind, x, x, missing)


def read_near(near, observations, n) -> dict:
    """The items of ``near`` as ``NearItem`` objects, in the order given. Raises ValueError for a bad item."""
    if not isinstance(near, Mapping):
        raise ValueError("near must be a mapping from a name to one value per point, for example near={'time': t}.")
    if not near:
        raise ValueError("near is empty; give at least one item, for example near={'time': t}, or leave near out.")
    items = {}
    for name, value in near.items():
        if not isinstance(name, str):
            raise ValueError(f"the names in near must be strings, got {name!r}.")
        parts = [(f"near[{name!r}]", value)]
        if isinstance(value, Mapping):
            parts = [(f"near[{name!r}][{key!r}]", part) for key, part in value.items()]
        elif isinstance(value, tuple):
            parts = [(f"near[{name!r}][{i}]", part) for i, part in enumerate(value)]
        for label, part in parts:
            check_labels_aligned(observations, part, label, name=label, labels=True, columns=part is value)
        items[name] = _read_item(name, value, n)
    return items


def codes_of(item: Optional[NearItem], n: int):
    """(integer code of every point's value, number of distinct values). Codes follow the sorted values."""
    if item is None:
        return np.zeros(n, dtype=np.int64), 1
    _, inverse = np.unique(item.key, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    return inverse.astype(np.int64), (int(inverse.max()) + 1 if inverse.size else 0)


def _common_step(gaps: np.ndarray) -> float:
    """The most common positive gap; the median if no gap repeats."""
    rel = np.round(gaps / np.median(gaps), 3)
    values, counts = np.unique(rel, return_counts=True)
    if counts.max() == 1:
        return float(np.median(gaps))
    return float(np.median(gaps[rel == values[np.argmax(counts)]]))


def time_grid(time: np.ndarray, place_codes: np.ndarray, series_per_place: bool, max_lag: int) -> np.ndarray:
    """Row order for a shift by real time: ``src[row]`` is the point in that row, or -1 for an empty row.

    Points are sorted by (place, time). A gap of m whole steps (within 1% of a step) inside a place gets
    min(m - 1, max_lag) empty rows, so a shift of k rows is a shift of k steps. Any other gap, and the start of
    each place, gets ``max_lag`` empty rows, so that no shift reaches across it.
    """
    n = time.size
    order = np.lexsort((time, place_codes))
    t, c = time[order], place_codes[order]
    same = c[1:] == c[:-1]
    gap = np.diff(t)
    if np.any(same & (gap <= 0)):
        if series_per_place:
            raise ValueError("near['time'] has the same time twice at one place, so the points cannot be put in order; "
                             "give each (place, time) once, or leave max_lag out.")
        raise ValueError("near['time'] has the same time more than once. Pass near['place'] with the place of each point "
                         "so that each place is one series (the places must repeat: at most n / 3 distinct places), or leave max_lag out.")
    if not same.any():
        raise ValueError("max_lag needs at least two times at one place to find the step of the series; leave max_lag out.")
    step = _common_step(gap[same])
    m = np.round(gap / step)
    whole = (m >= 1) & (np.abs(gap - m * step) <= _WHOLE_STEP * step)
    if np.mean(whole[same]) < 0.5:
        raise ValueError("the times in near['time'] are not equally spaced (fewer than half of the gaps are a whole number of steps), "
                         "so max_lag cannot be used; leave max_lag out or resample the series to a regular step.")
    pad = np.where(same & whole, np.minimum(m - 1, max_lag), max_lag).astype(np.int64)
    start = np.concatenate(([0], np.cumsum(pad)))
    src = np.full(n + int(start[-1]), -1, dtype=np.int64)
    src[np.arange(n) + start] = order
    return src

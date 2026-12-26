"""Draw resamples of paired observations (private module, shared by rank, get_metrics and grouped_metrics).

Needs only NumPy. A draw is a function ``draw(rng)`` that returns integer indices into the
kept pairs. The same indices are used for the observations and for every candidate or prediction
set, so the pairs stay together. The rules on ``blocks`` (how many blocks there are, when there are too few, and the notes
that say so) live here, in ``_draws_of_pairs`` and ``_draws_of_groups``.
"""

from typing import Any, NamedTuple, Optional, Tuple

import numpy as np

_MIN_RESAMPLE_N = 10  # fewer finite pairs than this: no resampling
_FEW_BLOCKS = 5  # fewer blocks than this: each resample is close to the original series


def _check_per_point_shape(value, obs_shape, label):
    """A per-point array has the shape of the observations or is 1-D with one value per observation.

    The same rule as ``ErrorMetrics``. Another shape of the same size, for example (3, 2) for
    observations of shape (2, 3), would pair by flat position, so it raises. A wrong size is
    reported by ``cut_by_mask``.
    """
    shape = np.shape(value)
    size = int(np.prod(obs_shape))
    if shape != tuple(obs_shape) and not (len(shape) == 1 and shape[0] == size) and int(np.prod(shape)) == size:
        raise ValueError(f"{label} has shape {shape} but the observations have shape {tuple(obs_shape)}; "
                         f"pass an array of that shape or a 1-D array with {size} values.")


def _has_missing_label(arr):
    """True when a label array holds a missing value (NaN, NaT, None or pandas NA), whatever its dtype."""
    if arr.dtype.kind in "fc":
        return bool(np.isnan(arr).any())
    if arr.dtype.kind in "mM":
        return bool(np.isnat(arr).any())
    if arr.dtype == object:
        for v in arr:
            if v is None or type(v).__name__ in ("NAType", "NaTType"):
                return True
            try:
                if v != v:
                    return True
            except (TypeError, ValueError):
                continue
    return False


_BLOCKS_EXPECTED = "None, an integer block length, or one group label per observation"


def _check_blocks_type(blocks, n_obs, obs_shape=None, name="blocks", expected=_BLOCKS_EXPECTED, with_groups=False):
    """Classify ``blocks``: ("points", None), ("blocks", L) or ("groups", labels array).

    ``name`` and ``expected`` only change the wording of the errors, for callers (``grouped_metrics``)
    that take labels under another argument name. ``with_groups`` is True when whole groups are drawn, where a
    block length raises ValueError.
    """
    if blocks is None:
        return "points", None
    if isinstance(blocks, (int, np.integer)) and not isinstance(blocks, (bool, np.bool_)):
        if blocks < 1:
            raise ValueError(f"blocks must be a block length of at least 1, got {blocks!r}.")
        if with_groups:
            raise ValueError(f"blocks={int(blocks)} is a block length for single points. With groups, leave blocks out "
                             f"to draw whole groups, or pass one block label per observation with every group inside "
                             f"one block (for example the day that holds several profiles).")
        return "blocks", int(blocks)
    try:
        arr = None if isinstance(blocks, (str, bytes, dict)) else np.asarray(blocks)
    except (TypeError, ValueError):
        arr = None
    if isinstance(blocks, np.ma.MaskedArray) and np.ma.getmaskarray(blocks).any():
        raise ValueError(f"{name} labels must not contain NaN, NaT or None.")
    if arr is not None and arr.dtype == bool:
        raise ValueError(f"{name} labels must not be True/False values; use integers or strings.")
    if arr is None or arr.ndim == 0 or arr.size != n_obs:
        got = f" (got {arr.size} labels for {n_obs} observations)" if arr is not None and arr.ndim else ""
        raise ValueError(f"{name} must be {expected}{got}.")
    if obs_shape is not None:
        _check_per_point_shape(arr, obs_shape, name)
    arr = arr.ravel()
    if _has_missing_label(arr):
        raise ValueError(f"{name} labels must not contain NaN, NaT or None.")
    return "groups", arr


def _group_codes(labels):
    """(integer code per label, number of distinct labels)."""
    try:
        uniq, codes = np.unique(labels, return_inverse=True)
    except TypeError:
        raise ValueError("blocks labels must be of one comparable type, for example all numbers or all strings.")
    return codes.ravel(), int(uniq.size)


def _block_of_group(labels, uniq, starts, order, keep, present) -> np.ndarray:
    """The block code of each present group, from one block label per observation. Raises ValueError when a group spans blocks.

    ``present`` holds the groups that have a kept pair, ``uniq`` the labels of all groups, ``starts`` the first
    position of each group among the values sorted by group and ``order`` that sorting (None when it is the identity).
    ``keep`` marks the pairs that are kept. ``rank`` calls it before any scoring, so bad labels are refused at once.
    """
    kept_codes, n_blocks = _group_codes(labels[keep])
    codes = np.full(keep.size, -1, dtype=np.int64)
    codes[keep] = kept_codes
    if order is not None:
        codes = codes[order]
    if not present.size:
        return np.empty(0, dtype=np.int64)
    highest = np.maximum.reduceat(codes, starts)[present]
    lowest = np.minimum.reduceat(np.where(codes < 0, n_blocks, codes), starts)[present]
    split = np.flatnonzero(highest != lowest)
    if split.size:
        label = uniq[present][int(split[0])]
        label = label.item() if hasattr(label, "item") else label
        more = "" if split.size == 1 else f", as do {split.size - 1} other groups"
        raise ValueError(f"blocks must keep every group inside one block, but group {label!r} has values in "
                         f"more than one block{more}. Use block labels that are the same for all values of "
                         f"a group, or leave blocks out to draw whole groups.")
    return highest


class _Draws(NamedTuple):
    """How the resamples are drawn: ``_make_sampler(kind, n, spec)`` gives the draws of ``n`` pairs or groups."""

    kind: str  # "points" (one by one), "blocks" (moving blocks) or "groups" (all with the same label together)
    spec: Any  # None, the block length, or one label for each pair or group that is drawn from
    n_blocks: Optional[int]  # the number of blocks or labels, None for "points"
    notes: Tuple[str, ...]


def _draws_of_pairs(kind, spec, keep, n_dropped, n_zero_weight, effect) -> _Draws:
    """The draws of the pairs marked in ``keep``. ``kind`` and ``spec`` come from ``_check_blocks_type``.

    ``n_dropped`` and ``n_zero_weight`` count the pairs removed because a value was not finite and because the
    weight was 0. ``effect`` says what few blocks do to the result of the caller and ends that note, for example
    "the intervals may be too narrow". Raises ValueError for fewer than 2 blocks.
    """
    if kind == "points":
        return _Draws(kind, None, None, ())
    if kind == "groups":
        labels = spec[keep]
        n_blocks = _group_codes(labels)[1]
        if n_blocks < 2:
            raise ValueError("blocks has fewer than 2 distinct labels among the finite pairs, so "
                             "there is nothing to resample.")
        few = (f"Only {n_blocks} blocks, one for each label: each resample is close to the original data, "
               f"so {effect}.",)
        return _Draws(kind, labels, n_blocks, few if n_blocks < _FEW_BLOCKS else ())
    n_kept = int(np.count_nonzero(keep))
    n_blocks = -(-n_kept // spec)
    if n_blocks < 2:
        raise ValueError(f"blocks={spec} leaves {n_blocks} block for {n_kept} pairs. Use a block "
                         f"length below {n_kept} so that there are at least 2 blocks.")
    notes = []
    if n_blocks < _FEW_BLOCKS:
        notes.append(f"Only {n_blocks} blocks of {spec} points: each resample is close to the original series, "
                     f"so {effect}.")
    if n_dropped or n_zero_weight:
        what = ("non-finite pairs" if not n_zero_weight else "zero-weight pairs" if not n_dropped
                else "non-finite and zero-weight pairs")
        notes.append(f"Blocks are contiguous in the pairs that remain after removing {what}, "
                     f"so a block can span a removed gap.")
    return _Draws(kind, spec, n_blocks, tuple(notes))


def _draws_of_groups(block_of_group, effect) -> _Draws:
    """The draws of whole groups, or of whole blocks of groups when ``block_of_group`` (``_block_of_group``) is given.

    ``effect`` is that of ``_draws_of_pairs``. Raises ValueError for fewer than 2 blocks.
    """
    if block_of_group is None:
        return _Draws("points", None, None, ())
    n_blocks = int(np.unique(block_of_group).size)
    if n_blocks < 2:
        raise ValueError("blocks has fewer than 2 distinct labels among the groups that are scored, so "
                         "there is nothing to resample.")
    few = (f"Only {n_blocks} blocks of groups: each resample is close to the original data, so {effect}.",)
    return _Draws("groups", block_of_group, n_blocks, few if n_blocks < _FEW_BLOCKS else ())


def _make_sampler(kind, n, spec):
    """Return draw(rng) -> integer indices into the n kept pairs, the same for observations and candidates."""
    if kind == "points":
        return lambda rng: rng.integers(0, n, size=n)
    if kind == "blocks":
        length = spec
        n_blocks = -(-n // length)
        offsets = np.arange(length)
        return lambda rng: (rng.integers(0, n - length + 1, size=n_blocks)[:, None] + offsets).ravel()[:n]
    codes, n_groups = _group_codes(spec)
    order = np.argsort(codes, kind="stable")  # group members stay in their original order
    counts = np.bincount(codes)
    starts = np.cumsum(counts) - counts

    def draw(rng):
        g = rng.integers(0, n_groups, size=n_groups)
        c = counts[g]
        shift = np.repeat(starts[g] - (np.cumsum(c) - c), c)
        return order[np.arange(int(c.sum())) + shift]

    return draw


def _resampling_rng(seed):
    """A stream apart from the weight draws, so adding this check never moves the weight results."""
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))

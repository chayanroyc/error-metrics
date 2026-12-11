"""Draw resamples of paired observations (private module, shared by rank and get_metrics).

Needs only NumPy. A draw is a function ``draw(rng)`` that returns integer indices into the
kept pairs. The same indices are used for the observations and for every candidate or prediction
set, so the pairs stay together.
"""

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


def _check_blocks_type(blocks, n_obs, obs_shape=None, name="blocks", expected=_BLOCKS_EXPECTED):
    """Classify ``blocks``: ("points", None), ("blocks", L) or ("groups", labels array).

    ``name`` and ``expected`` only change the wording of the errors, for callers (``grouped_metrics``)
    that take labels under another argument name.
    """
    if blocks is None:
        return "points", None
    if isinstance(blocks, (int, np.integer)) and not isinstance(blocks, (bool, np.bool_)):
        if blocks < 1:
            raise ValueError(f"blocks must be a block length of at least 1, got {blocks!r}.")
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

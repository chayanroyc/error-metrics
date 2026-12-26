"""Score every group of points separately, then summarise the scores across the groups."""

import copy
import math
import warnings
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ._checks import is_real_number as _is_real_number, to_float as _to_float
from ._helpers import _EPS, _is_tiny_scale, _mb_needs_exact_sum, _mean, bn
from ._pairs import as_point_weights as _as_point_weights, check_labels_aligned
from ._perpoint import cut_at, per_point_arrays
from ._registry import MetricRegistry, _ideal_at, _perfect_cell, _spec
from ._intervals import UNDEFINED_SHARE_WARNING, Interval, interval_table
from ._report import MetricResult, _plain, _write_csv
from ._resample import (
    _FEW_BLOCKS, _MIN_RESAMPLE_N, _check_blocks_type, _group_codes, _make_sampler, _resampling_rng,
)
from .core import (
    ErrorMetrics, MetricWarning, _UNSET, _check_interval_scalars, _check_metric_params, _names_text, _parse_metric_names,
    _refuse_without_ci,
)

__all__ = ["grouped_metrics", "GroupedResult"]

_TOL = 1e-12  # slack on a cumulative weight, so that 0.1 + 0.2 against 0.3 does not move a quantile

_SIMPLE = ("mean", "median", "min", "max", "worst", "best", "std", "iqr", "rms")
_ALLOWED = ('"mean", "median", "min", "max", "worst", "best", "std", "iqr", "rms", ("quantile", q), '
            '("quantile_range", lo, hi), ("trimmed_mean", share), ("share_within", tol), '
            'or a function f(values, weights) that returns one number')


class _Plan:
    """A summary spec after checking: ``kind``, its numbers ``args`` and the text shown in the printout."""

    def __init__(self, kind: str, args: tuple, spec: Any, text: str):
        self.kind, self.args, self.spec, self.text = kind, args, spec, text


def _number_arg(value, what: str, spec) -> float:
    x = _to_float(value) if _is_real_number(value) else None
    if x is None or math.isnan(x):
        raise ValueError(f"summary {spec!r}: {what} must be a number. Allowed summaries: {_ALLOWED}.")
    return x


def _spec_text(spec) -> str:
    if isinstance(spec, str):
        return f'"{spec}"'
    if isinstance(spec, tuple):
        return "(" + ", ".join(_spec_text(s) for s in spec) + ")"
    if callable(spec):
        return getattr(spec, "__name__", None) or repr(spec)
    return repr(spec)


def _parse_summary(spec) -> _Plan:
    """Check a summary spec and return it as a ``_Plan``. Raises ValueError naming the allowed forms."""
    if callable(spec) and not isinstance(spec, (str, tuple, list)):
        return _Plan("callable", (spec,), spec, _spec_text(spec))
    if isinstance(spec, str):
        if spec not in _SIMPLE:
            raise ValueError(f"Unknown summary {spec!r}. Allowed summaries: {_ALLOWED}.")
        if spec == "iqr":
            return _Plan("quantile_range", (0.25, 0.75), spec, _spec_text(spec))
        return _Plan(spec, (), spec, _spec_text(spec))
    if not isinstance(spec, (tuple, list)) or not spec or not isinstance(spec[0], str):
        raise ValueError(f"Unknown summary {spec!r}. Allowed summaries: {_ALLOWED}.")
    spec = tuple(spec)
    name, rest = spec[0], spec[1:]
    counts = {"quantile": 1, "trimmed_mean": 1, "share_within": 1, "quantile_range": 2}
    if name not in counts or len(rest) != counts[name]:
        raise ValueError(f"Unknown summary {spec!r}. Allowed summaries: {_ALLOWED}.")
    if name == "quantile":
        q = _number_arg(rest[0], "q", spec)
        if not 0 <= q <= 1:
            raise ValueError(f"summary {spec!r}: q must be between 0 and 1.")
        args = (q,)
    elif name == "quantile_range":
        lo, hi = _number_arg(rest[0], "lo", spec), _number_arg(rest[1], "hi", spec)
        if not 0 <= lo < hi <= 1:
            raise ValueError(f"summary {spec!r}: lo and hi must satisfy 0 <= lo < hi <= 1.")
        args = (lo, hi)
    elif name == "trimmed_mean":
        share = _number_arg(rest[0], "share", spec)
        if not 0 <= share < 0.5:
            raise ValueError(f"summary {spec!r}: share must be at least 0 and below 0.5.")
        args = (share,)
    else:
        tol = _number_arg(rest[0], "tol", spec)
        if tol < 0:
            raise ValueError(f"summary {spec!r}: tol must be 0 or more.")
        args = (tol,)
    return _Plan(name, args, spec, _spec_text(spec))


def _summary_spec(plan: _Plan):
    """The summary spec as the user gave it (a tuple for a list): ``GroupedResult.summary`` and ``resampling["summary"]`` of ``rank``."""
    return plan.spec if not isinstance(plan.spec, list) else tuple(plan.spec)


def _component_label(name: str, base: str, index: Optional[int], position: Optional[int]) -> str:
    if position is None or index is not None:
        return name
    return f"{base}[{position}]"


_DISTANCE_KINDS = ("worst", "best", "share_within")  # the summaries that measure the distance from the perfect value


def _check_plan(plan: _Plan, infos: Dict[str, Tuple[str, Optional[int]]], sizes: Dict[str, Optional[int]]) -> None:
    """Refuse a summary that does not fit a metric: no perfect value for worst, best and share_within, tol below 1 for a ratio.

    ``sizes[name]`` is the number of components of a whole tuple metric, None while it is not known yet. The
    trailing count of a whole tuple metric (``PeakTiming``) is not checked: it has no perfect value and gets no
    summary by distance (``_summarise`` gives NaN), as it gets no interval.
    """
    if plan.kind not in _DISTANCE_KINDS:
        return
    for name, (base, index) in infos.items():
        facts = _spec(base)
        if index is not None or not isinstance(facts.ideal, tuple):
            positions: List[Optional[int]] = [None]  # one number: a scalar metric, or one component
        else:
            count = sizes.get(name) or (len(facts.ideal) + (1 if facts.trailing_count else 0))
            positions = [j for j in range(count) if not _is_count(base, j)]
        for position in positions:
            at = index if position is None else position
            label = _component_label(name, base, index, position)
            if _ideal_at(base, at) is None:
                if position is None:
                    advice = f"Use another summary, or leave {name} out of metrics."
                else:
                    advice = (f"Use another summary, or name the components that have one, for example "
                              f"{_first_component_with_ideal(base)}.")
                    label = f"component {position} of {name}"
                raise ValueError(f"summary {plan.text} needs a perfect value, and {label} has none. {advice}")
            if plan.kind == "share_within" and facts.is_ratio(at) and plan.args[0] < 1:
                raise ValueError(f"summary {plan.text}: {label} is a ratio, so tol is a factor of at least 1 "
                                 f"(tol=2 counts the groups within a factor of 2 of the perfect value).")


def _first_component_with_ideal(base: str) -> str:
    """``base[j]`` for the first component j that has a perfect value, or ``base[0]``."""
    size = len(_spec(base).ideal)
    return f"{base}[{next((j for j in range(size) if _ideal_at(base, j) is not None), 0)}]"


def _summary_perfect(kind: str, best: Optional[float]) -> Optional[float]:
    """The perfect value of a summarised score, for a metric whose own perfect value is ``best``. None when it has none.

    The metric's own value for every summary that keeps the scale of the score (mean, median, quantile, worst, best,
    min, max, trimmed mean), 0 for the spread summaries (std, quantile ranges), 1 for ``share_within`` (a share), the
    metric's own for ``rms`` only when it is 0, and none for a function.
    """
    if kind in ("std", "quantile_range"):
        return 0.0
    if kind == "share_within":
        return 1.0
    if kind == "rms":
        return 0.0 if best == 0 else None
    if kind == "callable":
        return None
    return best


# ---- the summaries -----------------------------------------------------------------------------

def _type1(sorted_v: np.ndarray, cdf: Optional[np.ndarray], q: float, tol: float = _TOL) -> float:
    """Type-1 quantile (Hyndman and Fan 1996, inverted CDF) of sorted values: always one of the values.

    ``cdf`` is the cumulative weight of the sorted values, ending at 1, or None for equal weights. Equal
    weights use the integer rule index = ceil(q * n) - 1. A product q * n that is an integer up to
    rounding is not pushed up. Unequal weights take the first value whose cumulative weight is at least
    q, less ``tol``. ``tol`` is 1e-12, or half the smallest weight when that is smaller, so the slack never skips a group
    that has weight.
    """
    n = sorted_v.size
    if cdf is None:
        index = math.ceil(q * n - _TOL * n) - 1
    else:
        index = int(np.searchsorted(cdf, q - tol, side="left"))
    return float(sorted_v[min(max(index, 0), n - 1)])


def _distance(v: np.ndarray, best: float, ratio: bool) -> np.ndarray:
    """Distance from the perfect value: |v - best|, or |ln v| for a ratio metric (infinite for v <= 0)."""
    with np.errstate(all="ignore"):
        if ratio:
            positive = v > 0
            return np.where(positive, np.abs(np.log(np.where(positive, v, 1.0))), np.inf)
        return np.abs(v - best)


def _summarise_column(plan: _Plan, v: np.ndarray, gw: np.ndarray, best: Optional[float], ratio: bool) -> float:
    """One summary of the scores ``v`` (one per group) with the group weights ``gw``.

    NaN scores are left out first. All groups NaN gives NaN. Weights that are all equal run the unweighted code.
    """
    present = ~np.isnan(v)
    v = v[present]
    k = v.size
    if k == 0:
        return float("nan")
    w = gw[present]
    equal = bool(w.min() == w.max())
    if not equal:
        w = w / w.max()
        w = w / w.sum()
    kind = plan.kind
    with np.errstate(over="ignore", invalid="ignore"):
        if kind == "callable":
            weights = np.full(k, 1.0 / k) if equal else w
            value = plan.args[0](v.copy(), weights.copy())
            try:
                return float(value)
            except (TypeError, ValueError):
                raise ValueError(f"The summary function must return one number, got {value!r}.") from None
        if kind == "mean":
            if equal:
                return float(_mean(v))
            return float(v[0]) if v.min() == v.max() else float(np.sum(w * v))
        if kind == "min":
            return float(v.min())
        if kind == "max":
            return float(v.max())
        if kind in ("worst", "best"):
            d = _distance(v, best, ratio)
            return float(v[int(np.argmax(d) if kind == "worst" else np.argmin(d))])
        if kind == "share_within":
            tol = plan.args[0]
            inside = ((v > 0) & (v >= 1.0 / tol) & (v <= tol)) if ratio else (np.abs(v - best) <= tol)
            return float(inside.sum() / k) if equal else float(np.sum(w[inside]))
        if kind == "std":
            if equal:
                m = _mean(v)
                return float(np.sqrt(_mean((v - m) ** 2)))
            m = float(v[0]) if v.min() == v.max() else float(np.sum(w * v))
            return float(np.sqrt(np.sum(w * (v - m) ** 2)))
        if kind == "rms":
            return float(np.sqrt(_mean(v ** 2))) if equal else float(np.sqrt(np.sum(w * v ** 2)))
        order = np.argsort(v, kind="stable")
        sv = v[order]
        cdf, tol = None, _TOL
        if not equal:
            sw = w[order]
            cdf = np.cumsum(sw)
            cdf = cdf / cdf[-1]
            tol = min(_TOL, 0.5 * float(sw.min()))  # never larger than half the smallest weight
        if kind == "median":
            return _type1(sv, cdf, 0.5, tol)
        if kind == "quantile":
            return _type1(sv, cdf, plan.args[0], tol)
        if kind == "quantile_range":
            return _type1(sv, cdf, plan.args[1], tol) - _type1(sv, cdf, plan.args[0], tol)
        if kind == "trimmed_mean":
            share = plan.args[0]
            if equal:
                cut = int(share * k)  # as scipy.stats.trim_mean: whole elements, rounded down
                return float(_mean(sv[cut:k - cut]))
            if share == 0:
                return float(np.sum(sw * sv))
            before = cdf - sw
            left = ~((cdf <= share + tol) | (before >= 1 - share - tol))
            if not left.any():
                return _type1(sv, cdf, 0.5, tol)
            return float(np.sum(sw[left] * sv[left]) / np.sum(sw[left]))
    raise ValueError(f"Unknown summary kind {kind!r}.")  # pragma: no cover


def _summarise(plan: _Plan, per_group: Dict[str, np.ndarray], gw: np.ndarray,
               infos: Dict[str, Tuple[str, Optional[int]]]) -> Dict[str, Any]:
    """{name: summary} for every name. A whole tuple metric gives a tuple, one summary per component."""
    k = gw.size
    out: Dict[str, Any] = {}
    nan_notes = []
    for name, (base, index) in infos.items():
        arr = per_group[name]
        facts = _spec(base)
        if arr.ndim == 1:
            columns = [(arr, index, name)]
        else:
            columns = [(arr[:, j], j, f"{base}[{j}]") for j in range(arr.shape[1])]
        values = []
        for column, at, label in columns:
            if plan.kind in _DISTANCE_KINDS and _is_count(base, at):
                values.append(float("nan"))  # a count has no perfect value to measure a distance from
                continue
            best, ratio = _ideal_at(base, at), facts.is_ratio(at)
            values.append(_summarise_column(plan, column, gw, best, ratio))
            n_nan = int(np.isnan(column).sum())
            if n_nan:
                nan_notes.append((label, n_nan))
        out[name] = values[0] if arr.ndim == 1 else tuple(values)
    texts = []
    for label, n_nan in nan_notes:
        if n_nan == k:
            text = f"{label}: all groups gave NaN, so the summary is NaN."
        else:
            text = f"{label}: {n_nan} of {k} groups gave NaN and are left out of the summary."
        texts.append(text)
    for text in dict.fromkeys(texts):  # "KGE" and "KGE[2]" together would say the same thing twice
        warnings.warn(text, MetricWarning, stacklevel=4)  # _summarise, _make_result, grouped_metrics or summarize, the caller
    return out


# ---- intervals -----------------------------------------------------------------------------------
#
# The score of a group does not change when whole groups are drawn again, so the scores are computed once. Each
# resample draws indices into the kept groups (a group drawn twice counts twice, with its group weight) and computes
# only the summary of the drawn scores. The result stores the state of the random generator from just before the
# first draw, not the indices, so ``summarize`` makes the same draws again and gives the intervals of another summary.

_BLOCKS_EXPECTED = "None, or one block label per observation (every group must lie inside one block)"


def _is_count(base: str, at: Optional[int]) -> bool:
    """True for the trailing count of a tuple metric (PeakTiming), which get_metrics gives no interval."""
    facts = _spec(base)
    return bool(facts.trailing_count) and isinstance(facts.ideal, tuple) and at == len(facts.ideal)


def _targets(result) -> list:
    """[(key, column of scores, perfect value, ratio flag, summary)] for every value that gets an interval.

    The keys are those of ``get_metrics``: the name of a number or of one component, ``KGE[0]``, ``KGE[1]``, ... for
    a whole tuple metric. A key that two names share (``KGE`` and ``KGE[2]``) appears once. A count has none.
    """
    targets, seen = [], set()
    for name, (base, index) in result._infos.items():
        arr = result.per_group[name]
        facts = _spec(base)
        if arr.ndim == 1:
            columns = [(name, arr, index, result[name])]
        else:
            columns = [(f"{base}[{j}]", arr[:, j], j, result[name][j]) for j in range(arr.shape[1])]
        for key, column, at, value in columns:
            if key in seen or _is_count(base, at):
                continue
            seen.add(key)
            targets.append((key, column, _ideal_at(base, at), facts.is_ratio(at), value))
    return targets


def _save_generator(rng: np.random.Generator):
    """What is needed to make a generator again at its present point, small and picklable, or the tuple ('none',) when it cannot be.

    First choice: the class of its bit generator and the state. That rebuilds a subclass of PCG64, or any bit generator
    that can be made without arguments and takes ``state``. numpy's own copy and pickle rebuild a bit generator by its
    name in numpy, so they fail for such classes. Second choice: a deep copy of the generator.
    """
    bit_generator = rng.bit_generator
    state = copy.deepcopy(bit_generator.state)
    try:
        rebuilt = type(bit_generator)()
        rebuilt.state = copy.deepcopy(state)
        return ("state", type(bit_generator), state)
    except Exception:  # a bit generator that needs arguments, or does not take its own state back
        pass
    try:
        return ("copy", copy.deepcopy(rng))
    except Exception:
        return ("none",)


def _saved_generator(saved) -> np.random.Generator:
    """A new generator at the point that ``_save_generator`` saw. ``saved`` stays as it is."""
    if saved[0] == "none":
        raise ValueError("The draws of this result cannot be made again: the bit generator of the Generator that was "
                         "passed as seed cannot be copied. Pass an integer seed, or a Generator over a numpy "
                         "bit generator such as PCG64.")
    if saved[0] == "state":
        bit_generator = saved[1]()
        bit_generator.state = copy.deepcopy(saved[2])
        return np.random.Generator(bit_generator)
    return copy.deepcopy(saved[1])


def _replay_draws(options: Dict[str, Any], n_groups: int):
    """The draws of the resamples, one array of group numbers at a time, from the saved state of the generator.

    They are the draws that the first call made: the same sampler, group count and block mapping, and a generator
    that is a copy of the one saved just before the first draw. Only one draw is in memory at a time.
    """
    sampler = _make_sampler(options["kind"], n_groups, options["block_codes"])
    rng = _saved_generator(options["rng_state"])
    for _ in range(options["n_boot"]):
        yield sampler(rng)


def _attach_intervals(result: "GroupedResult") -> None:
    """Put ``intervals``, ``interval_settings`` and ``interval_notes`` on ``result``.

    The first time (``rng_state`` not saved yet) the draws come from the seed, or from the user's Generator, which
    advances as in ``get_metrics``. Its state, copied just before the first draw, goes into the options, so that
    ``summarize`` makes the same draws from a new Generator and leaves the user's untouched. The draws themselves
    are never stored.
    """
    options = result._interval_options
    gw = result.group_weights
    n_groups = gw.size
    plan = result._plan
    targets = _targets(result)
    names = [t[0] for t in targets]
    notes = list(options["notes"])
    settings = {"level": options["level"], "method": "percentile", "n_boot": options["n_boot"],
                "resampling": options["resampling"]}
    if n_groups < _MIN_RESAMPLE_N:
        intervals = {key: Interval(np.nan, np.nan, 0) for key in names}
        settings["reason"] = f"The resampling check needs at least {_MIN_RESAMPLE_N} groups."
    elif not targets:
        intervals = {}
        settings["resampling"] = "none"
        settings["reason"] = "No value is a float, so none gets an interval."
    else:
        def evaluate(idx):
            weights = gw[idx]
            out = np.full(len(targets), np.nan)
            for t, (_, column, best, ratio, _) in enumerate(targets):
                x = _summarise_column(plan, column[idx], weights, best, ratio)
                if np.isfinite(x):
                    out[t] = x
            return out

        if options["rng_state"] is None:
            rng = _resampling_rng(options["seed"])
            # The seed is dropped: an int is spent in the state, and a Generator must not stay referenced here.
            result._interval_options = dict(options, rng_state=_save_generator(rng), seed=None)
            sampler = _make_sampler(options["kind"], n_groups, options["block_codes"])
        else:
            rng = None
            replay = _replay_draws(options, n_groups)

            def sampler(_):
                return next(replay)

        points = np.array([t[4] for t in targets], dtype=float)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", MetricWarning)
            values, interval_notes, too_many = interval_table(
                points, evaluate, sampler, rng, options["n_boot"], options["level"], "percentile", n_groups, names)
        if too_many:
            warnings.warn(f"More than {int(UNDEFINED_SHARE_WARNING * 100)}% of the resamples are undefined "
                          f"for {_names_text(too_many)}. Those intervals rest on fewer resamples and can be "
                          f"unreliable.", MetricWarning, stacklevel=4)  # _attach_intervals, _make_result, grouped_metrics or summarize, the caller
        notes.extend(interval_notes)
        intervals = dict(zip(names, values))
    result.intervals = intervals
    result.interval_notes = tuple(notes)
    result.interval_settings = settings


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


def _set_up_draws(interval, uniq, starts, order, keep, present, n_empty, weighted) -> None:
    """Fill in how the draws are made, and check the block labels against the groups. Raises ValueError.

    The arguments are those of ``_block_of_group``.
    """
    k = int(present.size)
    notes = interval["notes"]
    if interval["block_labels"] is not None:
        block_of_group = _block_of_group(interval["block_labels"], uniq, starts, order, keep, present)
        if k:
            n_drawn = int(np.unique(block_of_group).size)
            if k >= _MIN_RESAMPLE_N and n_drawn < 2:
                raise ValueError("blocks has fewer than 2 distinct labels among the groups that are scored, so "
                                 "there is nothing to resample.")
            if k >= _MIN_RESAMPLE_N and n_drawn < _FEW_BLOCKS:
                notes.append(f"Only {n_drawn} blocks of groups: each resample is close to the original data, so the "
                             f"intervals may be too narrow.")
            interval["kind"], interval["block_codes"] = "groups", block_of_group
            interval["block_labels"] = None  # one number per group is kept, not the label of every value
            interval["resampling"] = f"{n_drawn} whole blocks of groups"
    if not interval["resampling"]:
        interval["resampling"] = f"{k} whole groups"
    if k < _MIN_RESAMPLE_N:
        notes.append(f"Resampling needs at least {_MIN_RESAMPLE_N} groups and there are {k}. No interval is given.")
        interval["resampling"] = "none"
    elif n_empty:
        notes.append(f"{n_empty} of {uniq.size} groups had no pair with finite values"
                     f"{' and a weight above 0' if weighted else ''} and were left out. "
                     f"The intervals use the {k} groups that remain.")


def _check_interval_options(ci, n_boot, blocks, seed, method, size, shape, observations) -> Optional[Dict[str, Any]]:
    """Check ci, n_boot, blocks, seed and method before any scoring. None without ci, else what the draws need.

    The labels of ``blocks`` are checked against the groups later, in ``_set_up_draws``.
    """
    _refuse_without_ci(ci, n_boot, blocks, seed, method)
    if ci is None:
        return None
    level, count = _check_interval_scalars(ci, 1000 if n_boot is _UNSET else n_boot,
                                           None if seed is _UNSET else seed,
                                           "percentile" if method is _UNSET else method)
    method = "percentile" if method is _UNSET else method
    blocks = None if blocks is _UNSET else blocks
    check_labels_aligned(observations, blocks, "blocks", name="blocks", labels=True)
    kind, labels = _check_blocks_type(blocks, size, shape, name="blocks", expected=_BLOCKS_EXPECTED)
    if kind == "blocks":
        raise ValueError(f"blocks={labels} is a block length for single points. With groups, leave blocks out to draw "
                         f"whole groups, or pass one block label per observation with every group inside one block "
                         f"(for example the day that holds several profiles).")
    if method == "bca":
        raise ValueError("method='bca' is not available with groups. Its acceleration comes from a jackknife that "
                         "drops one point at a time, which does not keep the points of a group together. "
                         "Use method='percentile'.")
    return {"level": level, "n_boot": count, "seed": None if seed is _UNSET else seed, "kind": "points",
            "block_labels": labels, "block_codes": None, "rng_state": None, "notes": [], "resampling": "", "method": method}


# ---- the result --------------------------------------------------------------------------------

class GroupedResult(MetricResult):
    """The dict that ``grouped_metrics`` returns: one summary per requested name, printed as a table.

    It is a ``dict`` like ``MetricResult``. A tuple metric (``"KGE"`` without a component) gives a tuple
    with one summary per component. The attributes are:

    * ``group_labels``: the labels of the groups that were scored, sorted. A group with no usable pair is left out.
    * ``per_group``: ``{name: array}`` with the score of every group, in the order of ``group_labels``.
      A tuple metric gives an array of shape (number of groups, number of components).
    * ``group_weights``: the weight of every group in the summaries. Without ``point_weights`` it is 1 for every
      group. With them it is the mean point weight of the group's pairs, divided by the largest of these means, so
      the heaviest group has weight 1 and only the ratios matter.
    * ``summary``: the summary spec in use.

    ``summarize(spec)`` returns a new result with another summary and recomputes no metric. With ``ci`` its
    intervals come from the same draws as the intervals of this result.
    With ``ci``, ``intervals``, ``interval_settings`` and ``interval_notes`` are set as for ``get_metrics``.
    The draws are not stored: the result keeps the state of the random generator from just before the first draw
    (a few hundred bytes, whatever ``n_boot``), and ``summarize`` makes the same draws again, one at a time. A
    Generator passed as ``seed`` is advanced by the call that makes the draws, as in ``get_metrics``, and never by
    ``summarize``.
    The printout adds a line with the summary and the number of groups. Its ``perfect`` column shows the perfect value of the
    summary: the metric's own for ``mean``, ``median``, ``quantile``, ``min``, ``max``, ``worst``, ``best`` and
    ``trimmed_mean``, 0 for ``std`` and the quantile ranges, 1 for ``share_within``, the metric's own for
    ``rms`` when it is 0. It is blank where there is none.

    ``as_rows()`` and ``to_csv(path)`` give the summary table, as for ``get_metrics``, with a last column
    ``summary`` that names the summary. With ``per_group=True`` they give one row per group instead.
    """

    _plan: _Plan
    _infos: Dict[str, Tuple[str, Optional[int]]]
    _interval_options: Optional[Dict[str, Any]] = None

    def _perfect_cell_at(self, base: str, index: Optional[int]) -> str:
        if _is_count(base, index):
            return ""  # a count has no perfect value under any summary
        perfect = _summary_perfect(self._plan.kind, _ideal_at(base, index))
        return "" if perfect is None else _perfect_cell(perfect)

    def _footer_lines(self) -> List[str]:
        k = len(self.group_labels)
        return [f"summary: {self._plan.text} across {k} {'group' if k == 1 else 'groups'}"]

    def as_rows(self, per_group: bool = False) -> List[list]:
        """The summary table as a header row and one row per value, or with ``per_group=True`` the per-group table.

        The summary table has the columns of ``MetricResult.as_rows`` and a last column ``summary``, for example
        ``mean``, ``("quantile", 0.9)`` or the name of a summary function. The per-group table has the columns ``group``, ``weight`` (from
        ``group_weights``), then one column per name in ``per_group``; a tuple metric gives one column per
        component, named like ``KGE[1]``. Its rows follow ``group_labels``. A NumPy datetime label is written as
        its ISO text, for example ``2020-01-01T00:00:00.000000000``. A NumPy number or string becomes the Python
        value. Any other label stays as it is, so a CSV file holds ``str(label)``: a Python ``datetime`` or a
        pandas ``Timestamp`` in a list gives ``2020-01-01 00:00:00``.
        """
        if not per_group:
            rows = super().as_rows()
            spec = self._plan.spec
            summary = spec if isinstance(spec, str) else self._plan.text  # mean, not "mean"
            rows[0].append("summary")
            for row in rows[1:]:
                row.append(summary)
            return rows
        names, columns = [], []
        for name, arr in self.per_group.items():
            if arr.ndim == 2:
                names += [f"{name}[{i}]" for i in range(arr.shape[1])]
                columns += [arr[:, i] for i in range(arr.shape[1])]
            else:
                names.append(name)
                columns.append(arr)
        rows = [["group", "weight", *names]]
        for g, label in enumerate(self.group_labels):
            rows.append([_plain_label(label), float(self.group_weights[g]), *(_plain(c[g]) for c in columns)])
        return rows

    def to_csv(self, path, per_group: bool = False) -> None:
        """Write ``as_rows(per_group)`` to a CSV file (UTF-8) at ``path``, a string or a ``pathlib.Path``."""
        _write_csv(path, self.as_rows(per_group))

    def summarize(self, spec) -> "GroupedResult":
        """A new result with another summary of the same per-group scores. No metric is computed again."""
        plan = _parse_summary(spec)
        sizes = {name: (arr.shape[1] if arr.ndim == 2 else None) for name, arr in self.per_group.items()}
        _check_plan(plan, self._infos, sizes)
        return _make_result(plan, self.per_group, self.group_weights, self.group_labels, self._infos,
                            self._interval_options)


GroupedResult.__module__ = "error_metrics.grouped"


def _plain_label(label):
    """A group label as a plain Python value for a CSV file: ISO text for a datetime, ``item()`` for other NumPy scalars."""
    if isinstance(label, (np.datetime64, np.timedelta64)):
        return str(label)
    if isinstance(label, np.generic):
        return label.item()
    return label


def _make_result(plan, per_group, group_weights, group_labels, infos, interval=None) -> GroupedResult:
    result = GroupedResult(_summarise(plan, per_group, group_weights, infos))
    result._plan = plan
    result._infos = infos
    result.group_labels = group_labels
    result.per_group = per_group
    result.group_weights = group_weights
    result.summary = _summary_spec(plan)
    if interval is not None:
        result._interval_options = interval
        _attach_intervals(result)
    return result


# ---- the fast path -----------------------------------------------------------------------------
#
# MAE, MAGE, CRPS, MSE, RMSE and MB are one (weighted) mean of a number per pair, MSE and RMSE followed by a
# monotone square root. For these the scores of all groups are computed at once.
# The result must equal the ErrorMetrics of each group bit for bit, and that depends on the order in which the
# values are added. np.add.reduceat adds in another order than ErrorMetrics does (it differs in the last digits
# in about half of the groups), so the groups are bucketed by their number of pairs and
# every bucket is reduced along axis 1 of a (groups, pairs) array with the very reducers that ErrorMetrics
# uses on one group. Before the path is used, ``_fast_plan`` and ``_spot_check`` compare it with ErrorMetrics.

_FAST_BASES = ("MAE", "MAGE", "CRPS", "MSE", "RMSE", "MB")
_FAST = True              # tests set it to False to force the reference path
_FAST_MIN_GROUPS = 500    # below this the checks cost more than the groups
_FAST_CHUNK = 1 << 21     # most values of one temporary array
_FAST_TINY_WEIGHT = 1e-300  # a group with a normalised weight below this is left to ErrorMetrics (it may drop the pair)
_FAST_SPOTS = 8


def _row_mean(terms: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """``ErrorMetrics._nan_mean`` of every row of ``terms``, for terms that are not NaN.

    Without weights it is ``bn.nanmean`` with no shortcut. With the normalised weights of each row it is
    sum(w * x), and a row of one common value gives that value.
    """
    if weights is None:
        return bn.nanmean(terms, axis=1)
    return np.where(terms.min(axis=1) == terms.max(axis=1), terms[:, 0], np.sum(weights * terms, axis=1))


def _row_data_mean(values: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """``_mean`` (no weights) or ``ErrorMetrics._data_mean`` (weights) of every row: a row of one common value gives that value."""
    mean = bn.nanmean(values, axis=1) if weights is None else np.sum(weights * values, axis=1)
    return np.where(values.min(axis=1) == values.max(axis=1), values[:, 0], mean)


def _row_mean_bias(diff: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    """``mean_bias`` of every row of the differences ``diff``, with NaN for a row that ErrorMetrics must score.

    Without weights, a row for which ``_mb_needs_exact_sum`` holds gets NaN, because ``mean_bias`` takes its value from
    the exactly rounded sum there. ``_fast_values`` then sends the group to ErrorMetrics. The mean of |diff| is computed
    only when the rule needs it.
    """
    mean = _row_data_mean(diff, weights)
    if weights is None and diff.shape[0]:
        largest = np.maximum(diff.max(axis=1), -diff.min(axis=1))
        mean[_mb_needs_exact_sum(mean, largest, diff.shape[1], lambda: _row_data_mean(np.abs(diff), None))] = np.nan
    return mean


def _block_values(bases, pred: np.ndarray, obs: np.ndarray, weights: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    """The scores of every row of ``pred`` and ``obs`` (groups of equal size) for the fast bases, as ErrorMetrics computes them."""
    out: Dict[str, np.ndarray] = {}
    absolute = squares = None
    for base in bases:
        if base in ("MAE", "MAGE", "CRPS"):
            if absolute is None:
                absolute = _row_mean(np.abs(pred - obs), weights)
            out[base] = absolute
        elif base in ("MSE", "RMSE"):
            if squares is None:
                squares = _row_mean((pred - obs) ** 2, weights)
            out[base] = squares if base == "MSE" else np.sqrt(squares)
        else:  # MB
            out[base] = _row_mean_bias(pred - obs, weights)
    perfect = (pred == obs).all(axis=1)  # ErrorMetrics returns the best value, +0.0, for a perfect fit; any other group keeps its sign
    if perfect.any():
        out = {base: np.where(perfect, 0.0, value) for base, value in out.items()}
    return out


def _rows(values: np.ndarray, starts: np.ndarray, size: int) -> np.ndarray:
    """The groups that start at ``starts`` (all of ``size`` values) as a C-contiguous (groups, size) array."""
    if starts.size == 1 or bool(np.all(np.diff(starts) == size)):
        return values[int(starts[0]):int(starts[0]) + starts.size * size].reshape(starts.size, size)
    return values[starts[:, None] + np.arange(size)]


def _fast_values(bases, pred, obs, weights, sizes):
    """({base: score of every group}, trusted) for groups laid out one after the other in ``pred`` and ``obs``.

    ``sizes`` is the number of pairs of each group. The pairs are the kept ones, so every value is finite and every
    weight is above 0. ``trusted[i]`` is False when a score of group i is not finite, the group's weights are so
    small that ErrorMetrics might drop a pair, or the group's largest |value| is tiny (``_is_tiny_scale``):
    ErrorMetrics must score such a group.
    """
    n = sizes.size
    values = {base: np.full(n, np.nan) for base in bases}
    trusted = np.ones(n, dtype=bool)
    starts = np.cumsum(sizes) - sizes
    order = np.argsort(sizes, kind="stable")
    distinct, first, count = np.unique(sizes[order], return_index=True, return_counts=True)
    with np.errstate(all="ignore"):
        for size, lo, cnt in zip(distinct.tolist(), first.tolist(), count.tolist()):
            members = order[lo:lo + cnt]
            step = max(1, _FAST_CHUNK // size)
            for c in range(0, cnt, step):
                ids = members[c:c + step]
                at = starts[ids]
                pred_rows, obs_rows = _rows(pred, at, size), _rows(obs, at, size)
                if weights is None:
                    parts = [(None, None)]
                else:
                    raw = _rows(weights, at, size)
                    equal = raw.min(axis=1) == raw.max(axis=1)  # equal weights run the unweighted code
                    parts = [(np.flatnonzero(equal), None), (np.flatnonzero(~equal), raw)]
                for rows, raw in parts:
                    if rows is not None and rows.size == 0:
                        continue
                    p, o, target = pred_rows, obs_rows, ids
                    w = None
                    if rows is not None:
                        p, o, target = pred_rows[rows], obs_rows[rows], ids[rows]
                    if raw is not None:
                        raw = raw[rows]
                        scaled = raw / raw.max(axis=1, keepdims=True)
                        w = scaled / scaled.sum(axis=1, keepdims=True)
                        trusted[target[w.min(axis=1) < _FAST_TINY_WEIGHT]] = False
                    # A group whose largest |value| is tiny (_is_tiny_scale) is computed by ErrorMetrics on scaled data.
                    largest = np.maximum(np.maximum(p.max(axis=1), -p.min(axis=1)), np.maximum(o.max(axis=1), -o.min(axis=1)))
                    trusted[target[_is_tiny_scale(largest)]] = False
                    for base, value in _block_values(bases, p, o, w).items():
                        values[base][target] = value
    for base in bases:
        trusted &= np.isfinite(values[base])
    return values, trusted


def _same_bits(a, b) -> bool:
    return np.float64(a).tobytes() == np.float64(b).tobytes()


def _differing(bases, pred, obs, weights, sizes, values, trusted, ids) -> set:
    """The bases whose fast score differs in any bit from ErrorMetrics, or that make ErrorMetrics warn, in the groups ``ids``."""
    starts = np.cumsum(sizes) - sizes
    bad = set()
    for i in ids:
        if not trusted[i]:
            continue
        a, b = int(starts[i]), int(starts[i] + sizes[i])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            slow = ErrorMetrics(pred[a:b], obs[a:b], None if weights is None else weights[a:b]).get_metrics(list(bases))
        for base in bases:
            if caught or not _same_bits(values[base][i], slow[base]):
                bad.add(base)
    return bad


def _probe():
    """Small fixed data for the check of the fast path: (pred, obs, weights, sizes).

    The sizes surround the points where a sum changes its order (8, 16, 128), twin sizes make buckets of several
    groups, and some groups have a constant prediction, a constant error, a perfect fit, huge or tiny values or
    equal weights.
    """
    rng = np.random.default_rng(20261211)
    sizes = [1, 1, 2, 2, 3, 5, 7, 8, 8, 9, 15, 16, 16, 17, 17, 40, 64, 99, 99, 99, 129, 130, 131, 300, 1000]
    pred, obs, weights = [], [], []
    for k, size in enumerate(sizes):
        scale = (1.0, 1e-9, 1e9)[k % 3] if size == 99 else 1.0
        o = rng.normal(5.0, 3.0, size) * scale
        p = o + rng.normal(0.0, 1.0, size) * scale
        w = rng.lognormal(0.0, 1.0, size)
        if size == 9:
            p = np.full(size, 2.5)  # constant prediction
        elif size == 16 and k % 2 == 0:
            p = 0.5 * np.arange(size)
            o = p + 0.25  # constant error
        elif size == 17 and k % 2 == 1:
            p = o.copy()  # perfect fit
        elif size in (8, 40):
            w = np.full(size, 3.0)  # equal weights inside a weighted call
        pred.append(p)
        obs.append(o)
        weights.append(w)
    return np.concatenate(pred), np.concatenate(obs), np.concatenate(weights), np.array(sizes)


def _fast_plan(bases) -> list:
    """The bases in ``bases`` for which the fast path is used, after checks that it equals ErrorMetrics.

    A base is dropped when its registry facts say it is more than a mean (a domain note, a per-point argument
    or a required argument), or when its fast score differs in any bit from the ErrorMetrics score on the probe
    data, with and without weights, or when ErrorMetrics warns there. So a later change of one of these formulas
    sends the metric to the reference path instead of changing its scores.
    """
    keep = []
    for base in bases:
        facts = _spec(base)
        if base in _FAST_BASES and facts.domain_note is None and not facts.per_point and not facts.requires:
            keep.append(base)
    if not keep:
        return []
    pred, obs, weights, sizes = _probe()
    bad = set()
    for w in (None, weights):
        values, trusted = _fast_values(keep, pred, obs, w, sizes)
        if not trusted.all():
            return []
        bad |= _differing(keep, pred, obs, w, sizes, values, trusted, range(sizes.size))
    return [base for base in keep if base not in bad]


def _spot_ids(sizes: np.ndarray) -> list:
    """One group of each of at most ``_FAST_SPOTS`` sizes: the smallest, the largest and sizes between."""
    distinct, first = np.unique(sizes, return_index=True)
    pick = np.unique(np.linspace(0, distinct.size - 1, min(_FAST_SPOTS, distinct.size)).round().astype(int))
    return [int(first[j]) for j in pick]



# ---- the scoring -------------------------------------------------------------------------------

def _per_point_params(params, bases, shape, size, index):
    """[(base, key, flat array cut at ``index``)] for the per-point arguments (INE) that are arrays."""
    return [(base, key, cut_at(value, index, size, base, key))
            for base, key, value in per_point_arrays(params, bases, shape)]


# The metric method that checks each per-point argument against the kept pairs (INE).
_PER_POINT_CHECKS = {"climatology": "_climatology_at_kept", "weights": "_weights_at_kept"}


def _check_per_point_values(whole, params, bases) -> None:
    """Check the values of the per-point arguments on all the data, so a bad one raises before any group is scored.

    ``whole`` is the ``ErrorMetrics`` of all the pairs. It raises the error that ``ErrorMetrics`` gives, for example
    a climatology that is NaN at a pair with finite values.
    """
    for base in bases:
        entry = params.get(base) or {}
        for key in _spec(base).per_point:
            check = getattr(whole, _PER_POINT_CHECKS.get(key, ""), None)
            if entry.get(key) is not None and check is not None:
                check(entry[key])


def _stack(name: str, rows: list) -> np.ndarray:
    """The per-group values of one name as a float array: (groups,) for a number, (groups, components) for a tuple."""
    tuples = [isinstance(r, (tuple, list)) for r in rows]
    if any(tuples) and not all(tuples):
        raise ValueError(f"{name} gave a number in some groups and a tuple in others, so it cannot be summarised.")
    if all(tuples):
        if len({len(r) for r in rows}) > 1:
            raise ValueError(f"{name} gave tuples of different lengths in different groups, "
                             f"so it cannot be summarised.")
        return np.array([[float(x) for x in r] for r in rows], dtype=float)
    return np.array([float(r) for r in rows], dtype=float)


def _group_layout(groups, size, shape, observations=None):
    """(labels of all groups, order, first position of each group, end of each group) for the ``groups`` argument.

    ``order`` is the stable sort of the positions by group, or None when the values already lie group after
    group. ``groups`` is "rows" (every row of 2-D input is a group) or one label per observation. Raises ValueError
    for anything else, for labels with a missing value, and for labels that cannot be compared. With ``observations`` (as the
    user passed them), labels that carry an index (a pandas Series) must have the index of the observations, as
    ``point_weights`` must; a mismatch raises ValueError and nothing is aligned silently.
    """
    if isinstance(groups, str):
        if groups != "rows":
            raise ValueError(f"groups must be 'rows' or one label per observation, got {groups!r}.")
        if len(shape) != 2:
            raise ValueError(f"groups='rows' needs 2-D predictions and observations, got shape {tuple(shape)}.")
        n_groups_all, width = shape
        starts = np.arange(n_groups_all) * width
        return np.arange(n_groups_all), None, starts, starts + width
    if groups is None or (isinstance(groups, (int, np.integer)) and not isinstance(groups, (bool, np.bool_))):
        raise ValueError("groups must be 'rows' or one label per observation.")
    if observations is not None:
        check_labels_aligned(observations, groups, "groups", name="groups", labels=True)
    _, labels = _check_blocks_type(groups, size, shape, name="groups", expected="'rows' or one label per observation")
    try:
        uniq, codes = np.unique(labels, return_inverse=True)
    except TypeError:
        raise ValueError("groups labels must be of one comparable type, for example all numbers or all strings.") from None
    codes = codes.ravel()
    counts = np.bincount(codes, minlength=uniq.size)
    ends = np.cumsum(counts)
    starts = ends - counts
    order = None if bool(np.all(codes[1:] >= codes[:-1])) else np.argsort(codes, kind="stable")
    return uniq, order, starts, ends


def _group_weights(raw_w, starts, present, counts):
    """The weight of each group that is present: its mean point weight, divided by the largest of these means.

    ``raw_w`` holds the point weights in group order (0 where a pair is dropped), ``starts`` the first position
    of every group, ``present`` the groups that have a kept pair and ``counts`` their kept pairs.
    """
    weights = np.add.reduceat(raw_w / raw_w.max(), starts)[present] / counts[present]
    return weights / weights.max()


def _score_groups(pred, obs, raw_w, keep_sorted, group_starts, group_ends, sizes, params, per_point, infos,
                  stacklevel, who="", plan_cache=None):
    """{name: score of every group} for the names in ``infos``: (groups,) for a number, (groups, components) for a tuple.

    ``pred``, ``obs`` and ``raw_w`` (None without weights) lie group after group, ``keep_sorted`` marks the pairs
    that are kept. ``group_starts``, ``group_ends`` and ``sizes`` (kept pairs) describe the groups that are present.
    ``per_point`` is the list of ``_per_point_params`` in the same order. The metrics see the pairs of a group in
    the order of the input. The metrics that the fast path claims are scored for all groups at once.
    The MetricWarnings of the single groups are merged into one per text, with the number of groups and, when
    ``who`` is given, that text in front. ``plan_cache`` (a dict) keeps the result of ``_fast_plan`` between calls.
    The arrays that are returned are read-only.
    """
    names = list(infos)
    n_groups = int(sizes.size)
    fast: Dict[str, np.ndarray] = {}  # name -> score of every group, for the names that the fast path scores
    trusted = None
    if _FAST and names and n_groups >= _FAST_MIN_GROUPS:
        candidates = [name for name, (base, index) in infos.items()
                      if index is None and base in _FAST_BASES and not params.get(base)]
        claimed: list = []
        if candidates:
            wanted = tuple(dict.fromkeys(infos[name][0] for name in candidates))
            if plan_cache is not None and wanted in plan_cache:
                claimed = list(plan_cache[wanted])
            else:
                claimed = _fast_plan(list(wanted))
                if plan_cache is not None:
                    plan_cache[wanted] = list(claimed)
        if claimed and all(a is None or a.dtype == np.float64 for a in (pred, obs, raw_w)):
            compact = bool(keep_sorted.all())
            pred_k, obs_k = (pred, obs) if compact else (pred[keep_sorted], obs[keep_sorted])
            weights_k = None if raw_w is None else (raw_w if compact else raw_w[keep_sorted])
            values, trusted = _fast_values(claimed, pred_k, obs_k, weights_k, sizes)
            bad = _differing(claimed, pred_k, obs_k, weights_k, sizes, values, trusted, _spot_ids(sizes))
            claimed = [base for base in claimed if base not in bad]
            fast = {name: values[name] for name in candidates if name in claimed}
    rows: Dict[str, list] = {name: [None] * n_groups for name in infos}
    slow_names = [name for name in infos if name not in fast]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if names:
            for position in range(n_groups):
                need = slow_names if fast and trusted[position] else list(infos)  # a group the fast path cannot score gets every name
                if not need:
                    continue
                a, b = int(group_starts[position]), int(group_ends[position])
                group_params = params
                if per_point:
                    group_params = {base: dict(entry) for base, entry in params.items()}
                    for base, key, arr in per_point:
                        group_params.setdefault(base, {})[key] = arr[a:b]
                sub = ErrorMetrics(pred[a:b], obs[a:b], None if raw_w is None else raw_w[a:b])
                result = sub.get_metrics(need, params=group_params)
                for name in need:
                    rows[name][position] = result[name]
    texts = Counter()
    others = {}
    for item in caught:
        if issubclass(item.category, MetricWarning):
            texts[str(item.message)] += 1
        else:
            others.setdefault((item.category, str(item.message)), item.message)
    for text, count in texts.items():
        text = text if text.endswith(".") else text + "."
        noun = "group" if n_groups == 1 else "groups"
        warnings.warn(f"{who}{text} This happened in {count} of {n_groups} {noun}.", MetricWarning, stacklevel=stacklevel)
    for (category, _), message in others.items():
        warnings.warn(message, category, stacklevel=stacklevel)

    per_group = {}
    for name, values in rows.items():
        if name in fast:
            scores = fast[name]  # the groups that the fast path could not score come from ErrorMetrics
            for position in np.flatnonzero(~trusted):
                scores[position] = float(values[position])
            per_group[name] = scores
        else:
            per_group[name] = _stack(name, values)
    for arr in per_group.values():
        arr.flags.writeable = False
    return per_group


def grouped_metrics(predictions, observations, metrics, groups, summary="mean", point_weights=None,
                    params=None, *, ci: Optional[float] = None, n_boot: Any = _UNSET, blocks: Any = _UNSET,
                    seed: Any = _UNSET, method: Any = _UNSET) -> GroupedResult:
    """Score every group of points separately with each metric, then summarise the scores across the groups.

    For example, with one row per curve of 99 quantiles at equally spaced levels, ``groups="rows"`` and
    ``metrics=["RMSE"]`` give the RMSE of every curve (a discrete form of the Wasserstein-2 distance between the
    two 1-D distributions that the curves describe), and ``summary=("quantile", 0.9)`` its 0.9 quantile across the
    curves.

    Every argument is checked before any metric is computed.

    Args:
        predictions, observations: the inputs of ``ErrorMetrics``: lists, arrays, pandas or xarray objects
            with the same shape and, for labelled inputs, equal labels.
        metrics: a list of abbreviations, as for ``get_metrics``, including components such as ``"KGE[2]"``.
        groups: ``"rows"`` (2-D input: every row is one group), or one label per value, with the shape of
            the observations or 1-D. Labels must not be NaN, NaT or None and must be of one comparable type
            (NumPy turns a plain list that mixes numbers and strings into strings, so pass labels of one type).
            A pandas Series of labels must have the index of the observations, as ``point_weights`` must
            (a mismatch raises ValueError).
        summary: how the per-group scores are combined. One of
            ``"mean"`` (weighted mean),
            ``"median"`` (the lower middle score: for the scores 1 and 3 it is 1, not 2),
            ``("quantile", q)`` with 0 <= q <= 1,
            ``"min"``, ``"max"``,
            ``"worst"``, ``"best"`` (the score of the group farthest from, or nearest to, the perfect value; the
            distance is |score - perfect|, or |ln score| for a ratio metric; ties go to the first group in label
            order; refused for a metric with no perfect value),
            ``("trimmed_mean", share)`` with 0 <= share < 0.5 (drops the lowest and highest ``share`` of the
            weight, whole groups only; with equal weights the same as ``scipy.stats.trim_mean``),
            ``"std"`` (population standard deviation),
            ``"iqr"`` or ``("quantile_range", lo, hi)`` (the difference of two quantiles),
            ``("share_within", tol)`` (the weighted share of groups with |score - perfect| <= tol; for a ratio
            metric tol is a factor of at least 1 and a group counts when 1 / tol <= score <= tol; refused for a
            metric with no perfect value),
            ``"rms"`` (root mean square of the scores; for RMSE with equal group sizes and no weights it is the
            pooled RMSE),
            or a function ``f(values, weights)`` that returns a number, with the weights summing to 1.
            Quantiles are type 1 (Hyndman and Fan 1996, inverted CDF): always the score of an actual group.
            A tuple metric is summarised component by component, each with its own perfect value, so the
            components of the summary may come from different groups.
        point_weights: as for ``ErrorMetrics``. Within a group the metrics use them as usual. Across the groups,
            the weight of a group is the mean point weight of its pairs. Integer weights equal repeated rows
            inside a group, but not for the weight across groups. Equal weights give the unweighted result
            exactly. A metric with no weighted form raises ValueError when the weights of the remaining
            pairs are not all equal.
        params: as for ``get_metrics``. An array argument with one value per observation (the climatology of
            INE) is cut into the groups with the data.
        ci: None (default) for point values only. A level between 0 and 1, for example 0.95, adds a bootstrap
            interval to every value that is a float, as for ``get_metrics`` (see ``MetricResult.intervals``).
            The scores of the groups are computed once. Each resample draws whole groups with replacement
            (a group drawn twice counts twice, with its group weight) and computes only the summary again.
            With fewer than 10 groups no interval is given. A draw in which no group has a finite score is
            undefined for that value. The result keeps the state of the random generator from just before the
            first draw, so ``result.summarize(spec)`` makes the same draws again (one at a time, so the memory
            does not grow with n_boot) and has the intervals of the new summary.
        n_boot: number of resamples, an integer of 1 or more. Default 1000. Only with ci.
        blocks: only with ci. None (default) draws whole groups. One label per observation draws whole blocks of
            groups, for example the day that holds several profiles: every group must lie inside one block, and
            a drawn block brings all its groups. An integer block length raises ValueError. A pandas Series of
            labels must have the index of the observations, as ``point_weights`` must; otherwise ValueError.
        seed: None (default), an integer of 0 or more, or a numpy Generator. Only with ci: the same seed gives
            the same draws. A Generator is advanced by this call, as in ``get_metrics``.
        method: "percentile" (default). "bca" raises ValueError with groups. Only with ci.

    Pairs are removed as ``ErrorMetrics`` removes them (non-finite values, zero weight). A group left with no
    pair is dropped, with one MetricWarning. A group score that is NaN is left out of the summary of that
    metric, with one MetricWarning that counts them. The warnings that the metrics give in single groups are
    merged into one MetricWarning per distinct text with the number of groups. Each group sees its own pairs in
    the order of the input, so metrics that use the time order (MASE, PCD, PeakTiming, U2) work on every
    group's own sequence.

    Returns:
        A ``GroupedResult``.

    Raises:
        ValueError: bad inputs, labels, metric names, params, weights or summary, a summary that does not fit a
            metric, ``groups="rows"`` with input that is not 2-D, n_boot, blocks, seed or method without ci,
            a bad ci, n_boot, seed or method, an integer ``blocks``, block labels that split a group, or
            method="bca".
    """
    plan = _parse_summary(summary)
    whole = ErrorMetrics(predictions, observations, point_weights)  # shapes, labels and weights are checked here
    names, parsed, bases = _parse_metric_names(metrics, whole._w is not None)
    params = _check_metric_params(params, bases)
    shape, keep = whole._input_shape, whole._keep_mask
    size = keep.size
    weighted = whole._w is not None
    infos = {name: parsed[name] for name in dict.fromkeys(names)}
    _check_plan(plan, infos, {name: None for name in infos})
    interval = _check_interval_options(ci, n_boot, blocks, seed, method, size, shape, observations)

    uniq, order, starts, ends = _group_layout(groups, size, shape, observations)
    keep_sorted = keep if order is None else keep[order]
    kept_count = np.add.reduceat(keep_sorted.astype(np.int64), starts)
    present = np.flatnonzero(kept_count > 0)
    n_empty = int(starts.size - present.size)
    if interval is not None:
        _set_up_draws(interval, uniq, starts, order, keep, present, n_empty, point_weights is not None)
    per_point = _per_point_params(params, bases, shape, size, order)

    _check_per_point_values(whole, params, bases)
    pred = ErrorMetrics._as_float_array(predictions).ravel()
    obs = ErrorMetrics._as_float_array(observations).ravel()
    raw_w = None
    if point_weights is not None:
        raw_w = np.where(keep, _as_point_weights(point_weights, observations, shape), 0.0)  # 0 where a pair is dropped
    if order is not None:
        pred, obs = pred[order], obs[order]
        raw_w = None if raw_w is None else raw_w[order]
    del whole

    if weighted:
        group_weights = _group_weights(raw_w, starts, present, kept_count)
    else:
        group_weights = np.ones(present.size)
    if n_empty:
        warnings.warn(f"{n_empty} of {starts.size} groups have no pair with finite values"
                      f"{' and a weight above 0' if point_weights is not None else ''} and are left out.",
                      MetricWarning, stacklevel=2)

    per_group = _score_groups(pred, obs, raw_w, keep_sorted, starts[present], ends[present], kept_count[present],
                              params, per_point, infos, stacklevel=3)
    group_labels = uniq[present]
    group_weights.flags.writeable = False
    return _make_result(plan, per_group, group_weights, group_labels, infos, interval)

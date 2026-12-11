"""Score every group of points separately, then summarise the scores across the groups."""

import math
import warnings
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ._checks import is_real_number as _is_real_number, to_float as _to_float
from ._helpers import _mean
from ._pairs import as_point_weights as _as_point_weights, unmask as _unmask
from ._registry import MetricRegistry, _ideal_at, _perfect_cell, _spec
from ._report import MetricResult
from ._resample import _check_blocks_type, _check_per_point_shape
from .core import ErrorMetrics, MetricWarning, _check_metric_params, _parse_metric_names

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


def _component_label(name: str, base: str, index: Optional[int], position: Optional[int]) -> str:
    if position is None or index is not None:
        return name
    return f"{base}[{position}]"


def _check_plan(plan: _Plan, infos: Dict[str, Tuple[str, Optional[int]]], sizes: Dict[str, Optional[int]]) -> None:
    """Refuse a summary that does not fit a metric: no perfect value for worst, best and share_within, tol below 1 for a ratio.

    ``sizes[name]`` is the number of components of a whole tuple metric, None while it is not known yet.
    """
    if plan.kind not in ("worst", "best", "share_within"):
        return
    for name, (base, index) in infos.items():
        facts = _spec(base)
        if index is not None or not isinstance(facts.ideal, tuple):
            positions: List[Optional[int]] = [None]  # one number: a scalar metric, or one component
        else:
            count = sizes.get(name) or (len(facts.ideal) + (1 if facts.trailing_count else 0))
            positions = list(range(count))
        for position in positions:
            at = index if position is None else position
            label = _component_label(name, base, index, position)
            if _ideal_at(base, at) is None:
                raise ValueError(f"summary {plan.text} needs a perfect value, and {label} has none. "
                                 f"Use another summary, or leave {label} out of metrics.")
            if plan.kind == "share_within" and facts.is_ratio(at) and plan.args[0] < 1:
                raise ValueError(f"summary {plan.text}: {label} is a ratio, so tol is a factor of at least 1 "
                                 f"(tol=2 counts the groups within a factor of 2 of the perfect value).")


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

    ``summarize(spec)`` returns a new result with another summary and recomputes no metric. The printout adds
    a line with the summary and the number of groups. Its ``perfect`` column shows the perfect value of the
    summary: the metric's own for ``mean``, ``median``, ``quantile``, ``min``, ``max``, ``worst``, ``best`` and
    ``trimmed_mean``, 0 for ``std`` and the quantile ranges, 1 for ``share_within``, the metric's own for
    ``rms`` when it is 0. It is blank where there is none.
    """

    _plan: _Plan
    _infos: Dict[str, Tuple[str, Optional[int]]]

    def _perfect_cell_at(self, base: str, index: Optional[int]) -> str:
        best = _ideal_at(base, index)
        kind = self._plan.kind
        if kind in ("std", "quantile_range"):
            perfect: Optional[float] = 0.0
        elif kind == "share_within":
            perfect = 1.0
        elif kind == "rms":
            perfect = 0.0 if best == 0 else None
        elif kind == "callable":
            perfect = None
        else:
            perfect = best
        return "" if perfect is None else _perfect_cell(perfect)

    def _footer_lines(self) -> List[str]:
        k = len(self.group_labels)
        return [f"summary: {self._plan.text} across {k} {'group' if k == 1 else 'groups'}"]

    def summarize(self, spec) -> "GroupedResult":
        """A new result with another summary of the same per-group scores. No metric is computed again."""
        plan = _parse_summary(spec)
        sizes = {name: (arr.shape[1] if arr.ndim == 2 else None) for name, arr in self.per_group.items()}
        _check_plan(plan, self._infos, sizes)
        return _make_result(plan, self.per_group, self.group_weights, self.group_labels, self._infos)


GroupedResult.__module__ = "error_metrics.grouped"


def _make_result(plan, per_group, group_weights, group_labels, infos) -> GroupedResult:
    result = GroupedResult(_summarise(plan, per_group, group_weights, infos))
    result._plan = plan
    result._infos = infos
    result.group_labels = group_labels
    result.per_group = per_group
    result.group_weights = group_weights
    result.summary = plan.spec if not isinstance(plan.spec, list) else tuple(plan.spec)
    return result


# ---- the scoring -------------------------------------------------------------------------------

def _per_point_params(params, bases, shape, size, order):
    """[(base, key, flat array in the order of the sorted pairs)] for the per-point arguments (INE) that are arrays."""
    found = []
    for base in bases:
        entry = params.get(base) or {}
        for key in _spec(base).per_point:
            value = entry.get(key)
            if value is None or np.ndim(value) == 0:
                continue
            _check_per_point_shape(value, shape, f"{base} {key}")
            arr = np.asarray(_unmask(value))
            if arr.size != size:
                raise ValueError(f"{base} {key} has {arr.size} values but there are {size} observations; "
                                 f"pass one {key} value per observation.")
            arr = arr.ravel()
            found.append((base, key, arr if order is None else arr[order]))
    return found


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


def grouped_metrics(predictions, observations, metrics, groups, summary="mean", point_weights=None,
                    params=None) -> GroupedResult:
    """Score every group of points separately with each metric, then summarise the scores across the groups.

    For example, with one row per curve of 99 quantile levels, ``groups="rows"`` and ``metrics=["RMSE"]``
    give the RMSE of every curve (the Wasserstein-2 distance between two 1-D distributions when the values are
    quantile levels), and ``summary=("quantile", 0.9)`` its 0.9 quantile across the curves.

    Every argument is checked before any metric is computed.

    Args:
        predictions, observations: the inputs of ``ErrorMetrics``: lists, arrays, pandas or xarray objects
            with the same shape and, for labelled inputs, equal labels.
        metrics: a list of abbreviations, as for ``get_metrics``, including components such as ``"KGE[2]"``.
        groups: ``"rows"`` (2-D input: every row is one group), or one label per value, with the shape of
            the observations or 1-D. Labels must not be NaN, NaT or None and must be of one comparable type.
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
            metric, or ``groups="rows"`` with input that is not 2-D.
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

    sorted_already = True
    if isinstance(groups, str):
        if groups != "rows":
            raise ValueError(f"groups must be 'rows' or one label per observation, got {groups!r}.")
        if len(shape) != 2:
            raise ValueError(f"groups='rows' needs 2-D predictions and observations, got shape {tuple(shape)}.")
        n_groups_all, width = shape
        uniq = np.arange(n_groups_all)
        order = None
        starts = np.arange(n_groups_all) * width
        ends = starts + width
    else:
        if groups is None or (isinstance(groups, (int, np.integer)) and not isinstance(groups, (bool, np.bool_))):
            raise ValueError("groups must be 'rows' or one label per observation.")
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
    keep_sorted = keep if order is None else keep[order]
    kept_count = np.add.reduceat(keep_sorted.astype(np.int64), starts)
    present = np.flatnonzero(kept_count > 0)
    n_empty = int(starts.size - present.size)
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
        group_weights = np.add.reduceat(raw_w / raw_w.max(), starts)[present] / kept_count[present]
        group_weights = group_weights / group_weights.max()
    else:
        group_weights = np.ones(present.size)
    n_groups = int(present.size)
    if n_empty:
        warnings.warn(f"{n_empty} of {starts.size} groups have no pair with finite values"
                      f"{' and a weight above 0' if point_weights is not None else ''} and are left out.",
                      MetricWarning, stacklevel=2)

    rows: Dict[str, list] = {name: [] for name in infos}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if names:
            for g in present:
                a, b = int(starts[g]), int(ends[g])
                group_params = params
                if per_point:
                    group_params = {base: dict(entry) for base, entry in params.items()}
                    for base, key, arr in per_point:
                        group_params.setdefault(base, {})[key] = arr[a:b]
                sub = ErrorMetrics(pred[a:b], obs[a:b], None if raw_w is None else raw_w[a:b])
                result = sub.get_metrics(names, params=group_params)
                for name in rows:
                    rows[name].append(result[name])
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
        warnings.warn(f"{text} This happened in {count} of {n_groups} {noun}.", MetricWarning, stacklevel=2)
    for (category, _), message in others.items():
        warnings.warn(message, category, stacklevel=2)

    per_group = {name: _stack(name, values) for name, values in rows.items()}
    for arr in per_group.values():
        arr.flags.writeable = False
    group_labels = uniq[present]
    group_weights.flags.writeable = False
    return _make_result(plan, per_group, group_weights, group_labels, infos)

#!/usr/bin/env python3

import copy
import difflib
import inspect
import math
import warnings
import numpy as np
from functools import cached_property
from types import MappingProxyType
from typing import Any, Dict, List, Tuple, Union, Optional

# The helpers, registry and facts moved to _helpers.py and _registry.py; the names stay importable here.
from ._helpers import (  # noqa: F401
    MetricWarning, _accurate_sum, _ArgumentError, _EPS, _HAS_BOTTLENECK, _LARGE_VALUE, _NanReductions, _REMOVED_METRICS,
    _RATIO_TOO_LARGE, _SKILL_TOO_NEGATIVE, _SPATIAL_TOO_EXTREME, _Undefined, _ad_ksamp, _because_of, _bin_edges, _bottleneck,
    _ecdf, _exact_mean_difference, _fmt, _make_nan_reducer, _mean, _name_list, _points, _reject_complex, _safe_divide, _std, _steps,
    _is_tiny_scale, _own_exponent, _signed_sum_is_zero, _sum_is_zero, _sum_overflows, bn, split_component,
)
from ._registry import (  # noqa: F401
    _RETRY_CHECK_STEP, MetricInfo, MetricRegistry, NO_IDEAL, _FunctionInfo, _MetricFacts, _NO_FACTS, _NoIdeal,
    _apply_edge_case_rule, _best_output, _best_value_for, _component_requests, _few_points_note, _no_weighted_form_text,
    _is_finite, _is_undefined_value, _matches_best, _negative_value_note, _negative_values_note, _requested_components,
    _skipped_zero_note, _spec, _state, _validate_facts, _without_infinities,
)
from ._report import MetricResult
from ._taxonomy_vocab import TAXONOMY_AXES
from ._metrics.errors import _ErrorMetrics
from ._metrics.bias import _BiasMetrics
from ._metrics.relative import _RelativeMetrics
from ._metrics.correlation import _CorrelationMetrics
from ._metrics.efficiency import _EfficiencyMetrics
from ._metrics.distribution import _DistributionMetrics
from ._metrics.diagnostics import _DiagnosticMetrics
from ._metrics.decompositions import _DecompositionMetrics
from ._metrics.spatial import _SpatialMetrics
from ._metrics.events import _EventMetrics
from ._checks import is_real_number as _is_real_number, to_float as _to_float  # noqa: F401 (kept importable here)
from ._pairs import (  # noqa: F401 (_cut_by_mask kept importable here)
    as_float as _as_float, as_point_weights as _as_point_weights, check_labels_aligned as _check_labels_aligned,
    cut_by_mask as _cut_by_mask, finite_mask as _finite_mask, normalised_weights as _normalised_weights,
    unmask as _unmask, weight_keep_mask as _weight_keep_mask, label_view as _label_view,
)
from ._taxonomy import TAXONOMY as _TAXONOMY  # noqa: F401 (kept importable here)
from ._resample import _FEW_BLOCKS, _MIN_RESAMPLE_N, _check_blocks_type, _group_codes, _make_sampler, _resampling_rng
from ._intervals import MEAN_JACKKNIFE_BASES, UNDEFINED_SHARE_WARNING, Interval, interval_table, mean_jackknife

_TAXONOMY_AXES = TAXONOMY_AXES

CORE_SET = ("MB", "MAE", "MRAE", "KGE[2]", "SBF", "KendallTau", "KSI", "BM")
"""Default starting set of eight metrics, one per question, in this order.

* bias: ``MB``
* error size: ``MAE``
* relative error size: ``MRAE``
* spread: ``KGE[2]``, the ratio of the standard deviations (predictions over observations)
* gain: ``SBF``, the slope of the fit of the predictions on the observations
* pattern: ``KendallTau``
* distribution: ``KSI``
* overall: ``BM``

The picks come from ``docs/metric-robustness.md``. The set prefers metrics that
return one number. Spread is the one exception, because no single-number spread
metric passed the test. ``KGE[2]`` answers only the spread question. The test
winner ``SMAdecomposition[0]`` equals the standard-deviation ratio times the sign
of the correlation, and the sign belongs to the pattern question. A name with
brackets is a component of a tuple metric, counting from 0. ``get_metrics``
accepts it, and so does ``rank``.

Use as ``ErrorMetrics(pred, obs).get_metrics(list(CORE_SET))`` or
``rank(candidates, obs, metrics=list(CORE_SET))``.
"""



class _Unset:
    """Default of the arguments that only work with ci. It lets get_metrics see that a caller passed a value."""

    def __repr__(self) -> str:
        return "<default>"


_UNSET = _Unset()


def _requires_time_order(base) -> bool:
    """True for a metric whose value depends on the order of the pairs (taxonomy flag requires_time_order)."""
    try:
        return bool(MetricRegistry.taxonomy(base)["properties"]["requires_time_order"])
    except (KeyError, ValueError):
        return False


def _names_text(names) -> str:
    """Names as a readable list: 'A', 'A and B', 'A, B and C'."""
    names = [str(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _refuse_without_ci(ci, n_boot, blocks, seed, method) -> None:
    """Raise ValueError when n_boot, blocks, seed or method was passed (is not ``_UNSET``) while ci is None."""
    if ci is not None:
        return
    given = [name for name, value in (("n_boot", n_boot), ("blocks", blocks), ("seed", seed),
                                      ("method", method)) if value is not _UNSET]
    if given:
        verb = "needs" if len(given) == 1 else "need"
        raise ValueError(f"{_names_text(given)} {verb} ci, for example ci=0.95.")


def _check_interval_scalars(ci, n_boot, seed, method):
    """(level, number of resamples) after checking ci, n_boot, seed and method. Raises ValueError."""
    level = _to_float(ci) if _is_real_number(ci) else None
    if level is None or not 0 < level < 1:
        raise ValueError("ci must be None or a level between 0 and 1, for example 0.95.")
    count = _to_float(n_boot) if _is_real_number(n_boot) else None
    if count is None or not np.isfinite(count) or count < 1 or int(count) != count:
        raise ValueError("n_boot must be an integer of 1 or more.")
    if not (seed is None or isinstance(seed, np.random.Generator)
            or (isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_)) and seed >= 0)):
        raise ValueError("seed must be None, an integer of 0 or more, or a numpy Generator.")
    if method not in ("percentile", "bca"):
        raise ValueError("method must be 'percentile' or 'bca'.")
    return level, int(count)


def _is_float(value) -> bool:
    return isinstance(value, (float, np.floating)) and not isinstance(value, (bool, np.bool_))


def _interval_targets(names, parsed, computed):
    """(key, base, component index or None, point value) for every value that gets an interval.

    A scalar gets its own key. A tuple gets one key per component, ``NAME[i]``. Counts and other
    non-float values get none, so the result holds no interval for them.
    """
    targets, seen = [], set()
    for name in names:
        base, index = parsed[name]
        value = computed[base]
        if index is not None:
            pairs = [(name, index, value[index])]
        elif isinstance(value, (tuple, list)):
            pairs = [(f"{name}[{i}]", i, v) for i, v in enumerate(value)]
        else:
            pairs = [(name, None, value)]
        for key, i, v in pairs:
            if key in seen or not _is_float(v):
                continue
            seen.add(key)
            targets.append((key, base, i, float(v)))
    return targets


def _parse_metric_names(metric_names, weighted):
    """(names as a list, {name: (base, component index or None)}, distinct bases) for the names of ``get_metrics``.

    Raises ValueError for a single string, a non-string name, a removed or unknown metric, and, when
    ``weighted`` is True (unequal point weights), a metric that has no weighted form.
    """
    if isinstance(metric_names, str):
        raise ValueError("metric_names must be a list of abbreviations, not a single string")
    metric_names = list(metric_names)
    registry = MetricRegistry.get_all_metrics()
    parsed = {}
    for name in metric_names:
        if not isinstance(name, str):
            raise ValueError(f"Metric names must be strings, got {type(name).__name__}.")
        base, index = (name, None) if name in registry else split_component(name)
        if base in _REMOVED_METRICS:
            raise ValueError(_REMOVED_METRICS[base])
        if base not in registry:
            close = difflib.get_close_matches(str(base), list(registry), n=3)
            hint = f" Close matches: {', '.join(close)}." if close else ""
            raise ValueError(f"Unknown metric {name!r}.{hint}")
        if weighted and not _spec(base).weighted:
            raise _ArgumentError(_no_weighted_form_text(base))
        parsed[name] = (base, index)
    bases = list(dict.fromkeys(base for base, _ in parsed.values()))
    return metric_names, parsed, bases


def _check_metric_params(params, bases):
    """``params`` of ``get_metrics`` as a dict, after checking its keys and keyword names against ``bases``."""
    registry = MetricRegistry.get_all_metrics()
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        raise ValueError("params must be None or a dict of {abbreviation: dict}")
    for key, kwargs in params.items():
        if key not in bases:
            raise ValueError(f"params has a key {key!r} that is not in metric_names. Key params by the "
                             f"base abbreviation, for example 'KGE' for 'KGE[2]'.")
        if not isinstance(kwargs, dict):
            raise ValueError(f"params[{key!r}] must be a dict of keyword arguments")
        accepted = [
            p.name for p in list(inspect.signature(registry[key].function).parameters.values())[1:]
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ]
        for keyword in kwargs:
            if keyword not in accepted:
                raise ValueError(
                    f"{key} does not accept {keyword!r}. "
                    f"Accepted: {', '.join(accepted) if accepted else 'none'}."
                )
    return params


class ErrorMetrics(
        _ErrorMetrics,
        _BiasMetrics,
        _RelativeMetrics,
        _CorrelationMetrics,
        _EfficiencyMetrics,
        _DistributionMetrics,
        _DiagnosticMetrics,
        _DecompositionMetrics,
        _SpatialMetrics,
        _EventMetrics,
):
    """Class for calculating various error metrics between predictions and observations.

    Every metric that has a best value returns that value when the predictions equal the observations. A MetricWarning says so when the formula alone would give something else, including NaN. IQR, STD, MEAN, MEDIAN and Gini have no best value, and this rule does not apply to them.

    The data are read-only after the object is built, so every metric uses the same data. Build a new object for other data.
    """

    _READ_ONLY = frozenset({"predictions", "observations", "diff", "sum_", "N", "pred_mean", "obs_mean"})
    
    def __init__(self, predictions: Union[np.ndarray, List[float]], 
                 observations: Union[np.ndarray, List[float]],
                 point_weights: Optional[Union[np.ndarray, List[float]]] = None):
        """
        Initialize ErrorMetrics with predictions and observations.
        
        Args:
            predictions: Array-like of predicted values
            observations: Array-like of observed values
            point_weights: None (default) or one non-negative weight per prediction and
                observation pair, for example the area of a grid cell. Weighted metrics then
                average with these weights. See below.

        Both inputs must have the same shape; a shape of ``(n,)`` against ``(n, 1)`` raises. Two
        pandas objects must have equal indexes (same labels in the same order), and two xarray
        DataArrays equal dims and coordinates, or ``ValueError`` asks you to align them first.
        When only one input has labels, the values pair by position.

        ``point_weights`` has the shape of the observations, or is 1-D with one value per
        observation. It is checked against the observations like a candidate in ``rank`` is: two
        pandas objects need equal indexes, two xarray DataArrays equal dims and coordinates. A
        masked entry counts as NaN. Weights must be finite and 0 or more at every pair that has a
        finite prediction and observation, and not all 0 there. At a pair that is dropped because its
        prediction or observation is not finite, the weight is ignored, whatever its value (NaN,
        infinite or negative included). A single number raises, because a constant weight is the
        same as None. A pair with weight 0, or with a weight so small next to the others that it
        rounds to 0 once the weights are scaled, is removed like a pair with a NaN, so N counts the
        pairs with a positive weight. Only the ratios of the weights matter. Equal weights give the
        same values as ``point_weights=None``. A metric without a weighted form raises ``ValueError`` when
        the weights of the pairs that remain are not all equal; ``all_metrics`` skips such metrics and
        says so in one warning. See docs/weights.md.
        """
        raw_predictions, raw_observations = predictions, observations
        predictions = self._as_float_array(predictions)
        observations = self._as_float_array(observations)
        if predictions.shape != observations.shape:
            raise ValueError(
                "predictions and observations must have the same shape; got "
                f"{predictions.shape} and {observations.shape}."
            )
        _check_labels_aligned(raw_observations, raw_predictions, "the predictions")
        # The labels of the observations (not the data), kept only to check the labels of ``blocks`` in get_metrics;
        # None for plain arrays and lists, which have no labels to check.
        self._labelled_observations = _label_view(raw_observations)
        weights = None
        if point_weights is not None:
            weights = _as_point_weights(point_weights, raw_observations, observations.shape)
        self._input_shape = predictions.shape
        self.predictions = predictions.ravel()
        self.observations = observations.ravel()
        self._preprocess_data(weights)
        
        self.N = len(self.predictions)
        if self.N == 0:
            raise ValueError("No valid data points after preprocessing")
            
        # Overflow here is reported by the metrics that use these values (see _diff_overflows, _sum_overflows).
        with np.errstate(over="ignore"):
            self.diff = self.predictions - self.observations
            self.sum_ = self.predictions + self.observations
            self._set_means()
        self._lock()

    def _lock(self) -> None:
        """Make the data read-only: the differences, the means and the cached values are computed from them once."""
        for values in (self.predictions, self.observations, self.diff, self.sum_, self._keep_mask, self._w):
            if values is not None:
                values.setflags(write=False)
        self._locked = True

    def __setattr__(self, name, value):
        if name in self._READ_ONLY and self.__dict__.get("_locked"):
            raise AttributeError(f"{name} is read-only, because the metrics also use values computed from the first data. "
                                 f"For other data, build a new ErrorMetrics(predictions, observations).")
        super().__setattr__(name, value)

    def __setstate__(self, state) -> None:
        """Lock a copy or an unpickled object too: NumPy makes copied arrays writable again."""
        self.__dict__.update(state)
        self._lock()

    def _data_mean(self, values: np.ndarray) -> float:
        """Mean of one series over the kept pairs: the plain mean, or the weighted mean with point_weights.

        Like ``_mean``, a constant series gives its common value exactly.
        """
        if self._w is None:
            return _mean(values)
        return values[0] if values.min() == values.max() else float(np.sum(self._w * values))

    def _nan_mean(self, values: np.ndarray) -> float:
        """Mean of the values that are not NaN: ``bn.nanmean``, or with point_weights the weighted mean.

        A NaN value is skipped. With weights, the weights of the values that remain are divided by their
        sum, so a skipped pair neither counts nor lowers the mean. A common value gives exactly that
        value. No value left gives NaN.
        """
        if self._w is None:
            return bn.nanmean(values)
        keep = ~np.isnan(values)
        used = values[keep]
        if used.size == 0:
            return np.nan
        if used.min() == used.max():
            return used[0]
        if keep.all():
            return float(np.sum(self._w * used))
        w = self._w[keep]
        w = w / w.max()
        return float(np.sum(w * used) / np.sum(w))

    def _nan_sum(self, values: np.ndarray) -> float:
        """``bn.nansum``, or with point_weights the weighted sum sum(w * x) with NaN counted as 0.

        The weights sum to 1 over the kept pairs, so this is the weighted mean, not a total. Use it where
        a sum is divided by another sum.
        """
        if self._w is None:
            return bn.nansum(values)
        return float(np.sum(self._w * np.where(np.isnan(values), 0.0, values)))

    def _set_means(self) -> None:
        """Set pred_mean and obs_mean from the current predictions and observations."""
        self.pred_mean = self._data_mean(self.predictions)
        self.obs_mean = self._data_mean(self.observations)

    @staticmethod
    def _as_float_array(values) -> np.ndarray:
        if values is None:
            raise ValueError("inputs contain no numeric values")
        array = _as_float(values)
        if array.size and np.isnan(array).all() and not isinstance(values, np.ma.MaskedArray):
            raw = np.asarray(values, dtype=object).ravel()
            if all(item is None for item in raw):
                raise ValueError("inputs contain no numeric values")
        return array

    @cached_property
    def _is_perfect(self) -> bool:
        """True when predictions exactly equal observations after preprocessing."""
        return bool(np.array_equal(self.predictions, self.observations))

    @cached_property
    def _common_scale(self) -> float:
        """Largest absolute value over predictions and observations."""
        return float(np.max(np.abs(np.concatenate((self.predictions, self.observations)))))

    @cached_property
    def _diff_overflows(self) -> bool:
        """True when pred - obs is infinite for some pair (the inputs are finite, so this is overflow)."""
        return not bool(np.all(np.isfinite(self.diff)))

    @cached_property
    def _sum_overflows(self) -> bool:
        """True when pred + obs is infinite for some pair (the inputs are finite, so this is overflow)."""
        return not bool(np.all(np.isfinite(self.sum_)))

    @cached_property
    def _obs_var(self) -> float:
        if self._w is None:
            value = bn.nanmean((self.observations - self.obs_mean) ** 2)
        else:  # population form: sum(w (x - mean)^2), exactly 0 for constant data
            value = float(np.sum(self._w * (self.observations - self.obs_mean) ** 2))
        if not np.isfinite(value):
            raise _Undefined("a sum of squares overflows")
        return value

    @cached_property
    def _pred_var(self) -> float:
        if self._w is None:
            value = bn.nanmean((self.predictions - self.pred_mean) ** 2)
        else:
            value = float(np.sum(self._w * (self.predictions - self.pred_mean) ** 2))
        if not np.isfinite(value):
            raise _Undefined("a sum of squares overflows")
        return value

    @cached_property
    def _obs_constant(self) -> bool:
        """True when every kept observation is exactly equal (compared with ==, not by a rounded deviation)."""
        return bool(np.all(self.observations == self.observations[0]))

    @cached_property
    def _pred_constant(self) -> bool:
        """True when every kept prediction is exactly equal (compared with ==, not by a rounded deviation)."""
        return bool(np.all(self.predictions == self.predictions[0]))

    @cached_property
    def _obs_exponent(self) -> int:
        """``_own_exponent`` of the observations: 0 unless they are tiny (largest |value| below 2 ** -200), also next to ordinary predictions."""
        return _own_exponent(self.observations)

    @cached_property
    def _pred_exponent(self) -> int:
        """``_own_exponent`` of the predictions."""
        return _own_exponent(self.predictions)

    @cached_property
    def _own_scaled(self) -> "ErrorMetrics":
        """A copy whose predictions and observations are each multiplied by their own power of two (``_pred_exponent``, ``_obs_exponent``).

        Only the correlation and the standard deviations of one series may be read from it: the squares of a series
        that is tiny next to the other one underflow, and these values do not change under such a scaling.
        """
        return self._rescaled(-self._pred_exponent, -self._obs_exponent)

    @cached_property
    def _obs_std(self) -> float:
        if self._obs_exponent:  # std(x * 2^k) * 2^-k; the variance of tiny data may be below the float range while the std is not
            return float(np.ldexp(self._own_scaled._obs_std, -self._obs_exponent))
        return np.sqrt(self._obs_var)

    @cached_property
    def _pred_std(self) -> float:
        if self._pred_exponent:
            return float(np.ldexp(self._own_scaled._pred_std, -self._pred_exponent))
        return np.sqrt(self._pred_var)

    @cached_property
    def _obs_mean_is_zero(self) -> bool:
        return _sum_is_zero(self.observations, self._w)

    @cached_property
    def _pred_mean_is_zero(self) -> bool:
        return _sum_is_zero(self.predictions, self._w)

    def _over_obs_mean(self, numerator: float) -> float:
        """Divide by the observation mean; NaN when the mean is zero up to rounding."""
        if self._obs_mean_is_zero:
            return np.nan
        return numerator / self.obs_mean

    @cached_property
    def _residual_mean(self) -> float:
        return self._data_mean(self.diff)

    @cached_property
    def _residual_std(self) -> float:
        """Two-pass standard deviation of the residual."""
        if self._w is None:
            value = _std(self.diff, self._residual_mean)
        else:
            value = np.sqrt(np.sum(self._w * (self.diff - self._residual_mean) ** 2))
        if not np.isfinite(value):
            raise _Undefined("a sum of squares overflows")
        return value

    def _aggregates_overflow(self) -> bool:
        """True when a sum of the absolute values, or a product of two such sums, is at or near the float range.

        Checked for the predictions, the observations and their differences. A sum of squares or of
        products of any two of them is at most the square of such a sum, so a sum of absolute values
        of 2 ** 511 or more covers a sum of squares, a sum of products and a product of two sums.
        The limit is half the exponent of the largest float, so the answer does not depend on the order
        in which a backend adds the terms.

        With point weights the test is unchanged. A weighted sum of squares or products cannot exceed the
        largest single square or product, which overflows only when a value is above about 2 ** 511, and
        then the sum of the absolute values is above the limit too. So the test still covers every
        overflow, and when it fires without one the retry gives the same values.
        """
        limit = 2.0 ** 511
        with np.errstate(all="ignore"):
            return not all(np.sum(np.abs(values)) < limit for values in (self.predictions, self.observations, self.diff))

    def _rescaling_shift(self) -> Optional[int]:
        """Exponent e for the retry of a metric that overflows, or None when no retry applies.

        The retry divides the predictions and observations by 2 ** e, a power of two, which is exact.
        e is the smallest shift that brings the largest absolute value below 2 ** (500 - ceil(log2 N)),
        so that a sum of N squares fits. It is not the full exponent of the largest value. There is no retry (None) when no shift is needed, when no sum
        overflows, when a pair's difference or sum overflows (that pair stays NaN), or when a value that
        is not 0 would fall below the smallest normal float (2 ** -1022) after a shift of
        e + _RETRY_CHECK_STEP, because the division would then lose digits, or when the spread (largest
        minus smallest value) of the predictions, the observations or their differences is not 0 and falls
        below 2 ** -535 after that shift, because its square would be 0. The larger shift is the one of
        the check run (see ``_apply_edge_case_rule``).
        """
        if self._diff_overflows or self._sum_overflows:
            return None
        largest = self._common_scale
        if not 0 < largest < np.inf:
            return None
        shift = int(np.frexp(largest)[1]) - (500 - (self.N - 1).bit_length())
        if shift <= 0 or not self._aggregates_overflow():
            return None
        smallest_shift = shift + _RETRY_CHECK_STEP
        for values in (self.predictions, self.observations):
            nonzero = values[values != 0]
            if nonzero.size and int(np.frexp(nonzero)[1].min()) - smallest_shift < -1021:
                return None
        # The square of a series' spread must not be 0 after the larger shift. A series that varies by less
        # than 2 ** -535 there would have a sum of squares of 0 in both runs, and the check would not see it.
        with np.errstate(over="ignore"):
            for values in (self.predictions, self.observations, self.diff):
                spread = float(np.max(values) - np.min(values))
                if 0 < spread < np.inf and int(np.frexp(spread)[1]) - smallest_shift < -535:
                    return None
        return shift

    def _tiny_shift(self) -> Optional[int]:
        """Exponent e for the retry of a metric on tiny data, or None when the data are not tiny.

        Tiny means ``_is_tiny_scale`` of the largest absolute value. The retry multiplies the predictions and
        observations by 2 ** -e, which is exact for normal and subnormal values and does not overflow. e is
        even and brings the largest value into [0.5, 2), so no square or product falls into the subnormal range.
        The retry is ``self._rescaled(e)``.
        """
        largest = self._common_scale
        if not _is_tiny_scale(largest):
            return None
        exponent = int(np.frexp(largest)[1])
        return exponent if exponent % 2 == 0 else exponent - 1

    def _rescaled(self, shift: int, obs_shift: Optional[int] = None) -> "ErrorMetrics":
        """A copy of this object with the predictions divided by 2 ** shift and the observations by 2 ** obs_shift (default: shift).

        The copy keeps the class, the input shape, the kept-pair mask, the count of dropped pairs, the gap flag
        and the normalised point weights (weights are not data, so they are not scaled). The
        derived values (diff, sum_, the means and every cached property) are computed again from
        the divided data.
        """
        twin = copy.copy(self)
        twin._locked = False  # the data of the copy are replaced below
        cached = {name for cls in type(self).__mro__ for name, attr in vars(cls).items()
                  if isinstance(attr, cached_property)}
        for name in cached:
            twin.__dict__.pop(name, None)
        twin.predictions = np.ldexp(self.predictions, -shift)
        twin.observations = np.ldexp(self.observations, -shift if obs_shift is None else -obs_shift)
        with np.errstate(over="ignore"):
            twin.diff = twin.predictions - twin.observations
            twin.sum_ = twin.predictions + twin.observations
            twin._set_means()
        twin._lock()
        return twin

    def _undefined_causes(self) -> List[str]:
        """Cheaply detect why a metric may be undefined for these inputs."""
        p, o = self.predictions, self.observations
        causes = []
        all_zero = not np.any(o)
        if self.N < 2:
            return ["there are fewer than 2 points"]
        else:
            if o.min() == o.max() and not all_zero:
                causes.append("all observations are equal")
            if p.min() == p.max():
                causes.append("all predictions are equal")
        if all_zero:
            causes.append("all observations are 0")
        elif _signed_sum_is_zero(o, self._w):
            causes.append("the observation mean is 0")
        elif np.any(o == 0):
            causes.append("some observations are 0")
        if _sum_overflows(p, self._w) or _sum_overflows(o, self._w):
            causes.append("a sum of the values overflows")
        if np.any(p < 0) or np.any(o < 0):
            causes.append("some values are negative")
        if max(np.max(np.abs(p)), np.max(np.abs(o))) > _LARGE_VALUE:
            causes.append("some values are above 1e150")
        return causes

    def _undefined_causes_text(self) -> str:
        causes = self._undefined_causes() or ["the formula divides by 0 or overflows"]
        label = "Possible cause" if len(causes) == 1 else "Possible causes"
        return f"{label}: {', '.join(causes)}."

    def _gap_sentence(self) -> str:
        return " Inner gaps make the time steps uneven." if self._inner_gap else ""

    def _skipped_text(self) -> str:
        """The removed pairs as text for the time-order warnings, for example "2 points with NaN or infinite values"."""
        total = self._n_dropped + self._n_zero_weight
        if not self._n_zero_weight:
            reason = "NaN or infinite values"
        elif not self._n_dropped:
            reason = "zero weight"
        else:
            reason = "NaN, infinite or zero-weight values"
        return f"{_points(total)} with {reason}"

    def _preprocess_data(self, weights=None):
        """Remove NaNs and infinities, and with point weights the pairs of weight 0, from predictions and observations.

        _n_dropped counts only the non-finite pairs. _n_zero_weight counts the finite pairs removed for a
        weight of 0. _inner_gap is True when any pair between the first and last kept pair was removed,
        for either reason. _w holds the weights of the kept pairs, divided by their
        maximum and then by their sum, or None without weights and when the kept weights are all
        equal (the unweighted case).
        """
        finite = _finite_mask(self.predictions, self.observations)
        self._n_dropped = int((~finite).sum())
        mask = finite
        self._w = None
        self._n_zero_weight = 0
        if weights is not None:
            mask = _weight_keep_mask(weights, finite)
            self._n_zero_weight = int(finite.sum() - mask.sum())
            self._w = _normalised_weights(weights[mask])
        kept = np.flatnonzero(mask)  # a zero-weight pair is a dropped pair, so it can open a gap like a NaN
        self._inner_gap = bool(kept.size and (~mask[kept[0]:kept[-1] + 1]).any())
        self._keep_mask = mask
        self.predictions = self.predictions[mask]
        self.observations = self.observations[mask]

    @cached_property
    def _pearson_r(self) -> float:
        if self.N < 2:
            return np.nan
        # The sums of squares of the deviations must be finite, or np.corrcoef overflows silently.
        self._obs_var
        self._pred_var
        # A series whose values are exactly equal has no correlation, so r is NaN. The test compares the values,
        # because the mean of equal values can round away from them (the mean of [.1, .1, .1] is 0.10000000000000002),
        # which leaves deviations of about 1e-17 and a meaningless r.
        if self._pred_constant or self._obs_constant:
            return np.nan
        if self._pred_exponent or self._obs_exponent:
            # r does not change when one series is multiplied by a positive number: each series is brought to size 1.
            return self._own_scaled._pearson_r
        if self._w is not None:
            # Weighted covariance divided by each weighted standard deviation in turn, as np.corrcoef does.
            # Data of a series below 2^-200 never reach this code: _pearson_r above computes r on each series
            # multiplied by its own power of two, so the products inside the covariance keep their digits.
            # A weighted standard deviation of 0 also gives NaN.
            if not (self._pred_std > 0 and self._obs_std > 0):
                return np.nan
            covariance = np.sum(self._w * (self.predictions - self.pred_mean) * (self.observations - self.obs_mean))
            return float(np.clip(covariance / self._pred_std / self._obs_std, -1.0, 1.0))
        return np.corrcoef(self.predictions, self.observations)[0, 1]

    @cached_property
    def _linreg(self) -> Tuple[float, float]:
        if self._pred_exponent or self._obs_exponent:
            # The slope of x * 2^kp and y * 2^ko is the slope of x and y times 2^(ko - kp); R2 does not change.
            slope, r2 = self._own_scaled._linreg
            return float(np.ldexp(slope, self._pred_exponent - self._obs_exponent)), r2
        x = self.predictions
        y = self.observations
        x_mean = self.pred_mean
        y_mean = self.obs_mean
        denominator = self._nan_sum((x - x_mean) ** 2)
        if denominator == 0 or not np.isfinite(denominator):
            return np.nan, np.nan
        numerator = self._nan_sum((x - x_mean) * (y - y_mean))
        b1 = _safe_divide(numerator, denominator)
        b0 = y_mean - b1 * x_mean
        ss_total = self._nan_sum((y - y_mean) ** 2)
        if ss_total == 0 or not np.isfinite(ss_total):
            return b1, np.nan
        ss_residual = self._nan_sum((y - (b0 + b1 * x)) ** 2)
        r2 = 1 - _safe_divide(ss_residual, ss_total)
        return b1, r2

    # ---- Shared private engines (not registered). Each registered metric keeps its
    # own name, docstring and source and calls one of these. ----

    def _skill_vs_mean_baseline(self) -> float:
        """1 - SSE / SST with the observation mean as baseline; shared by NSE, EC and SS."""
        scale = self._common_scale
        if scale == 0:
            return np.nan
        pred = self.predictions / scale
        obs = self.observations / scale
        ss_res = self._nan_sum((pred - obs) ** 2)
        ss_tot = self._nan_sum((obs - self._data_mean(obs)) ** 2)
        raw_obs = self.observations
        if np.all(raw_obs == raw_obs[0]):
            return 1 - _safe_divide(ss_res, ss_tot)
        with np.errstate(over="ignore", divide="ignore"):
            ratio = ss_res / ss_tot if ss_tot > 0 else np.inf
        if not np.isfinite(ratio):
            # Observations vary, but far less than the errors: the score is below -1e308.
            raise _Undefined(_SKILL_TOO_NEGATIVE)
        return 1 - ratio

    def _mean_absolute_error_value(self) -> float:
        """mean(|pred - obs|); shared by MAE, MAGE and CRPS."""
        return self._nan_mean(np.abs(self.diff))

    def _mean_fractional_absolute_error(self, negative_values: str, zero_denominator: str) -> float:
        """2 * mean(|pred - obs| / (pred + obs)); shared by MFE and FAE.

        negative_values: "reject" raises _Undefined when any value is negative
        (MFE); "allow" computes the formula as it stands (FAE).
        zero_denominator: "as_zero" counts a pair with pred + obs = 0 as 0 (MFE);
        "skip" leaves the formula alone, so 0/0 is dropped and x/0 is infinite (FAE).
        """
        if negative_values == "reject" and (
                np.any(self.predictions < 0) or np.any(self.observations < 0)):
            raise _Undefined("some values are negative")
        if self._diff_overflows:
            raise _Undefined("a difference overflows")
        if self._sum_overflows:
            raise _Undefined("a sum overflows")
        if zero_denominator == "as_zero":
            denominator = self.sum_
            # Divide before doubling: 2 * |diff| overflows near 1e308, and |diff| / sum is at most 1 here.
            ratio = 2.0 * np.divide(np.abs(self.diff), denominator,
                                    out=np.zeros_like(self.diff), where=denominator != 0)
            return float(self._nan_mean(ratio))
        return 2 * self._nan_mean(np.abs(self.diff) / self.sum_)

    def _mean_percentage_error(self, scale: float) -> float:
        """scale * mean((pred - obs) / obs), skipping obs = 0; shared by MPE (100) and MNB (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * self._nan_mean(self.diff / safe_obs)

    def _mean_absolute_percentage_error(self, scale: float) -> float:
        """scale * mean(|pred - obs| / |obs|), skipping obs = 0; shared by MAPE (100), RE (1) and MNAE (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * self._nan_mean(np.abs(self.diff / safe_obs))

    def _log_accuracy_ratios(self, abbr: str) -> np.ndarray:
        """ln(pred / obs) over the pairs where both values are above 0; shared by MSA and SSPB.

        A pair with a value of 0 or less is skipped, and a MetricWarning names how many. No pair left
        raises _Undefined. Each pair uses the form that keeps its digits: log1p((pred - obs) / obs) for
        a ratio from 1/2 to 2, where pred - obs is exact; ln(pred / obs) for other ratios; and
        ln(pred) - ln(obs) where the ratio overflows or falls below the smallest normal float, so every
        kept pair gives a finite value in the right order for the median.
        """
        keep = (self.predictions > 0) & (self.observations > 0)
        if not keep.any():
            raise _Undefined("no point has both values above 0")
        skipped = int(keep.size - np.count_nonzero(keep))
        if skipped:
            warnings.warn(f"{abbr} skipped {_points(skipped)} with a value of 0 or less.", MetricWarning, stacklevel=2)
        pred, obs = self.predictions[keep], self.observations[keep]
        # Every branch is evaluated for every pair; the branches not chosen may overflow or divide by 0.
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            ratio = pred / obs
            near = (ratio >= 0.5) & (ratio <= 2.0)
            normal = np.isfinite(ratio) & (ratio >= np.finfo(np.float64).tiny)
            return np.where(near, np.log1p((pred - obs) / obs),
                            np.where(normal, np.log(np.where(normal, ratio, 1.0)), np.log(pred) - np.log(obs)))

    def _squared_error_ratio(self) -> float:
        """sum((pred - obs)^2) / sum((obs - mean(obs))^2); shared by RelSE and RRSE.

        Both series are divided by the largest absolute value first, as NSE does. The ratio is
        formed directly, not as 1 - NSE, so a small ratio keeps its digits.
        """
        scale = self._common_scale
        raw_obs = self.observations
        if scale == 0 or np.all(raw_obs == raw_obs[0]):
            raise _Undefined("the observations are constant")
        pred = self.predictions / scale
        obs = raw_obs / scale
        ss_res = self._nan_sum((pred - obs) ** 2)
        ss_tot = self._nan_sum((obs - self._data_mean(obs)) ** 2)
        with np.errstate(over="ignore", divide="ignore"):
            ratio = ss_res / ss_tot if ss_tot > 0 else np.inf
        if not np.isfinite(ratio):
            raise _Undefined(_RATIO_TOO_LARGE)
        return float(ratio)

    def _origin_regression_data(self, power_of_two: bool = False):
        """(y, yt, sums): the observations and predictions divided by the largest absolute value, and their sums.

        With power_of_two=True the divisor is instead the power of 2 at or below that value (so the
        largest scaled value is in [1, 2) and no square underflows earlier than with the default scaling), and the division is
        exact (no rounding of the data), and every sum is computed with _accurate_sum instead of accumulating a
        rounding error at each step; Rm uses this.

        sums holds sxy = sum(y yt), syy = sum(y^2), stt = sum(yt^2), the centred sums s_y = sum((y - mean y)^2),
        s_t = sum((yt - mean yt)^2) and cross = sum((y - mean y)(yt - mean yt)), the means mean_y and mean_yt, and
        total, the sum of the weights (the number of pairs without point_weights, 1 with them). Shared by
        _origin_regression_scores and Rm.
        """
        if power_of_two:
            exponent = 1 - int(np.frexp(self._common_scale)[1])  # the largest value lands in [1, 2)
            y, yt = np.ldexp(self.observations, exponent), np.ldexp(self.predictions, exponent)
        else:
            scale = self._common_scale
            y = self.observations / scale
            yt = self.predictions / scale
        if power_of_two:
            def total_of(values):
                return _accurate_sum(values if self._w is None else self._w * values)

            def mean_of(values):
                if values.min() == values.max():
                    return values[0]
                return total_of(values) / (values.size if self._w is None else 1.0)
        else:
            total_of, mean_of = self._nan_sum, self._data_mean
        sxy, syy, stt = total_of(y * yt), total_of(y ** 2), total_of(yt ** 2)
        mean_y, mean_yt = mean_of(y), mean_of(yt)
        s_y = total_of((y - mean_y) ** 2) if not self._obs_constant else 0.0
        s_t = total_of((yt - mean_yt) ** 2) if not self._pred_constant else 0.0
        cross = total_of((y - mean_y) * (yt - mean_yt))
        total = float(self.N) if self._w is None else 1.0
        sums = dict(sxy=sxy, syy=syy, stt=stt, s_y=s_y, s_t=s_t, cross=cross, mean_y=mean_y, mean_yt=mean_yt, total=total)
        return y, yt, sums

    def _origin_regression_scores(self):
        """(R^2, k, k', R0^2, R0'^2) and the causes of NaN; shared by GTcriteria and Rm.

        y is the observation and yt the prediction. k = sum(y yt) / sum(yt^2) and k' = sum(y yt) / sum(y^2)
        are the slopes of y = k yt and yt = k' y through the origin. R0^2 = 1 - sum((y - k yt)^2) / sum((y - mean y)^2)
        and R0'^2 = 1 - sum((yt - k' y)^2) / sum((yt - mean yt)^2). All five are unchanged by
        multiplying both series by one number, so both are divided by the largest absolute value first.
        causes is a list of (text, indices of the components that are NaN because of it), with text a clause that completes "because ...".
        """
        nan = float("nan")
        y, yt, sums = self._origin_regression_data()
        sxy, syy, stt, s_y, s_t, cross = (sums[key] for key in ("sxy", "syy", "stt", "s_y", "s_t", "cross"))
        causes = []
        obs_constant = self._obs_constant
        pred_constant = self._pred_constant
        tiny = "are so small that their squares round to 0"
        if s_y == 0:
            causes.append(("the observations are constant" if obs_constant else f"the observations {tiny}", (0, 3)))
        if s_t == 0:
            causes.append(("the predictions are constant" if pred_constant else f"the predictions {tiny}", (0, 4)))
        if stt == 0:
            every_zero = not np.any(self.predictions)
            causes.append(("every prediction is 0" if every_zero else f"the predictions {tiny}", (1, 3)))
        if syy == 0:
            every_zero = not np.any(self.observations)
            causes.append(("every observation is 0" if every_zero else f"the observations {tiny}", (2, 4)))
        merged = {}
        for text, indices in causes:
            merged[text] = tuple(sorted(set(merged.get(text, ())) | set(indices)))
        causes = list(merged.items())
        with np.errstate(all="ignore"):
            r2 = (cross ** 2 / (s_y * s_t)) if s_y > 0 and s_t > 0 else nan
            k = sxy / stt if stt > 0 else nan
            k_prime = sxy / syy if syy > 0 else nan
            r0 = 1 - self._nan_sum((y - k * yt) ** 2) / s_y if s_y > 0 and stt > 0 else nan
            r0_prime = 1 - self._nan_sum((yt - k_prime * y) ** 2) / s_t if s_t > 0 and syy > 0 else nan
            if pred_constant and r0 == r0:
                r0 = 0.0  # a constant yt makes k yt the mean of y, so the residual sum is s_y
            if obs_constant and r0_prime == r0_prime:
                r0_prime = 0.0
        values = tuple(float(v) if np.isfinite(v) else nan for v in (r2, k, k_prime, r0, r0_prime))
        return values, causes

    @cached_property
    def _obs_at_mean(self) -> np.ndarray:
        """True where an observation equals the observation mean up to rounding (4*sqrt(n)*eps*max|obs|); used by MRAE."""
        tolerance = 4 * np.sqrt(self.N) * _EPS * np.max(np.abs(self.observations))
        return np.abs(self.observations - self.obs_mean) <= tolerance

    def _geometric_mean_absolute_error(self) -> float:
        """exp(mean(log|pred - obs|)), or 0 when any error is exactly 0; shared by GMAE and GRMSE."""
        absolute = np.abs(self.diff)
        if np.any(absolute == 0):
            return 0.0
        return float(np.exp(self._nan_mean(np.log(absolute))))

    def _percentage_errors(self) -> np.ndarray:
        """100 * (obs - pred) / obs with obs = 0 as NaN; shared by MSPE and RMSPE."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        percentage = -100.0 * self.diff / safe_obs
        if np.isnan(percentage).all():
            raise _Undefined("every observation is 0")
        return percentage

    def _exact_sums_near_zero_prediction_sum(self):
        """(prediction sum, observation sum) as exactly rounded sums (math.fsum), or None.

        None unless the sum of the predictions is zero up to rounding: |P| <= (n + 1) eps sum|p|, a bound on the error
        of a left-to-right float sum (any backend), with P the float sum that the ratio uses (weighted: the sums of w * p).
        There the sign of P is a rounding residue that changes with the row order, so the exact sums decide.
        None also when a sum overflows or fsum fails, which keeps the overflow paths as they are.
        """
        if _sum_overflows(self.predictions, self._w):
            return None
        total = self._nan_sum(self.predictions)
        allowance = (len(self.predictions) + 1) * _EPS * self._nan_sum(np.abs(self.predictions))
        if not (np.isfinite(total) and np.isfinite(allowance) and abs(total) <= allowance):
            return None
        sums = []
        for values in (self.predictions, self.observations):
            values = np.asarray(values, dtype=float)
            terms = values if self._w is None else self._w * values
            try:
                sums.append(math.fsum(terms[~np.isnan(values)].tolist()))
            except (OverflowError, ValueError):
                return None
        return (sums[0], sums[1]) if all(np.isfinite(sums)) and sums[1] != 0.0 else None

    def _bias_over_obs_mean(self, scale: float, same_sign_means: bool) -> float:
        """scale * mean(pred - obs) / mean(obs); shared by MBD (100) and CRM (1).

        NaN when the observation mean is 0. same_sign_means=True (CRM) raises
        _Undefined when the prediction and observation means differ in sign and
        forms the ratio from the two sums, as CRM always has; False (MBD)
        applies no sign rule and divides the mean residual by the mean.
        """
        if self._obs_mean_is_zero:
            return np.nan
        if same_sign_means:
            exact = self._exact_sums_near_zero_prediction_sum()
            if exact is not None:
                exact_pred, exact_obs = exact
                if exact_pred == 0.0:
                    return -float(scale)
                if (exact_pred < 0) != (exact_obs < 0):
                    raise _Undefined("the prediction and observation means have different signs")
                return scale * _safe_divide(exact_pred - exact_obs, exact_obs)
            if self.pred_mean * self.obs_mean < 0:
                raise _Undefined("the prediction and observation means have different signs")
            sum_observations = self._nan_sum(self.observations)
            return scale * _safe_divide(
                self._nan_sum(self.predictions) - sum_observations, sum_observations)
        mean_difference = self._nan_mean(self.diff)
        if self._w is None and np.isfinite(mean_difference) and self._needs_exact_sum(mean_difference):
            # The rule of MB: the float mean of pred - obs is poor here, so use the exactly rounded sum.
            exact = _exact_mean_difference(self.predictions, self.observations)
            if exact is not None:
                mean_difference = exact
        return scale * (mean_difference / self.obs_mean)

    def _mean_bias_factor_value(self) -> float:
        """mean(pred) / mean(obs) for positive means (the MBF formula)."""
        zero_or_negative = "the prediction or observation mean is 0 or negative"
        # The signed sum is tested on data scaled by a power of two, so an overflow of the plain sum cannot hide a zero mean.
        if _signed_sum_is_zero(self.predictions, self._w) or _signed_sum_is_zero(self.observations, self._w):
            raise _Undefined(zero_or_negative)
        if any(np.isnan(mean) or mean == np.inf for mean in (self.pred_mean, self.obs_mean)):
            raise _Undefined("a sum of the values overflows")
        if self.pred_mean <= 0 or self.obs_mean <= 0:
            raise _Undefined(zero_or_negative)
        return float(self.pred_mean / self.obs_mean)

    def _concordance(self, kappa: bool) -> float:
        """2 Cov / (Var(obs) + Var(pred) + (mean(pred) - mean(obs))^2); shared by LCCC and lambda.

        kappa=True (lambda, Duveiller et al. 2016) adds kappa = 2|Cov| to the
        denominator when Cov < 0, which makes the value exactly 0. For
        Cov >= 0 both are the same formula, written as 2 Cov / D for LCCC and
        1 - MSE / D for lambda. A zero denominator gives 1.0 with kappa and
        NaN without it.
        """
        covariance = self._nan_mean(
            (self.predictions - self.pred_mean) * (self.observations - self.obs_mean)
        )
        if not np.isfinite(covariance):
            raise _Undefined("a sum of products overflows")
        if kappa and covariance < 0:
            # With kappa = 2|Cov| the denominator equals MSE exactly; return 0.0, not a rounding residue.
            return 0.0
        denominator = self._pred_var + self._obs_var + (self.pred_mean - self.obs_mean) ** 2
        if kappa:
            if denominator == 0:
                return 1.0
            if (self._pred_constant or self._obs_constant) and np.isfinite(denominator):
                return 0.0  # Cov = 0 and MSE = Var + (mean difference)^2 = the denominator exactly
            # 1 - MSE / D is in [0, 1] in exact arithmetic (kappa makes it 0 for Cov < 0); rounding can leave it 2e-16 outside.
            value = 1 - (self._nan_mean(self.diff ** 2) / denominator)
            return float(np.clip(value, 0.0, 1.0)) if np.isfinite(value) else value
        return _safe_divide(2 * covariance, denominator)

    def get_metrics(self, metric_names: List[str], round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None, *, ci: Optional[float] = None,
                    n_boot: Any = _UNSET, blocks: Any = _UNSET, seed: Any = _UNSET,
                    method: Any = _UNSET) -> MetricResult:
        """
        Calculate specified metrics.

        Every argument is validated before any metric is computed. Data
        problems give NaN plus a MetricWarning. Argument errors raise.

        Args:
            metric_names: List of metric abbreviations to calculate. A tuple
                metric can be named with one component in square brackets,
                counting from 0: ``"KGE[2]"`` returns that component as a
                number under the key ``"KGE[2]"``. ``"KGE"`` and ``"KGE[2]"``
                together compute KGE once. A metric that is undefined warns
                about the components that were requested and are NaN, for
                example ``"KGE[3] is NaN"``, and not at all when they are
                finite. A request for ``"KGE"`` by name warns as for the
                whole metric.
            round_factor: None for full precision, or an int >= 0 giving the
                number of decimal places for float results
            params: Optional {abbreviation: {keyword: value}}; each inner dict
                is passed as keyword arguments to that metric. Every key is a
                base abbreviation (``"KGE"``, not ``"KGE[2]"``) and must be the
                base of a name in metric_names.
            ci: None (default) for point values only. A level between 0 and 1, for
                example 0.95, adds a bootstrap interval for every value that is a
                float (see ``MetricResult.intervals``). The values stay the same.
            n_boot: number of bootstrap resamples, an integer of 1 or more. Default 1000.
                Only with ci: passing it without ci raises ValueError.
            blocks: how pairs are resampled, default None, used only with ci. None draws single
                pairs with replacement. An integer L draws moving blocks of L
                contiguous pairs (Kunsch 1989). An array with one label per
                observation draws whole groups, for example one label per year,
                station or profile. A pandas Series of labels must have the index of the
                observations, as ``point_weights`` must; otherwise ValueError.
            seed: None (default), an integer of 0 or more, or a numpy Generator.
                Only with ci: the same seed gives the same intervals. Passing it
                without ci raises ValueError.
            method: "percentile" (default) or "bca" (Efron 1987), only with ci.
                "bca" needs blocks=None. It adds a jackknife, one evaluation per pair, so its cost grows with the
                square of the number of pairs. For MB, MAE, MAGE, CRPS, MSE and RMSE the jackknife cost grows
                with the number of pairs, so a call that asks only for these grows linearly (see docs/intervals.md).
                Passing blocks, seed, n_boot or method without ci raises ValueError.

        Returns:
            A ``MetricResult``, a ``dict`` of metric abbreviations and their values (floats, or
            tuples of floats for tuple metrics). ``print`` shows a table with the columns metric,
            value, perfect and meaning (plus interval when ``ci`` is given), and one row per
            component of a tuple metric. The
            values in the dict are at full precision unless ``round_factor`` is set. The table shows
            ``round_factor`` decimals, or 2 when it is None.

        Raises:
            ValueError: unknown or removed metric name, a component index out of
                range or given to a metric that returns one number, bad
                round_factor, bad params, or a bad ci, n_boot, blocks, seed or method,
                including method="bca" with blocks.
        """
        metric_names, parsed, bases = _parse_metric_names(metric_names, self._w is not None)
        if round_factor is not None and (
                isinstance(round_factor, (bool, np.bool_))
                or not isinstance(round_factor, (int, np.integer))
                or round_factor < 0):
            raise ValueError("round_factor must be None or an integer >= 0")
        params = _check_metric_params(params, bases)
        registry = MetricRegistry.get_all_metrics()

        def _plain(value):
            if isinstance(value, np.floating):
                return float(value)
            if isinstance(value, np.bool_):
                return bool(value)
            if isinstance(value, np.integer):
                return int(value)
            return value

        def _round(value):
            if isinstance(value, tuple):
                return tuple(_round(v) for v in value)
            value = _plain(value)
            if round_factor is not None and isinstance(value, float):
                return round(value, int(round_factor))
            return value

        _refuse_without_ci(ci, n_boot, blocks, seed, method)
        if ci is None:
            interval = None
        else:
            interval = self._check_interval_args(
                ci, 1000 if n_boot is _UNSET else n_boot, None if blocks is _UNSET else blocks,
                None if seed is _UNSET else seed, "percentile" if method is _UNSET else method, bases)
        with _requested_components(_component_requests(parsed.values())):
            computed = {base: registry[base].function(self, **params.get(base, {})) for base in bases}
        results = {}
        for name in metric_names:
            base, index = parsed[name]
            value = computed[base]
            if index is not None:
                if not isinstance(value, (tuple, list)):
                    raise ValueError(f"{base} returns one number, so {name!r} is not a valid component name.")
                if index >= len(value):
                    raise ValueError(f"{name!r}: {base} has components 0 to {len(value) - 1}.")
                value = value[index]
            results[name] = _round(value)
        result = MetricResult(results, None if round_factor is None else int(round_factor))
        if interval is None:
            return result
        targets = _interval_targets(metric_names, parsed, computed)
        return self._attach_intervals(result, targets, params, bases, interval,
                                      None if round_factor is None else int(round_factor))

    def _removed_pairs_text(self) -> str:
        """One or two sentences on the pairs removed before scoring, or "" when none was removed."""
        size = self._keep_mask.size
        parts = []
        if self._n_dropped:
            parts.append(f"{self._n_dropped} of {size} pairs were removed because the observation or the "
                         f"prediction was not finite.")
        zero = self._n_zero_weight
        if zero:
            verb = "was" if zero == 1 else "were"
            if parts:
                parts.append(f"{zero} more {'pair' if zero == 1 else 'pairs'} had zero weight and {verb} removed too.")
            else:
                parts.append(f"{zero} of {size} pairs had zero weight and {verb} removed.")
        return " ".join(parts)

    def _check_interval_args(self, ci, n_boot, blocks, seed, method, bases) -> Dict[str, Any]:
        """Validate the interval arguments before any metric is computed, and return what the bootstrap needs."""
        level, count = _check_interval_scalars(ci, n_boot, seed, method)
        _check_labels_aligned(self._labelled_observations, blocks, "blocks", name="blocks", labels=True)
        kind, spec = _check_blocks_type(blocks, self._keep_mask.size, self._input_shape)
        if method == "bca" and kind != "points":
            raise ValueError("method='bca' needs blocks=None. Its acceleration comes from a jackknife that drops one "
                             "pair at a time, which does not keep the dependence that blocks keep, so it is not "
                             "valid with blocks. Use method='percentile' with blocks.")
        n_kept = self.N
        notes = []
        if n_kept < _MIN_RESAMPLE_N:
            notes.append(f"Resampling needs at least {_MIN_RESAMPLE_N} finite pairs and there are {n_kept}. "
                         f"No interval is given.")
            resampling, labels = "none", None
        else:
            removed = self._removed_pairs_text()
            if removed:
                notes.append(f"{removed} The intervals use the {n_kept} pairs that remain.")
            labels = None
            if kind == "blocks":
                n_blocks = -(-n_kept // spec)
                if n_blocks < 2:
                    raise ValueError(f"blocks={spec} leaves {n_blocks} block for {n_kept} pairs. Use a block "
                                     f"length below {n_kept} so that there are at least 2 blocks.")
                if n_blocks < _FEW_BLOCKS:
                    notes.append(f"Only {n_blocks} blocks of {spec} points: each resample is close to the "
                                 f"original series, so the intervals may be too narrow.")
                if self._n_dropped or self._n_zero_weight:
                    what = "non-finite pairs" if not self._n_zero_weight else (
                        "zero-weight pairs" if not self._n_dropped else "non-finite and zero-weight pairs")
                    notes.append(f"Blocks are contiguous in the pairs that remain after removing {what}, "
                                 f"so a block can span a removed gap.")
                resampling = f"moving blocks of {spec} pairs"
            elif kind == "groups":
                labels = _cut_by_mask(spec, self._keep_mask)
                n_groups = _group_codes(labels)[1]
                if n_groups < 2:
                    raise ValueError("blocks has fewer than 2 distinct labels among the finite pairs, so "
                                     "there is nothing to resample.")
                if n_groups < _FEW_BLOCKS:
                    notes.append(f"Only {n_groups} blocks, one for each label: each resample is close to the "
                                 f"original data, so the intervals may be too narrow.")
                resampling = f"{n_groups} whole groups"
            else:
                resampling = "single pairs"
        return {"level": level, "n_boot": count, "seed": seed, "method": method, "kind": kind,
                "spec": spec, "labels": labels, "n_kept": n_kept, "notes": notes,
                "resampling": resampling if n_kept >= _MIN_RESAMPLE_N else "none",
                "ordered": [b for b in bases if _requires_time_order(b)]}

    def _attach_intervals(self, result, targets, params, bases, options, round_factor):
        """Resample the kept pairs, and attach the intervals and their notes to ``result``."""
        notes = list(options["notes"])
        settings = {"level": options["level"], "method": options["method"], "n_boot": options["n_boot"],
                    "resampling": options["resampling"]}
        if options["n_kept"] < _MIN_RESAMPLE_N:
            intervals = {key: Interval(np.nan, np.nan, 0) for key, *_ in targets}
            settings["reason"] = "The resampling check needs at least 10 finite pairs."
        elif not targets:
            intervals = {}
            settings["resampling"] = "none"
            settings["reason"] = "No value is a float, so none gets an interval."
        else:
            if options["ordered"] and options["kind"] == "points":
                warnings.warn(
                    f"Resampling single pairs breaks the time order that {_names_text(options['ordered'])} "
                    f"{'uses' if len(options['ordered']) == 1 else 'use'}, so "
                    f"their values in the resamples are not comparable with the original. Pass blocks=<length> or "
                    f"group labels to keep neighbouring points together.", MetricWarning, stacklevel=3)
            registry = MetricRegistry.get_all_metrics()
            keep = self._keep_mask
            static = {}
            per_point = []  # (base, key, values cut to the kept pairs)
            for base in bases:
                entry = params.get(base) or {}
                static[base] = dict(entry)
                for key in _spec(base).per_point:
                    value = entry.get(key)
                    if value is not None and np.ndim(value) > 0:
                        per_point.append((base, key, _cut_by_mask(value, keep)))
            kept_pred, kept_obs, kept_w = self.predictions, self.observations, self._w

            def evaluate(idx, only=None):
                # The weights are cut with the same rows, so a draw (and a jackknife subset) keeps each pair's weight.
                # ``only`` lists the targets to compute (the others stay NaN); None computes every target.
                wanted = range(len(targets)) if only is None else only
                try:
                    sub = ErrorMetrics(kept_pred[idx], kept_obs[idx],
                                       point_weights=None if kept_w is None else kept_w[idx])
                except _ArgumentError:  # invalid for this resample only (every drawn weight is 0)
                    return np.full(len(targets), np.nan)
                sub_params = {b: dict(e) for b, e in static.items()}
                for base, key, value in per_point:
                    sub_params[base][key] = value[idx]
                vals = {}
                for b in (bases if only is None else [b for b in bases if any(targets[t][1] == b for t in wanted)]):
                    try:
                        vals[b] = registry[b].function(sub, **sub_params.get(b, {}))
                    except _ArgumentError:  # invalid for this resample only (for example all drawn weights 0)
                        vals[b] = None
                out = np.full(len(targets), np.nan)
                for t in wanted:
                    _, base, index, _ = targets[t]
                    if vals[base] is None:
                        continue
                    v = vals[base] if index is None else vals[base][index]
                    try:
                        x = float(v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(x):
                        out[t] = x
                return out

            fast_jackknife = {}
            if options["method"] == "bca":
                # MB, MAE, MAGE, CRPS, MSE and RMSE are a mean of one number per pair, so their leave-one-out values
                # come from the sums of the terms. A base with an argument keeps the slow jackknife.
                by_base = {}
                for t, (_, base, index, _) in enumerate(targets):
                    if index is None and base in MEAN_JACKKNIFE_BASES and not params.get(base) and not any(
                            b == base for b, _, _ in per_point):
                        if base not in by_base:
                            by_base[base] = mean_jackknife(base, kept_pred, kept_obs, kept_w)
                        if by_base[base] is not None:
                            fast_jackknife[t] = by_base[base]
            points = np.array([point for *_, point in targets], dtype=float)
            names = [key for key, *_ in targets]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MetricWarning)
                values, interval_notes, too_many = interval_table(
                    points, evaluate, _make_sampler(options["kind"], options["n_kept"],
                                                    options["labels"] if options["kind"] == "groups"
                                                    else options["spec"]),
                    _resampling_rng(options["seed"]), options["n_boot"], options["level"], options["method"],
                    options["n_kept"], names, fast_jackknife)
            if too_many:
                warnings.warn(f"More than {int(UNDEFINED_SHARE_WARNING * 100)}% of the resamples are undefined "
                              f"for {_names_text(too_many)}. Those intervals rest on fewer resamples and can be "
                              f"unreliable.", MetricWarning, stacklevel=3)
            notes.extend(interval_notes)
            intervals = dict(zip(names, values))
            if round_factor is not None:
                intervals = {k: Interval(round(iv.low, round_factor) if np.isfinite(iv.low) else iv.low,
                                         round(iv.high, round_factor) if np.isfinite(iv.high) else iv.high,
                                         iv.n_undefined)
                             for k, iv in intervals.items()}
        for key, *_ in targets:
            intervals.setdefault(key, Interval(np.nan, np.nan, 0))
        result.intervals = intervals
        result.interval_notes = tuple(notes)
        result.interval_settings = settings
        return result

    def all_metrics(self, round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> MetricResult:
        """
        Calculate all available metrics.

        With point_weights that are not all equal, the metrics that have no weighted form are skipped, and
        one MetricWarning lists them.

        Metrics that declare requires (REQUIRED_PARAMS) need an argument (EventScores, ClassScores and
        DiagRatios need a threshold, PinballLoss needs alpha), so each is skipped unless params has
        an entry for it, for example params={"EventScores": {"threshold": 5},
        "PinballLoss": {"alpha": 0.9}}. An entry without a valid argument raises
        ValueError.

        Args:
            round_factor: None for full precision, or an int >= 0
            params: Optional {abbreviation: {keyword: value}}

        Returns:
            A ``MetricResult`` (a ``dict``) of all metric abbreviations and their values
        """
        names = list(MetricRegistry.get_all_metrics().keys())
        names = [n for n in names if not _spec(n).requires or n in (params or {})]
        if self._w is not None:
            refused = [n for n in names if not _spec(n).weighted]
            if refused:
                names = [n for n in names if _spec(n).weighted]
                if isinstance(params, dict):
                    params = {k: v for k, v in params.items() if k not in refused}
                warnings.warn(
                    f"point_weights are set, so all_metrics skipped {len(refused)} metrics that have no weighted "
                    f"form in this library: {_names_text(refused)}. Leave point_weights out to compute them.",
                    MetricWarning, stacklevel=2)
        return self.get_metrics(names, round_factor, params)

    def print_abbreviations(self, verbose: bool = False) -> None:
        """
        Print available metric abbreviations and their descriptions.
        
        Args:
            verbose: If True, print detailed descriptions
        """
        for abbr, info in MetricRegistry.get_all_metrics().items():
            if verbose:
                print(f"{abbr}: {info.name} - {info.description}")
            else:
                print(f"{abbr}: {info.name}")


_ORDER = (
    'MB', 'MAE', 'MedAE', 'RMSE', 'R', 'SpearmanR',
    'KendallTau', 'LCCC', 'EV', 'NMSE', 'CRM', 'RE',
    'EC', 'MASE', 'MAAPE', 'CI', 'ME',
    'R2', 'MNB', 'MNAE', 'FB', 'FAE', 'MFB',
    'MFE', 'MAGE', 'GMB', 'FAC2', 'MBD', 'RMSD',
    'MAD', 'SD', 'SBF', 'U95', 'TS', 'NSE',
    'NNSE', 'RAE', 'VAF', 'RSE', 'KGE', 'KGE2012',
    'KGEdp', 'DE', 'LME', 'LCEf', 'WIA', 'WIAr',
    'LCE', 'KSI', 'PHI', 'SUSE', 'OVER', 'IQR',
    'STD', 'MBF', 'NMBF', 'CPI', 'RED', 'FoM',
    'MSDdecomposition', 'SS', 'AD', 'KLD', 'MPE', 'MAPE',
    'sMAPE', 'CRPS', 'U2', 'BM', 'dCor', 'lambda',
    'iqRMSE', 'SMAdecomposition', 'RNP', 'TSS', 'MEAN', 'MEDIAN',
    'CRMSE', 'MSLE', 'NMAEp', 'Gini', 'PCD', 'AIndex',
    'BVdecomposition', 'BDSdecomposition', 'QuantileDecomposition', 'MAEdecomposition', 'MSEsystematic',
    'KSdecomposition', 'NSEdecomposition', 'PeakTiming', 'MSPAEF', 'SPAEF', 'Esp',
    'WASPAEF', 'INE', 'EventScores', 'ClassScores', 'DiagRatios', 'PinballLoss',
    'MSE', 'SSE', 'RelSE', 'RRSE', 'GMAE', 'GRMSE',
    'MSPE', 'RMSPE', 'MRAE', 'RD', 'FBCH',
    'GTcriteria', 'Rm', 'NMAEF', 'MdAPE', 'MSA', 'SSPB',
)

# The family classes are an implementation detail: report each metric as a method of ErrorMetrics.
for _info in MetricRegistry._metrics.values():
    _func = _info.function
    while _func is not None:
        _func.__qualname__ = f"ErrorMetrics.{_func.__name__}"
        _func = getattr(_func, "__wrapped__", None)
del _info, _func

# Registration happens as each family module is imported, so the registry order is set here.
# A new metric must be added to _ORDER.
_registered = set(MetricRegistry._metrics)
if _registered != set(_ORDER) or len(_ORDER) != len(set(_ORDER)):
    raise ImportError(
        "error_metrics.core._ORDER does not match the registered metrics. "
        f"Missing from _ORDER: {sorted(_registered - set(_ORDER))}. "
        f"In _ORDER but not registered: {sorted(set(_ORDER) - _registered)}.")
_infos = [MetricRegistry._metrics[a] for a in _ORDER]
_facts = [MetricRegistry._facts[a] for a in _ORDER]
MetricRegistry._metrics.clear()
MetricRegistry._facts.clear()
for _abbr, _info, _fact in zip(_ORDER, _infos, _facts):
    MetricRegistry._metrics[_abbr] = _info
    MetricRegistry._facts[_abbr] = _fact
del _registered, _infos, _facts, _abbr, _info, _fact


_validate_facts(MetricRegistry._facts, require_weighted=True)

# Snapshot views of the facts, for code that reads one fact for all metrics. They hold the
# metrics registered by this module; a custom metric registered later is not added.
# They are read-only: write facts with MetricRegistry.register(..., best=..., requires=..., ...).
REQUIRED_PARAMS = MappingProxyType({a: f.requires for a, f in MetricRegistry._facts.items() if f.requires})
_BEST_VALUES = MappingProxyType({a: f.best for a, f in MetricRegistry._facts.items() if f.ideal is not None})
_BEST_ZEROS_PER_BIN = MappingProxyType({a: f.per_bin_default for a, f in MetricRegistry._facts.items()
                                        if f.per_bin_default is not None})
_BEST_THEN_COUNT = frozenset(a for a, f in MetricRegistry._facts.items() if f.trailing_count)
_EXEMPT_TUPLE_LENGTHS = MappingProxyType({a: f.nan_length for a, f in MetricRegistry._facts.items()
                                          if f.nan_length is not None})
_DOMAIN_NOTES = MappingProxyType({a: f.domain_note for a, f in MetricRegistry._facts.items()
                                  if f.domain_note is not None})

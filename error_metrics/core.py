#!/usr/bin/env python3

import difflib
import inspect
import numpy as np
from functools import cached_property
from types import MappingProxyType
from typing import Any, Dict, List, Tuple, Union, Optional

# The helpers, registry and facts moved to _helpers.py and _registry.py; the names stay importable here.
from ._helpers import (  # noqa: F401
    MetricWarning, _ArgumentError, _EPS, _HAS_BOTTLENECK, _LARGE_VALUE, _NanReductions, _REMOVED_METRICS,
    _RATIO_TOO_LARGE, _SKILL_TOO_NEGATIVE, _SPATIAL_TOO_EXTREME, _Undefined, _ad_ksamp, _because_of, _bin_edges, _bottleneck,
    _ecdf, _fmt, _make_nan_reducer, _mean, _name_list, _points, _reject_complex, _safe_divide, _std, _steps,
    _signed_sum_is_zero, _sum_is_zero, _sum_overflows, bn, split_component,
)
from ._registry import (  # noqa: F401
    MetricInfo, MetricRegistry, NO_IDEAL, _FunctionInfo, _MetricFacts, _NO_FACTS, _NoIdeal,
    _apply_edge_case_rule, _best_output, _best_value_for, _few_points_note, _is_finite, _is_undefined_value,
    _matches_best, _negative_value_note, _negative_values_note, _skipped_zero_note, _spec, _state,
    _validate_facts, _without_infinities,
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
from ._pairs import as_float as _as_float, check_labels_aligned as _check_labels_aligned, cut_by_mask as _cut_by_mask, finite_mask as _finite_mask, unmask as _unmask  # noqa: F401 (_cut_by_mask kept importable here)
from ._taxonomy import TAXONOMY as _TAXONOMY  # noqa: F401 (kept importable here)

_TAXONOMY_AXES = TAXONOMY_AXES

CORE_SET = ("MB", "MAE", "MRAE", "SMAdecomposition[0]", "SBF", "KendallTau", "KSI", "BM")
"""Default starting set of eight metrics, one per question, in this order.

* bias: ``MB``
* error size: ``MAE``
* relative error size: ``MRAE``
* spread: ``SMAdecomposition[0]``, the slope of the standardized major axis line
* gain: ``SBF``, the slope of the fit of the predictions on the observations
* pattern: ``KendallTau``
* distribution: ``KSI``
* overall: ``BM``

The picks come from ``docs/metric-robustness.md``. The set prefers metrics that
return one number. Spread is the one exception, because no single-number spread
metric passed the test. A name with brackets is a component of a tuple metric,
counting from 0. ``get_metrics`` accepts it, and so does ``rank``.

Use as ``ErrorMetrics(pred, obs).get_metrics(list(CORE_SET))`` or
``rank(candidates, obs, metrics=list(CORE_SET))``.
"""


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
    """
    
    def __init__(self, predictions: Union[np.ndarray, List[float]], 
                 observations: Union[np.ndarray, List[float]]):
        """
        Initialize ErrorMetrics with predictions and observations.
        
        Args:
            predictions: Array-like of predicted values
            observations: Array-like of observed values

        Both inputs must have the same shape; a shape of ``(n,)`` against ``(n, 1)`` raises. Two
        pandas objects must have equal indexes (same labels in the same order), and two xarray
        DataArrays equal dims and coordinates, or ``ValueError`` asks you to align them first.
        When only one input has labels, the values pair by position.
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
        self._input_shape = predictions.shape
        self.predictions = predictions.ravel()
        self.observations = observations.ravel()
        self._preprocess_data()
        
        self.N = len(self.predictions)
        if self.N == 0:
            raise ValueError("No valid data points after preprocessing")
            
        # Overflow here is reported by the metrics that use these values (see _diff_overflows, _sum_overflows).
        with np.errstate(over="ignore"):
            self.diff = self.predictions - self.observations
            self.sum_ = self.predictions + self.observations
            self.pred_mean = _mean(self.predictions)
            self.obs_mean = _mean(self.observations)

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
        value = bn.nanmean((self.observations - self.obs_mean) ** 2)
        if not np.isfinite(value):
            raise _Undefined("a sum of squares overflows")
        return value

    @cached_property
    def _pred_var(self) -> float:
        value = bn.nanmean((self.predictions - self.pred_mean) ** 2)
        if not np.isfinite(value):
            raise _Undefined("a sum of squares overflows")
        return value

    @cached_property
    def _obs_std(self) -> float:
        return np.sqrt(self._obs_var)

    @cached_property
    def _pred_std(self) -> float:
        return np.sqrt(self._pred_var)

    @cached_property
    def _obs_mean_is_zero(self) -> bool:
        return _sum_is_zero(self.observations)

    @cached_property
    def _pred_mean_is_zero(self) -> bool:
        return _sum_is_zero(self.predictions)

    def _over_obs_mean(self, numerator: float) -> float:
        """Divide by the observation mean; NaN when the mean is zero up to rounding."""
        if self._obs_mean_is_zero:
            return np.nan
        return numerator / self.obs_mean

    @cached_property
    def _residual_mean(self) -> float:
        return _mean(self.diff)

    @cached_property
    def _residual_std(self) -> float:
        """Two-pass standard deviation of the residual."""
        value = _std(self.diff, self._residual_mean)
        if not np.isfinite(value):
            raise _Undefined("a sum of squares overflows")
        return value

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
        elif _signed_sum_is_zero(o):
            causes.append("the observation mean is 0")
        elif np.any(o == 0):
            causes.append("some observations are 0")
        if _sum_overflows(p) or _sum_overflows(o):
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

    def _preprocess_data(self):
        """Remove NaNs and infinities from predictions and observations."""
        mask = _finite_mask(self.predictions, self.observations)
        self._keep_mask = mask
        self._n_dropped = int((~mask).sum())
        kept = np.flatnonzero(mask)
        self._inner_gap = bool(kept.size and (~mask[kept[0]:kept[-1] + 1]).any())
        self.predictions = self.predictions[mask]
        self.observations = self.observations[mask]

    @cached_property
    def _pearson_r(self) -> float:
        if self.N < 2:
            return np.nan
        # The sums of squares of the deviations must be finite, or np.corrcoef overflows silently.
        self._obs_var
        self._pred_var
        return np.corrcoef(self.predictions, self.observations)[0, 1]

    @cached_property
    def _linreg(self) -> Tuple[float, float]:
        x = self.predictions
        y = self.observations
        x_mean = self.pred_mean
        y_mean = self.obs_mean
        denominator = bn.nansum((x - x_mean) ** 2)
        if denominator == 0 or not np.isfinite(denominator):
            return np.nan, np.nan
        numerator = bn.nansum((x - x_mean) * (y - y_mean))
        b1 = _safe_divide(numerator, denominator)
        b0 = y_mean - b1 * x_mean
        ss_total = bn.nansum((y - y_mean) ** 2)
        if ss_total == 0 or not np.isfinite(ss_total):
            return b1, np.nan
        ss_residual = bn.nansum((y - (b0 + b1 * x)) ** 2)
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
        ss_res = bn.nansum((pred - obs) ** 2)
        ss_tot = bn.nansum((obs - _mean(obs)) ** 2)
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
        return bn.nanmean(np.abs(self.diff))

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
            ratio = np.divide(2.0 * np.abs(self.diff), denominator,
                              out=np.zeros_like(self.diff), where=denominator != 0)
            return float(bn.nanmean(ratio))
        return 2 * bn.nanmean(np.abs(self.diff) / self.sum_)

    def _mean_percentage_error(self, scale: float) -> float:
        """scale * mean((pred - obs) / obs), skipping obs = 0; shared by MPE (100) and MNB (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * bn.nanmean(self.diff / safe_obs)

    def _mean_absolute_percentage_error(self, scale: float) -> float:
        """scale * mean(|pred - obs| / |obs|), skipping obs = 0; shared by MAPE (100), RE (1) and MNAE (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * bn.nanmean(np.abs(self.diff / safe_obs))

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
        ss_res = bn.nansum((pred - obs) ** 2)
        ss_tot = bn.nansum((obs - _mean(obs)) ** 2)
        with np.errstate(over="ignore", divide="ignore"):
            ratio = ss_res / ss_tot if ss_tot > 0 else np.inf
        if not np.isfinite(ratio):
            raise _Undefined(_RATIO_TOO_LARGE)
        return float(ratio)

    def _origin_regression_scores(self):
        """(R^2, k, k', R0^2, R0'^2) and the causes of NaN; shared by GTcriteria and Rm.

        y is the observation and yt the prediction. k = sum(y yt) / sum(yt^2) and k' = sum(y yt) / sum(y^2)
        are the slopes of y = k yt and yt = k' y through the origin. R0^2 = 1 - sum((y - k yt)^2) / sum((y - mean y)^2)
        and R0'^2 = 1 - sum((yt - k' y)^2) / sum((yt - mean yt)^2). All five are unchanged by
        multiplying both series by one number, so both are divided by the largest absolute value first.
        causes is a list of (text, indices of the components that are NaN because of it), with text a clause that completes "because ...".
        """
        nan = float("nan")
        scale = self._common_scale
        y = self.observations / scale
        yt = self.predictions / scale
        sxy, syy, stt = bn.nansum(y * yt), bn.nansum(y ** 2), bn.nansum(yt ** 2)
        s_y = bn.nansum((y - _mean(y)) ** 2) if not np.all(self.observations == self.observations[0]) else 0.0
        s_t = bn.nansum((yt - _mean(yt)) ** 2) if not np.all(self.predictions == self.predictions[0]) else 0.0
        causes = []
        if s_y == 0:
            causes.append(("the observations are constant", (0, 3)))
        if s_t == 0:
            causes.append(("the predictions are constant", (0, 4)))
        if stt == 0:
            causes.append(("every prediction is 0", (1, 3)))
        if syy == 0:
            causes.append(("every observation is 0", (2, 4)))
        with np.errstate(all="ignore"):
            r2 = (bn.nansum((y - _mean(y)) * (yt - _mean(yt))) ** 2 / (s_y * s_t)) if s_y > 0 and s_t > 0 else nan
            k = sxy / stt if stt > 0 else nan
            k_prime = sxy / syy if syy > 0 else nan
            r0 = 1 - bn.nansum((y - k * yt) ** 2) / s_y if s_y > 0 and stt > 0 else nan
            r0_prime = 1 - bn.nansum((yt - k_prime * y) ** 2) / s_t if s_t > 0 and syy > 0 else nan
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
        return float(np.exp(bn.nanmean(np.log(absolute))))

    def _percentage_errors(self) -> np.ndarray:
        """100 * (obs - pred) / obs with obs = 0 as NaN; shared by MSPE and RMSPE."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        percentage = -100.0 * self.diff / safe_obs
        if np.isnan(percentage).all():
            raise _Undefined("every observation is 0")
        return percentage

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
            if self.pred_mean * self.obs_mean < 0:
                raise _Undefined("the prediction and observation means have different signs")
            sum_observations = bn.nansum(self.observations)
            return scale * _safe_divide(
                bn.nansum(self.predictions) - sum_observations, sum_observations)
        return scale * (bn.nanmean(self.diff) / self.obs_mean)

    def _mean_bias_factor_value(self) -> float:
        """mean(pred) / mean(obs) for positive means (the MBF formula)."""
        if (self._pred_mean_is_zero or self._obs_mean_is_zero
                or self.pred_mean <= 0 or self.obs_mean <= 0):
            raise _Undefined("the prediction or observation mean is 0 or negative")
        return float(self.pred_mean / self.obs_mean)

    def _concordance(self, kappa: bool) -> float:
        """2 Cov / (Var(obs) + Var(pred) + (mean(pred) - mean(obs))^2); shared by LCCC and lambda.

        kappa=True (lambda, Duveiller et al. 2016) adds kappa = 2|Cov| to the
        denominator when Cov < 0, which makes the value exactly 0. For
        Cov >= 0 both are the same formula, written as 2 Cov / D for LCCC and
        1 - MSE / D for lambda. A zero denominator gives 1.0 with kappa and
        NaN without it.
        """
        covariance = bn.nanmean(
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
            return 1 - (bn.nanmean(self.diff ** 2) / denominator)
        return _safe_divide(2 * covariance, denominator)

    def get_metrics(self, metric_names: List[str], round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> MetricResult:
        """
        Calculate specified metrics.

        Every argument is validated before any metric is computed. Data
        problems give NaN plus a MetricWarning. Argument errors raise.

        Args:
            metric_names: List of metric abbreviations to calculate. A tuple
                metric can be named with one component in square brackets,
                counting from 0: ``"KGE[2]"`` returns that component as a
                number under the key ``"KGE[2]"``. ``"KGE"`` and ``"KGE[2]"``
                together compute KGE once.
            round_factor: None for full precision, or an int >= 0 giving the
                number of decimal places for float results
            params: Optional {abbreviation: {keyword: value}}; each inner dict
                is passed as keyword arguments to that metric. Every key is a
                base abbreviation (``"KGE"``, not ``"KGE[2]"``) and must be the
                base of a name in metric_names.

        Returns:
            A ``MetricResult``, a ``dict`` of metric abbreviations and their values (floats, or
            tuples of floats for tuple metrics). ``print`` shows a table with the columns metric,
            value, perfect and meaning, and one row per component of a tuple metric. The
            values in the dict are at full precision unless ``round_factor`` is set. The table shows
            ``round_factor`` decimals, or 2 when it is None.

        Raises:
            ValueError: unknown or removed metric name, a component index out of
                range or given to a metric that returns one number, bad
                round_factor, or bad params.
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
            parsed[name] = (base, index)
        bases = list(dict.fromkeys(base for base, _ in parsed.values()))
        if round_factor is not None and (
                isinstance(round_factor, (bool, np.bool_))
                or not isinstance(round_factor, (int, np.integer))
                or round_factor < 0):
            raise ValueError("round_factor must be None or an integer >= 0")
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
        return MetricResult(results, None if round_factor is None else int(round_factor))

    def all_metrics(self, round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> MetricResult:
        """
        Calculate all available metrics.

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
    'EC', 'MASE', 'MAAPE', 'A10', 'CI', 'ME',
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
    'A20', 'BVdecomposition', 'BDSdecomposition', 'QuantileDecomposition', 'MAEdecomposition', 'MSEsystematic',
    'KSdecomposition', 'NSEdecomposition', 'PeakTiming', 'MSPAEF', 'SPAEF', 'Esp',
    'WASPAEF', 'INE', 'EventScores', 'ClassScores', 'DiagRatios', 'PinballLoss',
    'MSE', 'SSE', 'RelSE', 'RRSE', 'GMAE', 'GRMSE',
    'MSPE', 'RMSPE', 'MRAE', 'RD', 'FBCH',
    'GTcriteria', 'Rm',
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


_validate_facts(MetricRegistry._facts)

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

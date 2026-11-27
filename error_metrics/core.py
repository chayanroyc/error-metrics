#!/usr/bin/env python3

import numpy as np
try:
    import bottleneck as _bottleneck
    _HAS_BOTTLENECK = True
except ImportError:
    _bottleneck = None
    _HAS_BOTTLENECK = False


def _make_nan_reducer(name):
    """Wrap a nan-reduction so results do not depend on bottleneck.

    bottleneck returns Python scalars for 0-d results while NumPy returns
    NumPy scalars. Python floats raise on division by zero or overflow, so
    0-d results are normalized to NumPy scalars; array results are unchanged.
    """
    backend = _bottleneck if _HAS_BOTTLENECK else np
    func = getattr(backend, name)

    def reducer(a, *args, **kwargs):
        result = func(a, *args, **kwargs)
        if np.ndim(result) == 0 and not isinstance(result, np.generic):
            result = np.asarray(result)[()]
        return result

    reducer.__name__ = name
    reducer.__qualname__ = name
    return reducer


class _NanReductions:
    """Internal shim exposing the nan-reductions used by this module."""
    nanmean = staticmethod(_make_nan_reducer("nanmean"))
    nansum = staticmethod(_make_nan_reducer("nansum"))
    nanstd = staticmethod(_make_nan_reducer("nanstd"))
    nanmedian = staticmethod(_make_nan_reducer("nanmedian"))
    nanmax = staticmethod(_make_nan_reducer("nanmax"))
    nanvar = staticmethod(_make_nan_reducer("nanvar"))


bn = _NanReductions()
import decimal
import difflib
import inspect
import numbers
from typing import Any, Dict, List, Tuple, Union, Callable, Optional
from dataclasses import dataclass
from functools import cached_property, wraps
import threading
import warnings
from statsmodels.distributions.empirical_distribution import ECDF
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew as scipy_skew, kurtosis as scipy_kurtosis

_EPS = float(np.finfo(float).eps)
_LARGE_VALUE = 1e150  # squares of larger values overflow double precision


class MetricWarning(RuntimeWarning):
    """Warning about a metric value that is undefined or set by rule."""


class _Undefined(Exception):
    """Raised inside a metric when its result is undefined for the inputs.

    The reason is a short clause that completes "X is NaN because ...".
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _fmt(value) -> str:
    """Format a float or a tuple of floats without NumPy type names."""
    if isinstance(value, tuple):
        return "(" + ", ".join(_fmt(v) for v in value) + ")"
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return str(value)


def _points(n: int) -> str:
    return f"{n} point" if n == 1 else f"{n} points"


def _steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def _because_of(exc: BaseException) -> str:
    """Clause "of a {Type}: {text}" for an exception, with no double period."""
    kind = type(exc).__name__
    article = "an" if kind[:1].upper() in "AEIOU" else "a"
    text = str(exc).strip().rstrip(".")
    return f"of {article} {kind}: {text}" if text else f"of {article} {kind}"


class _ArgumentError(ValueError):
    """Raised for invalid metric arguments; never converted to NaN."""


_REMOVED_METRICS = {
    "NAE": "NAE was removed in 0.2.0. Use FAE, which computes the same formula.",
}


def _reject_complex(value, name: str) -> None:
    """Raise _ArgumentError when a numeric argument is a complex number."""
    if isinstance(value, (complex, np.complexfloating)):
        raise _ArgumentError(f"{name} must be a real number, not a complex number")


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator divided by denominator, or NaN for a zero denominator."""
    if denominator == 0:
        return np.nan
    return numerator / denominator


def _sum_is_zero(values) -> bool:
    """True when the sum of signed data is zero up to rounding error (4*sqrt(n)*eps*sum|x|)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return True
    total = np.sum(values)
    scale = np.sum(np.abs(values))
    return bool(abs(total) <= 4 * np.sqrt(values.size) * _EPS * scale)


def _bin_edges(data: np.ndarray, n_bins: int) -> np.ndarray:
    """Histogram bin edges; undefined when the data range cannot be binned."""
    try:
        return np.histogram_bin_edges(data, bins=n_bins)
    except ValueError as exc:
        raise _Undefined(
            f"the values are too large for histogram bins. NumPy says: {str(exc).rstrip('.')}"
        ) from exc


def _ad_ksamp(samples, midrank: bool = True) -> float:
    """Unstandardized k-sample Anderson-Darling statistic (Scholz and Stephens 1987).

    midrank=True returns A2akN (eq 7, the midrank ECDF, the average of the left
    and right limits). midrank=False returns A2kN (eq 6, the right-continuous
    ECDF). Ties are handled exactly as in scipy.stats._morestats
    (_anderson_ksamp_midrank and _anderson_ksamp_right, BSD-3-Clause); this is
    an independent NumPy implementation of the same equations.
    """
    samples = [np.sort(np.asarray(s, dtype=float).ravel()) for s in samples]
    k = len(samples)
    n = np.array([s.size for s in samples], dtype=float)
    if k < 2 or np.any(n == 0):
        raise _Undefined("a sample has no values")
    z = np.sort(np.concatenate(samples))
    big_n = float(z.size)
    zstar = np.unique(z)
    if zstar.size < 2:
        raise _Undefined("all values are equal, so the ranks carry no information")

    left = z.searchsorted(zstar, "left")
    right = z.searchsorted(zstar, "right")
    if midrank:
        lj = (right - left).astype(float)
        bj = left + lj / 2.0
        denominator = bj * (big_n - bj) - big_n * lj / 4.0
        keep = slice(None)
    else:
        keep = slice(None, -1)  # the largest value has B_j = N and no term
        lj = (right - left)[keep].astype(float)
        bj = np.cumsum(right - left)[keep].astype(float)
        denominator = bj * (big_n - bj)

    total = 0.0
    for sample, n_i in zip(samples, n):
        s_right = sample.searchsorted(zstar[keep], "right").astype(float)
        if midrank:
            s_left = sample.searchsorted(zstar[keep], "left")
            m_ij = s_right - (s_right - s_left) / 2.0
        else:
            m_ij = s_right
        inner = lj / big_n * (big_n * m_ij - bj * n_i) ** 2 / denominator
        total += inner.sum() / n_i
    if midrank:
        total *= (big_n - 1.0) / big_n
    return float(total)


def _mean(x: np.ndarray) -> float:
    """Mean that is exactly the common value for a constant array."""
    if x.size and x.min() == x.max():
        return x[0]
    return bn.nanmean(x)


def _std(x: np.ndarray, mean: float) -> float:
    """Population standard deviation by the two-pass formula."""
    return np.sqrt(bn.nanmean((x - mean) ** 2))


@dataclass
class MetricInfo:
    """Information about a metric including its name, function, and description."""
    name: str
    function: Callable
    description: str
    abbreviation: str


# Best value of every metric that has a fixed ideal (source: output.ideal_value in
# audit/metrics.yaml). IQR, STD, MEAN, MEDIAN and Gini have no fixed ideal and are exempt.
_BEST_VALUES = {
    "MB": 0.0, "MAE": 0.0, "MedAE": 0.0, "RMSE": 0.0,
    "R": 1.0, "SpearmanR": 1.0, "KendallTau": 1.0, "LCCC": 1.0, "EV": 1.0,
    "NMSE": 0.0, "CRM": 0.0, "RE": 0.0, "EC": 1.0, "MASE": 0.0, "MAAPE": 0.0,
    "A10": 1.0, "AIndex": 1.0, "A20": 1.0, "CI": 1.0, "ME": 0.0, "R2": 1.0, "MNB": 0.0, "MNAE": 0.0,
    "FB": 0.0, "FAE": 0.0, "MFB": 0.0, "MFE": 0.0, "MAGE": 0.0, "GMB": 1.0,
    "FAC2": 1.0, "MBD": 0.0, "RMSD": 0.0, "MAD": 0.0, "SD": 0.0, "SBF": 1.0,
    "U95": 0.0, "TS": 0.0, "NSE": 1.0, "NNSE": 1.0, "RAE": 0.0, "VAF": 100.0,
    "RSE": 0.0,
    "KGE": (1.0, 1.0, 1.0, 1.0), "KGE2012": (1.0, 1.0, 1.0, 1.0),
    "KGEdp": (1.0, 1.0, 1.0, 0.0), "DE": (0.0, 1.0, 0.0, 0.0),
    "LME": (1.0,) * 5, "LCEf": (1.0,) * 6,
    "WIA": 1.0, "WIAr": 1.0, "LCE": 1.0, "KSI": 0.0, "PHI": 1.0, "SUSE": 0.0,
    "OVER": 0.0, "nESkew": 0.0, "nEKurt": 0.0, "MBF": 1.0, "RMBF": 0.0,
    "NMBF": 0.0, "RNMBF": 0.0, "CPI": 0.0, "RED": 0.0, "FoM": 100.0,
    "MSDdec": (0.0, 0.0, 0.0, 0.0), "SS": 1.0, "AD": 0.0, "KLD": 0.0,
    "MPE": 0.0, "MAPE": 0.0, "sMAPE": 0.0, "CRPS": 0.0, "TAcc": 1.0, "U2": 0.0,
    "BM": 1.0, "dCor": 1.0, "lambda": 1.0, "iqRMSE": 0.0,
    "SMA": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "RNP": (1.0, 1.0, 1.0, 1.0),
    "TSS": 1.0, "CRMSE": 0.0, "MSLE": 0.0, "NMAEp": 0.0, "PCD": 1.0,
}
# Length of tuple results of exempt metrics (needed to build all-NaN tuples).
_EXEMPT_TUPLE_LENGTHS = {"MEAN": 2, "MEDIAN": 2}

_state = threading.local()


def _is_finite(value) -> bool:
    try:
        return bool(np.isfinite(value))
    except TypeError:
        return True


def _is_undefined_value(value) -> bool:
    if isinstance(value, tuple):
        return any(not _is_finite(v) for v in value)
    return not _is_finite(value)


def _without_infinities(value):
    if isinstance(value, tuple):
        return tuple(np.nan if np.isinf(v) else v for v in value)
    return np.nan if np.isinf(value) else value


def _matches_best(value, best) -> bool:
    if isinstance(best, tuple):
        if not isinstance(value, tuple) or len(value) != len(best):
            return False
        return bool(np.allclose(value, best, rtol=1e-9, atol=1e-9))
    if isinstance(value, tuple):
        return False
    return bool(np.isclose(value, best, rtol=1e-9, atol=1e-9))


def _best_output(best):
    if isinstance(best, tuple):
        return tuple(float(b) for b in best)
    return float(best)


def _apply_edge_case_rule(self, abbr, func, args, kwargs):
    """Compute one metric and apply the edge-case rule to its result."""
    undefined_reason = None
    undefined = False
    value = None
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            value = func(self, *args, **kwargs)
        except _ArgumentError:
            raise
        except _Undefined as exc:
            undefined, undefined_reason = True, exc.reason
        except ArithmeticError as exc:
            undefined = True
            undefined_reason = _because_of(exc)
        if not undefined and _is_undefined_value(value):
            undefined = True

    # Pass through our own and non-RuntimeWarning warnings; drop NumPy/SciPy noise.
    for item in caught:
        category = item.category
        if issubclass(category, RuntimeWarning) and not issubclass(category, MetricWarning):
            continue
        warnings.warn(item.message, stacklevel=3)

    best = _BEST_VALUES.get(abbr)
    if best is not None and self._is_perfect:
        if not undefined and _matches_best(value, best):
            return _best_output(best)
        if undefined:
            formula = "NaN"
        else:
            formula = _fmt(value)
        warnings.warn(
            f"{abbr} is set to {_fmt(best)} because the predictions equal the observations. "
            f"The formula alone gives {formula}.",
            MetricWarning,
            stacklevel=3,
        )
        return _best_output(best)

    if undefined:
        if undefined_reason:
            text = f"{abbr} is NaN because {undefined_reason}."
        else:
            text = f"{abbr} is NaN. {self._undefined_causes_text()}"
        warnings.warn(text, MetricWarning, stacklevel=3)
        if isinstance(value, tuple):
            return _without_infinities(value)
        length = (len(best) if isinstance(best, tuple)
                  else _EXEMPT_TUPLE_LENGTHS.get(abbr))
        return (np.nan,) * length if length else np.nan
    return value


class MetricRegistry:
    """Registry for error metrics to make the system extensible."""
    _metrics: Dict[str, MetricInfo] = {}
    _removed: Dict[str, str] = _REMOVED_METRICS

    @classmethod
    def register(cls, name: str, abbreviation: str, description: str = ""):
        """Decorator to register a new metric.

        The registered function is wrapped so that the edge-case rule (perfect
        forecast value, NaN plus one MetricWarning when undefined, never inf)
        is applied once, by the outermost metric call.
        """
        def decorator(func):
            if abbreviation in cls._metrics:
                existing = cls._metrics[abbreviation]
                if existing.function.__qualname__ != func.__qualname__:
                    raise ValueError(
                        f"Metric abbreviation '{abbreviation}' is already registered to "
                        f"'{existing.name}' ({existing.function.__qualname__}); cannot also "
                        f"register '{name}' ({func.__qualname__}) under the same abbreviation."
                    )

            @wraps(func)
            def wrapper(self, *args, **kwargs):
                if getattr(_state, "depth", 0):
                    return func(self, *args, **kwargs)
                _state.depth = 1
                try:
                    return _apply_edge_case_rule(self, abbreviation, func, args, kwargs)
                finally:
                    _state.depth = 0

            cls._metrics[abbreviation] = MetricInfo(
                name=name,
                function=wrapper,
                description=description,
                abbreviation=abbreviation
            )
            return wrapper
        return decorator

    @classmethod
    def get_metric(cls, abbreviation: str) -> MetricInfo:
        """Get metric information by abbreviation."""
        if abbreviation in cls._removed:
            raise ValueError(cls._removed[abbreviation])
        if abbreviation not in cls._metrics:
            raise KeyError(f"Metric {abbreviation} not found in registry")
        return cls._metrics[abbreviation]

    @classmethod
    def get_all_metrics(cls) -> Dict[str, MetricInfo]:
        """Get all registered metrics."""
        return cls._metrics.copy()

class ErrorMetrics:
    """Class for calculating various error metrics between predictions and observations."""
    
    def __init__(self, predictions: Union[np.ndarray, List[float]], 
                 observations: Union[np.ndarray, List[float]]):
        """
        Initialize ErrorMetrics with predictions and observations.
        
        Args:
            predictions: Array-like of predicted values
            observations: Array-like of observed values
        """
        predictions = self._as_float_array(predictions)
        observations = self._as_float_array(observations)
        if predictions.shape != observations.shape:
            raise ValueError(
                "predictions and observations must have the same shape; got "
                f"{predictions.shape} and {observations.shape}."
            )
        self.predictions = predictions.ravel()
        self.observations = observations.ravel()
        self._preprocess_data()
        
        self.N = len(self.predictions)
        if self.N == 0:
            raise ValueError("No valid data points after preprocessing")
            
        self.diff = self.predictions - self.observations
        self.sum_ = self.predictions + self.observations
        self.pred_mean = _mean(self.predictions)
        self.obs_mean = _mean(self.observations)

    @staticmethod
    def _as_float_array(values) -> np.ndarray:
        if values is None:
            raise ValueError("inputs contain no numeric values")
        array = np.asarray(values, dtype=float)
        if array.size and np.isnan(array).all():
            raw = np.asarray(values, dtype=object).ravel()
            if all(item is None for item in raw):
                raise ValueError("inputs contain no numeric values")
        return array

    @cached_property
    def _is_perfect(self) -> bool:
        """True when predictions exactly equal observations after preprocessing."""
        return bool(np.array_equal(self.predictions, self.observations))

    @cached_property
    def _obs_var(self) -> float:
        return bn.nanmean((self.observations - self.obs_mean) ** 2)

    @cached_property
    def _pred_var(self) -> float:
        return bn.nanmean((self.predictions - self.pred_mean) ** 2)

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
        return _std(self.diff, self._residual_mean)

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
        elif self._obs_mean_is_zero:
            causes.append("the observation mean is 0")
        elif np.any(o == 0):
            causes.append("some observations are 0")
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
        mask = np.isfinite(self.predictions) & np.isfinite(self.observations)
        self._n_dropped = int((~mask).sum())
        kept = np.flatnonzero(mask)
        self._inner_gap = bool(kept.size and (~mask[kept[0]:kept[-1] + 1]).any())
        self.predictions = self.predictions[mask]
        self.observations = self.observations[mask]

    @cached_property
    def _pearson_r(self) -> float:
        if self.N < 2:
            return np.nan
        return np.corrcoef(self.predictions, self.observations)[0, 1]

    @cached_property
    def _ecdf_obs(self) -> ECDF:
        return ECDF(self.observations)

    @cached_property
    def _ecdf_pred(self) -> ECDF:
        return ECDF(self.predictions)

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
        ss_res = bn.nansum(self.diff ** 2)
        ss_tot = bn.nansum((self.observations - self.obs_mean) ** 2)
        return 1 - _safe_divide(ss_res, ss_tot)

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
        """scale * mean(|pred - obs| / |obs|), skipping obs = 0; shared by MAPE (100) and RE (1)."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return scale * bn.nanmean(np.abs(self.diff / safe_obs))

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

    def _mean_bias_factor_deviation(self, positive_means: bool) -> float:
        """|mean(pred) / mean(obs) - 1|; shared by RMBF and RNMBF.

        positive_means=True (RMBF) requires both means above 0 and raises
        _Undefined otherwise; False (RNMBF) only requires a nonzero
        observation mean.
        """
        if positive_means:
            ratio = self._mean_bias_factor_value()
        else:
            if not np.isfinite(np.sum(self.observations)):
                raise _Undefined("the observation sum overflows")
            if self._obs_mean_is_zero:
                raise _Undefined("the observation mean is 0")
            if not np.isfinite(np.sum(self.predictions)):
                raise _Undefined("the prediction sum overflows")
            ratio = self.pred_mean / self.obs_mean
        return float(np.abs(ratio - 1.0))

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
        if kappa and covariance < 0:
            # With kappa = 2|Cov| the denominator equals MSE exactly; return 0.0, not a rounding residue.
            return 0.0
        denominator = self._pred_var + self._obs_var + (self.pred_mean - self.obs_mean) ** 2
        if kappa:
            if denominator == 0:
                return 1.0
            return 1 - (bn.nanmean(self.diff ** 2) / denominator)
        return _safe_divide(2 * covariance, denominator)

    @MetricRegistry.register("Mean Bias", "MB", "Mean Bias")
    def mean_bias(self) -> float:
        """Calculate mean bias."""
        return self.pred_mean - self.obs_mean

    @MetricRegistry.register("Mean Absolute Error", "MAE", "Mean Absolute Error")
    def mean_absolute_error(self) -> float:
        """Calculate mean absolute error.

        Shares its engine with MAGE and CRPS (same formula; differs only in name).
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register("Median Absolute Error", "MedAE", "Median Absolute Error")
    def median_absolute_error(self) -> float:
        """
        Calculate Median Absolute Error (MedAE).
        
        Formula: MedAE = median(|predictions - observations|)
        
        MedAE is more robust to outliers than MAE as it uses the median
        instead of the mean of absolute errors.
        
        Range: [0, +∞)
        Perfect score: 0
        """
        return bn.nanmedian(np.abs(self.diff))

    @MetricRegistry.register("Root Mean Squared Error", "RMSE", "Root Mean Squared Error")
    def root_mean_squared_error(self) -> float:
        """Calculate root mean squared error."""
        return np.sqrt(bn.nanmean(self.diff ** 2))

    @MetricRegistry.register("Correlation Coefficient", "R", "Pearson correlation coefficient")
    def correlation_coefficient(self) -> float:
        """Calculate Pearson correlation coefficient."""
        return self._pearson_r

    @MetricRegistry.register("Spearman Rank Correlation", "SpearmanR", "Spearman rank correlation coefficient")
    def spearman_r(self) -> float:
        """Calculate Spearman rank correlation coefficient."""
        from scipy import stats
        return stats.spearmanr(self.predictions, self.observations)[0]

    @MetricRegistry.register("Kendall Tau Correlation", "KendallTau", "Kendall's tau rank correlation coefficient")
    def kendall_tau(self) -> float:
        """
        Calculate Kendall's Tau rank correlation coefficient.
        
        Kendall's tau measures the ordinal association between two variables
        based on the number of concordant and discordant pairs.
        
        Formula: τ = (concordant pairs - discordant pairs) / total pairs
        
        Range: [-1, 1]
        Perfect score: 1 (or -1 for perfect negative correlation)
        
        Advantages:
        - More robust to outliers than Pearson correlation
        - Has direct interpretation in terms of probability
        - Less sensitive to ties than Spearman correlation
        """
        from scipy.stats import kendalltau
        correlation, _ = kendalltau(self.observations, self.predictions, nan_policy='omit')
        return correlation

    @MetricRegistry.register("Lin's Concordance Correlation", "LCCC", "Measure of agreement")
    def lccc(self) -> float:
        """Calculate Lin's Concordance Correlation Coefficient.

        Shares its engine with lambda (same formula; differs in the Duveiller kappa term for a negative covariance, and at a zero denominator lambda gives 1 and LCCC gives NaN).
        """
        return self._concordance(kappa=False)

    def _explained_variance_ratio(self) -> float:
        """Return 1 - Var(obs - pred) / Var(obs); shared by EV and VAF."""
        return 1 - _safe_divide(bn.nanvar(self.diff), self._obs_var)

    @MetricRegistry.register("Explained Variance", "EV", "Proportion of variance explained")
    def ev(self) -> float:
        """Calculate Explained Variance.

        Shares its engine with VAF (same formula; differs only in scale, 1 versus 100).
        """
        return self._explained_variance_ratio()

    @MetricRegistry.register("Normalized Mean Square Error", "NMSE", "Normalized mean square error")
    def nmse(self) -> float:
        """Calculate Normalized Mean Square Error."""
        if self._obs_mean_is_zero or self._pred_mean_is_zero:
            return np.nan
        return _safe_divide(bn.nanmean(self.diff**2), self.pred_mean * self.obs_mean)

    @MetricRegistry.register("Coefficient of Residual Mass", "CRM", "Coefficient of Residual Mass")
    def coefficient_of_residual_mass(self) -> float:
        """
        Calculate Coefficient of Residual Mass (CRM).

        Formula: CRM = (sum(pred) - sum(obs)) / sum(obs)

        This is the normalized mean bias (NMB) of Yu et al. (2006, Atmos. Sci.
        Lett. 7:26-34, doi:10.1002/asl.125). Gustafson and Yu (2012, Atmos. Sci.
        Lett. 13:262-267, doi:10.1002/asl.393) restrict NMB to prediction and
        observation means of the same sign, so CRM is undefined when the signs
        differ. The published Loague and Green sign is obs - pred; this library
        uses pred - obs, so over-prediction gives a positive value.

        Shares its engine with MBD (same formula; differs only in scale, 1 versus 100, and the different-sign rule).

        Range = (-inf, +inf). Best value is 0. Smaller absolute value is better.

        Returns:
            float: CRM value
        """
        return self._bias_over_obs_mean(scale=1, same_sign_means=True)

    @MetricRegistry.register("Relative Error", "RE", "Relative Error")
    def relative_error(self) -> float:
        """
        Calculate Relative Error (RE).
        
        RE measures the ratio of the absolute error to the actual value.
        Best possible score is 0.0, smaller value is better. Range = [0, +inf)
        
        Formula: RE = |y_i - ŷ_i| / |y_i|

        Shares its engine with MAPE (same formula; differs only in scale, 1 versus 100).
        
        Returns:
            float: Mean relative error
        """
        return self._mean_absolute_percentage_error(scale=1)

    @MetricRegistry.register("Efficiency Coefficient", "EC", "Efficiency Coefficient")
    def efficiency_coefficient(self) -> float:
        """
        Calculate Efficiency Coefficient (EC).
        
        EC evaluates the accuracy of a regression model in predicting continuous values.
        Best possible value is 1, bigger value is better. Range = [-inf, 1]
        
        Formula: EC = 1 - ∑(y_i - ŷ_i)² / ∑(y_i - mean(Y))²

        Shares its engine with NSE and SS (same formula; differs only in name).
        
        Returns:
            float: EC value
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Mean Absolute Scaled Error", "MASE", "Mean Absolute Scaled Error")
    def mean_absolute_scaled_error(self, m: int = 1) -> float:
        """
        Calculate Mean Absolute Scaled Error (MASE).

        Formula: MASE = mean(|obs_t - pred_t|) / mean(|obs_t - obs_{t-m}|)
        where the scale is the mean over t = m+1..N of the evaluation series
        itself (Hyndman and Koehler 2006, Int. J. Forecast. 22:679-688,
        doi:10.1016/j.ijforecast.2006.03.001; same scaling as permetrics v1.4.3).
        Undefined when N <= m or when the scale is 0.

        Range = [0, +inf). Best value is 0. Smaller is better.

        Args:
            m: Seasonal lag (default=1 for non-seasonal data)

        Returns:
            float: MASE value
        """
        _reject_complex(m, "m")
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < 1:
            raise _ArgumentError("m must be an integer >= 1")
        m = int(m)
        if self._n_dropped:
            warnings.warn(
                f"MASE skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N <= m:
            verb = "is" if self.N == 1 else "are"
            raise _Undefined(f"{_points(self.N)} {verb} too few for m = {m}")

        mae = bn.nanmean(np.abs(self.diff))
        scale = bn.nanmean(np.abs(self.observations[m:] - self.observations[:-m]))
        if scale == 0:
            raise _Undefined(f"each observation equals the observation {_steps(m)} before")
        return _safe_divide(mae, scale)

    @MetricRegistry.register("Mean Arctangent Absolute Percentage Error", "MAAPE", "Mean Arctangent Absolute Percentage Error")
    def mean_arctangent_absolute_percentage_error(self) -> float:
        """Return MAAPE in radians following Kim and Kim (2016).

        MAAPE is the mean of ``atan(abs((prediction - observation) /
        observation))`` and is bounded in ``[0, pi / 2]``. A zero observation
        contributes ``pi / 2`` for a nonzero prediction and ``0`` for a
        zero-zero pair.
        """
        absolute_error = np.abs(self.diff)
        zero_observation = self.observations == 0
        contributions = np.empty_like(absolute_error)

        nonzero_observation = ~zero_observation
        contributions[nonzero_observation] = np.arctan(
            absolute_error[nonzero_observation]
            / np.abs(self.observations[nonzero_observation])
        )
        contributions[zero_observation] = np.where(
            absolute_error[zero_observation] == 0,
            0.0,
            np.pi / 2,
        )

        return float(bn.nanmean(contributions))

    def _ratio_share(self, lo: float, hi: float) -> float:
        """Share of points with observation / prediction in [lo, hi].

        A (0, 0) pair is a hit. A pair with exactly one zero is a miss. A ratio
        that is not finite is a miss. The denominator is N.
        """
        obs, pred = self.observations, self.predictions
        both_nonzero = (obs != 0) & (pred != 0)
        ratio = np.divide(obs, pred, out=np.zeros_like(obs), where=both_nonzero)
        hit = both_nonzero & np.isfinite(ratio) & (ratio >= lo) & (ratio <= hi)
        hit = hit | ((obs == 0) & (pred == 0))
        return float(np.mean(hit))

    def _a_index(self, tolerance: float) -> float:
        """Share of points with obs / pred in [1 - tolerance, 1 + tolerance]."""
        return self._ratio_share(1 - tolerance, 1 + tolerance)

    @MetricRegistry.register("A10 Index", "A10", "A10 Index")
    def a10_index(self) -> float:
        """
        Calculate A10 Index (a-index with tolerance 0.10).

        Formula: A10 = (1/n) * count(1 - 0.10 <= obs_i / pred_i <= 1 + 0.10)

        The ratio is observation over prediction, as published by Getachew et al.
        (2026, Mater. Today Commun. 53, doi:10.1016/j.mtcomm.2026.115277, eq 7)
        and Le et al. (2022, Rock Mech. Rock Eng. 55:6805-6840,
        doi:10.1007/s00603-022-02992-8, eq 9). Proposed by Apostolopoulou et al.
        (2019, 2020) and Asteris and Mokos (2019). A (0, 0) pair is a hit. A zero
        on one side only is a miss.

        Range = [0, 1]. Best value is 1. Bigger is better.

        Returns:
            float: A10 index value
        """
        return self._a_index(0.10)

    @MetricRegistry.register("Confidence Index", "CI", "Confidence Index")
    def confidence_index(self) -> float:
        """
        Calculate Confidence Index (CI).
        
        CI is a performance metric that combines Pearson correlation (R) and
        Willmott's Index (WI) to provide a comprehensive measure of model performance.
        Best possible score is 1.0, bigger value is better. Range = (-inf, 1]
        
        Interpretation:
        > 0.85          Excellent Model
        0.76-0.85       Very good
        0.66-0.75       Good
        0.61-0.65       Satisfactory
        0.51-0.60       Poor
        0.41-0.50       Bad
        < 0.40          Very bad
        
        Formula: CI = R * WI
        where R is Pearson correlation coefficient and WI is Willmott's Index
        
        Returns:
            float: Confidence Index value
        """
        # Calculate Pearson correlation (R)
        r = self.correlation_coefficient()
        
        # Calculate Willmott's Index (WI)
        wi = self.willmotts_index_of_agreement()
        
        # Calculate Confidence Index
        return r * wi

    @MetricRegistry.register("Max Error", "ME", "Max Error")
    def max_error(self) -> float:
        """
        Calculate Max Error (ME).
        
        ME computes the maximum residual error, capturing the worst case error between
        the predicted value and the true value. In a perfectly fitted model, max_error
        would be 0, though this is highly unlikely in real-world scenarios.
        Best possible score is 0.0, smaller value is better. Range = [0, +inf)
        
        Formula: ME = max(|y_i - ŷ_i|)
        
        Returns:
            float: Maximum error value
        """
        # Calculate absolute differences
        abs_diff = np.abs(self.diff)
        
        # Return maximum error
        return bn.nanmax(abs_diff)

    @MetricRegistry.register("Coefficient of Determination", "R2", "R-squared")
    def coefficient_of_determination(self) -> float:
        """
        Calculate coefficient of determination (R2) as the squared Pearson correlation.

        Formula: R2 = r^2, where r is the Pearson correlation of predictions and
        observations (Moriasi et al. 2007, Trans. ASABE 50(3):885-900).
        Range = [0, 1]. Best value is 1. Undefined for a constant series.

        Note: scikit-learn r2_score computes 1 - SSE/SST, which is NSE in this library.
        """
        return float(self._pearson_r ** 2)

    @MetricRegistry.register("Mean Normalized Bias", "MNB", "Mean Normalized Bias")
    def mean_normalized_bias(self) -> float:
        """Calculate mean normalized bias.

        Shares its engine with MPE (same formula; differs only in scale, 1 versus 100).
        """
        return self._mean_percentage_error(scale=1)

    @MetricRegistry.register("Mean Normalized Absolute Error", "MNAE", "Mean Normalized Absolute Error")
    def mean_normalized_absolute_error(self) -> float:
        """Calculate mean normalized absolute error."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return bn.nanmean(np.abs(self.diff) / safe_obs)

    @MetricRegistry.register("Fractional Bias", "FB", "Measure of relative bias")
    def fb(self) -> float:
        """Calculate Fractional Bias."""
        return 2 * bn.nanmean(self.diff / self.sum_)

    @MetricRegistry.register("Fractional Absolute Error", "FAE", "Measure of relative absolute error")
    def fae(self) -> float:
        """Calculate Fractional Absolute Error.

        Formula: FAE = 2 * mean(|pred - obs| / (pred + obs)).
        NAE, removed in 0.2.0, was the same formula.

        Shares its engine with MFE (same formula; differs only in zero handling and negative values: FAE skips a (0, 0) pair and accepts negative values).
        """
        return self._mean_fractional_absolute_error("allow", "skip")

    @MetricRegistry.register("Mean Fractional Bias", "MFB", "Pointwise mean fractional bias")
    def mean_fractional_bias(self) -> float:
        """Return pointwise mean fractional bias for nonnegative data."""
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        denominator = self.predictions + self.observations
        ratio = np.divide(2.0 * self.diff, denominator, out=np.zeros_like(self.diff), where=denominator != 0)
        return float(bn.nanmean(ratio))

    @MetricRegistry.register("Mean Fractional Error", "MFE", "Pointwise mean fractional absolute error")
    def mean_fractional_error(self) -> float:
        """Return pointwise mean fractional absolute error for nonnegative data.

        On nonnegative data this is the formula that the removed NAE (0.2.0)
        and FAE use, apart from the zero-denominator rule.

        Shares its engine with FAE (same formula; differs only in zero handling and negative values: MFE counts a (0, 0) pair as 0 and rejects negative values).
        """
        return self._mean_fractional_absolute_error("reject", "as_zero")

    @MetricRegistry.register("Mean Absolute Gross Error", "MAGE", "Mean Absolute Gross Error")
    def mean_absolute_gross_error(self) -> float:
        """
        Calculate Mean Absolute Gross Error (MAGE).

        Formula: MAGE = mean(|pred - obs|)

        Yu et al. (2006, Atmos. Sci. Lett. 7:26-34, doi:10.1002/asl.125, Table I);
        also used by the US EPA. It has the same value as MAE.

        Shares its engine with MAE (same formula; differs only in name).

        Range = [0, +inf). Best value is 0. Smaller is better.
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register("Geometric Mean Bias", "GMB", "Geometric Mean Bias")
    def geometric_mean_bias(self) -> float:
        """
        Calculate Geometric Mean Bias (GMB).
        
        Formula: GMB = exp(mean(ln(predictions / observations)))
        
        GMB measures multiplicative bias:
        - GMB = 1: No bias (perfect)
        - GMB > 1: Over-prediction bias
        - GMB < 1: Under-prediction bias
        
        Range: (0, +∞)
        Perfect score: 1
        
        Note: Requires positive values for both predictions and observations.
        """
        # Check for non-positive values
        nonpositive = (self.predictions <= 0) | (self.observations <= 0)
        if np.all(nonpositive):
            raise _Undefined("no point has both values above 0")
        if np.any(nonpositive):
            warnings.warn(
                f"GMB skipped {_points(int(nonpositive.sum()))} with a value of 0 or less.",
                MetricWarning,
                stacklevel=2,
            )
        
        # Calculate ratio, handling non-positive values
        ratio = self.predictions / self.observations
        ratio = np.where((self.predictions <= 0) | (self.observations <= 0), np.nan, ratio)
        
        # Calculate geometric mean bias
        log_ratio = np.log(ratio)
        return np.exp(bn.nanmean(log_ratio))

    @MetricRegistry.register("Factor of Observations 2", "FAC2", "Factor of Observations 2")
    def factor_of_observations2(self) -> float:
        """
        Calculate factor of observations 2 (FAC2).

        Formula: FAC2 = (1/N) * count(0.5 <= obs_i / pred_i <= 2)

        Chang and Hanna (2004, Meteorol. Atmos. Phys. 87:167-196,
        doi:10.1007/s00703-003-0070-7, eq 6) use Cp/Co in [0.5, 2]. That band
        is closed under inversion, so obs/pred gives the same count. A (0, 0)
        pair is a hit. A zero on one side only is a miss.

        Range = [0, 1]. Best value is 1. Bigger is better. Before 0.2.0 the
        value was multiplied by 100 and a (0, 0) pair was a miss.
        """
        return self._ratio_share(0.5, 2.0)

    @MetricRegistry.register("Mean Bias Difference", "MBD", "Mean Bias Difference")
    def mean_bias_difference(self) -> float:
        """Calculate mean bias difference.

        Shares its engine with CRM (same formula; differs only in scale, 100 versus 1, and the different-sign rule: MBD has none).
        """
        return self._bias_over_obs_mean(scale=100, same_sign_means=False)

    @MetricRegistry.register("Root Mean Square Difference", "RMSD", "Root Mean Square Difference")
    def root_mean_square_difference(self) -> float:
        """Calculate root mean square difference."""
        return 100 * self._over_obs_mean(np.sqrt(bn.nanmean(self.diff ** 2)))

    @MetricRegistry.register("Mean Absolute Difference", "MAD", "Mean Absolute Difference")
    def mean_absolute_difference(self) -> float:
        """Calculate mean absolute difference."""
        return 100 * self._over_obs_mean(bn.nanmean(np.abs(self.diff)))

    @MetricRegistry.register("Standard Deviation of Residual", "SD", "Standard Deviation of Residual")
    def standard_deviation_of_residual(self) -> float:
        """Calculate standard deviation of the residual."""
        return 100 * self._over_obs_mean(self._residual_std)

    @MetricRegistry.register("Slope of Best-Fit Line", "SBF", "Slope of Best-Fit Line")
    def slope_of_best_fit_line(self) -> float:
        """Calculate slope of best-fit line."""
        numerator = bn.nansum((self.predictions - self.pred_mean) * (self.observations - self.obs_mean))
        denominator = bn.nansum((self.observations - self.obs_mean) ** 2)
        return _safe_divide(numerator, denominator)

    @MetricRegistry.register("Uncertainty at 95%", "U95", "Uncertainty at 95%")
    def uncertainty_95(self) -> float:
        """Calculate uncertainty at 95%."""
        sd = self.standard_deviation_of_residual()
        rmsd = self.root_mean_square_difference()
        return 1.96 * np.sqrt(sd ** 2 + rmsd ** 2)

    @MetricRegistry.register("t-Statistic", "TS", "t-Statistic")
    def t_statistic(self) -> float:
        """Calculate t-statistic."""
        mbd = self.mean_bias_difference()
        sd = self.standard_deviation_of_residual()
        if np.isnan(mbd) or np.isnan(sd):
            return np.nan
        bias = self._residual_mean
        if bias != 0 and self._residual_std <= self.N * _EPS * abs(bias):
            raise _Undefined("all prediction errors are equal")
        return _safe_divide(np.sqrt(self.N - 1) * abs(mbd), abs(sd))

    @MetricRegistry.register("Nash-Sutcliffe Efficiency", "NSE", "Nash-Sutcliffe Efficiency")
    def nash_sutcliffe_efficiency(self) -> float:
        """Calculate Nash-Sutcliffe efficiency.

        Shares its engine with EC and SS (same formula; differs only in name).
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Normalized NSE", "NNSE", "Normalized Nash-Sutcliffe Efficiency")
    def normalized_nse(self) -> float:
        """
        Calculate Normalized Nash-Sutcliffe Efficiency (NNSE).
        
        NNSE is a variant of NSE that provides a more objective measure of model performance.
        The normalization ensures the metric is bounded between 0 and 1, with 1 being the best score.
        
        Returns:
            float: NNSE value in range [0, 1]
        """
        nse = self._skill_vs_mean_baseline()
        return _safe_divide(1, 2 - nse)

    @MetricRegistry.register("Relative Absolute Error", "RAE", "Relative Absolute Error")
    def relative_absolute_error(self) -> float:
        """
        Calculate Relative Absolute Error (RAE).
        
        Formula: RAE = sum|pred - obs| / sum|obs - mean(obs)|

        This is the mlr3measures definition
        (https://mlr3measures.mlr-org.com/reference/rae.html), which is
        undefined for constant observations. Earlier versions of this library
        returned sqrt(sum(diff^2)) / sqrt(sum(obs^2)), the uncentered L2 form
        used by permetrics v1.4.3.
        Best possible score is 0.0, smaller value is better. Range = [0, +inf)
        
        Returns:
            float: RAE value
        """
        numerator = bn.nansum(np.abs(self.diff))
        denominator = bn.nansum(np.abs(self.observations - self.obs_mean))
        return _safe_divide(numerator, denominator)

    @MetricRegistry.register("Variance Accounted For", "VAF", "Variance Accounted For")
    def variance_accounted_for(self) -> float:
        """
        Calculate Variance Accounted For (VAF).

        Formula: VAF = 100 * (1 - Var(obs - pred) / Var(obs))

        Shares its engine with EV (same formula; differs only in scale, 100 versus 1).
        This is EV times 100. Sources: permetrics v1.4.3 code (its documentation
        page shows a different formula; the code matches this one) and the TU Delft
        SIPE lecture notes. Range = (-inf, 100]. Best value is 100. Bigger is better.

        Returns:
            float: VAF value as a percentage
        """
        return 100 * self._explained_variance_ratio()

    @MetricRegistry.register("Residual Standard Error", "RSE", "Residual Standard Error")
    def residual_standard_error(self, p: int = 1) -> float:
        """
        Calculate Residual Standard Error (RSE).
        
        RSE measures the average distance between observed values and predicted values,
        taking into account the degrees of freedom. Best possible score is 0.0,
        smaller value is better. Range = [0, +inf)
        
        Args:
            p: Number of predictors in the model (default=1 for simple regression)
            
        Returns:
            float: RSE value
        """
        _reject_complex(p, "p")
        if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p < 0:
            raise _ArgumentError("p must be an integer >= 0")
        # Calculate sum of squared residuals
        ss_res = bn.nansum(self.diff ** 2)
        
        # Calculate degrees of freedom (n - p - 1)
        df = self.N - p - 1
        if df <= 0:
            verb = "is" if self.N == 1 else "are"
            raise _Undefined(f"{_points(self.N)} {verb} too few for p = {int(p)}")
        
        # Calculate RSE
        return np.sqrt(ss_res / df)

    @MetricRegistry.register("Kling-Gupta Efficiency", "KGE", "Kling-Gupta Efficiency (2009 version)")
    def kling_gupta_efficiency(self) -> Tuple[float, float, float, float]:
        """
        Calculate Kling-Gupta efficiency (2009 version) and its components.
        
        This is the original formulation from Kling et al. (2009) where alpha is the
        ratio of standard deviations.
        
        Returns:
            Tuple[float, float, float, float]: (KGE value, r component, alpha component, beta component)
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        alpha = _safe_divide(std_pred, std_obs)
        beta = self._over_obs_mean(self.pred_mean)
        kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        return kge, r, alpha, beta

    @MetricRegistry.register("Modified Kling-Gupta Efficiency", "KGE2012", "Kling-Gupta Efficiency (2012 version)")
    def modified_kling_gupta_efficiency(self) -> Tuple[float, float, float, float]:
        """
        Calculate Modified Kling-Gupta efficiency (2012 version) and its components.
        https://doi.org/10.1016/j.jhydrol.2012.01.011
        
        This is the modified formulation from Gupta et al. (2012) where alpha is the
        ratio of coefficients of variation (CV) instead of standard deviations.
        
        Formula:
            r = Pearson correlation coefficient
            alpha = CV(predictions) / CV(observations) = (std_pred / mean_pred) / (std_obs / mean_obs)
            beta = mean(predictions) / mean(observations)
            KGE = 1 - sqrt((r - 1)² + (alpha - 1)² + (beta - 1)²)
        
        Returns:
            Tuple[float, float, float, float]: (KGE value, r component, alpha component, beta component)
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        # Alpha is ratio of coefficients of variation (CV)
        cv_pred = np.nan if self._pred_mean_is_zero else std_pred / self.pred_mean
        cv_obs = self._over_obs_mean(std_obs)
        alpha = _safe_divide(cv_pred, cv_obs)
        beta = self._over_obs_mean(self.pred_mean)
        kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
        return kge, r, alpha, beta

    @MetricRegistry.register("Kling-Gupta Efficiency Double Prime", "KGEdp", "Kling-Gupta Efficiency (Tang et al. 2021)")
    def kling_gupta_efficiency_double_prime(self) -> Tuple[float, float, float, float]:
        """
        Calculate Kling-Gupta Efficiency double prime (KGE'') by Tang et al. (2021).
        https://journals.ametsoc.org/view/journals/clim/34/16/JCLI-D-21-0067.1.xml
        
        This variant uses a normalized bias ratio instead of the mean ratio, which makes
        it more robust when mean values are close to zero.
        
        Formula:
            r = Pearson correlation coefficient
            alpha = std(predictions) / std(observations)
            beta_n = (mean(predictions) - mean(observations)) / std(observations)
            KGE'' = 1 - sqrt((r - 1)² + (alpha - 1)² + beta_n²)
        
        Note: beta_n is squared directly (not (beta_n - 1)²) because it's a normalized
        difference rather than a ratio.
        
        Returns:
            Tuple[float, float, float, float]: (KGE'' value, r component, alpha component, beta_n component)
        """
        std_obs = self._obs_std
        std_pred = self._pred_std
        r = self._pearson_r
        alpha = _safe_divide(std_pred, std_obs)
        # Normalized bias: (mean_pred - mean_obs) / std_obs
        beta_n = _safe_divide(self.pred_mean - self.obs_mean, std_obs)
        # Note: beta_n is squared directly, not (beta_n - 1)²
        kge_dp = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta_n ** 2)
        return kge_dp, r, alpha, beta_n

    @MetricRegistry.register("Diagnostic Efficiency", "DE", "Diagnostic Efficiency (Schwemmle et al. 2021)")
    def diagnostic_efficiency(self) -> Tuple[float, float, float, float]:
        """
        Calculate Diagnostic Efficiency (DE) by Schwemmle et al. (2021).
        https://doi.org/10.5194/hess-25-2187-2021
        
        DE decomposes model errors into three distinct components to provide diagnostic
        insights into model performance:
        
        1. Constant Error (B_rel_mean): Systematic bias calculated on Flow Duration Curve
        2. Dynamic Error (B_area): Variability discrepancies after removing constant error
        3. Timing Error (r): Temporal misalignments via correlation on original time series
        
        Formula:
            DE = sqrt(B_rel_mean² + B_area² + (r - 1)²)
        
        Schwemmle et al. (2021, Hydrol. Earth Syst. Sci. 25:2187-2198,
        doi:10.5194/hess-25-2187-2021, eq 1-6). Range = [0, +inf). Best value
        is 0. Lower values are better.

        Note: eq 3 applies to perennial streamflow and gives no rule for zero
        flows. This library drops pairs whose observation is 0 or less before it
        builds the flow duration curves.
        
        Returns:
            Tuple[float, float, float, float]: (DE, r, B_area, B_rel_mean)
        """
        obs = self.observations
        sim = self.predictions
        
        # --- 1. Timing Error (r) ---
        # Check for constant arrays (zero variance)
        if self._obs_std == 0 or self._pred_std == 0:
            r = np.nan
        else:
            r = self._pearson_r
        
        # --- Pre-processing: Remove zeros before FDC construction ---
        valid = obs > 0
        if np.sum(valid) < 2:
            return np.nan, r, np.nan, np.nan
        
        obs_valid = obs[valid]
        sim_valid = sim[valid]
        
        # Sort independently in descending order for FDC
        obs_fdc = np.sort(obs_valid)[::-1]
        sim_fdc = np.sort(sim_valid)[::-1]
        
        # --- 2. Constant Error (B_rel_mean) ---
        # B_rel(i) = (Qsim(i) - Qobs(i)) / Qobs(i)
        b_rel = (sim_fdc - obs_fdc) / obs_fdc
        b_rel_mean = np.mean(b_rel)
        
        # --- 3. Dynamic Error (B_area) ---
        # Residual bias after removing constant error
        b_res = b_rel - b_rel_mean
        
        # Integrate using trapezoidal rule over normalized domain [0, 1]
        n = len(b_res)
        exceedance_prob = np.linspace(0, 1, n)
        integrate = getattr(np, "trapezoid", None) or np.trapz
        b_area = integrate(np.abs(b_res), exceedance_prob)
        
        # --- Final Calculation ---
        de = np.sqrt(b_rel_mean**2 + b_area**2 + (r - 1)**2)
        
        return de, r, b_area, b_rel_mean

    @MetricRegistry.register("Liu Model Efficiency", "LME", "Liu Model Efficiency (Liu 2020)")
    def liu_model_efficiency(self) -> Tuple[float, float, float, float, float]:
        """
        Calculate Liu Model Efficiency (LME) by Liu (2020).
        https://www.sciencedirect.com/science/article/pii/S0022169420309483
        
        LME is a performance criterion that combines correlation and variability into
        a single slope term, providing a more integrated assessment of model performance.
        
        Formula:
            r = Pearson correlation coefficient
            alpha = std(predictions) / std(observations)  (variability ratio)
            beta = mean(predictions) / mean(observations)  (bias ratio)
            slope_term = r * alpha  (regression slope)
            LME = 1 - sqrt((r*alpha - 1)² + (beta - 1)²)
        
        The key difference from KGE is that LME uses the combined term (r*alpha)
        instead of separate r and alpha terms. This slope_term represents the slope
        of the regression line and combines both correlation and variability.
        
        Range: (-∞, 1]
        Perfect score: 1
        
        Returns:
            Tuple[float, float, float, float, float]: (LME value, r component, alpha component, beta component, slope_term component)
        """
        r = self._pearson_r
        
        # Beta (Bias ratio) and alpha (variability ratio); NaN when undefined
        beta = self._over_obs_mean(self.pred_mean)
        alpha = _safe_divide(self._pred_std, self._obs_std)
        
        # Slope Term (r * alpha)
        # This represents the slope of the regression line (sim = k * obs + c)
        slope_term = r * alpha
        
        # LME Calculation
        # LME = 1 - sqrt((r*alpha - 1)² + (beta - 1)²)
        # We use Euclidean distance of the components from the ideal point (1, 1)
        euclidean_dist = np.sqrt((slope_term - 1) ** 2 + (beta - 1) ** 2)
        lme = 1 - euclidean_dist
        
        return lme, r, alpha, beta, slope_term

    @MetricRegistry.register("Least-squares Combined Efficiency", "LCEf", "Least-squares Combined Efficiency (Lee & Choi 2022)")
    def least_squares_combined_efficiency(self) -> Tuple[float, float, float, float, float, float]:
        """
        Calculate Least-squares Combined Efficiency (LCEf) by Lee & Choi (2022).
        
        LCEf is a rebalanced performance criterion that considers both forward and
        inverse regression slopes, providing a more symmetric evaluation of model performance.
        
        Formula:
            r = Pearson correlation coefficient
            alpha = std(predictions) / std(observations)  (variability ratio)
            beta = mean(predictions) / mean(observations)  (bias ratio)
            slope_1 = r * alpha  (Sim vs Obs slope)
            slope_2 = r / alpha  (Obs vs Sim slope term)
            LCEf = 1 - sqrt((r*alpha - 1)² + (r/alpha - 1)² + (beta - 1)²)
        
        The key difference from LME is that LCEf includes both forward (r*alpha) and
        inverse (r/alpha) slope terms, making it symmetric and more balanced.
        
        Range: (-∞, 1]
        Perfect score: 1
        
        Returns:
            Tuple[float, float, float, float, float, float]: (LCEf value, r component, alpha component, beta component, slope_1 component, slope_2 component)
        """
        r = self._pearson_r
        
        # Beta (Bias ratio) and alpha (variability ratio); NaN when undefined
        beta = self._over_obs_mean(self.pred_mean)
        alpha = _safe_divide(self._pred_std, self._obs_std)
        
        # Slope Terms
        slope_1 = r * alpha  # Sim vs Obs slope
        slope_2 = _safe_divide(r, alpha)  # Obs vs Sim slope term (NaN for flat simulation)
        
        # LCEf = 1 - Euclidean distance of components from (1, 1, 1)
        euclidean_dist = np.sqrt(
            (slope_1 - 1) ** 2 +
            (slope_2 - 1) ** 2 +
            (beta - 1) ** 2
        )
        lcef = 1 - euclidean_dist
        
        return lcef, r, alpha, beta, slope_1, slope_2

    @MetricRegistry.register("Willmott's Index of Agreement", "WIA", "Willmott's Index of Agreement")
    def willmotts_index_of_agreement(self) -> float:
        """Calculate Willmott's index of agreement."""
        numerator = bn.nansum((self.predictions - self.observations) ** 2)
        denominator = bn.nansum((np.abs(self.predictions - self.obs_mean) + 
                               np.abs(self.observations - self.obs_mean)) ** 2)
        return 1 - _safe_divide(numerator, denominator)

    @MetricRegistry.register("Refined Index of Agreement", "WIAr", "Refined Index of Agreement (Willmott et al. 2012)")
    def refined_index_of_agreement(self) -> float:
        """
        Calculate Refined Index of Agreement (dr) by Willmott et al. (2012).
        
        Reference: Willmott, C.J., Robeson, S.M. and Matsuura, K. (2012). 
        A refined index of model performance. International Journal of climatology, 
        32(13), pp.2088-2094. doi:10.1002/joc.2419
        
        In contrast to the original Index of Agreement (d), which ranges from 0 to 1.0,
        the Refined Index of Agreement (dr) is bounded by -1.0 and 1.0. The closer to 1
        the better the performance of the model. The A > B branch is B / A - 1
        (Willmott et al. 2012, eq 5).

        Formula:
            A = sum(|predictions - observations|)
            B = c * sum(|observations - mean_obs|)  where c = 2
            if A <= B: dr = 1 - A / B
            else: dr = B / A - 1
        
        Range: [-1.0, 1.0]
        Perfect score: 1.0
        
        Returns:
            float: Refined Index of Agreement (dr)
        """
        # Mean of observed values
        Om = self.obs_mean
        
        # Constant 'c' value
        c = 2
        
        # Components of the formula
        A = bn.nansum(np.abs(self.predictions - self.observations))
        B = c * bn.nansum(np.abs(self.observations - Om))
        
        if A <= B:
            dr = 1 - _safe_divide(A, B)
        else:
            dr = _safe_divide(B, A) - 1
        
        return dr

    @MetricRegistry.register("Legates Coefficient of Efficiency", "LCE", "Legates Coefficient of Efficiency")
    def legates_coefficient_of_efficiency(self) -> float:
        """Calculate Legates coefficient of efficiency."""
        numerator = bn.nansum(np.abs(self.predictions - self.observations))
        denominator = bn.nansum(np.abs(self.observations - self.obs_mean))
        return 1 - _safe_divide(numerator, denominator)

    @MetricRegistry.register("Kolmogorov-Smirnov Test Integral", "KSI", "Measure of distribution similarity")
    def ksi(self, normed: bool = True) -> float:
        """
        Calculate Kolmogorov-Smirnov Test Integral (KSI).
        
        Formula: KSI = sum(D * dx) with D(x) = |F_obs(x) - F_pred(x)| on the
        pooled grid. normed=True returns 100 * KSI / Ac with
        Ac = 1.63 / sqrt(N) * (x_max - x_min) (Gueymard 2014 eqs 12-14, in
        percent). normed=False returns the raw area in data units.

        Range = [0, inf). Best value is 0.

        Sources: Espinar et al. 2009, Solar Energy 83:118-125,
        doi:10.1016/j.solener.2008.07.009. Gueymard 2014, Renew. Sustain.
        Energy Rev. 39:1024-1034, doi:10.1016/j.rser.2014.07.117.

        Args:
            normed: If True, return the normalized KSI [%]
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        ecdf_obs = self._ecdf_obs
        ecdf_fx = self._ecdf_pred

        x = np.unique(np.concatenate((self.observations, self.predictions)))
        y_o = ecdf_obs(x)
        y_f = ecdf_fx(x)

        D = np.abs(y_o - y_f)
        ksi = np.sum(D[:-1] * np.diff(x))

        if normed:
            Vc = _safe_divide(1.63, np.sqrt(len(self.observations)))
            a_critical = Vc * (x.max() - x.min())
            return 100 * _safe_divide(ksi, a_critical)
        return ksi

    @MetricRegistry.register("Percentage of Histogram Intersection", "PHI", "Histogram-overlap distribution similarity")
    def phi(self, n_bins: int = 10) -> float:
        """Return normalized histogram intersection as a fraction in [0, 1]."""
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        edges = _bin_edges(np.concatenate((self.predictions, self.observations)), n_bins)
        pred_counts, _ = np.histogram(self.predictions, bins=edges)
        obs_counts, _ = np.histogram(self.observations, bins=edges)
        pred_probability = pred_counts / pred_counts.sum()
        obs_probability = obs_counts / obs_counts.sum()
        return float(np.sum(np.minimum(pred_probability, obs_probability)))

    @staticmethod
    def _shannon_entropy(data: np.ndarray, edges: np.ndarray) -> float:
        counts, _ = np.histogram(data, bins=edges)
        probabilities = counts / counts.sum()
        probabilities = probabilities[probabilities > 0]
        return float(-np.sum(probabilities * np.log(probabilities)))

    @MetricRegistry.register("Scaled and Unscaled Shannon Entropy Difference", "SUSE", "Entropy-based variability similarity")
    def suse(self, n_bins: int = 10) -> float:
        """Return the maximum scaled or unscaled Shannon entropy difference."""
        _reject_complex(n_bins, "n_bins")
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
            raise _ArgumentError("n_bins must be an integer >= 1")
        common = _bin_edges(np.concatenate((self.predictions, self.observations)), n_bins)
        scaled = abs(self._shannon_entropy(self.predictions, common) - self._shannon_entropy(self.observations, common))
        pred_edges = _bin_edges(self.predictions, n_bins)
        obs_edges = _bin_edges(self.observations, n_bins)
        unscaled = abs(self._shannon_entropy(self.predictions, pred_edges) - self._shannon_entropy(self.observations, obs_edges))
        return float(max(scaled, unscaled))

    @MetricRegistry.register("OVER Statistic", "OVER", "KSI area above the critical value")
    def over_metric(self, normed: bool = True) -> float:
        """
        Calculate the OVER statistic.

        Formula: with D(x) = |F_obs(x) - F_pred(x)| on the pooled grid and
        Vc = 1.63 / sqrt(N), OVER = sum(max(D - Vc, 0) * dx).
        normed=True returns 100 * OVER / Ac with Ac = Vc * (x_max - x_min)
        (Gueymard 2014 eq 15, in percent). normed=False returns the raw area
        in data units (the Solar Forecast Arbiter form).

        OVER does not measure over-estimation. It measures where the gap
        between the two distributions exceeds the Kolmogorov-Smirnov critical
        value 1.63 / sqrt(N).

        Range = [0, inf). Best value is 0.

        Sources: Espinar et al. 2009, Solar Energy 83:118-125,
        doi:10.1016/j.solener.2008.07.009. Gueymard 2014, Renew. Sustain.
        Energy Rev. 39:1024-1034, doi:10.1016/j.rser.2014.07.117.
        Solar Forecast Arbiter core 1.0.1 (MIT), metrics/deterministic.py.

        Args:
            normed: If True, return the normalized OVER [%]
        """
        _reject_complex(normed, "normed")
        if not isinstance(normed, (bool, np.bool_)):
            raise _ArgumentError("normed must be a bool")
        ecdf_obs = self._ecdf_obs
        ecdf_fx = self._ecdf_pred

        x = np.unique(np.concatenate((self.observations, self.predictions)))
        D = np.abs(ecdf_obs(x) - ecdf_fx(x))
        Vc = 1.63 / np.sqrt(len(self.observations))
        Dstar = np.where(D > Vc, D - Vc, 0.0)
        over = np.sum(Dstar[:-1] * np.diff(x))

        if normed:
            a_critical = Vc * (x.max() - x.min())
            if a_critical == 0:
                raise _Undefined("all values are equal, so the critical area is 0")
            return 100 * over / a_critical
        return over

    @MetricRegistry.register("Interquartile Range", "IQR", "Measure of statistical dispersion")
    def IQR(self) -> float:
        """Calculate Interquartile Range."""
        return np.percentile(self.observations, 75) - np.percentile(self.observations, 25)

    @MetricRegistry.register("Standard Deviation", "STD", "Measure of data spread")
    def STD(self) -> float:
        """Calculate Standard Deviation."""
        return self._obs_std

    @MetricRegistry.register("Normalized Error Skewness", "nESkew", "Skewness of normalized error (Correndo et al. 2021)")
    def normalized_error_skewness(self) -> float:
        """Calculate skewness of the normalized error."""
        ne = self._usable_normalized_error(3)
        if ne is None:
            return np.nan
        return scipy_skew(ne, bias=False)

    @MetricRegistry.register("Normalized Error Kurtosis", "nEKurt", "Kurtosis of normalized error (Correndo et al. 2021)")
    def normalized_error_kurtosis(self) -> float:
        """Calculate kurtosis of the normalized error."""
        ne = self._usable_normalized_error(4)
        if ne is None:
            return np.nan
        return scipy_kurtosis(ne, fisher=True, bias=False)

    def _usable_normalized_error(self, min_points: int) -> Optional[np.ndarray]:
        """Finite normalized errors, or None when shape statistics are undefined."""
        ne = self._normalized_error()
        if ne is None:
            return None
        ne = ne[np.isfinite(ne)]
        if len(ne) < min_points:
            return None
        center = _mean(ne)
        if _std(ne, center) <= len(ne) * _EPS * abs(center):
            return None  # constant normalized errors: shape statistics are noise
        return ne

    def msd(self) -> float:
        """Calculate Mean Square Deviation. Available through msd_decomposition()."""
        return bn.nanmean(self.diff ** 2)

    def sb(self) -> float:
        """Calculate Systematic Bias. Available through msd_decomposition()."""
        return bn.nanmean(self.diff) ** 2

    @MetricRegistry.register("Mean Bias Factor", "MBF", "Ratio of mean prediction to mean observation")
    def mean_bias_factor(self) -> float:
        """Return mean prediction divided by mean observation."""
        return self._mean_bias_factor_value()

    @MetricRegistry.register("Relative Mean Bias Factor", "RMBF", "Absolute deviation of MBF from one")
    def relative_mean_bias_factor(self) -> float:
        """Return the absolute deviation of MBF from one.

        Shares its engine with RNMBF (same formula; differs only in the sign rule: RMBF requires positive means).
        """
        return self._mean_bias_factor_deviation(positive_means=True)

    def _nmbf_value(self) -> float:
        """Return NMBF by Gustafson and Yu (2012) eq 4 from the two means."""
        m, o = self.pred_mean, self.obs_mean
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        if self._pred_mean_is_zero:
            raise _Undefined("the prediction mean is 0")
        if m * o < 0:
            raise _Undefined("the prediction and observation means have different signs")
        if abs(m) >= abs(o):
            return abs(m) / abs(o) - 1
        return 1 - abs(o) / abs(m)

    @MetricRegistry.register("Normalized Mean Bias Factor", "NMBF", "Measure of bias factor")
    def nmbf(self) -> float:
        """
        Calculate Normalized Mean Bias Factor (NMBF).

        With M the mean prediction and O the mean observation
        (Gustafson and Yu 2012, Atmos. Sci. Lett. 13:262-267, doi:10.1002/asl.393, eq 4):
            |M| >= |O|, same sign: |M| / |O| - 1
            |M| <  |O|, same sign: 1 - |O| / |M|
        Undefined when the signs differ or the divisor mean is 0.
        Equal to Yu et al. (2006) eq 3 for positive means.

        Range = (-inf, inf). Best value is 0.
        """
        return self._nmbf_value()

    @MetricRegistry.register("Relative Normalized Mean Bias Factor", "RNMBF", "Measure of relative bias factor")
    def rnmbf(self) -> float:
        """
        Calculate Relative Normalized Mean Bias Factor (RNMBF).

        Formula: RNMBF = |mean(pred) / mean(obs) - 1|

        No published source defines this metric. It equals RMBF without the
        positive-mean requirement. Undefined when the observation mean is 0.

        Shares its engine with RMBF (same formula; differs only in the sign rule: RNMBF has no positive-mean requirement).

        Range = [0, inf). Best value is 0.
        """
        return self._mean_bias_factor_deviation(positive_means=False)

    @MetricRegistry.register("Combined Performance Index", "CPI", "Overall performance measure")
    def cpi(self) -> float:
        """
        Calculate Combined Performance Index.
        
        Formula: CPI = (KSI + OVER + 2*RMSE) / 4, with KSI and OVER raw
        (normed=False) and RMSE, all in data units. This is the Solar
        Forecast Arbiter form (core 1.0.1). Gueymard 2014 eq 16 is the
        published all-percent version, where every term is a percentage.

        Where:
            KSI: Kolmogorov-Smirnov Test Integral
            OVER: OVER statistic (KSI area above the critical value)
            RMSE: Root Mean Squared Error

        Range = [0, inf). Best value is 0.
        """
        ksi_val = self.ksi(normed=False)
        over_val = self.over_metric(normed=False)
        rmse_val = self.root_mean_squared_error()
        return (ksi_val + over_val + 2 * rmse_val) / 4

    @MetricRegistry.register("Relative Euclidean Distance", "RED", "Measure of relative distance")
    def red(self) -> float:
        """Calculate Relative Euclidean Distance."""
        safe_obs = np.where(self.observations == 0, np.nan, self.observations)
        return np.sqrt(bn.nanmean((self.diff / safe_obs) ** 2))

    @MetricRegistry.register("Figure of Merit", "FoM", "Measure of model performance")
    def figure_of_merit(self) -> float:
        """Calculate Figure of Merit."""
        Aov = np.minimum(self.observations, self.predictions)
        Afn = np.maximum(self.observations - Aov, 0)
        Afp = np.maximum(self.predictions - Aov, 0)

        Aov_sum = bn.nansum(Aov)
        Afn_sum = bn.nansum(Afn)
        Afp_sum = bn.nansum(Afp)

        return 100 * _safe_divide(Aov_sum, Aov_sum + Afn_sum + Afp_sum)

    def nu(self) -> float:
        """Calculate Non-uniformity. Available through msd_decomposition()."""
        b1, _ = self.linear_regression()
        return (1 - b1) ** 2 * self._pred_var

    def lc(self) -> float:
        """Calculate Lack of Correlation. Available through msd_decomposition()."""
        _, r2 = self.linear_regression()
        return (1 - r2) * self._obs_var

    @MetricRegistry.register("MSD Decomposition", "MSDdec", "Mean Square Deviation decomposition (Gauche)")
    def msd_decomposition(self) -> Tuple[float, float, float, float]:
        """
        Calculate the Mean Square Deviation (MSD) decomposition from Gauche.
        Gauch, H. G., Hwang, J. T. G., & Fick, G. W. (2003). Model evaluation by comparison of model-based predictions and measured values. Agronomy Journal, 95(6), 1442–1446. 
        https://doi.org/10.2134/agronj2003.1442↩︎

        MSD can be decomposed into three additive components:
            MSD = SB + NU + LC
        where:
            SB: Systematic Bias component
            NU: Non-uniformity component
            LC: Lack of Correlation component

        Returns:
            Tuple[float, float, float, float]: (MSD, SB, NU, LC)
        """
        total_msd = self.msd()
        sb_component = self.sb()
        nu_component = self.nu()
        lc_component = self.lc()
        return total_msd, sb_component, nu_component, lc_component

    @MetricRegistry.register("Skill Score vs Climatology", "SS", "Skill score against climatology")
    def skill_score_against_climatology(self) -> float:
        """Calculate skill score against climatology.

        Shares its engine with NSE and EC (same formula; differs only in name).
        """
        return self._skill_vs_mean_baseline()

    @MetricRegistry.register("Anderson-Darling Distance", "AD", "Two-sample Anderson-Darling rank statistic (Scholz and Stephens 1987)")
    def anderson_darling_distance(self) -> float:
        """
        Calculate the two-sample Anderson-Darling rank statistic A2akN.

        Formula (Scholz and Stephens 1987, eq 7, with k = 2 samples, the
        observations and the predictions): with the pooled values sorted, and
        z*_j the distinct pooled values, l_j the count of pooled values equal
        to z*_j, and B_j = (number of pooled values below z*_j) + l_j / 2,

            A2 = (N - 1) / N * sum_i (1 / n_i) * sum_j (l_j / N)
                 * (N * M_ij - n_i * B_j)^2 / (B_j * (N - B_j) - N * l_j / 4)

        where N is the pooled count, n_i the size of sample i, and M_ij the
        count of sample i below z*_j plus half the count equal to z*_j. This is
        the midrank form, the tie handling that scipy uses by default.

        The result is the unstandardized rank statistic. It depends only on
        the ordering of the pooled values, and it compares the two
        distributions, not the pairs, so it is symmetric in the two samples.
        scipy.stats.anderson_ksamp reports the standardized
        T = (A2 - (k - 1)) / sigma_N, which can be negative; this method
        returns A2 itself.

        Range = [0, inf). Best value is 0 (identical samples).

        The earlier formula weighted only by the observation ECDF and added a
        1e-10 stabilizer; it came from no published source.

        Sources: Scholz and Stephens 1987, J. Am. Stat. Assoc. 82:918-924,
        doi:10.1080/01621459.1987.10478517. Computing form follows
        scipy.stats.anderson_ksamp (BSD-3-Clause), _anderson_ksamp_midrank.
        """
        return _ad_ksamp([self.observations, self.predictions], midrank=True)

    @MetricRegistry.register("Kullback-Leibler Divergence", "KLD", "Kullback-Leibler divergence")
    def kullback_leibler_divergence(self) -> float:
        """Calculate Kullback-Leibler divergence."""
        from scipy.special import rel_entr
    
        pred = self.predictions.copy()
        obs = self.observations.copy()
    
        # Convert to probability distributions
        pred = np.abs(pred)
        obs = np.abs(obs)
        
        pred_total = bn.nansum(pred)
        obs_total = bn.nansum(obs)
        if pred_total == 0 or obs_total == 0 or not np.isfinite(pred_total * obs_total):
            return np.nan
        pred = pred / pred_total
        obs = obs / obs_total
    
        return bn.nansum(rel_entr(np.abs(obs), pred))

    @MetricRegistry.register("Mean Percentage Error", "MPE", "Mean percentage error")
    def mean_percentage_error(self) -> float:
        """Calculate mean percentage error.

        Shares its engine with MNB (same formula; differs only in scale, 100 versus 1).
        """
        return self._mean_percentage_error(scale=100)

    @MetricRegistry.register("Mean Absolute Percentage Error", "MAPE", "Mean absolute percentage error")
    def mean_absolute_percentage_error(self) -> float:
        """Calculate mean absolute percentage error.

        Shares its engine with RE (same formula; differs only in scale, 100 versus 1).
        """
        return self._mean_absolute_percentage_error(scale=100)

    @MetricRegistry.register("Symmetric Mean Absolute Percentage Error", "sMAPE", "Symmetric mean absolute percentage error")
    def symmetric_mean_absolute_percentage_error(self) -> float:
        """Calculate symmetric mean absolute percentage error."""
        denom = (np.abs(self.observations) + np.abs(self.predictions)) / 2
        safe_denom = np.where(denom == 0, np.nan, denom)
        return 100 * bn.nanmean(np.abs(self.predictions - self.observations) / safe_denom)

    @MetricRegistry.register("Continuous Ranked Probability Score", "CRPS", "Continuous ranked probability score")
    def continuous_ranked_probability_score(self) -> float:
        """
        Calculate Continuous Ranked Probability Score (CRPS).
        
        CRPS is a proper scoring rule for evaluating probabilistic forecasts. It measures the
        difference between the predicted and observed cumulative distribution functions.
        Best possible score is 0.0, smaller value is better. Range = [0, +inf)
        
        For deterministic forecasts, CRPS reduces to the mean absolute error.
        Shares its engine with MAE (same formula; differs only in name).
        
        Returns:
            float: CRPS value
        """
        return self._mean_absolute_error_value()

    @MetricRegistry.register("Trend Accuracy", "TAcc", "Trend accuracy")
    def trend_accuracy(self) -> float:
        """Calculate trend accuracy."""
        if self._n_dropped:
            warnings.warn(
                f"TAcc skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            raise _Undefined("there are fewer than 2 points")
        index = np.arange(self.N) - (self.N - 1) / 2.0
        spread = np.sum(index * index)
        obs_trend = np.sum(index * (self.observations - self.obs_mean)) / spread
        pred_trend = np.sum(index * (self.predictions - self.pred_mean)) / spread
        if obs_trend == 0:
            raise _Undefined("the observations have a flat trend")
        return 1 - abs(obs_trend - pred_trend) / abs(obs_trend)

    @MetricRegistry.register("Theil's Inequality Coefficient", "U2", "Theil's U2 coefficient")
    def theils_u2(self) -> float:
        """
        Calculate Theil's Inequality Coefficient (U2).

        U2 = RMSE / sqrt(mean(observation^2))
        """
        rmse = self.root_mean_squared_error()
        obs_rms = np.sqrt(bn.nanmean(self.observations ** 2))
        if obs_rms == 0 or np.isnan(obs_rms):
            return np.nan
        return rmse / obs_rms

    @MetricRegistry.register("Berry-Mielke Index", "BM", "Berry & Mielke's agreement score")
    def berry_mielke_score(self, c: float = 2.0) -> float:
        """
        Calculate Berry and Mielke's agreement index.

        delta = n^-1 * Σ |F_i - A_i|
        mu    = (c / n^2) * Σ Σ |F_j - A_i|
        R     = 1 - delta / mu

        Args:
            c: Scaling constant (default=2) balancing numerator and denominator.
        """
        _reject_complex(c, "c")
        if isinstance(c, (bool, np.bool_)) or not np.isscalar(c) or isinstance(c, str) \
                or not np.isfinite(c) or c <= 0:
            raise _ArgumentError("c must be finite and > 0")
        if self.N == 0:
            return np.nan

        delta = bn.nanmean(np.abs(self.predictions - self.observations))
        pairwise = np.abs(np.subtract.outer(self.predictions, self.observations))
        mu = (c / (self.N ** 2)) * np.nansum(pairwise)

        if mu == 0 or np.isnan(mu):
            return np.nan
        return 1 - (delta / mu)

    @MetricRegistry.register("Distance Correlation", "dCor", "Distance correlation (Székely et al. 2007)")
    def distance_correlation(self) -> float:
        """
        Calculate the distance correlation between predictions and observations.

        Distance correlation detects both linear and non-linear associations.

        References:
            - Székely, G. J., Rizzo, M. L., & Bakirov, N. K. (2007).
              Measuring and testing dependence by correlation of distances.
              Annals of Statistics, 35(6), 2769–2794.
            - Rizzo, M. L., & Székely, G. J. (2022). Energy statistics for
              independent variables. Statistics & Probability Letters.

        Returns:
            float: Distance correlation in [0, 1]. 0 implies independence,
                   1 implies perfect dependence.
        """
        if self.N < 2:
            return np.nan

        obs = self.observations[:, None]
        preds = self.predictions[:, None]

        # Compute pairwise Euclidean distance matrices
        a = squareform(pdist(obs, metric="euclidean"))
        b = squareform(pdist(preds, metric="euclidean"))

        # Double centering
        mu_a = np.mean(a)
        mu_b = np.mean(b)
        mu_a_row = np.mean(a, axis=1)
        mu_b_row = np.mean(b, axis=1)

        A = a - mu_a_row[:, None] - mu_a_row[None, :] + mu_a
        B = b - mu_b_row[:, None] - mu_b_row[None, :] + mu_b

        # Distance covariance components
        dcov2_xy = max(np.mean(A * B), 0.0)
        dcov2_xx = max(np.mean(A * A), 0.0)
        dcov2_yy = max(np.mean(B * B), 0.0)

        if dcov2_xx == 0 or dcov2_yy == 0:
            return np.nan

        dcov_xy = np.sqrt(dcov2_xy)
        dcov_xx = np.sqrt(dcov2_xx)
        dcov_yy = np.sqrt(dcov2_yy)

        return dcov_xy / np.sqrt(dcov_xx * dcov_yy)

    @MetricRegistry.register("Duveiller Agreement Coefficient", "lambda", "Symmetric agreement coefficient (Duveiller et al. 2016)")
    def duveiller_agreement_coefficient(self) -> float:
        """
        Calculate Duveiller's agreement coefficient (lambda).

        Reference:
            Duveiller, G., Fasbender, D., & Meroni, M. (2016).
            Revisiting the concept of a symmetric index of agreement for continuous datasets.
            Scientific Reports, 6, 19401. https://doi.org/10.1038/srep19401

        Formula (eqs 13 to 15, per-n form):
            lambda = 1 - MSE / (Var(obs) + Var(pred) + MBE^2 + kappa)
            kappa = 0 if r >= 0, otherwise 2 * |Cov(obs, pred)|

        Where:
            MSE = mean squared error between predictions and observations
            Var(obs), Var(pred) and Cov are population moments (means of products of deviations)
            MBE = mean(obs) - mean(pred) (mean bias error)
            r >= 0 is decided by the sign of the covariance, which gives the same answer
            whenever r is defined (r is NaN for a constant series, where Cov is 0).

        When Cov < 0, MSE = Var(obs) + Var(pred) + MBE^2 - 2 Cov = Var(obs) + Var(pred)
        + MBE^2 + kappa, so the numerator equals the denominator and lambda is exactly 0.
        When Cov >= 0, kappa = 0 and lambda equals Lin's CCC (LCCC).
        Shares its engine with LCCC (same formula; differs in the kappa term for a negative covariance, and at a zero denominator lambda gives 1 and LCCC gives NaN).

        Range = [0, 1]. Best value is 1. Bigger is better. Before 0.2.0 kappa was
        missing, so the value equaled LCCC and could be negative.

        Returns:
            float: Duveiller's agreement coefficient in [0, 1], where 1 indicates perfect agreement.
        """
        return self._concordance(kappa=True)

    @MetricRegistry.register("Inter-Quartile RMSE", "iqRMSE", "Inter-Quartile Root Mean Squared Error")
    def interquartile_rmse(self) -> float:
        """
        Calculate the inter-quartile Root Mean Squared Error (iqRMSE).

        iqRMSE normalizes RMSE by the inter-quartile range (IQR) of observations.
        Reference: Correndo et al., metrica package (https://adriancorrendo.github.io/metrica/).

        Returns:
            float: iqRMSE value. Lower is better.
        """
        rmse = self.root_mean_squared_error()
        q75 = np.percentile(self.observations, 75)
        q25 = np.percentile(self.observations, 25)
        iqr = q75 - q25
        if iqr == 0:
            raise _Undefined("the IQR of the observations is 0")
        return rmse / iqr

    @MetricRegistry.register("SMA Regression Metrics", "SMA", "SMA regression and error decomposition (Correndo et al. 2021)")
    def sma_metrics(self) -> Tuple[float, float, float, float, float, float, float]:
        """
        Calculate SMA regression parameters and MSE decomposition (MLA/MLP).

        Reference:
            Correndo et al. (2021). https://doi.org/10.1016/j.agsy.2021.103194

        Returns:
            Tuple containing:
                - smaslope: SMA slope
                - smaintercept: SMA intercept
                - mse: Mean Squared Error
                - mla: Mean Lack of Accuracy (systematic error)
                - mlp: Mean Lack of Precision (unsystematic error)
                - pla_percent: Percentage contribution of MLA
                - plp_percent: Percentage contribution of MLP
        """
        mean_obs = self.obs_mean
        mean_sim = self.pred_mean

        std_obs = self._obs_std
        std_sim = self._pred_std

        r = self._pearson_r
        if np.isnan(r) or std_obs == 0:
            slope_sma = np.nan
        else:
            slope_sma = np.sign(r) * (std_sim / std_obs)
        intercept_sma = mean_sim - (slope_sma * mean_obs)

        mse = bn.nanmean(self.diff ** 2)
        mla = (mean_sim - mean_obs) ** 2 + (std_sim - std_obs) ** 2
        mlp = 2 * std_sim * std_obs * (1 - r)

        if mse == 0:
            pla = 0.0
            plp = 0.0
        else:
            pla = (mla / mse) * 100
            plp = (mlp / mse) * 100

        return slope_sma, intercept_sma, mse, mla, mlp, pla, plp

    def linear_regression(self) -> Tuple[float, float]:
        """Perform linear regression of observations on predictions."""
        return self._linreg

    @MetricRegistry.register("Non-parametric KGE", "RNP", "Non-parametric Kling-Gupta efficiency")
    def rnp(self) -> Tuple[float, float, float, float]:
        """
        Calculate non-parametric Kling-Gupta efficiency (RNP).
        
        RNP consists of three components:
        - mean discharge (beta component)
        - normalized flow duration curve (alpha component)
        - Spearman rank correlation (r component)
        
        A perfect fit results in a RNP value of 1.
        
        Returns:
            Tuple[float, float, float, float]: (RNP value, r component, alpha component, beta component)
        """
        # Calculate means
        mean_sim = self.pred_mean
        mean_obs = self.obs_mean
        
        # Calculate normalized flow duration curves (undefined for a zero mean)
        if self._pred_mean_is_zero or self._obs_mean_is_zero:
            rnp_alpha = np.nan
        else:
            fdc_sim = np.sort(self.predictions / (mean_sim * self.N))
            fdc_obs = np.sort(self.observations / (mean_obs * self.N))
            # Calculate alpha component (flow duration curve similarity)
            rnp_alpha = 1 - 0.5 * bn.nansum(np.abs(fdc_sim - fdc_obs))
        
        # Calculate beta component (mean ratio)
        rnp_beta = self._over_obs_mean(mean_sim)
        
        # Calculate r component (Spearman correlation)
        from scipy.stats import spearmanr
        rnp_r = spearmanr(self.predictions, self.observations)[0]
        
        # Calculate RNP value
        rnp = 1 - np.sqrt((rnp_alpha - 1)**2 + (rnp_beta - 1)**2 + (rnp_r - 1)**2)
        
        return rnp, rnp_r, rnp_alpha, rnp_beta

    def _normalized_error(self) -> Optional[np.ndarray]:
        """Return normalized error array nE = (pred - obs) / max(pred)."""
        if hasattr(self, "_normalized_error_cache"):
            return self._normalized_error_cache

        max_pred = bn.nanmax(self.predictions)
        if not np.isfinite(max_pred) or max_pred == 0:
            self._normalized_error_cache = None
            return self._normalized_error_cache

        self._normalized_error_cache = (self.predictions - self.observations) / max_pred
        return self._normalized_error_cache

    @MetricRegistry.register("Taylor Skill Score", "TSS", "Taylor skill score")
    def taylor_skill_score(self) -> float:
        """Calculate Taylor skill score."""
        r = self.correlation_coefficient()
        std_ratio = _safe_divide(self._pred_std, self._obs_std)
        return _safe_divide(
            4 * (1 + r)**4,
            (_safe_divide(1, std_ratio) + std_ratio)**2 * (1 + 1)**4,
        )

    @MetricRegistry.register("Mean Values", "MEAN", "Mean values of observations and predictions")
    def meann(self) -> Tuple[float, float]:
        """Return means of observations and predictions."""
        return self.obs_mean, self.pred_mean

    @MetricRegistry.register("Median Values", "MEDIAN", "Median values of observations and predictions")
    def mediann(self) -> Tuple[float, float]:
        """Return medians of observations and predictions."""
        return bn.nanmedian(self.observations), bn.nanmedian(self.predictions)

    def normed_mean_bias_factor(self) -> Tuple[float, float]:
        """Calculate Normed Mean Bias Factor and Normalized Mean Absolute Error Factor."""
        mage = self.mean_absolute_gross_error()
        if self.pred_mean >= self.obs_mean:
            nmbf = _safe_divide(bn.nansum(self.predictions), bn.nansum(self.observations)) - 1
            nmaef = _safe_divide(mage, self.obs_mean)
        else:
            nmbf = 1 - _safe_divide(bn.nansum(self.observations), bn.nansum(self.predictions))
            nmaef = _safe_divide(mage, self.pred_mean)
        return nmbf, nmaef

    def revised_nmbf(self) -> Tuple[float, float]:
        """Return NMBF and NMAEF from Gustafson and Yu (2012) eq 4 and eq 5.

        NMAEF = sum|M_i - O_i| / |sum O_i| if |M| >= |O|,
        sum|M_i - O_i| / |sum M_i| if |M| < |O|. NaN when the means differ in sign.
        """
        try:
            nmbf = self._nmbf_value()
        except _Undefined:
            return np.nan, np.nan
        sum_abs_error = bn.nansum(np.abs(self.diff))
        if abs(self.pred_mean) >= abs(self.obs_mean):
            divisor = abs(bn.nansum(self.observations))
        else:
            divisor = abs(bn.nansum(self.predictions))
        return nmbf, _safe_divide(sum_abs_error, divisor)

    @MetricRegistry.register("Centered Root Mean Square", "CRMSE", "Centered root mean square error")
    def centered_root_mean_square(self) -> float:
        """Calculate centered (unbiased) root mean square error."""
        return np.sqrt(
            np.mean(
                (
                    (self.predictions - self.pred_mean)
                    - (self.observations - self.obs_mean)
                )
                ** 2
            )
        )

    @MetricRegistry.register("Mean Squared Logarithmic Error", "MSLE", "Mean squared logarithmic error")
    def mean_squared_logarithmic_error(self) -> float:
        """
        Calculate Mean Squared Logarithmic Error (MSLE).
        
        MSLE is similar to MSE but uses the natural logarithm of the predictions and observations.
        This metric is useful when you want to penalize underestimates more than overestimates.
        
        Returns:
            float: The MSLE value
        """
        if np.any(self.predictions < 0) or np.any(self.observations < 0):
            raise _Undefined("some values are negative")
        # Add 1 to avoid log(0)
        log_pred = np.log1p(self.predictions)
        log_obs = np.log1p(self.observations)
        return bn.nanmean((log_pred - log_obs) ** 2)

    @MetricRegistry.register("Normalized Mean Absolute p-Error", "NMAEp", "Lp-norm accuracy normalized by mean observation")
    def nmaep(self, p: float = 1.0) -> float:
        """Return generalized absolute p-error normalized by mean observation."""
        _reject_complex(p, "p")
        if p is None or isinstance(p, str) or not np.isscalar(p):
            raise _ArgumentError("p must be a positive number")
        if isinstance(p, (bool, np.bool_)) or not np.isfinite(p) or p <= 0:
            raise _ArgumentError("p must be finite and > 0")
        if self._obs_mean_is_zero:
            raise _Undefined("the observation mean is 0")
        lp_norm = bn.nanmean(np.abs(self.diff) ** p) ** (1.0 / p)
        return float(lp_norm / np.abs(self.obs_mean))

    @MetricRegistry.register("Gini Coefficient", "Gini", "Gini coefficient for ranking evaluation")
    def gini_coefficient(self) -> float:
        """
        Calculate Gini coefficient for ranking evaluation.
        
        Based on Ben Hamner's implementation:
        https://github.com/benhamner/Metrics/blob/master/MATLAB/metrics/gini.m
        
        The Gini coefficient measures the inequality of a distribution and is commonly
        used in machine learning competitions for ranking problems.
        
        Algorithm:
        1. Sort predictions in descending order
        2. Calculate cumulative population and loss percentages  
        3. Compute area between Lorenz curve and diagonal
        
        Range: [0, 1]
        Perfect score: 1 (maximum inequality/perfect ranking)
        
        Note: Higher values indicate better ranking ability.
        """
        if self.N == 0:
            return np.nan
            
        # Sort by predictions in descending order
        sort_indices = np.argsort(-self.predictions)
        
        population_delta = 1.0 / self.N
        accumulated_population_percentage_sum = 0.0
        accumulated_loss_percentage_sum = 0.0
        score = 0.0
        total_losses = bn.nansum(self.observations)
        
        if _sum_is_zero(self.observations):
            raise _Undefined("the observations sum to 0")
        if not np.isfinite(total_losses):
            raise _Undefined("the observation sum overflows")
            
        for i in range(self.N):
            loc = sort_indices[i]
            accumulated_loss_percentage_sum += self.observations[loc] / total_losses
            accumulated_population_percentage_sum += population_delta
            score += accumulated_loss_percentage_sum - accumulated_population_percentage_sum
            
        return score / self.N

    @MetricRegistry.register("Prediction of Change in Direction", "PCD", "Prediction of Change in Direction")
    def prediction_of_change_in_direction(self) -> float:
        """
        Calculate Prediction of Change in Direction (PCD).
        
        Based on Permetrics implementation:
        https://permetrics.readthedocs.io/en/latest/pages/regression/PCD.html
        
        PCD evaluates how well a model predicts the direction of change in a time series.
        It measures the proportion of times the model correctly predicts whether the 
        target variable will increase or decrease.
        
        Formula: PCD = (1/(n-1)) × ∑[I((f_i - f_{i-1})(y_i - y_{i-1}) > 0)]
        
        Where:
        - f_i is the predicted value at time i
        - y_i is the actual value at time i
        - I(·) is the indicator function (1 if true, 0 if false)
        
        Range: [0, 1]
        Perfect score: 1.0 (bigger is better)
        
        Note: Requires at least 2 data points for calculation.
        """
        if self._n_dropped:
            warnings.warn(
                f"PCD skipped {_points(self._n_dropped)} with NaN or infinite values."
                + self._gap_sentence(),
                MetricWarning,
                stacklevel=2,
            )
        if self.N < 2:
            return np.nan
            
        # Calculate differences between consecutive points
        pred_diff = self.predictions[1:] - self.predictions[:-1]
        obs_diff = self.observations[1:] - self.observations[:-1]
        
        # Check if direction changes match (both positive or both negative)
        # This is equivalent to checking if their product is positive
        direction_matches = (pred_diff * obs_diff) > 0
        
        # Calculate PCD as proportion of correct direction predictions
        return np.sum(direction_matches) / (self.N - 1)

    def _a_index_tolerance(self, tolerance) -> float:
        _reject_complex(tolerance, "tolerance")
        message = "tolerance must be a finite number with 0 < tolerance < 1"
        if isinstance(tolerance, (bool, np.bool_)) \
                or not isinstance(tolerance, (numbers.Real, decimal.Decimal)):
            raise _ArgumentError(message)
        try:
            value = float(tolerance)
        except (TypeError, ValueError, OverflowError):
            raise _ArgumentError(message) from None
        if not np.isfinite(value) or not 0 < value < 1:
            raise _ArgumentError(message)
        return value

    @MetricRegistry.register("A-Index", "AIndex", "Share of points with observation/prediction within 1 +/- tolerance")
    def a_index(self, tolerance: float = 0.20) -> float:
        """
        Calculate the a-index with a chosen tolerance.

        Formula: AIndex = (1/N) * count(1 - t <= obs_i / pred_i <= 1 + t)

        Getachew et al. (2026, Mater. Today Commun. 53,
        doi:10.1016/j.mtcomm.2026.115277, eq 7) and Le et al. (2022, Rock Mech.
        Rock Eng. 55:6805-6840, doi:10.1007/s00603-022-02992-8, eq 9). Proposed
        by Apostolopoulou et al. (2019, 2020) and Asteris and Mokos (2019). A
        (0, 0) pair is a hit. A zero on one side only is a miss.

        Args:
            tolerance: Finite real number with 0 < tolerance < 1 (default 0.20)

        Range = [0, 1]. Best value is 1. Bigger is better.
        """
        return self._a_index(self._a_index_tolerance(tolerance))

    @MetricRegistry.register("A20 Index", "A20", "A20 Index")
    def a20_index(self) -> float:
        """
        Calculate A20 Index (a-index with tolerance 0.20).

        Formula: A20 = (1/N) * count(0.8 <= obs_i / pred_i <= 1.2)

        Sources are the same as for AIndex (Getachew et al. 2026 eq 7; Le et al.
        2022 eq 9). Range = [0, 1]. Best value is 1. Bigger is better.
        """
        return self._a_index(0.20)

    def get_metrics(self, metric_names: List[str], round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Calculate specified metrics.

        Every argument is validated before any metric is computed. Data
        problems give NaN plus a MetricWarning. Argument errors raise.

        Args:
            metric_names: List of metric abbreviations to calculate
            round_factor: None for full precision, or an int >= 0 giving the
                number of decimal places for float results
            params: Optional {abbreviation: {keyword: value}}; each inner dict
                is passed as keyword arguments to that metric. Every key must
                appear in metric_names.

        Returns:
            Dictionary of metric abbreviations and their values

        Raises:
            ValueError: unknown or removed metric name, bad round_factor, or
                bad params.
        """
        if isinstance(metric_names, str):
            raise ValueError("metric_names must be a list of abbreviations, not a single string")
        metric_names = list(metric_names)
        registry = MetricRegistry.get_all_metrics()
        for name in metric_names:
            if not isinstance(name, str):
                raise ValueError(f"Metric names must be strings, got {type(name).__name__}.")
            if name in _REMOVED_METRICS:
                raise ValueError(_REMOVED_METRICS[name])
            if name not in registry:
                close = difflib.get_close_matches(str(name), list(registry), n=3)
                hint = f" Close matches: {', '.join(close)}." if close else ""
                raise ValueError(f"Unknown metric {name!r}.{hint}")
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
            if key not in metric_names:
                raise ValueError(f"params has a key {key!r} that is not in metric_names")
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

        results = {}
        for name in metric_names:
            value = registry[name].function(self, **params.get(name, {}))
            results[name] = _round(value)
        return results

    def all_metrics(self, round_factor: Optional[int] = None,
                    params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Calculate all available metrics.

        Args:
            round_factor: None for full precision, or an int >= 0
            params: Optional {abbreviation: {keyword: value}}

        Returns:
            Dictionary of all metric abbreviations and their values
        """
        return self.get_metrics(list(MetricRegistry.get_all_metrics().keys()), round_factor, params)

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

"""Where does the mismatch between a prediction series and an observation series come from?

``error_sources`` splits the mean squared error (MSE) of one prediction series
against one observation series into five parts that add up to it exactly:

* timing (displacement): the series are shifted in time, for example "the model
  is two steps late";
* bias: the predictions are on average too high or too low;
* amplitude: the predictions vary too little or too much (straight-line slope
  of the predictions on the observations is not 1);
* non-linearity: the predictions follow a curve, not a straight line, of the
  observations (this library's own step);
* random: what is left.

A separate indicator, not part of the sum, compares RMSE with MAE of the final
residual to show whether a few large errors dominate (also this library's own).
See docs/error-sources.md for the formulas, assumptions and validation.

Sources. The shift-then-bias idea follows Ebert and McBride (2000), Sect. 2.3,
Eq. 1-6, and the displacement-then-amplitude-then-residual order follows
Hoffman et al. (1995); both worked in space, here the shift is in time. Bias plus
amplitude equals the systematic MSE and the linear residual equals the
unsystematic MSE of Willmott (1981) (``MSEsystematic``).
"""

import math
import numbers
import re
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from .core import MetricWarning
from .ranking import _freeze, _pct

__all__ = ["error_sources", "ErrorSourcesResult"]

MIN_POINTS = 20          # fewest valid points on the common window
_MIN_LAG_BLOCK = 10      # points needed per time block when checking the lag
_MIN_CV_BLOCK = 30       # points needed per time block for the curve step
_ACCEPT_GAIN = 0.05      # a shift must cut the mean-removed MSE by this fraction
_CHANCE_P = 0.05        # a shift must beat this share of phase-randomised surrogates
_ACCEPT_BLOCK_SHARE = 0.8  # share of time blocks (rounded up) that must agree on the sign
_SHAPE_MIN_SHARE = 0.05  # non-linearity share of the MSE needed before a shape phrase is given
_NORMAL_RATIO = math.sqrt(math.pi / 2.0)  # RMSE / MAE for normal errors, 1.2533
_PARTS = ("displacement", "bias", "amplitude", "nonlinearity", "random")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: the nondecreasing fit closest to ``y`` in weighted least squares."""
    values, weights, counts = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist()):
        v, ww, c = yi, wi, 1
        while values and values[-1] > v:
            pv, pw, pc = values.pop(), weights.pop(), counts.pop()
            v = (pv * pw + v * ww) / (pw + ww)
            ww += pw
            c += pc
        values.append(v)
        weights.append(ww)
        counts.append(c)
    return np.repeat(np.array(values), np.array(counts))


def _iso_fit(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Isotonic (nondecreasing) fit of y on x. Tied x values are merged first.

    Returns the sorted unique x values and the fitted value at each.
    """
    ux, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    mean_y = np.bincount(inverse, weights=y) / counts
    return ux, _pava(mean_y, counts.astype(float))


def _iso_predict(ux: np.ndarray, fit: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linear interpolation between the fitted knots; edge values outside the training range."""
    return np.interp(x, ux, fit)


def _line_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Least-squares intercept and slope of y on x (slope 0 if x is constant)."""
    mx, my = float(np.mean(x)), float(np.mean(y))
    var = float(np.mean((x - mx) ** 2))
    if var == 0:
        return my, 0.0
    slope = float(np.mean((x - mx) * (y - my))) / var
    return my - slope * mx, slope


def _surrogate_gain_p(p_seg, offset, idx, o, lags, gain, n_surr, rng):
    """Chance-level p-value of the best-shift gain, against phase-randomised surrogates of the predictions.

    Surrogates keep each Fourier amplitude of the predictions (so their smoothness and
    autocorrelation) and draw random phases, which breaks any relation to the observations
    (Theiler et al. 1992). The statistic is the relative gain of the best shift over shift 0
    on the mean-removed MSE, with the same shift search. p = (1 + #{G_s >= G}) / (1 + n_surr).
    ``p_seg`` is the contiguous prediction segment starting at index ``offset``.
    """
    seg = p_seg.copy()
    bad = ~np.isfinite(seg)
    if bad.any():  # only to build surrogates: fill gaps by linear interpolation
        pos = np.arange(seg.size)
        seg[bad] = np.interp(pos[bad], pos[~bad], seg[~bad])
    mean = seg.mean()
    spec = np.fft.rfft(seg - mean)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_surr, spec.size))
    phases[:, 0] = 0.0
    if seg.size % 2 == 0:
        phases[:, -1] = 0.0
    surr = np.fft.irfft(np.abs(spec) * np.exp(1j * phases), n=seg.size, axis=1)
    centred = np.empty((n_surr, lags.size))
    for j, k in enumerate(lags):
        d = surr[:, idx + k - offset] - o
        centred[:, j] = np.var(d, axis=1)
    c0 = centred[:, lags.size // 2]
    with np.errstate(all="ignore"):
        g = np.where(c0 > 0, 1.0 - centred.min(axis=1) / c0, 0.0)
    return float((1 + np.sum(g >= gain - 1e-12)) / (1 + n_surr))


def _argmin_near_zero(values: np.ndarray, lags: np.ndarray) -> int:
    """Index of the smallest value; among near-ties, the one with the smallest |lag|."""
    best = float(np.min(values))
    tol = 1e-12 * max(abs(best), 1e-300)
    near = np.flatnonzero(values <= best + tol)
    return int(near[np.argmin(np.abs(lags[near]))])


def _parse_time_step(time_step) -> Optional[Tuple[float, str]]:
    if time_step is None:
        return None
    if isinstance(time_step, bool):
        raise ValueError("time_step must be a positive number or a string such as '1 h'.")
    if isinstance(time_step, numbers.Real):
        value, unit = float(time_step), ""
    elif isinstance(time_step, str):
        m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([^0-9\s].*?)?\s*", time_step)
        if m is None:
            raise ValueError(f"time_step {time_step!r} is not a number followed by an optional unit, such as '1 h'.")
        value, unit = float(m.group(1)), (m.group(2) or "")
    else:
        raise ValueError("time_step must be a positive number or a string such as '1 h'.")
    if not (math.isfinite(value) and value > 0):
        raise ValueError("time_step must be positive and finite.")
    return value, unit


def _g(x: float) -> str:
    return f"{x:.3g}"


def _signed(x: float) -> str:
    return f"{x:+.3g}"


def _outlier_text(ratio: float) -> str:
    if not math.isfinite(ratio):
        return "not defined (the final residual is zero)"
    lead = f"RMSE/MAE {ratio:.2f} (normal noise gives {_NORMAL_RATIO:.2f}): "
    if ratio < 1.15:
        return lead + "errors are more even in size than normal noise"
    if ratio <= 1.40:
        return lead + "errors look like ordinary noise"
    if ratio <= 1.60:
        return lead + "somewhat heavy tails, some large errors"
    return lead + "a few large errors dominate"


def _shape_phrase(low: float, mid: float, high: float) -> Optional[str]:
    """Plain phrase for how the isotonic curve sits against the straight line, by thirds of the observations."""
    top = max(abs(low), abs(mid), abs(high))
    if top == 0:
        return None
    sign = [0 if abs(v) < 0.2 * top else (1 if v > 0 else -1) for v in (low, mid, high)]
    sl, sm, sh = sign
    if sl > 0 and sh < 0:
        return "model is too high at low observed values and too low at high observed values (compared with a straight line)"
    if sl < 0 and sh > 0:
        return "model is too low at low observed values and too high at high observed values (compared with a straight line)"
    if sl <= 0 and sh <= 0 and sm > 0:
        return "the curve lies below the straight line at both ends and above it in the middle observed values"
    if sl >= 0 and sh >= 0 and sm < 0:
        return "the curve lies above the straight line at both ends and below it in the middle observed values"
    if sl < 0 and sh < 0:
        return "model is lower than the straight line at low and high observed values"
    if sl > 0 and sh > 0:
        return "model is higher than the straight line at low and high observed values"
    if sh != 0 and sl == 0:
        return f"model is {'higher' if sh > 0 else 'lower'} than the straight line at high observed values"
    if sl != 0 and sh == 0:
        return f"model is {'higher' if sl > 0 else 'lower'} than the straight line at low observed values"
    return "the curve departs from the straight line in the middle observed values only"


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------

@dataclass(frozen=True, repr=False)
class ErrorSourcesResult:
    """Outcome of ``error_sources``. All containers are read-only.

    Attributes:
        mse: mean squared error of the unshifted series on the common window
            (data units squared). The five parts add up to it.
        parts: {"displacement", "bias", "amplitude", "nonlinearity", "random"}:
            each part in data units squared. NaN where undefined.
        shares: the same keys, each part divided by ``mse`` (they add up to 1).
        bias: signed bias after the shift, mean(prediction) - mean(observation), data units.
        slope: slope b of the straight-line fit of the shifted predictions on the observations.
        intercept: intercept of that line.
        lag: accepted shift in time steps (positive = model late, negative = model early; 0 = none).
        lag_label: the lag as text with the unit of ``time_step`` (for example "2 h"), or None.
        max_lag: the largest shift tested, or None when the timing step was skipped.
        lag_curve: None, or a mapping with arrays ``lags``, ``centred_mse`` (mean-removed MSE
            used to choose the lag) and ``mse`` (plain MSE), both in data units squared.
        lag_gain: fraction by which the best shift cut the mean-removed MSE (0 when no shift tested).
        n_used: number of points on the common window actually used.
        n_input: length of the inputs.
        nonlinearity_estimated: False when the curve step was skipped (too few points) or undefined.
        shape: None, or a mapping with ``thirds`` (mean of curve minus line in the low, middle and
            high third of the observations, data units) and ``text`` (plain phrase or None).
        outlier_ratio: RMSE / MAE of the centred final residual (normal errors give 1.2533).
        outlier_text: that ratio in words. An indicator only, not part of the sum.
        notes: plain-English remarks about choices made and data dropped.
        lag_p_value: chance-level p-value of the best shift against phase-randomised surrogates
            of the predictions (Theiler et al. 1992); None when no shift was tested, the best shift
            was 0, or ``n_surrogates=0``. A shift is accepted only if it is at most 0.05.
    """

    mse: float
    parts: Mapping[str, float]
    shares: Mapping[str, float]
    bias: float
    slope: float
    intercept: float
    lag: int
    lag_label: Optional[str]
    max_lag: Optional[int]
    lag_curve: Optional[Mapping[str, Any]]
    lag_gain: float
    n_used: int
    n_input: int
    nonlinearity_estimated: bool
    shape: Optional[Mapping[str, Any]]
    outlier_ratio: float
    outlier_text: str
    notes: Tuple[str, ...]
    lag_p_value: Optional[float] = None

    def __repr__(self) -> str:
        sh, pt = self.shares, self.parts
        rows = []
        if self.max_lag is None:
            rows.append(("timing:", "not tested (max_lag not given)"))
        elif self.lag == 0:
            if self.lag_p_value is not None and self.lag_p_value > _CHANCE_P:
                rows.append(("timing:", f"no clear timing shift (chance level, p = {self.lag_p_value:.2g}; tested up to {self.max_lag} steps); 0%"))
            else:
                rows.append(("timing:", f"no shift found (tested up to {self.max_lag} steps); 0%"))
        else:
            side = "late" if self.lag > 0 else "early"
            n = abs(self.lag)
            label = f" ({self.lag_label.lstrip('-')})" if self.lag_label else ""
            rows.append(("timing:", f"model {side} by {n} step{'s' if n != 1 else ''}{label}; removes {_pct(sh['displacement'])} of the MSE"
                                      + (f" (p = {self.lag_p_value:.2g} against chance)" if self.lag_p_value is not None else "")))
        if math.isnan(sh["bias"]):
            rows.append(("bias:", "undefined"))
        else:
            word = "model high" if self.bias > 0 else ("model low" if self.bias < 0 else "none")
            rows.append(("bias:", f"{_signed(self.bias)} ({word}); {_pct(sh['bias'])}"))
        if math.isnan(sh["amplitude"]):
            rows.append(("amplitude:", "undefined (the observations are constant)"))
        else:
            if abs(self.slope - 1) < 0.02:
                word = "close to 1"
            else:
                word = "model too flat, varies too little" if self.slope < 1 else "model too steep, varies too much"
            rows.append(("amplitude:", f"slope {self.slope:.2f} ({word}); {_pct(sh['amplitude'])}"))
        if math.isnan(sh["nonlinearity"]):
            rows.append(("non-linearity:", "undefined (the observations are constant)"))
        elif not self.nonlinearity_estimated:
            rows.append(("non-linearity:", "not estimated (too few points)"))
        else:
            text = _pct(sh["nonlinearity"])
            if self.shape and self.shape["text"]:
                text += "; " + self.shape["text"]
            rows.append(("non-linearity:", text))
        rows.append(("random:", "undefined (the observations are constant)" if math.isnan(sh["random"]) else _pct(sh["random"])))
        rows.append(("outliers:", self.outlier_text + " (indicator, not part of the sum)"))
        width = max(len(label) for label, _ in rows)
        lines = [f"ErrorSourcesResult(MSE {_g(self.mse)} in squared data units, {self.n_used} points)"]
        lines.extend(f"  {label:<{width}} {text}" for label, text in rows)
        if self.notes:
            lines.append(f"  {len(self.notes)} note(s): see .notes")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# The diagnostic
# ---------------------------------------------------------------------------

def _check_int(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def _empty_shares(value):
    return {k: value for k in _PARTS}


def error_sources(observations, predictions, max_lag: Optional[int] = None, time_step=None, n_blocks: int = 5,
                  n_surrogates: int = 199, seed=None) -> ErrorSourcesResult:
    """Split the MSE of a prediction series into timing, bias, amplitude, non-linearity and random parts.

    Args:
        observations: 1-D observed series in time order, equally spaced.
        predictions: 1-D predicted series, same length and time stamps.
        max_lag: largest shift (in steps) to test, an integer with 0 <= max_lag < n / 4.
            None (default) or 0 skips the timing step, which suits unordered data such as
            flattened maps. With a lag, pairs are compared on the window of indices
            [max_lag, n - max_lag) and an index is dropped if any value needed at any tested
            shift is missing, so every shift uses the same points.
        time_step: only labels the lag: a positive number, or a string with a number and a unit
            such as "1 h" or "30 min". The lag is shown as steps times that number, for example "2 h".
        n_blocks: number of contiguous time blocks (an integer >= 2) for the lag-consistency check and
            the cross-validation of the curve step. Fewer are used if blocks would be too short.
        n_surrogates: number of phase-randomised surrogates of the predictions for the chance-level
            test of the lag (an integer >= 0; 0 switches the test off, with a note). A shift is
            accepted only if its p-value, (1 + #{surrogate gain >= gain}) / (1 + n_surrogates), is at
            most 0.05.
        seed: seed or ``numpy.random.Generator`` for the surrogates (None: fresh randomness, so a
            borderline p-value can change between calls).

    Returns:
        An ``ErrorSourcesResult``. Print it for a plain-language summary.

    Raises:
        ValueError: for inputs that are not 1-D, unequal in length, shorter than 20 valid
            points, or for a bad ``max_lag``, ``time_step`` or ``n_blocks``.

    Emits a ``MetricWarning`` when the observations are constant on the window (the amplitude,
    non-linearity and random parts are then NaN) or a part cannot be stored as a float.

    The five parts add up to the MSE of the unshifted series on the window. Shift: the lag
    is chosen on the mean-removed MSE over k in [-max_lag, max_lag] (positive k: the model is late, so
    prediction[i + k] is compared with observation[i]), and accepted only if it cuts that MSE by
    at least 5%, the best lag has the same sign in at least 80% of the time blocks (rounded up) and
    the gain beats 95% of phase-randomised surrogates of the predictions (Theiler et al. 1992);
    otherwise the lag is 0 and a note says so. Bias, amplitude and the linear residual are
    the systematic and unsystematic parts of ``MSEsystematic`` (Willmott 1981) on the shifted
    series. Non-linearity is the gain in time-blocked cross-validated squared error of an isotonic
    curve over a straight line, and random is the linear residual minus it. The non-linearity
    and outlier steps are this library's own methods.

    References:
        Ebert and McBride (2000). Verification of precipitation in weather systems: determination of systematic errors. Journal of Hydrology 239:179-202, Sect. 2.3, Eq. 1-6. https://doi.org/10.1016/S0022-1694(00)00343-7
        Hoffman, Liu, Louis and Grassotti (1995). Distortion representation of forecast errors. Monthly Weather Review 123:2758-2770. https://doi.org/10.1175/1520-0493(1995)123<2758:DROFE>2.0.CO;2
        Theiler, Eubank, Longtin, Galdrikian and Farmer (1992). Testing for nonlinearity in time series: the method of surrogate data. Physica D 58:77-94. https://doi.org/10.1016/0167-2789(92)90102-S (used here for phase-randomised surrogates in the lag test, not for a nonlinearity test)
        Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213
    """
    try:
        obs = np.asarray(observations, dtype=float)
        pred = np.asarray(predictions, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"observations and predictions must be numeric arrays: {exc}") from None
    if obs.ndim != 1 or pred.ndim != 1:
        raise ValueError("observations and predictions must be 1-D.")
    if obs.shape != pred.shape:
        raise ValueError(f"observations and predictions must have the same length, got {obs.size} and {pred.size}.")
    n = int(obs.size)
    n_blocks = _check_int("n_blocks", n_blocks, 2)
    n_surrogates = _check_int("n_surrogates", n_surrogates, 0)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    step = _parse_time_step(time_step)
    notes = []
    if max_lag is None:
        L = 0
    else:
        L = _check_int("max_lag", max_lag, 0)
        if 4 * L >= n:
            raise ValueError(f"max_lag must be below n / 4 = {n / 4:g} (n = {n}), got {L}.")
    test_lags = L > 0

    # Common window and valid indices.
    fin_o, fin_p = np.isfinite(obs), np.isfinite(pred)
    if test_lags:
        bad = np.concatenate(([0], np.cumsum(~fin_p)))
        i = np.arange(L, n - L)
        ok = fin_o[i] & ((bad[i + L + 1] - bad[i - L]) == 0)
        idx = i[ok]
        in_window = n - 2 * L
    else:
        idx = np.flatnonzero(fin_o & fin_p)
        in_window = n
    N = int(idx.size)
    if N < MIN_POINTS:
        hint = (f" With max_lag={L}, one missing prediction removes up to {2 * L + 1} indices; try a smaller max_lag or max_lag=None."
                if test_lags and not np.all(fin_p) else "")
        raise ValueError(f"At least {MIN_POINTS} valid points are needed on the comparison window, found {N}." + hint)
    if N < in_window:
        notes.append(f"{in_window - N} of {in_window} points on the comparison window were dropped because of missing or non-finite values"
                     + (" (an index is dropped if any value needed at any tested shift is missing)." if test_lags else "."))
    if test_lags:
        notes.append(f"The first and last {L} points are used only as shift partners; the parts are computed on the other {N}.")
    elif max_lag is None:
        notes.append("Timing step skipped (max_lag not given).")
    else:
        notes.append("Timing step skipped (max_lag is 0).")
    if step is not None and not test_lags:
        notes.append("time_step is ignored because no timing step was run.")
    notes.append("Observations are assumed much more accurate than the model, and equally spaced in time.")

    scale = float(np.max(np.abs(obs[idx])))
    for k in range(-L, L + 1):
        scale = max(scale, float(np.max(np.abs(pred[idx + k]))))
    o_all = obs / scale if scale > 0 else obs
    p_all = pred / scale if scale > 0 else pred
    o = o_all[idx]
    nan = float("nan")

    def build(parts_s, mse_s, bias_s, slope, intercept, lag, lag_curve, lag_gain, nl_est, shape, ratio, notes_, lag_p=None):
        """Turn scaled quantities into the result; shares come from the scaled parts."""
        shares = {k: (v / mse_s if mse_s > 0 else (0.0 if v == v else nan)) for k, v in parts_s.items()}
        sq = scale * scale
        restored, problems = {}, []
        for k, v in parts_s.items():
            with np.errstate(all="ignore"):
                r = float(v * sq)
            if v == v and (not math.isfinite(r) or (r == 0 and v > 0)):
                problems.append(k)
                r = nan
            restored[k] = r
        with np.errstate(all="ignore"):
            mse_r = float(mse_s * sq)
        if not math.isfinite(mse_r) or (mse_r == 0 and mse_s > 0):
            problems.append("mse")
            mse_r = nan
        notes_ = list(notes_)
        if problems:
            text = (f"{', '.join(problems)} cannot be stored as a float at this data scale and is NaN; the shares are still exact.")
            notes_.append(text)
            warnings.warn(text, MetricWarning, stacklevel=3)
        label = None
        if step is not None and test_lags:
            val, unit = step
            label = f"{lag * val:g} {unit if unit else 'time units'}"
        if shape is not None:
            shape = _freeze({"thirds": {k: v * scale for k, v in shape["thirds"].items()}, "text": shape["text"]})
        curve = None
        if lag_curve is not None:
            arrays = {"lags": lag_curve["lags"], "centred_mse": lag_curve["centred_mse"] * sq, "mse": lag_curve["mse"] * sq}
            for a in arrays.values():
                a.setflags(write=False)
            curve = MappingProxyType(arrays)
        return ErrorSourcesResult(
            mse=mse_r, parts=_freeze(restored), shares=_freeze(shares), bias=float(bias_s * scale),
            slope=float(slope), intercept=float(intercept * scale), lag=int(lag), lag_label=label,
            max_lag=(L if test_lags else None), lag_curve=curve, lag_gain=float(lag_gain), n_used=N, n_input=n,
            nonlinearity_estimated=bool(nl_est), shape=shape, outlier_ratio=float(ratio),
            outlier_text=_outlier_text(ratio), notes=tuple(notes_), lag_p_value=lag_p)

    p0 = p_all[idx]
    mse0 = float(np.mean((p0 - o) ** 2))
    if mse0 == 0:
        notes.append("The predictions equal the observations on the window; every part is 0.")
        zero = _empty_shares(0.0)
        return build(zero, 0.0, 0.0, 1.0, 0.0, 0, None, 0.0, True, None, nan, notes)

    constant = bool(np.ptp(o) <= 1e-12 * float(np.max(np.abs(o))))
    if constant:
        bias_s = float(np.mean(p0) - np.mean(o))
        text = ("The observations are constant on the window, so the amplitude (slope of the predictions on the "
                "observations) is undefined; amplitude, non-linearity and random are NaN. Timing is not tested either.")
        warnings.warn(text, MetricWarning, stacklevel=2)
        notes.append(text)
        parts = {"displacement": 0.0, "bias": bias_s ** 2, "amplitude": nan, "nonlinearity": nan, "random": nan}
        return build(parts, mse0, bias_s, nan, nan, 0, None, 0.0, False, None, nan, notes)

    # Step 1: timing.
    lag, lag_curve, lag_gain, lag_p = 0, None, 0.0, None
    if test_lags:
        lags = np.arange(-L, L + 1)
        nb_lag = min(n_blocks, N // _MIN_LAG_BLOCK)
        blocks = np.array_split(np.arange(N), nb_lag)
        centred = np.empty(lags.size)
        raw = np.empty(lags.size)
        per_block = np.empty((lags.size, nb_lag))
        for j, k in enumerate(lags):
            d = p_all[idx + k] - o
            centred[j] = np.var(d)
            raw[j] = np.mean(d * d)
            for b, blk in enumerate(blocks):
                per_block[j, b] = np.var(d[blk])
        lag_curve = {"lags": lags, "centred_mse": centred, "mse": raw}
        j0 = L
        jbest = _argmin_near_zero(centred, lags)
        kstar = int(lags[jbest])
        lag_gain = float(1.0 - centred[jbest] / centred[j0]) if centred[j0] > 0 else 0.0
        if kstar != 0:
            need = math.ceil(_ACCEPT_BLOCK_SHARE * nb_lag - 1e-9)
            agree = 0
            for b in range(nb_lag):
                kb = int(lags[_argmin_near_zero(per_block[:, b], lags)])
                agree += int(kb != 0 and (kb > 0) == (kstar > 0))
            if n_surrogates > 0:
                lo = int(idx.min()) - L
                lag_p = _surrogate_gain_p(pred[lo:int(idx.max()) + L + 1] / scale, lo, idx, o, lags, lag_gain, n_surrogates, rng)
            why = None
            if lag_gain < _ACCEPT_GAIN:
                why = f"it cut the mean-removed MSE by {100 * lag_gain:.1f}% (at least {100 * _ACCEPT_GAIN:.0f}% needed)"
            elif agree < need:
                why = f"the best shift had the same sign in only {agree} of {nb_lag} time blocks ({need} needed)"
            elif lag_p is not None and lag_p > _CHANCE_P:
                why = f"its gain is not clearly above chance (p = {lag_p:.2g} against phase-randomised surrogates, at most {_CHANCE_P} needed)"
            else:
                disp_try = mse0 - float(raw[jbest])
                if disp_try <= 0:
                    why = "it did not reduce the plain MSE"
            if why is None:
                lag = kstar
                if abs(kstar) == L:
                    notes.append(f"The best shift is at the edge of the tested range (+-{L}); the true lag may be larger.")
            else:
                notes.append(f"A shift of {kstar:+d} steps was rejected because {why}; lag set to 0.")

    if test_lags and n_surrogates == 0:
        notes.append("Chance-level test of the lag is off (n_surrogates=0).")
    mse_k = float(raw[lag + L]) if test_lags else mse0
    displacement = mse0 - mse_k if lag != 0 else 0.0
    pk = p_all[idx + lag]

    # Steps 2-3: bias, amplitude, linear residual (Willmott's systematic and unsystematic parts).
    mo, mp = float(np.mean(o)), float(np.mean(pk))
    bias_s = mp - mo
    var_o = float(np.mean((o - mo) ** 2))
    intercept, slope = _line_fit(o, pk)
    lin_resid = pk - (intercept + slope * o)
    lin = float(np.mean(lin_resid ** 2))
    amp = (slope - 1.0) ** 2 * var_o

    # Step 4: non-linearity by the same time-blocked cross-validation for line and curve.
    nb_cv = min(n_blocks, N // _MIN_CV_BLOCK)
    nonlin, estimated = 0.0, False
    if nb_cv < 2:
        notes.append(f"Non-linearity not estimated: it needs at least 2 time blocks of {_MIN_CV_BLOCK} points, and {N} points allow {nb_cv}. It is counted as 0 and the random part includes it.")
    else:
        estimated = True
        sse_lin = sse_iso = 0.0
        for blk in np.array_split(np.arange(N), nb_cv):
            train = np.ones(N, dtype=bool)
            train[blk] = False
            a, b = _line_fit(o[train], pk[train])
            sse_lin += float(np.sum((pk[blk] - (a + b * o[blk])) ** 2))
            ux, fit = _iso_fit(o[train], pk[train])
            sse_iso += float(np.sum((pk[blk] - _iso_predict(ux, fit, o[blk])) ** 2))
        gain = sse_lin / N - sse_iso / N
        nonlin = min(max(gain, 0.0), lin)
        if gain > lin:
            notes.append("Cross-validated non-linearity exceeded the in-sample linear residual and was capped at it.")
        if nb_cv < n_blocks:
            notes.append(f"{nb_cv} time blocks were used for the curve step (at least {_MIN_CV_BLOCK} points per block).")
    random = lin - nonlin

    # Final residual and shape.
    ux, fit_all = (None, None)
    shape = None
    if estimated:
        ux, fit_all = _iso_fit(o, pk)
        curve_in = _iso_predict(ux, fit_all, o)
        if nonlin / mse0 >= _SHAPE_MIN_SHARE:
            line = intercept + slope * o
            order = np.argsort(o, kind="stable")
            thirds = [float(np.mean((curve_in - line)[g])) for g in np.array_split(order, 3)]
            shape = {"thirds": {"low": thirds[0], "middle": thirds[1], "high": thirds[2]},
                     "text": _shape_phrase(*thirds)}
    resid = (pk - curve_in) if estimated else lin_resid
    resid = resid - np.mean(resid)
    mae = float(np.mean(np.abs(resid)))
    ratio = float(np.sqrt(np.mean(resid ** 2)) / mae) if mae > 0 else nan

    parts = {"displacement": displacement, "bias": bias_s ** 2, "amplitude": amp, "nonlinearity": nonlin, "random": random}
    return build(parts, mse0, bias_s, slope, intercept, lag, lag_curve, lag_gain, estimated, shape, ratio, notes, lag_p)

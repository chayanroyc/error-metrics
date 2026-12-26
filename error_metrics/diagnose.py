"""Where does the mismatch between a prediction series and an observation series come from?

``error_sources`` splits the mean squared error (MSE) of one prediction series
against one observation series into five components that add up to it exactly:

* timing: the series are shifted in time, for example "the model
  is two steps late";
* bias: the predictions are on average too high or too low;
* amplitude: the straight-line slope of the predictions on the observations
  is not 1 (with slope 0.8, the predictions rise 0.8 units when the
  observations rise 1 unit);
* nonlinearity: the predictions follow a curve, not a straight line, of the
  observations (this library's own step);
* scatter: what is left.

A separate indicator, not a component of the sum, compares RMSE with MAE of the final
residual to show whether a few large errors dominate (also this library's own). With ``near``,
the leftover error (the scatter) is also checked for correlation between points that are close in
time, place or any other metadata. See docs/error-sources.md for the formulas, assumptions and validation.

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

from ._checks import is_real_number, to_float as _to_float
from ._near import codes_of, read_near, repeats, time_grid
from ._pairs import as_float, check_labels_aligned
from ._scatter import check_scatter
from .core import MetricWarning
from ._text import _TEXT_CELL, _freeze, _pct

__all__ = ["error_sources", "ErrorSourcesResult"]

MIN_POINTS = 20          # fewest valid points on the common window
_MIN_CV_BLOCK = 30       # points needed per time block for the curve step
_ACCEPT_GAIN = 0.05      # a shift must cut the mean-removed MSE by this fraction
_RANGE_LOW, _RANGE_HIGH = 0.05, 0.95  # the lag range is the 5th to 95th percentile of the bootstrap lags
_SHAPE_MIN_SHARE = 0.05  # nonlinearity share of the MSE needed before a shape phrase is given
_CURVE_MIN_GAIN = 0.10   # share of the linear residual the curve must explain before the note on a shared cause
_CURVE_MIN_SHARE = 0.05  # bias plus amplitude share of the MSE needed for that note
_NORMAL_RATIO = math.sqrt(math.pi / 2.0)  # RMSE / MAE for normal errors, 1.2533
_GATHER_ELEMENTS = 1 << 22  # the lag bootstrap gathers at most this many block sums at once
_PARTS = ("timing", "bias", "amplitude", "nonlinearity", "scatter")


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


def _bootstrap_starts(N, block_length, n_boot, rng):
    """Start indices of the moving blocks of every resample: (n_boot, ceil(N / block_length)), drawn in one call."""
    return rng.integers(0, N - block_length + 1, size=(n_boot, -(-N // block_length)))


def _resample_totals(squared_error, block_length, starts):
    """Total of the squared error of every resample at one lag: shape (n_boot,).

    ``squared_error`` is the squared mean-centred error of every window index at that lag. A resample
    is the blocks of ``block_length`` consecutive window indices that begin at its row of ``starts``.
    The rows are gathered in batches, so the temporary array stays small.
    """
    cum = np.concatenate(([0.0], np.cumsum(squared_error)))
    block_sums = cum[block_length:] - cum[:cum.size - block_length]
    total = np.empty(starts.shape[0])
    batch = max(1, _GATHER_ELEMENTS // max(starts.shape[1], 1))
    for a in range(0, starts.shape[0], batch):
        total[a:a + batch] = block_sums[starts[a:a + batch]].sum(axis=1)
    return total


def _best_lags(total, lags):
    """Best lag of every resample from its (n_boot, n_lags) totals; near-ties go to the smaller |lag|, as for the full window."""
    best = total.min(axis=1)
    near = total <= (best + 1e-12 * np.abs(best))[:, None]
    return lags[np.argmin(np.where(near, np.abs(lags)[None, :], np.iinfo(np.int64).max), axis=1)]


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
    if is_real_number(time_step):
        value, unit = _to_float(time_step), ""
        if value is None:
            raise ValueError("time_step must be positive and finite.")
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
        return "not defined (the final residual is zero, so there is no error left to judge)"
    lead = f"RMSE/MAE {ratio:.2f} (normal noise gives {_NORMAL_RATIO:.2f}): "
    if ratio < 1.15:
        return lead + "errors are more even in size than normal noise"
    if ratio <= 1.40:
        return lead + "error sizes are spread like normal noise"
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
            (data units squared). The five components add up to it.
        components: {"timing", "bias", "amplitude", "nonlinearity", "scatter"}:
            each component in data units squared. NaN where undefined. The scatter is the linear
            residual minus the nonlinearity.
        scatter_size: the square root of the scatter component, in data units (a root mean square).
        shares: the same keys as ``components``, each component divided by ``mse`` (they add up to 1).
        bias: signed bias after the shift, mean(prediction) - mean(observation), data units.
        slope: slope b of the straight-line fit of the shifted predictions on the observations.
        intercept: intercept of that line.
        lag: accepted shift in time steps (positive = model late, negative = model early; 0 = none).
        lag_label: the lag as text with the unit of ``time_step`` (for example "2 h"), or None without ``time_step``
            or when the timing step was skipped.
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
        outlier_text: that ratio in words. An indicator only, not a component of the sum.
        notes: plain-English remarks about choices made and data dropped.
        lag_range: None, or (low, high): the 5th to 95th percentile of the best lag over the block-bootstrap
            resamples (a 90% range, in steps). A non-zero lag is accepted only if the range excludes 0.
        lag_sign_share: None, or the share of resamples whose best lag has the same sign as the best lag
            on the full window (0 counts as its own sign).
        block_length: block length of the bootstrap actually used (None if it was not run).
        step: the parsed ``time_step`` as (number, unit), or None.
        best_lag: the best shift on the full window (k*) before the acceptance rules, or None when no
            shift was tested. Equals ``lag`` when the shift was accepted.
        lag_at_edge: True when k* is at the edge of the search (+-max_lag) with a gain of at least 5%.
            The shift is then not accepted (``lag`` is 0 for the split): the true lag may be larger,
            so widen ``max_lag``.
        correlations: None, or a read-only mapping from each name in ``near`` that could be used to a
            read-only mapping with ``r`` (correlation of the leftover error between points close in that
            item, NaN if too few points), ``p`` (chance of a value as large from sign flips), ``n``
            (query points with a neighbour), ``detected`` (p <= 0.05 and r > 0), ``inseparable_from``
            (names of items it always goes with, which were not left out) and ``text`` (one sentence).
        pair_correlation: None, or a read-only mapping with ``r``, ``p``, ``n``, ``items`` (A, B: the
            correlation between points with the nearest different A among points at the same B) and ``text``.
            Only the pair that gains most over the single correlations is given, and only if it is detected.
    """

    mse: float
    components: Mapping[str, float]
    scatter_size: float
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
    lag_range: Optional[Tuple[int, int]] = None
    lag_sign_share: Optional[float] = None
    block_length: Optional[int] = None
    step: Optional[Tuple[float, str]] = None
    best_lag: Optional[int] = None
    lag_at_edge: bool = False
    correlations: Optional[Mapping[str, Mapping[str, Any]]] = None
    pair_correlation: Optional[Mapping[str, Any]] = None

    @property
    def _timing_outcome(self) -> str:
        """The outcome of the timing step in one word, for the printout and the plot.

        "untested", "accepted", "edge" (best shift at the edge of the search), "none" (no shift found), "unclear" (the
        bootstrap range includes 0) or "rejected" (a best shift that was not accepted for another reason).
        """
        if self.max_lag is None:
            return "untested"
        if self.lag_at_edge:
            return "edge"
        if self.lag != 0:
            return "accepted"
        if self.lag_range is None:
            return "rejected" if self.best_lag != 0 and self.lag_gain >= _ACCEPT_GAIN else "none"
        if self.lag_range == (0, 0):
            return "none"
        if self.lag_range[0] <= 0 <= self.lag_range[1]:
            return "unclear"
        return "rejected" if self.best_lag != 0 else "none"

    def _dur(self, steps, signed=False):
        """A number of steps as text, in the unit of time_step when one was given."""
        if self.step is not None:
            val, unit = self.step
            return f"{steps * val:+g}" if signed else f"{steps * val:g}"
        return f"{steps:+d}" if signed else f"{steps:d}"

    def _unit(self, steps=None):
        """The unit after a number; ``steps=1`` gives the singular "step" when no time_step was given."""
        if self.step is not None:
            return " " + (self.step[1] or "time units")
        return " step" if steps is not None and abs(steps) == 1 else " steps"

    def __repr__(self) -> str:
        return _render_error_sources(self)

    def _repr_html_(self) -> str:
        """The same content as ``repr``, as HTML for Jupyter."""
        from html import escape as e
        title, rows, notes = _error_sources_report(self)
        out = [f"<div class='error-sources'><p><b>{e(title)}</b></p><table><tbody>"]
        out.extend(f"<tr><td style='{_TEXT_CELL}'><b>{e(label)}</b></td><td style='{_TEXT_CELL}'>{e(text)}</td></tr>"
                   for label, text in rows)
        out.append("</tbody></table>")
        if notes:
            out.append(f"<p><b>Notes ({len(notes)}):</b></p><ol>" + "".join(f"<li>{e(n)}</li>" for n in notes) + "</ol>")
        out.append("</div>")
        return "".join(out)


def _render_error_sources(result) -> str:
    """The plain-language text printed for an ``ErrorSourcesResult``."""
    import textwrap
    title, rows, notes = _error_sources_report(result)
    width = max(len(label) for label, _ in rows)
    lines = [title, ""]
    lines.extend(f"  {label:<{width}} {text}" for label, text in rows)
    if len(notes) == 1:
        lines += [""] + textwrap.wrap(notes[0], 96, initial_indent="Notes (1): ", subsequent_indent="  ")
    elif notes:
        lines += ["", f"Notes ({len(notes)}):"]
        for i, note in enumerate(notes, 1):
            lines += textwrap.wrap(note, 96, initial_indent=f"  {i}. ", subsequent_indent="     ")
    return "\n".join(lines)


def _error_sources_report(result):
    """(title, [(label, text)], notes) of an ``ErrorSourcesResult``, shared by ``repr`` and the HTML display."""
    sh = result.shares
    rows = []
    outcome = result._timing_outcome
    if outcome == "untested":
        if not any(sh.values()):  # every share is 0 only for a perfect forecast; NaN counts as non-zero
            why = "the predictions equal the observations"
        elif math.isnan(sh["amplitude"]):
            why = "the observations are constant"
        else:
            why = "max_lag not given or 0"
        rows.append(("timing:", f"not tested ({why})"))
    elif outcome == "edge":
        rows.append(("timing:", f"lag at the search edge (best shift {result.best_lag:+d} steps, limit +-{result.max_lag}); the true lag may be larger, widen max_lag; lag 0 is used for the split; 0%"))
    elif outcome == "none":
        rows.append(("timing:", f"no shift found (tested up to {result.max_lag} steps); 0%"))
    elif outcome == "rejected":
        rows.append(("timing:", f"best shift {result.best_lag:+d} steps was not accepted (see the notes); lag 0 is used for the split; 0%"))
    elif outcome == "unclear":
        lo, hi = result.lag_range
        rows.append(("timing:", f"can't tell if there is a timing shift (bootstrap range {result._dur(lo, True)} to {result._dur(hi, True)}{result._unit()} includes 0); lag 0 is used for the split; 0%"))
    else:
        side = "late" if result.lag > 0 else "early"
        head = f"model {result._dur(abs(result.lag))}{result._unit(result.lag)} {side}"
        rng_text = ""
        if result.lag_range is not None:
            a, b = sorted(abs(v) for v in result.lag_range)
            rng_text = (f" (bootstrap range {result._dur(a)}{result._unit(a)})" if a == b
                        else f" (bootstrap range {result._dur(a)} to {result._dur(b)}{result._unit()})")
        rows.append(("timing:", f"{head}{rng_text}; removes {_pct(sh['timing'])} of the error"))
    if math.isnan(sh["bias"]):
        rows.append(("bias:", "undefined"))
    else:
        word = "model high" if result.bias > 0 else ("model low" if result.bias < 0 else "none")
        rows.append(("bias:", f"{_signed(result.bias)} ({word}); {_pct(sh['bias'])}"))
    if math.isnan(sh["amplitude"]):
        rows.append(("amplitude:", "undefined (the observations are constant)"))
    else:
        rows.append(("amplitude:", f"slope {result.slope:.2f}; {_pct(sh['amplitude'])}"))
    if math.isnan(sh["nonlinearity"]):
        rows.append(("nonlinearity:", "undefined (the observations are constant)"))
    elif not result.nonlinearity_estimated:
        rows.append(("nonlinearity:", "not estimated (too few points)"))
    else:
        text = _pct(sh["nonlinearity"])
        if result.shape and result.shape["text"]:
            text += "; " + result.shape["text"]
        rows.append(("nonlinearity:", text))
    if math.isnan(sh["scatter"]):
        rows.append(("scatter:", "undefined (the observations are constant)"))
    elif math.isnan(result.scatter_size):
        rows.append(("scatter:", _pct(sh["scatter"])))
    else:
        rows.append(("scatter:", f"{_pct(sh['scatter'])}; typical size {_g(result.scatter_size)} in data units (root mean square)"))
    for name, found in (result.correlations or {}).items():
        rows.append((f"near {name}:", found["text"]))
    if result.pair_correlation is not None:
        first, second = result.pair_correlation["items"]
        rows.append((f"near {first} within {second}:", result.pair_correlation["text"]))
    rows.append(("outliers:", result.outlier_text + " (indicator, not a component of the sum)"))
    title = f"Error sources: MSE {_g(result.mse)} in squared data units, {result.n_used} points"
    return title, rows, list(result.notes)


# ---------------------------------------------------------------------------
# The diagnostic
# ---------------------------------------------------------------------------

def _check_int(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def _empty_shares(value):
    return {k: value for k in _PARTS}


def _timing_step(p_all, o, idx, L, n_boot, block_length, rng, mse0, notes, group=None):
    """Step 1: search the lag on the mean-removed MSE and apply the acceptance rule.

    Returns ``(lag, lag_curve, lag_gain, lag_extra, raw)``; ``lag`` is 0 unless the best shift passes the
    gain rule and the bootstrap range excludes 0. Appends its remarks to ``notes``. With ``L == 0`` nothing
    is tested and ``raw`` is None. ``group`` (None, or the time number 0, 1, ... of every window index) makes
    the bootstrap sum the squared errors of all points at one time and draw blocks of consecutive times.
    """
    lag, lag_curve, lag_gain, lag_extra, raw = 0, None, 0.0, None, None
    if L == 0:
        return lag, lag_curve, lag_gain, lag_extra, raw
    N = int(idx.size)
    series = N if group is None else int(group.max()) + 1  # length of the series the bootstrap draws blocks from
    lags = np.arange(-L, L + 1)
    centred = np.empty(lags.size)
    raw = np.empty(lags.size)
    blen, starts, totals = None, None, None
    if n_boot > 0:
        blen = block_length if block_length is not None else min(max(2 * L + 1, int(round(series ** (1.0 / 3.0)))), max(series // 2, 1))
        if blen > series:
            what = "points" if group is None else "distinct times"
            raise ValueError(f"block_length must be at most the number of {what} on the window, {series}, got {blen}.")
        starts = _bootstrap_starts(series, blen, n_boot, rng)
        totals = np.empty((lags.size, n_boot))
    for j, k in enumerate(lags):
        d = p_all[idx + k] - o
        centred[j] = np.var(d)
        raw[j] = np.mean(d * d)
        if totals is not None:
            squared = (d - np.mean(d)) ** 2
            if group is not None:
                squared = np.bincount(group, weights=squared, minlength=series)
            totals[j] = _resample_totals(squared, blen, starts)
    lag_curve = {"lags": lags, "centred_mse": centred, "mse": raw}
    j0 = L
    jbest = _argmin_near_zero(centred, lags)
    kstar = int(lags[jbest])
    lag_gain = float(1.0 - centred[jbest] / centred[j0]) if centred[j0] > 0 else 0.0
    lo_hi, sign_share = None, None
    if totals is not None:
        boot = _best_lags(totals.T, lags)
        ordered = np.sort(boot)
        lo_hi = (int(ordered[int(math.floor(_RANGE_LOW * (n_boot - 1)))]), int(ordered[int(math.ceil(_RANGE_HIGH * (n_boot - 1)))]))
        sign_share = float(np.mean(np.sign(boot) == np.sign(kstar)))
    lag_extra = dict(lag_range=lo_hi, lag_sign_share=sign_share, block_length=blen, best_lag=kstar)
    if kstar != 0 and abs(kstar) == L and lag_gain >= _ACCEPT_GAIN:
        lag_extra["lag_at_edge"] = True
        notes.append(f"The best shift, {kstar:+d} steps, is at the edge of the tested range (+-{L}); the true lag may be larger, widen max_lag. Lag 0 is used for the split.")
    elif kstar != 0:
        why = None
        if lag_gain < _ACCEPT_GAIN:
            why = f"it cut the mean-removed MSE by {100 * lag_gain:.1f}% (at least {100 * _ACCEPT_GAIN:.0f}% needed)"
        elif lo_hi is not None and lo_hi[0] <= 0 <= lo_hi[1]:
            why = (f"the 90% bootstrap range of the best shift, {lo_hi[0]:+d} to {lo_hi[1]:+d} steps, includes 0 "
                   f"({100 * sign_share:.0f}% of resamples agree with the sign of {kstar:+d})")
        else:
            disp_try = mse0 - float(raw[jbest])
            if disp_try <= 0:
                why = "it did not reduce the plain MSE"
        if why is None:
            lag = kstar
        else:
            notes.append(f"A shift of {kstar:+d} steps was rejected because {why}; lag set to 0.")
    if n_boot == 0:
        notes.append("No bootstrap range for the lag (n_boot=0): a shift is accepted on the 5% gain rule alone.")
    else:
        notes.append(f"Lag range: 5th to 95th percentile of the best shift over {n_boot} moving-block bootstrap resamples (block length {blen}).")
    return lag, lag_curve, lag_gain, lag_extra, raw


def _mse_split(o, pk, mse0, displacement, n_blocks, notes, cv_order=None):
    """Steps 2-5 on the (shifted, scaled) series: bias, amplitude, nonlinearity, scatter and the outlier ratio.

    Returns ``(bias, slope, intercept, components, nonlinearity_estimated, shape, outlier_ratio, residual)``, all
    scaled; ``residual`` is the centred final residual. The curve step cross-validates over contiguous blocks of
    the rows in the order ``cv_order`` (None: the order of the rows). Appends its remarks to ``notes``.
    """
    N = int(o.size)
    nan = float("nan")
    # Steps 2-3: bias, amplitude, linear residual (Willmott's systematic and unsystematic components).
    mo, mp = float(np.mean(o)), float(np.mean(pk))
    bias_s = mp - mo
    var_o = float(np.mean((o - mo) ** 2))
    intercept, slope = _line_fit(o, pk)
    lin_resid = pk - (intercept + slope * o)
    lin = float(np.mean(lin_resid ** 2))
    amp = (slope - 1.0) ** 2 * var_o

    # Step 4: nonlinearity by the same time-blocked cross-validation for line and curve.
    nb_cv = min(n_blocks, N // _MIN_CV_BLOCK)
    nonlin, estimated = 0.0, False
    if nb_cv < 2:
        notes.append(f"Nonlinearity not estimated: it needs at least 2 time blocks of {_MIN_CV_BLOCK} points, and {N} points allow {nb_cv}. It is counted as 0 and the scatter component includes it.")
    else:
        estimated = True
        sse_lin = sse_iso = 0.0
        for blk in np.array_split(np.arange(N) if cv_order is None else cv_order, nb_cv):
            train = np.ones(N, dtype=bool)
            train[blk] = False
            a, b = _line_fit(o[train], pk[train])
            sse_lin += float(np.sum((pk[blk] - (a + b * o[blk])) ** 2))
            ux, fit = _iso_fit(o[train], pk[train])
            sse_iso += float(np.sum((pk[blk] - _iso_predict(ux, fit, o[blk])) ** 2))
        gain = sse_lin / N - sse_iso / N
        nonlin = min(max(gain, 0.0), lin)
        if gain > lin:
            notes.append("Cross-validated nonlinearity exceeded the in-sample linear residual and was capped at it.")
        if nb_cv < n_blocks:
            notes.append(f"{nb_cv} time blocks were used for the curve step (at least {_MIN_CV_BLOCK} points per block).")
        # A curve such as a ceiling also shifts the mean and flattens the line. A linear residual that is only
        # rounding error (below 1e-12 of the MSE) is no curve.
        if lin > 1e-12 * mse0 and nonlin >= _CURVE_MIN_GAIN * lin and bias_s ** 2 + amp >= _CURVE_MIN_SHARE * mse0:
            notes.append("The predictions follow a curve, not a straight line, of the observations. Part of the bias and amplitude can come from the same cause, so read bias, amplitude and nonlinearity together.")
    scatter = lin - nonlin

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

    components = {"timing": displacement, "bias": bias_s ** 2, "amplitude": amp, "nonlinearity": nonlin, "scatter": scatter}
    return bias_s, slope, intercept, components, estimated, shape, ratio, resid


def _make_result(scale, step, test_lags, L, N, n, parts_s, mse_s, bias_s, slope, intercept, lag, lag_curve, lag_gain, nl_est, shape, ratio, notes_,
                 lag_extra=None, lag_ran=True, outlier_override=None, correlations=None, pair_correlation=None):
    """Turn scaled quantities into the result; shares come from the scaled components.

    Call it directly from ``error_sources``: the warning's ``stacklevel=3`` points at the caller of ``error_sources``.
    """
    nan = float("nan")
    shares = {k: (v / mse_s if mse_s > 0 else (0.0 if v == v else nan)) for k, v in parts_s.items()}
    sq = scale * scale
    restored, problems = {}, []
    for k, v in parts_s.items():
        with np.errstate(all="ignore"):
            r = 0.0 if v == 0 else float(v * sq)
        if v == v and (not math.isfinite(r) or (r == 0 and v > 0)):
            problems.append(k)
            r = nan
        restored[k] = r
    with np.errstate(all="ignore"):
        mse_r = 0.0 if mse_s == 0 else float(mse_s * sq)
    if not math.isfinite(mse_r) or (mse_r == 0 and mse_s > 0):
        problems.append("mse")
        mse_r = nan
    notes_ = list(notes_)
    if problems:
        text = (f"{', '.join(problems)} cannot be stored as a float at this data scale and is NaN; the shares are still exact.")
        notes_.append(text)
        warnings.warn(text, MetricWarning, stacklevel=3)
    label = None
    if step is not None and test_lags and lag_ran:
        val, unit = step
        label = f"{lag * val:g} {unit if unit else 'time units'}"
    scatter_s = parts_s["scatter"]
    with np.errstate(all="ignore"):
        size = nan if not scatter_s >= 0 else float(scale * math.sqrt(scatter_s))
    if shape is not None:
        shape = _freeze({"thirds": {k: v * scale for k, v in shape["thirds"].items()}, "text": shape["text"]})
    curve = None
    if lag_curve is not None:
        arrays = {"lags": lag_curve["lags"], "centred_mse": lag_curve["centred_mse"] * sq, "mse": lag_curve["mse"] * sq}
        for a in arrays.values():
            a.setflags(write=False)
        curve = MappingProxyType(arrays)
    return ErrorSourcesResult(
        mse=mse_r, components=_freeze(restored), scatter_size=size, shares=_freeze(shares), bias=float(bias_s * scale),
        slope=float(slope), intercept=float(intercept * scale), lag=int(lag), lag_label=label,
        max_lag=(L if (test_lags and lag_ran) else None), lag_curve=curve, lag_gain=float(lag_gain), n_used=N, n_input=n,
        nonlinearity_estimated=bool(nl_est), shape=shape, outlier_ratio=float(ratio),
        outlier_text=outlier_override or _outlier_text(ratio), notes=tuple(notes_), step=step,
        correlations=_freeze(correlations) if correlations is not None else None,
        pair_correlation=_freeze(pair_correlation) if pair_correlation is not None else None, **(lag_extra or {}))


def _series_keys(items, n, with_lag):
    """(times, place codes, split by place) from ``near["time"]`` and ``near["place"]``.

    The times of points without one are infinite. The place codes are 0 unless the places repeat (at most n / 3
    distinct places), when each place is a series.
    """
    item = items["time"]
    if item.kind not in ("number", "time"):
        raise ValueError("near['time'] must be numbers or datetimes, one per point.")
    if with_lag:
        for name in ("time", "place"):
            if name in items and items[name].missing.any():
                raise ValueError(f"near[{name!r}] has missing values, and max_lag needs a {name} for every point. "
                                 f"Remove those points or leave max_lag out.")
    times = np.where(item.missing, np.inf, item.x[:, 0])
    place = items.get("place")
    codes, distinct = codes_of(place, n)
    by_place = place is not None and repeats(distinct, n)
    return times, (codes if by_place else np.zeros(n, dtype=np.int64)), by_place


def error_sources(predictions, observations, max_lag: Optional[int] = None, time_step=None, n_blocks: int = 5,
                  n_boot: int = 500, seed=None, block_length: Optional[int] = None, near=None) -> ErrorSourcesResult:
    """Split the MSE of a prediction series into timing, bias, amplitude, nonlinearity and scatter components.

    Args:
        predictions: 1-D predicted series in time order, equally spaced.
        observations: 1-D observed series, same length and time stamps. Two pandas Series must have
            equal indexes (and two xarray DataArrays equal coordinates), or ``ValueError`` asks you
            to align them first. If only one input has an index, the values pair by position.
        max_lag: largest shift (in steps) to test, an integer with 0 <= max_lag < n / 4.
            None (default) or 0 skips the timing step, which suits unordered data such as
            flattened maps. With a lag, pairs are compared on the window of indices
            [max_lag, n - max_lag) and an index is dropped if any value needed at any tested
            shift is missing, so every shift uses the same points.
        time_step: only labels the lag: a positive number, or a string with a number and a unit
            such as "1 h" or "30 min". The lag is shown as steps times that number, for example "2 h".
            Not allowed when ``near["time"]`` holds datetimes, which already set the step.
        n_blocks: number of contiguous time blocks (an integer >= 2) for the cross-validation of the curve step.
            Fewer are used if blocks would be too short.
        n_boot: number of moving-block-bootstrap resamples for the range of the lag (an integer >= 0;
            0 skips the bootstrap, with a note, and a shift is then accepted on the 5% gain rule alone).
        seed: seed or ``numpy.random.Generator`` for the bootstrap (None: fresh randomness, so a borderline
            range can change between calls).
        block_length: bootstrap block length in steps (integer, 1 <= block_length <= N). The default is
            max(2 * max_lag + 1, round(N ** (1 / 3))), capped at N // 2; for hourly data,
            block_length=24 (whole days) gives wider ranges.
        near: None, or a mapping from a name to one value per point (numbers, datetimes, labels, or coordinates:
            an (n, d) array, a tuple of d arrays, or a mapping with exactly "lat" and "lon" in degrees). The
            correlation of the leftover error between points that are close in each item, and for the pair
            that gains most, is reported in ``correlations`` and ``pair_correlation``. The names are free, but two
            have a meaning: with "time", the shifts of the timing step are real time steps (the rows may be in any
            order and several places may share the times; "place" splits them into series), and the curve
            step cross-validates over blocks of time. Pandas and xarray values must have the index of the
            observations. A point with a missing value is left out of the correlation check only; with
            ``max_lag`` a missing time or place raises ``ValueError``. None: nothing changes.

    Returns:
        An ``ErrorSourcesResult``. Print it for a plain-language summary.

    Raises:
        ValueError: for inputs that are not 1-D, unequal in length, shorter than 20 valid
            points, or for a bad ``max_lag``, ``time_step``, ``n_blocks``, ``n_boot``, ``block_length`` or ``near``
            (also: times that repeat at one place, or are not equally spaced, when ``max_lag`` is given, and
            ``time_step`` together with datetimes in ``near["time"]``).

    Emits a ``MetricWarning`` when the observations are constant on the window (the amplitude,
    nonlinearity and scatter components are then NaN) or a component cannot be stored as a float.

    The five components add up to the MSE of the unshifted series on the window. Shift: the lag
    is chosen on the mean-removed MSE over k in [-max_lag, max_lag] (positive k: the model is late, so
    prediction[i + k] is compared with observation[i]), and accepted only if it cuts that MSE by
    at least 5% and the 90% range of the best lag over a moving block bootstrap (Kuensch 1989)
    excludes 0; otherwise the lag is 0 and a note says so. A best shift at the edge of the
    search (+-max_lag) is not accepted: ``lag_at_edge`` is set and the lag is 0. Bias, amplitude and the linear residual are
    the systematic and unsystematic components of ``MSEsystematic`` (Willmott 1981) on the shifted
    series. Nonlinearity is the gain in time-blocked cross-validated squared error of an isotonic
    curve over a straight line, and scatter is the linear residual minus it. A note
    appears when the curve explains at least 10% of the linear residual and bias plus amplitude are at least 5% of the
    MSE, because a curve such as a ceiling also shifts the mean and flattens the line. The nonlinearity
    and outlier steps are this library's own methods. With ``near``, the scatter is also checked for
    correlation between points that are close in each item (see docs/error-sources.md).

    References:
        Ebert and McBride (2000). Verification of precipitation in weather systems: determination of systematic errors. Journal of Hydrology 239:179-202, Sect. 2.3, Eq. 1-6. https://doi.org/10.1016/S0022-1694(00)00343-7
        Hoffman, Liu, Louis and Grassotti (1995). Distortion representation of forecast errors. Monthly Weather Review 123:2758-2770. https://doi.org/10.1175/1520-0493(1995)123<2758:DROFE>2.0.CO;2
        Kuensch (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics 17(3):1217-1241. https://doi.org/10.1214/aos/1176347265
        Willmott (1981). On the validation of models. Physical Geography 2(2):184-194. https://doi.org/10.1080/02723646.1981.10642213
    """
    try:
        obs = as_float(observations)
        pred = as_float(predictions)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"observations and predictions must be numeric arrays: {exc}") from None
    if obs.ndim != 1 or pred.ndim != 1:
        raise ValueError("observations and predictions must be 1-D.")
    if obs.shape != pred.shape:
        raise ValueError(f"observations and predictions must have the same length, got {obs.size} and {pred.size}.")
    check_labels_aligned(observations, predictions, "the predictions")
    n = int(obs.size)
    items = None if near is None else read_near(near, observations, n)
    has_time = items is not None and "time" in items
    n_blocks = _check_int("n_blocks", n_blocks, 2)
    n_boot = _check_int("n_boot", n_boot, 0)
    if block_length is not None:
        block_length = _check_int("block_length", block_length, 1)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    step = _parse_time_step(time_step)
    if step is not None and has_time and items["time"].kind == "time":
        raise ValueError("time_step cannot be used when near['time'] holds datetimes, because the datetimes already set "
                         "the time step and the two could disagree. Leave time_step out.")
    notes = []
    if max_lag is None:
        L = 0
    else:
        L = _check_int("max_lag", max_lag, 0)
        if 4 * L >= n and not has_time:
            raise ValueError(f"max_lag must be below n / 4 = {n / 4:g} (n = {n}), got {L}.")
    test_lags = L > 0

    # With near["time"] and a lag, the rows go in order of (place, time) with empty rows at every gap, so that a shift is a real time shift.
    src, times, places = None, None, None
    if has_time:
        times, places, by_place = _series_keys(items, n, test_lags)
        if test_lags:
            n_times = int(np.unique(times).size)
            if 4 * L >= n_times:
                time_grid(times, places, by_place, 0)  # a repeated time or an uneven step is reported first
                raise ValueError(f"max_lag must be below the number of distinct times / 4 = {n_times / 4:g} (distinct times = {n_times}), got {L}.")
            src = time_grid(times, places, by_place, L)
            real = src >= 0
            at = np.where(real, src, 0)
            obs, pred = np.where(real, obs[at], np.nan), np.where(real, pred[at], np.nan)
    n_rows = int(obs.size)

    # Common window and valid indices.
    fin_o, fin_p = np.isfinite(obs), np.isfinite(pred)
    if test_lags:
        bad = np.concatenate(([0], np.cumsum(~fin_p)))
        i = np.arange(L, n_rows - L)
        ok = fin_o[i] & ((bad[i + L + 1] - bad[i - L]) == 0)
        idx = i[ok]
        in_window = n_rows - 2 * L
    else:
        idx = np.flatnonzero(fin_o & fin_p)
        in_window = n
    N = int(idx.size)
    if N < MIN_POINTS:
        missing_p = not np.all(fin_p if src is None else fin_p[src >= 0])
        cause = "one missing prediction" if src is None else "each gap and each new place"
        hint = (f" With max_lag={L}, {cause} removes up to {2 * L + 1} indices; try a smaller max_lag or max_lag=None."
                if test_lags and (missing_p or src is not None) else "")
        raise ValueError(f"At least {MIN_POINTS} valid points are needed on the comparison window, found {N}." + hint)
    if src is not None:
        valid = int(np.sum(fin_o[real] & fin_p[real]))
        if 2 * N < valid:
            notes.append(f"Only {N} of {valid} points are on the common window of all tested shifts; try a smaller max_lag.")
    elif N < in_window:
        notes.append(f"{in_window - N} of {in_window} points on the comparison window were dropped because of missing or non-finite values"
                     + (" (an index is dropped if any value needed at any tested shift is missing)." if test_lags else "."))
    edge = f"the first and last {L} points" if src is None else "the points without a partner at every shift"
    if src is not None:
        notes.append(f"The components are computed on the {N} points that have a partner at every tested shift; the others are used only as shift partners.")
    elif test_lags:
        notes.append(f"The first and last {L} points are used only as shift partners; the components are computed on the other {N}.")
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

    p0 = p_all[idx]
    mse0 = float(np.mean((p0 - o) ** 2))
    if mse0 == 0:
        notes.append("The predictions equal the observations on the window; every component is 0.")
        zero = _empty_shares(0.0)
        notes[:] = [n for n in notes if "shift partners" not in n]
        if test_lags:
            notes.append(f"Timing was not tested (nothing to explain); {edge} are left out of the window.")
        if items is not None:
            notes.append("The correlation of the leftover error was not checked because the predictions equal the observations.")
        return _make_result(scale, step, test_lags, L, N, n, zero, 0.0, 0.0, 1.0, 0.0, 0, None, 0.0, True, None, nan, notes, lag_ran=False,
                     outlier_override="not computed (the predictions equal the observations)")

    constant = bool(np.ptp(o) <= 1e-12 * float(np.max(np.abs(o))))
    if constant:
        bias_s = float(np.mean(p0) - np.mean(o))
        text = ("The observations are constant on the window, so the amplitude (slope of the predictions on the "
                "observations) is undefined; amplitude, nonlinearity and scatter are NaN. Timing is not tested either.")
        warnings.warn(text, MetricWarning, stacklevel=2)
        notes.append(text)
        components = {"timing": 0.0, "bias": bias_s ** 2, "amplitude": nan, "nonlinearity": nan, "scatter": nan}
        notes[:] = [n for n in notes if "shift partners" not in n]
        if test_lags:
            notes.append(f"{edge[0].upper() + edge[1:]} are left out of the window (it is the one the timing step would use).")
        if items is not None:
            notes.append("The correlation of the leftover error was not checked because the observations are constant.")
        return _make_result(scale, step, test_lags, L, N, n, components, mse0, bias_s, nan, nan, 0, None, 0.0, False, None, nan, notes, lag_ran=False,
                     outlier_override="not computed (the observations are constant)")

    rows = idx if src is None else src[idx]
    group = cv_order = None
    if has_time:
        window_times = times[rows]
        cv_order = np.lexsort((places[rows], window_times))
        group = np.unique(window_times, return_inverse=True)[1].ravel() if test_lags else None

    # Step 1: timing.
    lag, lag_curve, lag_gain, lag_extra, raw = _timing_step(p_all, o, idx, L, n_boot, block_length, rng, mse0, notes, group)

    mse_k = float(raw[lag + L]) if test_lags else mse0
    displacement = mse0 - mse_k if lag != 0 else 0.0
    pk = p_all[idx + lag]

    bias_s, slope, intercept, components, estimated, shape, ratio, resid = _mse_split(o, pk, mse0, displacement, n_blocks, notes, cv_order)
    correlations = pair = None
    if items is not None:
        correlations, pair, extra = check_scatter(resid, items, rows, rng)
        notes.extend(extra)
    return _make_result(scale, step, test_lags, L, N, n, components, mse0, bias_s, slope, intercept, lag, lag_curve, lag_gain, estimated, shape, ratio, notes,
                        lag_extra=lag_extra, correlations=correlations, pair_correlation=pair)

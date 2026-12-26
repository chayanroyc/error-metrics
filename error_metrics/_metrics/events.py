"""Event-based metrics: information noise, event scores and pinball loss."""

import math
import numpy as np
from typing import Tuple

from .._checks import is_real_number as _is_real_number, to_float as _to_float
from .._helpers import _ArgumentError, _Undefined, _mean, _reject_complex
from .._pairs import as_float as _as_float, check_labels_aligned as _check_labels_aligned, cut_by_mask as _cut_by_mask, unmask as _unmask
from .._registry import MetricRegistry, NO_IDEAL


class _EventMetrics:
    """Event-based metrics: information noise, event scores and pinball loss."""

    def _array_at_kept(self, values: np.ndarray, name: str) -> np.ndarray:
        """Float array (a scalar is broadcast) aligned with the kept points, after non-finite pairs were dropped."""
        if values.ndim == 0:
            values = np.full(self._keep_mask.size, float(values))
        elif values.shape == self._input_shape or (values.ndim == 1 and values.size == self._keep_mask.size):
            values = values.ravel()
        else:
            raise _ArgumentError(
                f"{name} has shape {values.shape}, but the inputs have shape {self._input_shape} "
                f"({self._keep_mask.size} values). Pass a number, an array of that shape, or a 1-D array "
                f"with {self._keep_mask.size} values."
            )
        return _cut_by_mask(values, self._keep_mask)

    def _climatology_at_kept(self, climatology) -> np.ndarray:
        """Climatology as a float array aligned with the kept points (after non-finite pairs were dropped)."""
        _reject_complex(climatology, "climatology")
        try:
            clim = _as_float(climatology)
        except (TypeError, ValueError):
            raise _ArgumentError("climatology must be None, a number or an array of numbers.") from None
        one_number = clim.ndim == 0
        clim = self._array_at_kept(clim, "climatology")
        if not one_number:
            _check_labels_aligned(self._labelled_observations, climatology, "INE climatology", name="climatology", gaps=False)
        if not np.all(np.isfinite(clim)):
            raise _ArgumentError("climatology is not finite at some points that have a finite prediction and observation.")
        return clim

    def _weights_at_kept(self, weights) -> np.ndarray:
        """INE weights aligned with the kept points, divided by their maximum and normalised to sum 1."""
        message = "weights must be an array of finite, non-negative real numbers"
        try:
            raw = np.asarray(_unmask(weights))
        except (TypeError, ValueError):
            raise _ArgumentError(message + ".") from None
        if raw.ndim == 0:
            raise _ArgumentError("weights is a single number. A constant weight is the same as weights=None, pass None.")
        if raw.dtype.kind not in "iuf":
            raise _ArgumentError(message + f"; {raw.dtype} values are not accepted.")
        w = self._array_at_kept(raw.astype(float), "weights")
        _check_labels_aligned(self._labelled_observations, weights, "INE weights", name="weights", gaps=False)
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise _ArgumentError(message + " at every point that has a finite prediction and observation.")
        top = w.max() if w.size else 0.0
        if not top > 0:
            raise _ArgumentError("weights sum to 0 at the kept points.")
        w = w / top
        return w / w.sum()

    @MetricRegistry.register(
        "Information and Noise Error", "INE", "Information error and noise error (Bonavita and Geer 2026)",
        best=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        components=(
            ("total", "total error"),
            ("IE", "information error"),
            ("NE", "noise error"),
            ("FI", "forecast information"),
            ("ACC", "anomaly correlation"),
            ("SDAF / SDAV", "forecast anomaly size over observed anomaly size"),
        ),
        overall_first=True,
        ratio=frozenset([5]),
        per_point=("climatology", "weights"),
        weighted=True,
    )
    def information_noise(self, climatology=None, subtract_mean: bool = True, weights=None) -> Tuple[float, float, float, float, float, float]:
        """Information and Noise Error (INE).

        Splits the error of a forecast into the component along the observed anomaly (information error, IE) and the component at right angles to it (noise error, NE). An anomaly is the departure from a climatology, a reference state such as the long-term mean. IE grows when the forecast anomaly is too small or too large. NE grows with forecast variability that is unrelated to the observed anomaly. Optional point weights give the area-weighted form of the paper.

        Formula: let x_f = pred, x_t = obs and x_c = climatology (0 when None). Then d_f = x_f - x_c and d_t = x_t - x_c, each minus its own mean when subtract_mean=True.
            SDAF = sqrt(mean(d_f^2)), SDAV = sqrt(mean(d_t^2)), p = mean(d_f * d_t)
            ACC = p / (SDAF * SDAV)
            FI = p / SDAV^2 = ACC * SDAF / SDAV
            IE = |1 - FI| * SDAV
            NE = sqrt(mean((d_f - FI * d_t)^2))
            total = STDE = sqrt(mean((e - mean(e))^2)) with e = pred - obs, or the RMSE = sqrt(mean(e^2)) when subtract_mean=False
        All means have equal weights 1/n and no Bessel correction. With weights, every mean is sum(w_i x_i) with w_i normalised to sum 1 (Eq. A1-A12), including the means removed when subtract_mean=True. The total is then sqrt(sum w_i (e_i - m)^2) with m = sum(w_i e_i), or sqrt(sum w_i e_i^2). The paper's Eq. A36 prints the STDE without the square inside the sum. The squared form keeps total^2 = IE^2 + NE^2.
        Identity: total^2 = IE^2 + NE^2. NE comes from the rejection vector d_f - FI * d_t, not from this identity.
        Returns: the tuple (total, IE, NE, FI, ACC, SDAF / SDAV). FI is the forecast information and ACC is the anomaly correlation. With subtract_mean=False, ACC is the uncentred cosine (RACC in the paper) and the total is the RMSE.
        Range: total, IE and NE are 0 and above. ACC is -1 to 1. FI is any real number. It is negative when ACC is negative and above 1 when the forecast anomaly is too large and well aligned. SDAF / SDAV is 0 and above. Best value: (0, 0, 0, 1, 1, 1). Units: total, IE and NE have the units of the data. FI, ACC and the ratio have none.
        Arguments: climatology is None (default), a number, or an array. The array has the shape of the inputs or the same number of values flattened. It is given for the original inputs, before non-finite pairs are dropped, and must be finite at every kept point. subtract_mean is True (default) or False. True removes the mean of each anomaly, as in Appendix A of the paper (ECMWF practice). weights is None (default, equal weights) or an array of finite, non-negative real numbers with the shape of the inputs or the same number of values flattened. It is given for the original inputs and cut to the kept pairs. A single number, a boolean, complex or string array, a wrong size, a NaN, infinity or negative value at a kept point, and weights that sum to 0 at the kept points raise ValueError.
        Needs: optional climatology and weights. subtract_mean=False needs a climatology and raises ValueError without one, because uncentred values depend on the zero point of the unit. Pairs with a NaN or an infinity are dropped.
        Undefined (NaN with a MetricWarning) when: the observed anomaly is 0 or negligible, which includes a single point and constant observations. All six values are NaN. Negligible means SDAV is at or below 1e-12 times max(1, C), where the data are divided by their largest absolute value and C is the largest absolute climatology on that scale (after its mean is removed when subtract_mean=True). ACC alone is NaN when SDAF is at or below the same bound. If the predictions equal the observations, the result is the best value.
        Names: this is the Bonavita and Geer (2026) convention. Their forecast information (FI) is the signed square root of the FI of Feng et al. (2024). Their NE differs from the forecast noise FN of Feng et al., which is FN = r.r / a_t^2.
        Notes: With point_weights on the data and no weights argument, INE uses the point_weights as its weights and gives the same values, up to rounding, as the weights argument with the same numbers. Passing both raises ValueError, unless the point_weights are all equal. A pair with point weight 0 is removed before climatology is cut to the kept pairs. Weights are area weights such as cos(latitude) per grid point in the paper. Only the ratios matter, because the weights are scaled to sum 1. FI is then the weighted least-squares slope. A point with weight 0 does not count. Flattening a 2-D field gives one pooled score, not the paper's average of per-forecast scores (Eq. A13-A18). These weights belong to INE per point and are unrelated to rank(weights=...), which weights metrics.
            With equal weights, climatology=None (or a constant climatology) and subtract_mean=True, FI equals the slope of the least-squares fit of pred on obs. IE^2 equals the 'amplitude' component of error_sources. NE^2 equals its 'nonlinearity' plus 'scatter' components at lag 0 (error_metrics/diagnose.py). This equivalence holds only for equal weights.
            Adding the same constant to pred, obs and climatology leaves the six values unchanged. Multiplying all three by a positive factor multiplies total, IE and NE by it and leaves FI, ACC and the ratio unchanged.
        Example: obs [2, 2, 4, 4, 6], pred [1, 2, 3, 5, 4] gives (1.0198, 0.4276, 0.9258, 0.7143, 0.7559, 0.9449).

        References:
            Bonavita and Geer (2026). Forecast verification using information and noise. Quarterly Journal of the Royal Meteorological Society 152:e70109, Eq. 1-15 and Appendix A (A1-A12 for the weights). https://doi.org/10.1002/qj.70109
            Feng, Toth, Zhang and Pena (2024). Ensemble forecasting: a foray of dynamics into the realm of statistics. Quarterly Journal of the Royal Meteorological Society 150(762):2537-2560. Bonavita and Geer revise its forecast information and forecast noise scores. https://doi.org/10.1002/qj.4745
        """
        if not isinstance(subtract_mean, (bool, np.bool_)):
            raise _ArgumentError("subtract_mean must be True or False.")
        if climatology is None:
            if not subtract_mean:
                raise _ArgumentError(
                    "INE with subtract_mean=False needs a climatology: uncentred values depend on the zero point of the unit."
                )
            clim = 0.0
        else:
            clim = self._climatology_at_kept(climatology)
        if weights is not None and self._w is not None:
            raise _ArgumentError("INE got weights and the data has point_weights. Pass one of them: "
                                 "point_weights alone weights every metric, weights alone only INE.")
        # Without its own weights, INE uses the point_weights of the data (already kept pairs only, normalised).
        w = self._w if weights is None else self._weights_at_kept(weights)
        if w is None:
            mean = _mean
        else:

            def mean(x):
                return x[0] if x.min() == x.max() else float(np.sum(w * x))
        scale = self._common_scale or 1.0
        pred = self.predictions / scale
        obs = self.observations / scale
        clim = np.broadcast_to(np.asarray(clim, dtype=float), pred.shape) / scale
        if subtract_mean:
            # Centre each series before taking differences. This equals removing the mean of each
            # anomaly, and it avoids losing digits when the climatology is far from the data.
            pred = pred - mean(pred)
            obs = obs - mean(obs)
            clim = clim - mean(clim)
        d_f, d_t, err = pred - clim, obs - clim, pred - obs
        var_f = mean(d_f ** 2)
        var_t = mean(d_t ** 2)
        # After rescaling, pred and obs are at most 1 in size. An anomaly spread at or below 1e-12 of
        # max(1, largest |climatology| after the same centring and rescaling) is rounding noise, and
        # dividing by it gives a meaningless FI. Data scaled by 1e-6 or 1e-12 is unaffected, because
        # the rescaling removes the data's unit.
        clim_max = np.abs(clim) if w is None else np.abs(clim)[w > 0]
        floor = 1e-12 * max(1.0, float(np.max(clim_max)))
        sd_f, sd_t = np.sqrt(var_f), np.sqrt(var_t)
        if sd_t <= floor:
            raise _Undefined("the observed anomaly is 0 or below the rounding bound")
        p = mean(d_f * d_t)
        fi = p / var_t + 0.0
        total = np.sqrt(mean(err ** 2))
        ie = abs(1 - fi) * sd_t
        ne = np.sqrt(mean((d_f - fi * d_t) ** 2))
        ratio = sd_f / sd_t
        if sd_f <= floor:
            raise _Undefined("the forecast anomaly is 0 or below the rounding bound",
                             value=(total * scale, ie * scale, ne * scale, fi, np.nan, ratio))
        acc = min(1.0, max(-1.0, p / (sd_f * sd_t)))
        return total * scale, ie * scale, ne * scale, fi, acc, ratio

    @staticmethod
    def _pinball_alpha(alpha) -> float:
        """Validate the quantile level of the pinball loss."""
        message = "alpha must be a finite real number strictly between 0 and 1"
        if alpha is None:
            raise _ArgumentError(message + "; None is not accepted.")
        _reject_complex(alpha, "alpha")
        value = _to_float(alpha) if _is_real_number(alpha) else None
        if value is None:
            raise _ArgumentError(message)
        if not np.isfinite(value) or not 0.0 < value < 1.0:
            raise _ArgumentError(message)
        return value

    @staticmethod
    def _event_arguments(threshold, inclusive, direction="above") -> Tuple[float, bool, str]:
        """Validate the threshold, inclusive and direction arguments of the event scores."""
        message = "threshold must be a finite real number in the units of the data"
        if threshold is None:
            raise _ArgumentError(message + "; None is not accepted.")
        _reject_complex(threshold, "threshold")
        value = _to_float(threshold) if _is_real_number(threshold) else None
        if value is None:
            raise _ArgumentError(message)
        if not np.isfinite(value):
            raise _ArgumentError(message)
        if not isinstance(inclusive, (bool, np.bool_)):
            raise _ArgumentError("inclusive must be True or False.")
        if not isinstance(direction, str) or direction not in ("above", "below"):
            raise _ArgumentError(f'direction must be the string "above" or "below", got {direction!r}.')
        return value, bool(inclusive), direction

    def contingency_table(self, threshold, inclusive: bool = True, *, direction: str = "above") -> Tuple[int, int, int, int]:
        """2x2 contingency table of events. Not a registered metric.

        With direction="above" (default) an event is a value >= threshold (inclusive=True) or > threshold (inclusive=False). With direction="below" an event is a value <= threshold (inclusive=True) or < threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions, after pairs with a NaN or an infinity were dropped.
        Returns: the tuple (a, b, c, d) of ints. a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither). Their sum is the number of kept pairs.
        Arguments: threshold is a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive must be True or False. direction must be the string "above" (default) or "below", given by keyword.
        """
        value, inclusive, direction = self._event_arguments(threshold, inclusive, direction)
        obs, pred = self.observations, self.predictions
        if direction == "above":
            obs_event, pred_event = (obs >= value, pred >= value) if inclusive else (obs > value, pred > value)
        else:
            obs_event, pred_event = (obs <= value, pred <= value) if inclusive else (obs < value, pred < value)
        a = int(np.count_nonzero(obs_event & pred_event))
        b = int(np.count_nonzero(~obs_event & pred_event))
        c = int(np.count_nonzero(obs_event & ~pred_event))
        d = int(np.count_nonzero(~obs_event & ~pred_event))
        return a, b, c, d

    @MetricRegistry.register(
        "Event Scores", "EventScores", "Binary event scores from a 2x2 contingency table (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI)",
        best=(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        components=(
            ("FBI", "predicted events per observed event"),
            ("POD", "hit rate"),
            ("FAR", "share of predicted events that did not occur"),
            ("POFD", "false alarm rate"),
            ("CSI", "threat score"),
            ("ETS", "Gilbert skill score"),
            ('HSS', "Heidke skill score, equals Cohen's kappa"),
            ("PSS", "Hanssen-Kuipers discriminant"),
            ("SEDI", "symmetric extremal dependence index"),
        ),
        requires=('threshold',),
        overall_first=False,
        weighted=False,
    )
    def event_scores(self, threshold=None, inclusive: bool = True, *, direction: str = "above") -> Tuple[float, float, float, float, float, float, float, float, float]:
        """Binary event scores (EventScores).

        Turns each pair into an event or a non-event and scores the 2x2 contingency table, which counts hits, false alarms, misses and correct negatives. With direction="above" (default) an event is a value >= threshold (inclusive=True) or > threshold (inclusive=False). With direction="below" an event is a value <= threshold (inclusive=True) or < threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions.

        Formula: with a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither) and T = a + b + c + d. H = a / (a + c) is the hit rate and F = b / (b + d) is the false alarm rate.
            FBI = (a + b) / (a + c)
            POD = H
            FAR = b / (a + b)
            POFD = F
            CSI = a / (a + b + c)
            ETS = (a - a_r) / (a + b + c - a_r) with a_r = (a + b)(a + c) / T
            HSS = 2(ad - bc) / [(a + c)(c + d) + (a + b)(b + d)]
            PSS = H - F
            SEDI = [ln F - ln H - ln(1 - F) + ln(1 - H)] / [ln F + ln H + ln(1 - F) + ln(1 - H)]
        Returns: the tuple (FBI, POD, FAR, POFD, CSI, ETS, HSS, PSS, SEDI).
        Range: FBI is 0 and above, where 1 means as many predicted events as observed ones. POD, FAR, POFD and CSI are 0 to 1. ETS is -1/3 to 1. HSS, PSS and SEDI are -1 to 1, where 0 means no skill. Best value: (1, 1, 0, 0, 1, 1, 1, 1, 1). Units: none.
        Arguments: threshold is required, a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive is True (default) or False. direction is "above" (default) or "below", given by keyword. Any other value of inclusive or direction raises ValueError.
        Needs: threshold, which has no default.
        Undefined (NaN with a MetricWarning, only the affected components) when: a + c = 0 (no observed event), which gives NaN for FBI, POD, PSS and SEDI. b + d = 0 (every observation is an event) gives NaN for POFD, PSS and SEDI. a + b = 0 (no predicted event) gives NaN for FAR. a + b + c = 0 (no event in either series) gives NaN for CSI, ETS and HSS. A zero denominator of ETS or HSS gives NaN for that score, which happens when every pair is a hit or every pair is a correct negative. SEDI is also NaN when H or F is 0 or 1, because a logarithm of 0 appears, except that SEDI is 1 when b = c = 0 with a > 0 and d > 0 (see Notes). The other components are returned.
            A perfect forecast (predictions equal to observations) returns the best tuple. A MetricWarning accompanies it only when the series hold no event or only events, because then b = c = 0 leaves a ratio empty. With events and non-events in the data no warning is given.
        Names: CSI is also called the threat score. ETS is also called the Gilbert skill score. PSS is also called the Hanssen-Kuipers discriminant and the true skill statistic. It is not the TSS of this library, which is the Taylor Skill Score. HSS equals Cohen's kappa for a 2x2 table.
        Notes: Pairs with a NaN or an infinity are dropped before counting. all_metrics() skips EventScores unless params has an "EventScores" entry that supplies the threshold, for example params={"EventScores": {"threshold": 5}}, and params={"EventScores": {"threshold": 5, "direction": "below"}} counts values at or below 5. contingency_table(threshold, inclusive, direction="above") returns the counts (a, b, c, d). With direction="above", when both series hold only 0 and 1 and the threshold is above 0 and at most 1, CSI equals FoM / 100. This does not hold for direction="below".
            SEDI for b = c = 0: the formula has ln F = ln 0 and ln(1 - H) = ln 0 there, so it has no value. For a table with b = c = 0, a > 0 and d > 0 this library returns SEDI = 1, the same value a perfect forecast returns. That is the library's convention for a table without misses or false alarms, not a value of the formula. verif and MET return NaN for this table. A table with b = 0 and c > 0, or c = 0 and b > 0, stays NaN.
        Example: obs [5, 5, 5, 0, 0, 0], pred [5, 5, 0, 5, 0, 0] and threshold 2.5 give a = 2, b = 1, c = 1, d = 2 and (1.0, 0.6667, 0.3333, 0.3333, 0.5, 0.2, 0.3333, 0.3333, 0.4608).

        References:
            Peirce (1884). The numerical measure of the success of predictions. Science ns-4(93):453-454 (PSS). https://doi.org/10.1126/science.ns-4.93.453.b
            Gilbert (1884). Finley's tornado predictions. American Meteorological Journal 1(5):166-172 (ETS and CSI). No DOI was found.
            Heidke (1926). Berechnung des Erfolges und der Guete der Windstaerkevorhersagen im Sturmwarnungsdienst. Geografiska Annaler 8(4):301-349 (HSS). https://doi.org/10.1080/20014422.1926.11881138
            Ferro and Stephenson (2011). Extremal dependence indices: improved verification measures for deterministic forecasts of rare binary events. Weather and Forecasting 26:699-713 (SEDI). https://doi.org/10.1175/WAF-D-10-05030.1
            Hogan and Mason (2012). Deterministic forecasts of binary events. In Jolliffe and Stephenson (eds), Forecast Verification: A Practitioner's Guide in Atmospheric Science, 2nd ed., Wiley (definitions). https://doi.org/10.1002/9781119960003.ch3
        """
        a, b, c, d = self.contingency_table(threshold, inclusive, direction=direction)
        total = a + b + c + d
        nan = float("nan")
        hit_rate = a / (a + c) if a + c else nan
        false_rate = b / (b + d) if b + d else nan
        fbi = (a + b) / (a + c) if a + c else nan
        far = b / (a + b) if a + b else nan
        csi = a / (a + b + c) if a + b + c else nan
        # a_r = (a + b)(a + c) / T. Multiplying by T keeps the zero test of the denominator exact.
        ets_den = (a + b + c) * total - (a + b) * (a + c)
        ets = (a * total - (a + b) * (a + c)) / ets_den if ets_den else nan
        hss_den = (a + c) * (c + d) + (a + b) * (b + d)
        hss = 2 * (a * d - b * c) / hss_den if hss_den else nan
        pss = hit_rate - false_rate
        if a and b and c and d:
            ln_f, ln_h = math.log(b / (b + d)), math.log(a / (a + c))
            ln_nf, ln_nh = math.log(d / (b + d)), math.log(c / (a + c))
            sedi = (ln_f - ln_h - ln_nf + ln_nh) / (ln_f + ln_h + ln_nf + ln_nh)
        elif b == 0 and c == 0 and a and d:
            sedi = 1.0
        else:
            sedi = nan
        value = (fbi, hit_rate, far, false_rate, csi, ets, hss, pss, sedi)
        if all(v == v for v in value):
            return value
        causes = []
        if a + c == 0:
            causes.append("the observations have no event (a + c = 0), so FBI, POD, PSS and SEDI have no hit rate")
        if b + d == 0:
            causes.append("every observation is an event (b + d = 0), so POFD, PSS and SEDI have no false alarm rate")
        if a + b == 0:
            causes.append("the predictions have no event (a + b = 0), so FAR has a zero denominator")
        if a + b + c == 0:
            causes.append("neither series has an event (a + b + c = 0), so CSI, ETS and HSS have a zero denominator")
        elif ets_den == 0:
            causes.append("every pair is a hit (b = c = d = 0), so ETS and HSS have a zero denominator")
        if a + c and b + d and not (a and b and c and d) and (b or c):
            causes.append("the hit rate or the false alarm rate is 0 or 1 (a, b, c or d is 0), so SEDI needs the logarithm of 0")
        raise _Undefined("some components have a zero denominator or need a logarithm of 0. " + ". Also, ".join(
            c[0].upper() + c[1:] for c in causes), value=value)

    @MetricRegistry.register(
        "Classification Scores", "ClassScores",
        "Binary classification scores from a 2x2 contingency table (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA)",
        best=(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        components=(
            ("TNR", "specificity, hit rate of non-events"),
            ("NPV", "negative predictive value"),
            ("FOR", "false omission rate"),
            ("LR-", "negative likelihood ratio"),
            ("ACC", "accuracy, share of correct pairs"),
            ("F1", "harmonic mean of precision and recall"),
            ("F2", "F-measure with beta = 2"),
            ("MCC", "Matthews correlation coefficient"),
            ("MK", "markedness"),
            ("BA", "balanced accuracy"),
        ),
        requires=('threshold',),
        overall_first=False,
        weighted=False,
    )
    def class_scores(self, threshold=None, inclusive: bool = True, *, direction: str = "above") -> Tuple[float, float, float, float, float, float, float, float, float, float]:
        """Binary classification scores (ClassScores).

        Turns each pair into an event or a non-event and scores the same 2x2 contingency table as EventScores, with the scores that are named in the classification literature instead of the forecast verification literature. With direction="above" (default) an event is a value >= threshold (inclusive=True) or > threshold (inclusive=False). With direction="below" an event is a value <= threshold (inclusive=True) or < threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions.

        Formula: with a = hits (event in both), b = false alarms (event in the predictions only), c = misses (event in the observations only), d = correct negatives (event in neither) and T = a + b + c + d.
            TNR = d / (b + d)
            NPV = d / (c + d)
            FOR = c / (c + d)
            LR- = [c / (a + c)] / [d / (b + d)]
            ACC = (a + d) / T
            F1 = 2a / (2a + b + c)
            F2 = 5a / (5a + 4c + b), the case beta = 2 of F_beta = (1 + beta^2) a / [(1 + beta^2) a + beta^2 c + b]
            MCC = (ad - bc) / sqrt[(a + b)(a + c)(b + d)(c + d)]
            MK = a / (a + b) + d / (c + d) - 1
            BA = [a / (a + c) + d / (b + d)] / 2
        Returns: the tuple (TNR, NPV, FOR, LR-, ACC, F1, F2, MCC, MK, BA).
        Range: TNR, NPV, FOR, ACC, F1 and F2 are 0 to 1. LR- is 0 and above. MCC and MK are -1 to 1. BA is 0 to 1. Best value: (1, 1, 0, 0, 1, 1, 1, 1, 1, 1). Units: none.
        Arguments: threshold is required, a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive is True (default) or False. direction is "above" (default) or "below", given by keyword. Any other value of inclusive or direction raises ValueError.
        Needs: threshold, which has no default.
        Undefined (NaN with a MetricWarning, only the affected components) when: a + c = 0 (no observed event) gives NaN for LR-, MCC and BA. b + d = 0 (every observation is an event) gives NaN for TNR, LR-, MCC and BA. a + b = 0 (no predicted event) gives NaN for MCC and MK. c + d = 0 (no predicted non-event) gives NaN for NPV, FOR, MCC and MK. d = 0 gives NaN for LR-, because its denominator is the specificity. a + b + c = 0 (no event in either series) gives NaN for F1 and F2. ACC is always defined. The other components are returned.
            A perfect forecast (predictions equal to observations) returns the best tuple. A MetricWarning accompanies it only when the series hold no event or only events, because then b = c = 0 leaves a ratio empty. With events and non-events in the data no warning is given.
        Names: TNR is also called specificity and selectivity, and equals 1 - POFD of EventScores. NPV and FOR add to 1. ACC is also called the Rand accuracy or the fraction correct. F1 is the harmonic mean of precision (1 - FAR of EventScores) and recall (POD of EventScores). MK is also called markedness (Powers 2011), and MK = 1 - FAR - FOR. MCC is also called the phi coefficient. BA is also called balanced accuracy and equals (POD + TNR) / 2 and (PSS + 1) / 2. The average class accuracy of Bhowan et al. (2012), W * TPR + (1 - W) * TNR, is BA for the weight W = 0.5. Other weights are not computed here, because W is chosen by the user and is not a property of the data. Hamming loss for one binary label is the share of wrong pairs, (b + c) / T, which is 1 - ACC. EventScores already holds TPR (POD), FPR (POFD), PPV (1 - FAR), FDR (FAR), informedness (PSS, also called Youden's J and the bookmaker informedness) and Cohen's kappa (HSS).
        Notes: Pairs with a NaN or an infinity are dropped before counting. all_metrics() skips ClassScores unless params has a "ClassScores" entry that supplies the threshold, for example params={"ClassScores": {"threshold": 5}}. contingency_table(threshold, inclusive, direction="above") returns the counts (a, b, c, d). F1 and F2 are written with the counts, so they are NaN only when a + b + c = 0. The form 2 * PPV * TPR / (PPV + TPR) is undefined whenever PPV or TPR is, which is more often. MCC squared equals PSS * MK of Powers (2011). LR+ and the diagnostic odds ratio have no finite best value and are in DiagRatios.
        Example: obs [5, 5, 5, 0, 0, 0], pred [5, 5, 0, 5, 0, 0] and threshold 2.5 give a = 2, b = 1, c = 1, d = 2 and (0.6667, 0.6667, 0.3333, 0.5, 0.6667, 0.6667, 0.6667, 0.3333, 0.3333, 0.6667).

        References:
            Matthews, B. W. (1975). Comparison of the predicted and observed secondary structure of T4 phage lysozyme. Biochimica et Biophysica Acta 405(2):442-451 (MCC). https://doi.org/10.1016/0005-2795(75)90109-9
            van Rijsbergen, C. J. (1979). Information Retrieval, 2nd ed. Butterworths (F-measure, F_beta). No DOI was found in a Crossref search. The author's online edition is https://www.dcs.gla.ac.uk/Keith/Preface.html
            Powers, D. M. W. (2011). Evaluation: from precision, recall and F-measure to ROC, informedness, markedness and correlation. Journal of Machine Learning Technologies 2(1):37-63 (MK, informedness). No journal DOI was found. The 2020 arXiv posting is https://doi.org/10.48550/arXiv.2010.16061
            Brodersen, K. H., Ong, C. S., Stephan, K. E. and Buhmann, J. M. (2010). The balanced accuracy and its posterior distribution. Proceedings of the 20th International Conference on Pattern Recognition, 3121-3124 (BA). https://doi.org/10.1109/ICPR.2010.764
            Bhowan, U., Johnston, M. and Zhang, M. (2012). Developing new fitness functions in genetic programming for classification with unbalanced data. IEEE Transactions on Systems, Man, and Cybernetics, Part B 42(2):406-421, Eq. (2) (average class accuracy). https://doi.org/10.1109/TSMCB.2011.2167144
            Destercke, S. (2014). Multilabel prediction with probability sets: the Hamming loss case. Communications in Computer and Information Science, 496-505 (Hamming loss). https://doi.org/10.1007/978-3-319-08855-6_50
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 2, rows 2, 4, 7, 9, 11, 12, 13, 15, 16, 34, 37 and 39. The paper prints FOR with the label FDR and the denominator FN + TPN, MCC with TN + PN, F_beta without brackets around 1 + beta^2, and the first term of ACA as TP / (TP + FP). This code follows the original sources, which give FN / (FN + TN), (TN + FN), (1 + beta^2) times the ratio, and TP / (TP + FN). https://doi.org/10.1007/s44150-021-00015-8
        """
        a, b, c, d = self.contingency_table(threshold, inclusive, direction=direction)
        total = a + b + c + d
        nan = float("nan")
        tnr = d / (b + d) if b + d else nan
        npv = d / (c + d) if c + d else nan
        false_omission = c / (c + d) if c + d else nan
        lr_neg = c * (b + d) / (d * (a + c)) if d and a + c else nan
        acc = (a + d) / total
        f1 = 2 * a / (2 * a + b + c) if a + b + c else nan
        f2 = 5 * a / (5 * a + 4 * c + b) if a + b + c else nan
        mcc_den = (a + b) * (a + c) * (b + d) * (c + d)
        mcc = (a * d - b * c) / math.sqrt(mcc_den) if mcc_den else nan
        mk = a / (a + b) + d / (c + d) - 1 if a + b and c + d else nan
        ba = (a / (a + c) + d / (b + d)) / 2 if a + c and b + d else nan
        value = (tnr, npv, false_omission, lr_neg, acc, f1, f2, mcc, mk, ba)
        if all(v == v for v in value):
            return value
        causes = []
        if a + c == 0:
            causes.append("the observations have no event (a + c = 0), so LR-, MCC and BA have no hit rate")
        if b + d == 0:
            causes.append("every observation is an event (b + d = 0), so TNR, LR-, MCC and BA have no specificity")
        if a + b == 0:
            causes.append("the predictions have no event (a + b = 0), so MCC and MK have a zero denominator")
        if c + d == 0:
            causes.append("the predictions have no non-event (c + d = 0), so NPV, FOR, MCC and MK have a zero denominator")
        if d == 0 and a + c and b + d:
            causes.append("there is no correct negative (d = 0), so LR- has a specificity of 0 in its denominator")
        if a + b + c == 0:
            causes.append("neither series has an event (a + b + c = 0), so F1 and F2 have a zero denominator")
        raise _Undefined("some components have a zero denominator. " + ". Also, ".join(
            c[0].upper() + c[1:] for c in causes), value=value)

    @MetricRegistry.register(
        "Diagnostic Ratios", "DiagRatios",
        "Positive likelihood and diagnostic odds ratios from a 2x2 table",
        best=NO_IDEAL,
        components=(
            ("LR+", "positive likelihood ratio"),
            ("DOR", "diagnostic odds ratio"),
        ),
        nan_length=2,
        requires=('threshold',),
        weighted=False,
    )
    def diagnostic_ratios(self, threshold=None, inclusive: bool = True, *, direction: str = "above") -> Tuple[float, float]:
        """Positive likelihood ratio and diagnostic odds ratio (DiagRatios).

        Scores the same 2x2 contingency table as EventScores and ClassScores. Both ratios grow without bound as the forecast improves and become infinite for a forecast without false alarms, so they have no finite best value and are kept apart from ClassScores, which holds every score that has one. With direction="above" (default) an event is a value >= threshold (inclusive=True) or > threshold (inclusive=False). With direction="below" an event is a value <= threshold (inclusive=True) or < threshold (inclusive=False), a direct comparison and not a negation of the data. The rule applies to the observations and to the predictions.

        Formula: with a = hits, b = false alarms, c = misses and d = correct negatives as in ClassScores.
            LR+ = [a / (a + c)] / [b / (b + d)] = a (b + d) / [b (a + c)]
            DOR = ad / (bc)
        Returns: the tuple (LR+, DOR).
        Range: 0 and above for both. Best value: none, because both are infinite for b = 0 (LR+) and for b = 0 or c = 0 (DOR). Units: none.
        Arguments: threshold is required, a finite real number in the units of the data. None, bool, complex, non-finite values and other types raise ValueError. inclusive is True (default) or False. direction is "above" (default) or "below", given by keyword. Any other value of inclusive or direction raises ValueError.
        Needs: threshold, which has no default.
        Undefined (NaN with a MetricWarning, only the affected components) when: a + c = 0 (no observed event) or b = 0 (no false alarm) gives NaN for LR+. b = 0 or c = 0 (no miss) gives NaN for DOR. A perfect forecast has b = c = 0, so both components are NaN with a MetricWarning, and it does not return a best tuple.
        Names: LR+ is also called the positive likelihood ratio, the ratio of POD to POFD of EventScores. DOR is also called the diagnostic odds ratio. DOR equals LR+ divided by LR- (LR- is in ClassScores), but it is written with the counts, so DOR is defined also when d = 0 and LR- is not. DOR is 1 when the forecast has no skill and is unchanged when predictions and observations swap.
        Notes: Pairs with a NaN or an infinity are dropped before counting. all_metrics() skips DiagRatios unless params has a "DiagRatios" entry that supplies the threshold, for example params={"DiagRatios": {"threshold": 5}}. contingency_table(threshold, inclusive, direction="above") returns the counts (a, b, c, d). The library never returns an infinity, so an infinite ratio is NaN with a MetricWarning.
        Example: obs [5, 5, 5, 0, 0, 0], pred [5, 5, 0, 5, 0, 0] and threshold 2.5 give a = 2, b = 1, c = 1, d = 2 and (2.0, 4.0).

        References:
            Glas, A. S., Lijmer, J. G., Prins, M. H., Bonsel, G. J. and Bossuyt, P. M. M. (2003). The diagnostic odds ratio: a single indicator of test performance. Journal of Clinical Epidemiology 56(11):1129-1135 (DOR, and its relation to LR+ and LR-). https://doi.org/10.1016/S0895-4356(03)00177-X
            Naser and Alavi (2023). Error metrics and performance fitness indicators for artificial intelligence and machine learning in engineering and sciences. Architecture, Structures and Construction 3:499-517, Table 2, rows 8 and 10. https://doi.org/10.1007/s44150-021-00015-8
        """
        a, b, c, d = self.contingency_table(threshold, inclusive, direction=direction)
        nan = float("nan")
        lr_pos = a * (b + d) / (b * (a + c)) if b and a + c else nan
        dor = a * d / (b * c) if b and c else nan
        value = (lr_pos, dor)
        if all(v == v for v in value):
            return value
        causes = []
        if a + c == 0:
            causes.append("the observations have no event (a + c = 0), so LR+ has no hit rate")
        if b == 0:
            causes.append("there is no false alarm (b = 0), so LR+ and DOR have a zero denominator")
        if c == 0:
            causes.append("there is no miss (c = 0), so DOR has a zero denominator")
        raise _Undefined("some components have a zero denominator. " + ". Also, ".join(
            c[0].upper() + c[1:] for c in causes), value=value)

    @MetricRegistry.register(
        "Pinball Loss", "PinballLoss", "Mean pinball (quantile) loss at quantile level alpha",
        best=0.0,
        requires=('alpha',),
        scale_degree=1,
        weighted=True,
    )
    def pinball_loss(self, alpha=None) -> float:
        """Mean pinball loss (PinballLoss).

        Average cost of a forecast of the alpha-quantile. An under-prediction costs alpha per unit and an over-prediction costs 1 - alpha per unit.

        Formula: mean(alpha * max(o - p, 0) + (1 - alpha) * max(p - o, 0)), with o the observation and p the prediction. With point_weights the mean is the weighted mean sum(w x). Under-prediction (p < o) costs alpha per unit and over-prediction (p > o) costs 1 - alpha per unit.
        Returns: one float.
        Range: 0 and above. Best value: 0. Units: same as the data.
        Arguments: alpha, the quantile level, is required and must be a finite real number strictly between 0 and 1. None, bool, complex, non-finite values, values at or outside 0 and 1, and other types raise ValueError.
        Needs: alpha, which has no default.
        Undefined (NaN with a MetricWarning) when: never for ordinary data. Large values give the true value whenever it fits in a float. When a sum, a sum of squares or a product of two sums overflows, PinballLoss is computed on the data divided by a power of two (2 raised to a whole number, so the division is exact) and scaled back. With obs [1e308, 1e308, 1] and pred [1, 2, 3], PinballLoss is 6e307. NaN remains when a single pair's difference or sum is beyond about 1.8e308, when the result is beyond the float range, or when the smallest values lie so far below the largest that dividing would lose their digits. With point_weights the sums are weighted means and do not overflow, so this retry is not needed for them.
        Names: also called quantile loss, check loss and tick loss.
        Notes: all_metrics() skips PinballLoss unless params has a "PinballLoss" entry that supplies alpha, for example params={"PinballLoss": {"alpha": 0.9}}. alpha = 0.5 gives MAE / 2. PinballLoss(alpha) + PinballLoss(1 - alpha) = MAE. Swapping predictions and observations gives PinballLoss(1 - alpha). The constant prediction that minimises it is an alpha-quantile of the observations.
        Example: obs [2, 2, 5], pred [1, 2, 3] and alpha = 0.9 give 0.9.

        References:
            Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica 46(1):33-50 (origin of the check loss). https://doi.org/10.2307/1913643
            Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. JASA 102(477):359-378, Sect. 6.1, Eq. (41), Theorem 6 (alpha in (0, 1)). https://doi.org/10.1198/016214506000001437
            Gneiting, T. (2011). Making and evaluating point forecasts. JASA 106(494):746-762, Theorem 9. https://doi.org/10.1198/jasa.2011.r10138
            Cross-check implementation: scikit-learn sklearn.metrics.mean_pinball_loss (BSD-3-Clause). https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html
        """
        level = self._pinball_alpha(alpha)
        diff = self.diff  # prediction - observation
        return self._data_mean(np.where(diff < 0, -level * diff, (1.0 - level) * diff))

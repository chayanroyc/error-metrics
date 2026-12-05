"""Rank candidate predictions on several metrics at once.

``rank`` scores every candidate with the library metrics and ranks them.
``rank_table`` ranks a table of metric values you already have. Both give a
``RankResult``. See docs/ranking.md for how to choose a method and how to read
the stability checks.

Four methods are offered, all on the distance of each metric value from its
perfect value (lower is better):

* ``"mean_rank"``: rank the candidates on each metric, then take the weighted
  mean rank. Magnitudes are ignored, so one very bad candidate cannot squeeze
  the others together.
* ``"topsis"``: discrete TOPSIS of Hwang and Yoon (1981).
* ``"distance_to_perfect"``: weighted L-p distance from the perfect point.
* ``"syi"``: synthesis index of Chou et al. (2014), Eq. 18. Each metric's
  distances are min-max scaled across the candidates (0 best, 1 worst), then
  averaged over the metrics with the weights.
"""

import math
import re
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from ._checks import is_real_number, to_float as _to_float
from ._pairs import cut_by_mask, finite_mask
from ._text import _freeze, _pct
from .core import (
    ErrorMetrics,
    MetricRegistry,
    MetricWarning,
    _best_value_for,
    _spec,
)

__all__ = ["rank", "rank_table", "RankResult", "RankGrid"]

def _align_per_point(metric_params, mask, bases):
    """Cut the per-point array arguments of the requested metrics to the pairs kept by rank, so they stay aligned with them."""
    out = metric_params
    for base in bases:
        entry = (out or {}).get(base)
        if not isinstance(entry, dict):
            continue
        new_entry = dict(entry)
        for key in _spec(base).per_point:
            value = entry.get(key)
            if value is None or np.ndim(value) == 0:
                continue
            # No dtype here: complex, boolean and string weights must reach the core validation unchanged.
            new_entry[key] = cut_by_mask(value, mask, lambda size, base=base, key=key: ValueError(
                f"{base} {key} has {size} values but there are {mask.size} observations; "
                f"pass one {key} value per observation."))
        out = {**out, base: new_entry}
    return out


# The three methods that every result compares in method_ranks, the rank grid and the stability
# report. "syi" is added to those comparisons only when it is the chosen method.
_COMPARED = ("mean_rank", "topsis", "distance_to_perfect")
_METHODS = _COMPARED + ("syi",)


def _methods_for(method):
    """The methods a result with this chosen method compares."""
    return _COMPARED + (("syi",) if method == "syi" else ())

_NORMALIZATIONS = ("vector", "max", "minmax")
_NAN_POLICIES = ("drop_candidate", "drop_metric", "raise")

# Ratio, overall-first and no-overall facts are declared on each metric's decorator in
# the family modules under error_metrics/_metrics/ (ratio=, overall_first=). The module constants below are snapshot views of
# them, kept for code that reads one fact for all metrics.
#
# Scalar metrics that are true ratios with a perfect value of 1 (GMB, MBF): a ratio of 2
# is as far from perfect as a ratio of 0.5, so these are scored by |ln(value)|.
# Not ratios, although their best value is 1 (scored by |value - 1|):
#   SBF: a regression slope. It can be zero or negative, and the sign matters,
#        so ln is undefined and the plain distance is the honest choice.
#   EventScores[0] (FBI): 0 when no event is predicted, a defined worst case,
#        so ln is undefined there and the plain distance is used.
#   R, NSE, KGE (overall), WIA, FAC2, A10, ...: bounded or skill scores.
_RATIO_SCALARS = frozenset(a for a, f in MetricRegistry._facts.items() if f.ratio is True)
# Ratio components of tuple metrics, by index (ideal 1, positive when defined).
_RATIO_COMPONENTS = MappingProxyType({a: f.ratio for a, f in MetricRegistry._facts.items()
                                      if isinstance(f.ratio, frozenset)})
# Tuple metrics that may be named without an index: element 0 is the overall score (or
# the total that the other elements add up to).
_OVERALL_FIRST = frozenset(a for a, f in MetricRegistry._facts.items() if f.overall_first is True)
# Tuple metrics with no overall score: they must be named with an index.
# SMAdecomposition (element 0 is a slope, not a score) and
# EventScores (nine independent scores of a 2x2 table).
_NO_OVERALL = frozenset(a for a, f in MetricRegistry._facts.items() if f.overall_first is False)

_INDEXED = re.compile(r"(.+)\[(\d+)\]")
_TIE_REL = 1e-15
_GRID = 2000


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------

def _q(name) -> str:
    return repr(str(name))


def _list(names, limit=5, word="and"):
    """'A, B and C' (or 'A, B or C'); at most ``limit`` names, then 'and N more'."""
    names = [str(n) for n in names]
    if len(names) > limit:
        return ", ".join(names[:limit]) + f" {word} {len(names) - limit} more"
    if len(names) < 2:
        return "".join(names)
    return ", ".join(names[:-1]) + f" {word} " + names[-1]


_METHOD_LABELS = {"mean_rank": "mean rank", "topsis": "TOPSIS", "distance_to_perfect": "distance to perfect",
                  "syi": "SyI"}


class RankGrid:
    """A read-only table of ranks: rows are candidates, columns are metrics then methods.

    Attributes:
        candidates: row labels, best first by the result's own method.
        columns: metric names, then "mean rank", "TOPSIS", "distance to perfect"
            (and "SyI" when the result was made with ``method="syi"``).
        ranks: 2-D integer array (candidates x columns), 1 is best, ties share the
            lower rank. Read-only.
        n_metrics: how many leading columns are metrics.

    ``as_rows()`` gives a list of lists with a header row; ``to_csv(path)`` writes it.
    """

    __slots__ = ("candidates", "columns", "ranks", "n_metrics")

    def __init__(self, candidates, columns, ranks, n_metrics):
        arr = np.array(ranks, dtype=int)
        arr.setflags(write=False)
        object.__setattr__(self, "candidates", tuple(candidates))
        object.__setattr__(self, "columns", tuple(columns))
        object.__setattr__(self, "ranks", arr)
        object.__setattr__(self, "n_metrics", int(n_metrics))

    def __setattr__(self, name, value):
        raise AttributeError("RankGrid is read-only.")

    def as_rows(self):
        """Header row ``["candidate", *columns]``, then one row per candidate."""
        rows = [["candidate", *self.columns]]
        rows.extend([c, *map(int, r)] for c, r in zip(self.candidates, self.ranks))
        return rows

    def to_csv(self, path) -> None:
        """Write ``as_rows()`` to a CSV file."""
        import csv
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(self.as_rows())

    def __repr__(self) -> str:
        width = max([len(str(c)) for c in self.candidates] + [9])
        heads = [str(c) for c in self.columns]
        lines = ["  ".join([f"{'candidate':<{width}}"] + heads)]
        for c, r in zip(self.candidates, self.ranks):
            lines.append("  ".join([f"{str(c):<{width}}"] + [f"{int(v):>{len(h)}}" for v, h in zip(r, heads)]))
        return "\n".join(lines)


@dataclass(frozen=True, repr=False)
class RankResult:
    """Outcome of a ranking. All containers are read-only.

    Attributes:
        order: candidate names, best first (ties keep the input order).
        scores: the method's score per candidate. Lower is better when
            ``higher_is_better`` is False (mean rank, distance to perfect, SyI), higher is
            better for TOPSIS closeness.
        ranks: rank per candidate, 1 is best; tied candidates share the lower
            rank (1, 1, 3).
        higher_is_better: direction of ``scores``.
        method: ``"mean_rank"``, ``"topsis"``, ``"distance_to_perfect"`` or ``"syi"``.
        normalization: ``"vector"``, ``"max"``, ``"minmax"``, or None for mean
            rank and SyI, which do not use one.
        weights: weight per metric actually used (sum 1). Metrics dropped for
            NaN or for being constant are absent.
        raw: {candidate: {metric: value}}, the single numbers that were ranked.
        distances: {candidate: {metric: distance from the perfect value}}.
        dominance: {"non_dominated": names, "dominator": name or None,
            "dominated_by": {candidate: names}}. A dominator is at least as
            good as every other candidate on every metric with positive weight
            and better on one against each. With positive weights it is first
            by mean rank, TOPSIS and distance to perfect with finite p; with p=inf it
            is never ranked below the candidates it dominates but can tie.
        stability: None unless requested, else a nested read-only mapping.
        notes: plain-English remarks about choices made and data dropped.
        p: the exponent used by ``"distance_to_perfect"``, else None.
        method_ranks: {method: {candidate: rank}} for the three methods
            (``"mean_rank"``, ``"topsis"``, ``"distance_to_perfect"``), plus ``"syi"`` when
            it is the chosen method, computed with this
            result's weights, normalization and p. ``method_ranks[method]``
            equals ``ranks``. None only if the result was built by hand.
    """

    order: Tuple[Any, ...]
    scores: Mapping[Any, float]
    ranks: Mapping[Any, int]
    higher_is_better: bool
    method: str
    normalization: Optional[str]
    weights: Mapping[str, float]
    raw: Mapping[Any, Mapping[str, float]]
    distances: Mapping[Any, Mapping[str, float]]
    dominance: Mapping[str, Any]
    stability: Optional[Mapping[str, Any]]
    notes: Tuple[str, ...]
    p: Optional[float] = None
    method_ranks: Optional[Mapping[str, Mapping[Any, int]]] = None

    def rank_grid(self) -> "RankGrid":
        """Ranks of every candidate on every metric and under every method.

        Rows follow ``order`` (best first). Columns are the metrics (those in
        ``weights``, including any with weight 0), then ``"mean rank"``,
        ``"TOPSIS"`` and ``"distance to perfect"`` (and ``"SyI"`` when the result was
        made with ``method="syi"``). In every column 1 is best
        and tied candidates share the lower rank (1, 1, 3). A metric column
        ranks candidates by distance from the perfect value on that metric
        alone. See ``plot_ranks`` to draw it.
        """
        if self.method_ranks is None:
            raise ValueError("This RankResult has no method_ranks, so the grid cannot be built.")
        cands = tuple(self.order)
        metrics = tuple(self.weights)
        cols = []
        for mn in metrics:
            d = np.array([self.distances[c][mn] for c in cands])
            cols.append(_rank_min(d, False))
        shown = [m for m in _METHODS if m in self.method_ranks]
        for meth in shown:
            cols.append(np.array([self.method_ranks[meth][c] for c in cands], dtype=int))
        grid = np.column_stack(cols).astype(int)
        return RankGrid(candidates=cands,
                        columns=metrics + tuple(_METHOD_LABELS[m] for m in shown),
                        ranks=grid, n_metrics=len(metrics))

    def __repr__(self) -> str:
        direction = "higher is better" if self.higher_is_better else "lower is better"
        norm = f", normalization={self.normalization!r}" if self.normalization else ""
        lines = [f"RankResult(method={self.method!r}{norm}, score: {direction})"]
        width = max([len(str(c)) for c in self.order] + [9])
        lines.append(f"  rank  {'candidate':<{width}}  score")
        for c in self.order:
            lines.append(f"  {self.ranks[c]:>4}  {str(c):<{width}}  {self.scores[c]:.6g}")
        lines.append(f"  metrics: {', '.join(self.weights)}")
        lines.extend(self._summary_lines())
        if self.notes:
            lines.append(f"  {len(self.notes)} note(s): see .notes")
        return "\n".join(lines)

    def _summary_lines(self):
        """Plain-language lines on dominance, stability and a verdict for the repr."""
        rows = []
        dom = self.dominance
        wt = "weighted metric" if any(v == 0 for v in self.weights.values()) else "metric"
        if dom["dominator"] is not None:
            text = (f"{_q(dom['dominator'])} dominates every other candidate (at least as good on every "
                    f"{wt}, better on at least one against each)")
        else:
            parts = [f"{_q(c)} is dominated by {_list([_q(x) for x in by])} (no better on any {wt}, "
                     f"worse on at least one)" for c, by in dom["dominated_by"].items() if by]
            if len(parts) > 5:
                text = "; ".join(parts[:5]) + f"; and {len(parts) - 5} more"
            else:
                text = "; ".join(parts) if parts else "no candidate is dominated by another"
        rows.append(("clearly better or worse:", text))

        st = self.stability
        base = [c for c in self.order if self.ranks[c] == 1]
        if st is not None:
            rows.extend(self._stability_rows(st, base))
        rows.append(("verdict:", self._verdict(st, base)))
        width = max(len(label) for label, _ in rows)
        return [f"  {label:<{width}} {text}" for label, text in rows]

    def _stability_rows(self, st, base):
        rows = []
        w = st["weights"]
        label = "if metric importance varies:"
        if w["mode"] == "dirichlet":
            shares = w["p_rank1"]
            ranked = sorted(self.order, key=lambda c: -shares[c])
            items = []
            for i, c in enumerate(ranked[:5]):
                share = "never" if shares[c] <= 0 else _pct(shares[c])
                if i == 0:
                    items.append(f"{_q(c)} wins {share} of the time" if shares[c] > 0 else f"{_q(c)} never wins")
                else:
                    items.append(f"{_q(c)} {share}")
            text = ", ".join(items)
            hidden = ranked[5:]
            if hidden:
                top = max(shares[c] for c in hidden)
                text += f" and {len(hidden)} more" + (f" (up to {_pct(top)})" if top > 0 else "")
            extra = "; ties count for each tied candidate" if sum(shares.values()) > 1 + 1e-9 else ""
            text += f"  ({w['n_draws']} random weightings{extra})"
        elif w["mode"] == "sweep":
            parts = []
            for c in self.order:
                spans = [f"{int(math.floor(100 * lo + 0.5))}-{int(math.floor(100 * hi + 0.5))}%"
                         for lo, hi in w["rank1_intervals"][c]]
                if spans:
                    when = (f"wins when {w['sweep_metric']} gets" if not parts else "when it gets")
                    parts.append(f"{_q(c)} {when} {' or '.join(spans)}"
                                 + (" of the weight" if not parts else ""))
            text = "; ".join(parts)
        else:
            text = "only one metric, nothing to vary"
        rows.append((label, text))

        agree = st["method_agreement"]["first_by_method"]
        names = _METHOD_LABELS
        groups = {}
        for m, first in agree.items():
            groups.setdefault(tuple(first), []).append(names[m])
        parts = []
        for first, ms in groups.items():
            who = _list([_q(c) for c in first]) if first else "no one"
            if len(ms) == len(agree) and len(ms) > 1:
                parts.append(f"{_list(ms)} all pick {who}")
            else:
                parts.append(f"{_list(ms)} {'picks' if len(ms) == 1 else 'pick'} {who}")
        rows.append(("other ranking methods:", "; ".join(parts)))

        loo = st["leave_one_metric_out_first"]
        if loo is not None:
            skipped = [m for m, v in loo.items() if v is None]
            if len(skipped) == len(loo):
                text = "could not be checked (too few non-constant metrics)"
            else:
                moved = {}
                for metric, first in loo.items():
                    if first is not None and set(first) != set(base):
                        moved.setdefault(tuple(first), []).append(metric)
                if moved:
                    text = "; ".join(
                        f"leaving out {_list(ms, word='or')}{'' if len(ms) == 1 else ' (each on its own)'} makes "
                        + (f"{_list([_q(c) for c in fs])} tie" if len(fs) > 1 else f"{_q(fs[0])} win")
                        for fs, ms in moved.items())
                else:
                    text = "the winner does not change"
                if skipped:
                    text += f"; not checked for {_list(skipped)} (too few non-constant metrics)"
            rows.append(("if one metric is left out:", text))
        loc = st["leave_one_candidate_out"]
        if loc is not None:
            rev = [_q(c) for c, v in loc.items() if v is not None and v["reversal"]]
            rows.append(("if one candidate is left out:", (
                f"leaving out {_list(rev, word='or')}{'' if len(rev) == 1 else ' (each on its own)'} "
                f"swaps the order of at least two others" if rev
                else "the order of the others does not change")))
        return rows

    def _verdict(self, st, base):
        dom = self.dominance["dominator"]
        if dom is not None:
            if list(base) == [dom]:
                return f"{_q(dom)} is the clear winner (it dominates every other candidate)"
            tied = [_q(c) for c in base if c != dom]
            return (f"{_q(dom)} dominates every other candidate, but this method ties it with "
                    f"{_list(tied)}; a finite p or another method separates them")
        if st is None:
            return "not checked (pass stability=True to see how firm this ranking is)"
        seen = set(base)
        consistent = len(base) == 1
        for first in st["method_agreement"]["first_by_method"].values():
            seen |= set(first)
            consistent = consistent and set(first) == set(base)
        loo = st["leave_one_metric_out_first"]
        if loo is not None:
            for first in loo.values():
                if first is not None:
                    seen |= set(first)
                    consistent = consistent and set(first) == set(base)
        w = st["weights"]
        if w["mode"] == "dirichlet":
            seen |= {c for c, p in w["p_rank1"].items() if p > 0}
            consistent = consistent and all(w["p_rank1"][c] >= 0.9 for c in base)
        elif w["mode"] == "sweep":
            for c, spans in w["rank1_intervals"].items():
                if spans:
                    seen.add(c)
            if base:
                spans = w["rank1_intervals"][base[0]]
                consistent = consistent and len(spans) == 1 and spans[0][0] <= 1e-6 and spans[0][1] >= 1 - 1e-6
        if consistent and len(base) == 1:
            return f"{_q(base[0])} wins consistently across these checks"
        names = [c for c in self.order if c in seen]
        return f"no clear winner between {_list([_q(c) for c in names])}"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _finite_float(x):
    """x as a float when it is a real number with a finite float value, else None."""
    value = _to_float(x) if is_real_number(x) else None
    return value if value is not None and math.isfinite(value) else None


def _check_options(method, normalization, nan_policy, stability, n_draws, p):
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(map(repr, _METHODS))}, got {method!r}.")
    if normalization not in _NORMALIZATIONS:
        raise ValueError(
            f"normalization must be one of {', '.join(map(repr, _NORMALIZATIONS))}, got {normalization!r}.")
    if nan_policy not in _NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {', '.join(map(repr, _NAN_POLICIES))}, got {nan_policy!r}.")
    if not isinstance(stability, (bool, np.bool_)):
        raise ValueError("stability must be True or False.")
    try:
        n_float = _to_float(n_draws) if is_real_number(n_draws) else None
        n_ok = (n_float is not None and np.isfinite(n_float)
                and int(n_draws) == n_draws and n_draws >= 1)
    except (TypeError, ValueError, OverflowError, ArithmeticError):
        n_ok = False
    if not n_ok:
        raise ValueError("n_draws must be an integer of at least 1.")
    p_float = _to_float(p) if is_real_number(p) else None
    if p_float is None or math.isnan(p_float) or p_float < 1:
        raise ValueError("p must be a number of at least 1 (np.inf is allowed).")
    # Decimal and Fraction become float; NumPy and plain numbers keep their own type.
    return p if isinstance(p, (int, float, np.number)) else p_float


def _split_name(name: str) -> Tuple[str, Optional[int]]:
    match = _INDEXED.fullmatch(name)
    if match:
        return match.group(1), int(match.group(2))
    return name, None


@dataclass
class _Spec:
    name: str
    base: str
    index: Optional[int]
    ideal: float
    ratio: bool


def _resolve_metric(name, ideals, params=None) -> _Spec:
    """Work out the base abbreviation, component, ideal and distance form."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Metric names must be non-empty strings, got {name!r}.")
    if ideals and name in ideals:
        base, index = _split_name(name)
        return _Spec(name, base, index, float(ideals[name]), False)
    base, index = _split_name(name)
    facts = _spec(base)
    best = facts.ideal
    if best is None:
        if base in MetricRegistry.get_all_metrics():
            raise ValueError(
                f"{base} has no fixed perfect value, so it cannot be ranked by distance from perfect. "
                f"Pass ideals={{{name!r}: value}} to choose one.")
        raise ValueError(
            f"{name!r} is not a library metric. For a custom metric pass ideals={{{name!r}: perfect_value}}.")
    if not isinstance(best, tuple):
        if index is not None:
            raise ValueError(f"{base} returns one number, so {name!r} is not a valid component name.")
        return _Spec(name, base, None, float(best), facts.is_ratio())
    # Tuple metric.
    if index is not None and facts.trailing_count and index >= len(best):
        raise ValueError(f"{name!r} is a count, not a score, so it cannot be ranked.")
    per_bin = facts.per_bin_default is not None
    if params is None:
        full, n = best, (None if per_bin else len(best))  # per-bin length is checked on the data
    else:
        full = _best_value_for(base, (), params.get(base, {}))
        n = len(full)
    if index is None:
        if not facts.overall_first:
            comps = ", ".join(f"{base}[{i}]" for i in range(len(best)))
            raise ValueError(
                f"{base} returns several values and none is an overall score. "
                f"Name one component: {comps}.")
        return _Spec(name, base, None, float(full[0]), False)
    if n is not None and index >= n:
        raise ValueError(f"{name!r}: {base} has components 0 to {n - 1} for this call.")
    ideal = 0.0 if per_bin else float(full[index])
    return _Spec(name, base, index, ideal, facts.is_ratio(index))


def _check_weights(weights, metrics) -> np.ndarray:
    k = len(metrics)
    if weights is None:
        return np.full(k, 1.0 / k)
    if not isinstance(weights, dict):
        raise ValueError("weights must be None or a dict {metric: weight}.")
    unknown = [w for w in weights if w not in metrics]
    if unknown:
        raise ValueError(f"weights has keys that are not in metrics: {unknown}.")
    missing = [m for m in metrics if m not in weights]
    if missing:
        raise ValueError(f"weights must give every metric a weight; missing: {missing}.")
    w = []
    for m in metrics:
        value = weights[m]
        number = _finite_float(value)
        if number is None or number < 0:
            raise ValueError(f"The weight of {m!r} must be a finite number of 0 or more, got {value!r}.")
        w.append(number)
    w = np.asarray(w)
    if w.sum() <= 0:
        raise ValueError("The weights are all zero.")
    return w / w.sum()


def _check_ideals(ideals, metrics):
    if ideals is None:
        return {}
    if not isinstance(ideals, dict):
        raise ValueError("ideals must be None or a dict {metric: perfect_value}.")
    checked = {}
    for key, value in ideals.items():
        if key not in metrics:
            raise ValueError(f"ideals has a key {key!r} that is not in metrics.")
        number = _finite_float(value)
        if number is None:
            raise ValueError(f"The ideal of {key!r} must be a finite number, got {value!r}.")
        checked[key] = number
    return checked


def _check_metric_list(metrics):
    if isinstance(metrics, str) or not isinstance(metrics, Sequence):
        raise ValueError("metrics must be a list of metric names.")
    metrics = list(metrics)
    if not metrics:
        raise ValueError("metrics is empty. Give at least one metric.")
    for m in metrics:
        if not isinstance(m, str):
            raise ValueError(f"Metric names must be strings, got {type(m).__name__}.")
    dup = sorted({m for m in metrics if metrics.count(m) > 1})
    if dup:
        raise ValueError(f"metrics lists {dup} more than once.")
    return metrics


# ---------------------------------------------------------------------------
# Numerical building blocks
# ---------------------------------------------------------------------------

def _snap(values: np.ndarray) -> np.ndarray:
    """Make values that differ only by rounding noise exactly equal."""
    order = np.argsort(values, kind="stable")
    out = values.astype(float).copy()
    anchor = None
    for i in order:
        if anchor is not None and abs(out[i] - anchor) <= 1e-12 * max(abs(out[i]), abs(anchor)):
            out[i] = anchor
        else:
            anchor = out[i]
    return out


def _avg_ranks(matrix: np.ndarray) -> np.ndarray:
    """Average ranks per column, smallest value = rank 1."""
    return np.column_stack([rankdata(_snap(matrix[:, j]), method="average")
                            for j in range(matrix.shape[1])])


def _rank_min(score: np.ndarray, higher: bool) -> np.ndarray:
    """Rank 1 = best; ties share the lower rank."""
    good = score if higher else -score
    order = np.argsort(-good, kind="stable")
    ranks = np.empty(len(score), dtype=int)
    for pos, i in enumerate(order):
        if pos and np.isclose(good[i], good[order[pos - 1]], rtol=_TIE_REL, atol=0):
            ranks[i] = ranks[order[pos - 1]]
        else:
            ranks[i] = pos + 1
    return ranks


def _constant_columns(D: np.ndarray) -> np.ndarray:
    top = np.abs(D).max(axis=0)
    return (D.max(axis=0) - D.min(axis=0)) <= 1e-12 * np.where(top > 0, top, 1.0)


def _normalize(D: np.ndarray, how: str) -> np.ndarray:
    lo, hi = D.min(axis=0), D.max(axis=0)
    if how == "minmax":
        return (D - lo) / (hi - lo)
    scaled = D / hi  # hi > 0 for a column that is not constant (distances >= 0)
    if how == "max":
        return scaled
    return scaled / np.sqrt((scaled ** 2).sum(axis=0))


def _scorer(D: np.ndarray, method: str, normalization: str, p: float):
    """Return (function weights -> scores, higher_is_better) for non-constant D."""
    if method == "mean_rank":
        R = _avg_ranks(D)
        return (lambda w: R @ w), False
    if method == "syi":
        scaled = _normalize(D, "minmax")  # 0 for the best candidate on a metric, 1 for the worst
        return (lambda w: scaled @ w), False
    N = _normalize(D, normalization)
    if method == "distance_to_perfect":
        if np.isinf(p):
            return (lambda w: (N * w).max(axis=1)), False
        return (lambda w: (N ** p @ w) ** (1.0 / p)), False

    def topsis(w):
        V = N * w
        ideal, anti = V.min(axis=0), V.max(axis=0)
        d_plus = np.sqrt(((V - ideal) ** 2).sum(axis=1))
        d_minus = np.sqrt(((V - anti) ** 2).sum(axis=1))
        total = d_plus + d_minus
        return np.where(total > 0, d_minus / np.where(total > 0, total, 1.0), 0.5)

    return topsis, True


def _evaluate(D, w, method, normalization, p):
    """Score a distance matrix; constant columns are ignored. Returns (scores, higher)."""
    keep = ~_constant_columns(D)
    if not keep.any():
        return None, method == "topsis"
    D, w = D[:, keep], w[keep]
    if w.sum() > 0:
        w = w / w.sum()
    scorer, higher = _scorer(D, method, normalization, p)
    return scorer(w), higher


def _dominance(D: np.ndarray, names) -> Dict[str, Any]:
    m = D.shape[0]
    dominated_by = {c: [] for c in names}
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            le = (D[a] <= D[b]) | np.isclose(D[a], D[b], rtol=1e-12, atol=0)
            lt = (D[a] < D[b]) & ~np.isclose(D[a], D[b], rtol=1e-12, atol=0)
            if le.all() and lt.any():
                dominated_by[names[b]].append(names[a])
    non_dominated = tuple(c for c in names if not dominated_by[c])
    dominator = None
    if len(non_dominated) == 1 and len(dominated_by) > 1:
        sole = non_dominated[0]
        if all(sole in dominated_by[c] for c in names if c != sole):
            dominator = sole
    return {"non_dominated": non_dominated, "dominator": dominator,
            "dominated_by": {c: tuple(v) for c, v in dominated_by.items()}}


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------

def _percentile_ranks(ranks: np.ndarray) -> Tuple[int, int]:
    s = np.sort(ranks)
    n = len(s)
    return int(s[int(math.floor(0.05 * (n - 1)))]), int(s[int(math.ceil(0.95 * (n - 1)))])


def _weight_summary(rank_matrix, names, extra):
    """rank_matrix: draws x candidates of min-ranks."""
    out = {
        "p_rank1": {c: float((rank_matrix[:, i] == 1).mean()) for i, c in enumerate(names)},
        "median_rank": {c: float(np.median(rank_matrix[:, i])) for i, c in enumerate(names)},
        "rank_5_95": {c: _percentile_ranks(rank_matrix[:, i]) for i, c in enumerate(names)},
    }
    out.update(extra)
    return out


def _sweep_two(scorer, higher, names, metric_names):
    """Sweep the weight t on the first metric over [0, 1] (second gets 1 - t)."""
    def ranks_at(t):
        return _rank_min(scorer(np.array([t, 1.0 - t])), higher)

    mids = (np.arange(_GRID) + 0.5) / _GRID
    rank_matrix = np.array([ranks_at(t) for t in mids])
    intervals = {}
    for i, c in enumerate(names):
        member = rank_matrix[:, i] == 1
        spans, start = [], (0.0 if member[0] else None)
        for j in range(1, _GRID):
            if member[j] != member[j - 1]:
                lo, hi = mids[j - 1], mids[j]
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if (ranks_at(mid)[i] == 1) == member[j - 1]:
                        lo = mid
                    else:
                        hi = mid
                edge = 0.5 * (lo + hi)
                if member[j]:
                    start = edge
                else:
                    spans.append((float(start), float(edge)))
                    start = None
        if start is not None:
            spans.append((float(start), 1.0))
        intervals[c] = tuple(spans)
    return _weight_summary(rank_matrix, names, {
        "mode": "sweep",
        "sweep_metric": metric_names[0],
        "rank1_intervals": intervals,
        "note": (f"Two metrics: the weight on {metric_names[0]} was swept from 0 to 1 (the other metric "
                 f"gets the rest) and each interval is the range of that weight where the candidate is "
                 f"first. Interval edges are found by bisection; an interval narrower than "
                 f"{1 / _GRID:.4f} can be missed. The weights you passed are not used here."),
    })


def _stability(D, w, names, metric_names, method, normalization, p, n_draws, rng, scores, higher):
    m, k = D.shape
    out: Dict[str, Any] = {}
    scorer, _ = _scorer(D, method, normalization, p)

    # 1. weight shaking
    if k == 1:
        out["weights"] = {"mode": "none", "note": "One metric left: there are no weights to vary."}
    elif k == 2:
        out["weights"] = _sweep_two(scorer, higher, names, metric_names)
    else:
        draws = rng.dirichlet(np.ones(k), size=int(n_draws))
        rank_matrix = np.array([_rank_min(scorer(d), higher) for d in draws])
        out["weights"] = _weight_summary(rank_matrix, names, {
            "mode": "dirichlet", "n_draws": int(n_draws),
            "note": ("Weights were drawn flat over all weight sets (weight-agnostic). This is not a "
                     "perturbation of the weights you passed.")})

    # 2. method agreement
    good = {}
    compared = _methods_for(method)
    for meth in compared:
        s, h = _evaluate(D, w, meth, normalization, p)
        good[meth] = None if s is None else (s if h else -s)
    spearman = {}
    for i, a in enumerate(compared):
        for b in compared[i + 1:]:
            if good[a] is None or good[b] is None:
                rho = float("nan")
            else:
                ra, rb = rankdata(_snap(good[a])), rankdata(_snap(good[b]))
                rho = float("nan") if ra.std() == 0 or rb.std() == 0 else float(np.corrcoef(ra, rb)[0, 1])
            spearman[f"{a} vs {b}"] = rho
    first = {}
    for meth in compared:
        if good[meth] is None:
            first[meth] = ()
        else:
            r = _rank_min(good[meth], True)
            first[meth] = tuple(c for c, rk in zip(names, r) if rk == 1)
    out["method_agreement"] = {
        "spearman": spearman, "first_by_method": first,
        "note": (f"The {'four' if method == 'syi' else 'three'} methods are related (all use distances from perfect), so agreement is "
                 "weaker evidence than agreement of independent methods. Spearman is the rank "
                 "correlation of the candidate orders."),
    }

    # 3. leave one metric out
    if k >= 3:
        loo, loo_first = {}, {}
        for j, mname in enumerate(metric_names):
            keep = [i for i in range(k) if i != j]
            s, h = _evaluate(D[:, keep], w[keep], method, normalization, p)
            if s is None:
                loo[mname] = None
                loo_first[mname] = None
                continue
            g = s if h else -s
            loo[mname] = tuple(names[i] for i in np.argsort(-g, kind="stable"))
            loo_first[mname] = tuple(c for c, rk in zip(names, _rank_min(g, True)) if rk == 1)
        out["leave_one_metric_out"] = loo
        out["leave_one_metric_out_first"] = loo_first
    else:
        out["leave_one_metric_out"] = None
        out["leave_one_metric_out_first"] = None

    # 4. leave one candidate out (rank reversal check)
    base_good = scores if higher else -scores
    if m >= 3:
        loc = {}
        for i, cname in enumerate(names):
            keep = [r for r in range(m) if r != i]
            s, h = _evaluate(D[keep], w, method, normalization, p)
            if s is None:
                loc[cname] = None
                continue
            g = s if h else -s
            reversal = False
            for x in range(len(keep)):
                for y in range(x + 1, len(keep)):
                    old = base_good[keep[x]] - base_good[keep[y]]
                    new = g[x] - g[y]
                    old_tie = np.isclose(base_good[keep[x]], base_good[keep[y]], rtol=_TIE_REL, atol=0)
                    new_tie = np.isclose(g[x], g[y], rtol=_TIE_REL, atol=0)
                    if not old_tie and not new_tie and old * new < 0:
                        reversal = True
            loc[cname] = {"order": tuple(names[keep[r]] for r in np.argsort(-g, kind="stable")),
                          "reversal": reversal}
        out["leave_one_candidate_out"] = loc
    else:
        out["leave_one_candidate_out"] = None
    return out


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def _redundancy_notes(specs):
    notes = []
    seen = {}
    for s in specs:
        seen.setdefault(s.base, s.name)
    bases = list(seen)
    for i, a in enumerate(bases):
        for b in bases[i + 1:]:
            try:
                linked = (b in MetricRegistry.taxonomy(a)["shares_engine_with"]
                          or a in MetricRegistry.taxonomy(b)["shares_engine_with"])
            except (KeyError, ValueError):
                continue
            if linked:
                notes.append(f"{seen[a]} and {seen[b]} share a calculation engine, so they carry nearly "
                             f"the same information and count twice in the ranking.")
    return notes


def _to_sequence(value):
    if isinstance(value, (tuple, list)):
        return list(value)
    if isinstance(value, np.ndarray) and value.ndim == 1:
        return list(value)
    return None


def rank_table(scores, metrics=None, method="mean_rank", normalization="vector", weights=None,
               ideals=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None,
               p=2.0) -> RankResult:
    """Rank candidates from a table of metric values.

    Args:
        scores: {candidate: {metric: value}}, the shape ``get_metrics`` returns.
            A value is a number or, for tuple metrics, a tuple.
        metrics: list of names to rank on, or None for every key of the first
            candidate. A tuple metric needs a component, written ``"KGE[2]"``
            (0 is the first element), unless it is one of the metrics whose
            first element is the overall score (KGE, KGE2012, KGEdp, RNP, LME,
            LCEf, DE, SPAEF, Esp, MSPAEF, WASPAEF, NSEdecomposition, PeakTiming
            and the total-first decompositions). The last element of
            ``PeakTiming`` is a count and is rejected. Metrics without a perfect value (STD, MEAN,
            MEDIAN, IQR, Gini) and custom metrics need ``ideals``.
        method: ``"mean_rank"`` (default), ``"topsis"``, ``"distance_to_perfect"`` or
            ``"syi"``.
        normalization: ``"vector"`` (default), ``"max"`` or ``"minmax"``, used by
            TOPSIS and distance to perfect. Mean rank and SyI do not use it.
        weights: None for equal weights, or {metric: weight >= 0} for every
            metric; they are scaled to sum to 1.
        ideals: {metric: perfect value} to supply or override perfect values.
            A metric listed here is scored by |value - ideal|.
        nan_policy: what to do with a NaN or infinite value: ``"drop_candidate"``
            (default, with a MetricWarning), ``"drop_metric"`` (with a
            MetricWarning) or ``"raise"``.
        stability: True to add weight, method, metric and candidate checks.
        n_draws: number of random weight sets for the weight check (3 or more
            metrics).
        seed: int or numpy Generator for the random weights.
        p: exponent of ``"distance_to_perfect"`` (1 or more, ``np.inf`` allowed). For
            finite p the score is (sum_j w_j * N_ij^p)^(1/p) with N the
            normalized distances; for ``np.inf`` it is the weighted Chebyshev
            form max_j (w_j * N_ij).

    Returns:
        RankResult.

    Raises:
        ValueError: any bad argument, fewer than 2 candidates or no metric left.
    """
    p = _check_options(method, normalization, nan_policy, stability, n_draws, p)
    if not isinstance(scores, dict) or not all(isinstance(v, dict) for v in scores.values()):
        raise ValueError("scores must be a dict of {candidate: {metric: value}}.")
    if len(scores) < 2:
        raise ValueError("Ranking needs at least 2 candidates.")
    names = list(scores)
    if metrics is None:
        metrics = list(scores[names[0]])
    metrics = _check_metric_list(metrics)
    ideals = _check_ideals(ideals, metrics)
    w_full = _check_weights(weights, metrics)
    specs = [_resolve_metric(m, ideals) for m in metrics]

    notes = []
    m, k = len(names), len(metrics)
    raw = np.full((m, k), np.nan)
    D = np.full((m, k), np.nan)
    reason = {}
    for j, spec in enumerate(specs):
        for i, c in enumerate(names):
            row = scores[c]
            key = spec.name if spec.name in row else spec.base
            if key not in row:
                raise ValueError(f"Candidate {c!r} has no value for {spec.base!r}.")
            value = row[key]
            seq = _to_sequence(value)
            if seq is not None:
                if spec.index is None:
                    if not _spec(spec.base).overall_first:
                        comps = ", ".join(f"{spec.base}[{q}]" for q in range(len(seq)))
                        raise ValueError(f"{spec.base} returned several values for candidate {c!r}. "
                                         f"Name one component: {comps}.")
                    value = seq[0]
                else:
                    if spec.index >= len(seq):
                        raise ValueError(f"{spec.name!r}: candidate {c!r} has only {len(seq)} values.")
                    if _spec(spec.base).trailing_count and spec.index >= len(_spec(spec.base).best):
                        raise ValueError(f"{spec.name!r} is a count, not a score, so it cannot be ranked.")
                    value = seq[spec.index]
            elif spec.index is not None and key != spec.name:
                raise ValueError(f"{spec.name!r} names a component but candidate {c!r} has one number "
                                 f"for {spec.base!r}.")
            if not is_real_number(value):
                raise ValueError(f"The value of {spec.name!r} for candidate {c!r} is not a number: {value!r}.")
            as_float = _to_float(value)
            if as_float is None:
                raise ValueError(f"The value of {spec.name!r} for candidate {c!r} is not a number: {value!r}.")
            value = as_float
            raw[i, j] = value
            if not np.isfinite(value):
                reason[(i, j)] = "not finite"
                raw[i, j] = np.nan
            elif spec.ratio:
                if value <= 0:
                    reason[(i, j)] = "not positive, but a ratio is scored by |ln(value)|"
                    continue
                D[i, j] = abs(math.log(value))
            else:
                D[i, j] = abs(value - spec.ideal)
    ratio_names = [s.name for s in specs if s.ratio]
    if ratio_names:
        notes.append(f"Ratio metrics {', '.join(ratio_names)} are scored by |ln(value)|, so a ratio of 2 "
                     f"and a ratio of 0.5 are equally far from perfect.")

    # NaN handling
    bad = np.isnan(D)
    if bad.any():
        if nan_policy == "raise":
            i, j = map(int, np.argwhere(bad)[0])
            raise ValueError(f"Candidate {names[i]!r} has an unusable value for {specs[j].name!r} "
                             f"({reason.get((i, j), 'NaN')}). Use nan_policy='drop_candidate' or "
                             f"'drop_metric' to continue.")
        if nan_policy == "drop_candidate":
            drop = np.where(bad.any(axis=1))[0]
            for i in drop:
                cols = [specs[j].name for j in np.where(bad[i])[0]]
                text = f"Candidate {names[i]!r} was dropped: no usable value for {', '.join(cols)}."
                warnings.warn(text, MetricWarning, stacklevel=2)
                notes.append(text)
            rows = np.setdiff1d(np.arange(m), drop)
            names = [names[i] for i in rows]
            raw, D = raw[rows], D[rows]
            m = len(names)
            if m < 2:
                raise ValueError("Fewer than 2 candidates are left after dropping candidates with "
                                 "unusable values.")
        else:
            drop = np.where(bad.any(axis=0))[0]
            for j in drop:
                who = [names[i] for i in np.where(bad[:, j])[0]]
                text = f"Metric {specs[j].name!r} was dropped: no usable value for {', '.join(map(repr, who))}."
                warnings.warn(text, MetricWarning, stacklevel=2)
                notes.append(text)
            cols = np.setdiff1d(np.arange(k), drop)
            specs = [specs[j] for j in cols]
            w_full = w_full[cols]
            raw, D = raw[:, cols], D[:, cols]
            k = len(specs)
            if k == 0:
                raise ValueError("No metric is left after dropping metrics with unusable values.")

    # Constant columns carry no information
    const = _constant_columns(D)
    for j in np.where(const)[0]:
        notes.append(f"Metric {specs[j].name!r} was dropped: every candidate has the same distance from perfect.")
    cols = np.where(~const)[0]
    if len(cols) == 0:
        raise ValueError("No metric is left: every metric gives all candidates the same distance from perfect.")
    # SyI gives a metric with equal distances for all candidates a scaled distance of 0, so it keeps its weight.
    constant_share = float(w_full[const].sum() / w_full.sum()) if w_full.sum() > 0 else 0.0
    specs = [specs[j] for j in cols]
    w_full = w_full[cols]
    raw, D = raw[:, cols], D[:, cols]
    if w_full.sum() <= 0:
        raise ValueError("The weights of the metrics that remain are all zero.")
    w = w_full / w_full.sum()
    metric_names = [s.name for s in specs]

    scores_arr, higher = _evaluate(D, w, method, normalization, p)
    if method == "syi":
        scores_arr = scores_arr * (1.0 - constant_share)
    ranks = _rank_min(scores_arr, higher)
    good = scores_arr if higher else -scores_arr
    order = tuple(names[i] for i in np.argsort(-good, kind="stable"))

    positive = w > 0
    dom = _dominance(D[:, positive], names)
    if dom["dominator"] is not None and positive.sum() >= 2:
        notes.append(f"{dom['dominator']!r} is at least as good as every other candidate on every metric with "
                     f"positive weight and better on one. With positive weights it is first by mean rank, "
                     f"TOPSIS and distance to perfect with finite p; with p=inf it is never below the candidates it "
                     f"dominates but can tie with them.")
    notes.extend(_redundancy_notes(specs))
    if method == "mean_rank":
        notes.append("Mean rank ignores how far apart candidates are; normalization is not used.")
    elif method == "syi":
        notes.append("SyI scales each metric between the best and the worst candidate, so adding or removing a "
                     "candidate (especially a very bad one) can change the order of the others. Normalization is "
                     "not used.")
        if constant_share > 0:
            notes.append("A metric with the same distance for every candidate scores 0 for all candidates in SyI "
                         "and still counts in the average, so it lowers every SyI score.")
    elif method in ("topsis", "distance_to_perfect"):
        notes.append("TOPSIS and distance to perfect scale each metric by the candidate pool, so adding or removing a "
                     "candidate (especially a very bad one) can change the order of the others.")

    method_ranks = {}
    for meth in _methods_for(method):
        if meth == method:
            method_ranks[meth] = {c: int(ranks[i]) for i, c in enumerate(names)}
        else:
            s_m, h_m = _evaluate(D, w, meth, normalization, p)
            method_ranks[meth] = {c: int(r) for c, r in zip(names, _rank_min(s_m, h_m))}

    stab = None
    if stability:
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        stab = _stability(D, w, names, metric_names, method, normalization, p, n_draws, rng,
                          scores_arr, higher)

    table = lambda M: {c: {mn: float(M[i, j]) for j, mn in enumerate(metric_names)}  # noqa: E731
                       for i, c in enumerate(names)}
    return RankResult(
        order=order,
        scores=_freeze({c: float(scores_arr[i]) for i, c in enumerate(names)}),
        ranks=_freeze({c: int(ranks[i]) for i, c in enumerate(names)}),
        higher_is_better=bool(higher),
        method=method,
        normalization=None if method in ("mean_rank", "syi") else normalization,
        weights=_freeze({mn: float(w[j]) for j, mn in enumerate(metric_names)}),
        raw=_freeze(table(raw)),
        distances=_freeze(table(D)),
        dominance=_freeze(dom),
        stability=None if stab is None else _freeze(stab),
        notes=tuple(notes),
        p=float(p) if method == "distance_to_perfect" else None,
        method_ranks=_freeze(method_ranks),
    )


def rank(observations, candidates, metrics, method="mean_rank", normalization="vector", weights=None,
         metric_params=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None,
         p=2.0, ideals=None) -> RankResult:
    """Score every candidate with library metrics and rank them.

    Args:
        observations: array-like of observed values.
        candidates: {name: predictions}, each the same size as the observations.
        metrics: required list of metric names, for example ``["MAE", "SpearmanR"]``
            (``CORE_SET`` is a reasonable start). Tuple metrics take a component such
            as ``"KGE[2]"``; a bare ``"KGEdp"`` ranks by its first component, the
            overall score, so name ``"KGEdp[2]"`` to rank by spread. See ``rank_table``.
        method, normalization, weights, nan_policy, stability, n_draws, seed, p:
            as in ``rank_table``.
        ideals: {metric: perfect value} as in ``rank_table``, to rank metrics
            without a perfect value or to override one. ``MEAN`` and ``MEDIAN``
            return tuples, so name them with an index (``"MEAN[0]"``) and key
            ``ideals`` the same way.
        metric_params: {abbreviation: {keyword: value}} passed to ``get_metrics``,
            for example ``{"QuantileDecomposition": {"n_bins": 6}}``.

    Pairs where the observation or any candidate is not finite are removed for
    every candidate, so all candidates are scored on the same pairs.

    Returns:
        RankResult.
    """
    p = _check_options(method, normalization, nan_policy, stability, n_draws, p)
    if not isinstance(candidates, dict):
        raise ValueError("candidates must be a dict of {name: predictions}.")
    if len(candidates) < 2:
        raise ValueError("Ranking needs at least 2 candidates.")
    metrics = _check_metric_list(metrics)
    if metric_params is not None and not isinstance(metric_params, dict):
        raise ValueError("metric_params must be None or a dict of {abbreviation: dict}.")
    _check_weights(weights, metrics)
    ideals = _check_ideals(ideals, metrics)
    specs = [_resolve_metric(m, ideals, metric_params or {}) for m in metrics]
    bases = list(dict.fromkeys(s.base for s in specs))

    obs = np.asarray(observations, dtype=float).ravel()
    preds = {}
    for name, series in candidates.items():
        arr = np.asarray(series, dtype=float).ravel()
        if arr.shape != obs.shape:
            raise ValueError(f"Candidate {name!r} has {arr.size} values but there are {obs.size} observations.")
        preds[name] = arr
    mask = finite_mask(obs, *preds.values())
    if not mask.any():
        raise ValueError("No pair is finite for the observations and every candidate.")
    extra = []
    if not mask.all():
        extra.append(f"{int((~mask).sum())} of {obs.size} pairs were removed because the observation or a "
                     f"candidate was not finite, so every candidate is scored on the same pairs.")
    metric_params = _align_per_point(metric_params, mask, bases)
    table = {name: ErrorMetrics(arr[mask], obs[mask]).get_metrics(bases, params=metric_params)
             for name, arr in preds.items()}
    result = rank_table(table, metrics=metrics, method=method, normalization=normalization,
                        weights=weights, ideals=ideals, nan_policy=nan_policy,
                        stability=stability, n_draws=n_draws, seed=seed, p=p)
    if extra:
        object.__setattr__(result, "notes", tuple(extra) + result.notes)
    return result

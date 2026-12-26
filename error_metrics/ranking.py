"""Rank candidate predictions on several metrics at once.

``rank`` scores every candidate with the library metrics and ranks them.
``rank_table`` ranks a table of metric values you already have. Both give a
``RankResult``. See docs/ranking.md for how to choose a method and how to read
the stability checks.

Eight methods are offered, all on the distance of each metric value from its
perfect value (lower is better). "(read)" marks a formula checked against the original paper.

* ``"promethee"`` (default): PROMETHEE II of Brans and Vincke (1985), Eqs. 3.1, 3.5, 3.9, 4.1, 5.1,
  5.2 and 5.6 (read). The score is the net outranking flow built from weighted pairwise
  preferences, higher is better. With the default "usual" criterion it orders the
  candidates exactly as mean rank, and the net flow is n + 1 - 2 x (weighted mean rank) for n candidates.
* ``"mean_rank"``: rank the candidates on each metric, then take the weighted
  mean rank. Magnitudes are ignored, so one very bad candidate cannot squeeze the
  others together. This is the Borda count (Borda 1781, volume printed 1784) with
  the points of a ballot taken from the rank on each metric, and the average rank of
  Demsar (2006, J. Mach. Learn. Res. 7:1-30) over data sets, here over metrics. Lower is better.
* ``"topsis"``: discrete TOPSIS of Hwang and Yoon (1981).
* ``"topsis_kuo"``: TOPSIS with the ranking index of Kuo (2017), Eq. 4 (read):
  w_plus * D-_i / sum(D-) - (1 - w_plus) * D+_i / sum(D+), on the separations of TOPSIS.
* ``"distance_to_perfect"``: the weighted L-p distance to the ideal point of compromise
  programming (Yu 1973, Management Science 19:936-946; Zeleny 1982), applied to the
  normalized distances from the perfect value.
* ``"syi"``: synthesis index of Chou et al. (2014), Eq. 18. Each metric's
  distances are min-max scaled across the candidates (0 best, 1 worst), then
  averaged over the metrics with the weights.
* ``"vikor"``: compromise ranking of Opricovic and Tzeng (2004), Eqs. 1-3 (read).
  S is the weighted sum and R the largest weighted term of the min-max
  scaled distances; Q = v (S - S*)/(S- - S*) + (1 - v)(R - R*)/(R- - R*), lower is better.
* ``"spotis"``: SPOTIS of Dezert et al. (2020), Eqs. 1-4 (read as a preprint). The score is
  sum_j w_j |value_j - perfect_j| / (max_j - min_j) with the absolute bounds of each metric,
  so a score does not depend on the other candidates. It needs bounds for every metric.
"""
import math
import warnings
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from ._checks import is_real_number, to_float as _to_float
from ._resample import (  # noqa: F401 (re-exported for the tests and diagnose)
    _FEW_BLOCKS, _MIN_RESAMPLE_N, _check_blocks_type, _check_per_point_shape, _group_codes, _make_sampler, _resampling_rng,
)
from ._pairs import (
    as_float, as_point_weights, check_labels_aligned, check_same_shape, cut_by_mask, finite_mask, normalised_weights,
    weight_keep_mask,
)
from ._perpoint import cut_per_point
from ._text import _NUMBER_CELL, _TEXT_CELL, _freeze, _pct
from ._helpers import _EPS, _REMOVED_METRICS, _ArgumentError, _is_tiny_scale, _mb_needs_exact_sum, _mean, bn, split_component
from ._registry import _component_requests, _ideal_at, _requested_components
from .core import (
    ErrorMetrics,
    MetricRegistry,
    MetricWarning,
    _UNSET,
    _best_value_for,
    _check_metric_params,
    _parse_metric_names,
    _spec,
)
from .grouped import (
    _block_of_group, _check_per_point_values, _check_plan, _group_layout, _group_weights, _parse_summary,
    _per_point_params, _score_groups, _set_up_draws, _summarise_column, _summary_perfect, _summary_spec,
)

__all__ = ["rank", "rank_table", "RankResult", "RankGrid"]

def _align_per_point(params, mask, bases, obs_shape=None):
    """Cut the per-point array arguments of the requested metrics to the pairs kept by rank, so they stay aligned with them."""
    mask = np.asarray(mask).ravel()
    return cut_per_point(params, bases, obs_shape, mask, mask.size)


# The seven methods that every result compares in method_ranks, the rank grid and the stability
# report, whichever method is chosen.
_METHODS = ("promethee", "mean_rank", "topsis", "topsis_kuo", "distance_to_perfect", "syi", "vikor", "spotis")
_NO_BOUNDS_METHODS = _METHODS[:-1]  # the methods that need nothing beyond the metric values


def _methods_for(method, with_spotis=False):
    """The methods a result compares: the seven that need no bounds, plus SPOTIS when every metric has bounds."""
    return _NO_BOUNDS_METHODS + (("spotis",) if with_spotis else ())

_HIGHER_IS_BETTER = frozenset({"topsis", "topsis_kuo", "promethee"})

# Metrics whose documented range is one fixed closed interval for every input (audit/metrics.yaml,
# "implemented_range"). SPOTIS takes these as its bounds unless spotis_bounds overrides them. Metrics
# whose range depends on the data (for example "nominally [0, 1]" or "for nonnegative inputs") are left out.
_FIXED_RANGES = MappingProxyType({
    "R": (-1.0, 1.0), "SpearmanR": (-1.0, 1.0), "KendallTau": (-1.0, 1.0), "LCCC": (-1.0, 1.0),
    "WIAr": (-1.0, 1.0), "BM": (-1.0, 1.0),
    "FAC2": (0.0, 1.0), "WIA": (0.0, 1.0), "PHI": (0.0, 1.0),
    "lambda": (0.0, 1.0), "dCor": (0.0, 1.0), "PCD": (0.0, 1.0), "AIndex": (0.0, 1.0), "R2": (0.0, 1.0),
    "MFB": (-2.0, 2.0), "MFE": (0.0, 2.0), "sMAPE": (0.0, 200.0),
})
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
#   R, NSE, KGE (overall), WIA, FAC2, AIndex, ...: bounded or skill scores.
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

_TIE_REL = 1e-15
_REVERSAL_BLOCK = 1 << 20  # candidate pairs checked at once in the leave-one-candidate-out check
_CHALLENGER_SHARE = 0.05  # a candidate first in at least this share of weightings or resamples is named in the verdict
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
                  "syi": "SyI", "vikor": "VIKOR", "promethee": "PROMETHEE II",
                  "topsis_kuo": "TOPSIS (Kuo)", "spotis": "SPOTIS"}


def _weight_text(w: float) -> str:
    """A weight with two decimals; a weight above 0 and below 0.005 shows as <0.01."""
    return "<0.01" if 0 < w < 0.005 else f"{w:.2f}"


def _format_scores(values, signed):
    """Scores with one common number of decimals (2, or more only when 2 would merge distinct scores).

    A value that rounds to zero prints as zero without a minus sign. Scores of magnitude 1e6 or more
    switch to the general format with just enough digits to keep distinct scores apart.
    """
    distinct = len({round(v, 12) for v in values})
    texts = None
    if max(abs(v) for v in values) < 1e6:
        for d in range(2, 11):
            texts = [f"{(0.0 if round(v, d) == 0 else v):+.{d}f}" if signed else f"{(0.0 if round(v, d) == 0 else v):.{d}f}"
                     for v in values]
            if len({float(t) for t in texts}) >= distinct:
                break
        else:
            texts = None
    if texts is None:
        for k in range(3, 18):
            texts = [f"{v:+.{k}g}" if signed else f"{v:.{k}g}" for v in values]
            if len({float(t) for t in texts}) >= distinct:
                break
    width = max(map(len, texts))
    return [t.rjust(width) for t in texts]


def _wrap_notes(notes, width=96):
    """The note texts for the printout: one note on the heading line, several as a numbered list."""
    import textwrap
    if len(notes) == 1:
        return textwrap.wrap(notes[0], width, initial_indent="Notes (1): ", subsequent_indent="  ")
    lines = [f"Notes ({len(notes)}):"]
    for i, note in enumerate(notes, 1):
        lines += textwrap.wrap(note, width, initial_indent=f"  {i}. ", subsequent_indent="     ")
    return lines


class RankGrid:
    """A read-only table of ranks: rows are candidates, columns are metrics then methods.

    Attributes:
        candidates: row labels, best first by the result's own method.
        columns: metric names, then "PROMETHEE II", "mean rank", "TOPSIS", "TOPSIS (Kuo)", "distance to perfect",
            "SyI" and "VIKOR", and "SPOTIS" when every metric has bounds.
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

    def _repr_html_(self) -> str:
        """The grid as an HTML table for Jupyter."""
        from html import escape as e
        out = [f"<table><thead><tr><th style='{_TEXT_CELL}'>candidate</th>"
               + "".join(f"<th style='{_NUMBER_CELL}'>{e(str(c))}</th>" for c in self.columns)
               + "</tr></thead><tbody>"]
        for c, r in zip(self.candidates, self.ranks):
            out.append(f"<tr><td style='{_TEXT_CELL}'>{e(str(c))}</td>"
                       + "".join(f"<td style='{_NUMBER_CELL}'>{int(v)}</td>" for v in r)
                       + "</tr>")
        out.append("</tbody></table>")
        return "".join(out)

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
            ``higher_is_better`` is False (mean rank, distance to perfect, SyI, VIKOR Q, SPOTIS), higher is
            better for the PROMETHEE II net flow (the default method), TOPSIS closeness and the Kuo ranking index.
        ranks: rank per candidate, 1 is best; tied candidates share the lower
            rank (1, 1, 3).
        higher_is_better: direction of ``scores``.
        method: ``"promethee"``, ``"mean_rank"``, ``"topsis"``, ``"topsis_kuo"``, ``"distance_to_perfect"``,
            ``"syi"``, ``"vikor"`` or ``"spotis"``.
        normalization: ``"vector"``, ``"max"``, ``"minmax"``, or None for mean
            rank, SyI, VIKOR, PROMETHEE II and SPOTIS, which do not use one.
        weights: weight per metric actually used (sum 1). Metrics dropped for
            NaN or for being constant are absent.
        weights_source: ``"critic"`` when the weights are the CRITIC weights (``weights="critic"``), else None.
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
        method_details: None unless the method is ``"vikor"``, ``"promethee"`` or ``"spotis"``. For SPOTIS:
            ``bounds`` ({metric: (min, max)} as used), ``bounds_from_registry`` (the metrics whose bounds
            came from the registry) and ``distances`` ({candidate: {metric: scaled distance}}). For VIKOR:
            ``S``, ``R`` and ``Q`` ({candidate: value}), ``v``, ``dq`` (the acceptable advantage
            1/(J-1)), ``acceptable_advantage`` and ``acceptable_stability`` (bool) and
            ``compromise_set`` (candidates). For PROMETHEE II: ``phi_plus`` and ``phi_minus``
            ({candidate: flow}), ``net_flow`` (equal to ``scores``) and ``thresholds``
            ({metric: (q, p)}, empty for the usual criterion).
        method_ranks: {method: {candidate: rank}} for the seven methods
            (``"promethee"``, ``"mean_rank"``, ``"topsis"``, ``"topsis_kuo"``, ``"distance_to_perfect"``, ``"syi"``,
            ``"vikor"``), plus ``"spotis"`` when every metric has bounds, computed with this
            result's weights, normalization and p. ``method_ranks[method]``
            equals ``ranks``. None only if the result was built by hand.
        resampling: None unless ``rank`` ran the data-resampling check (``n_resamples``), else a
            read-only mapping: ``n_resamples``, ``n_ranked``, ``n_not_ranked``,
            ``n_with_undefined``, ``n_every_metric_undefined``, ``mode`` (``"points"``, ``"blocks"`` or ``"groups"``),
            ``block_length``, ``n_groups``, ``candidates``, ``p_rank1`` (share of ranked
            resamples in which each candidate is first; a tie counts for each tied candidate),
            ``median_rank``, ``rank_5_95``, ``n_dropped`` and ``ranks`` (resamples x candidates
            array, 0 where a candidate was not ranked). See docs/ranking.md. With ``groups`` the mode is
            ``"groups"``, ``n_groups`` is the number of groups that were scored, ``n_points`` the pairs kept, and
            two keys are added: ``summary`` (the summary across groups, as you passed it, the same as
            ``GroupedResult.summary``) and ``n_blocks`` (the number of
            blocks of groups when ``blocks`` was labels, else None).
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
    resampling: Optional[Mapping[str, Any]] = None
    method_details: Optional[Mapping[str, Any]] = None
    weights_source: Optional[str] = None

    def rank_grid(self) -> "RankGrid":
        """Ranks of every candidate on every metric and under every method.

        Rows follow ``order`` (best first). Columns are the metrics (those in
        ``weights``, including any with weight 0), then ``"PROMETHEE II"``, ``"mean rank"``,
        ``"TOPSIS"``, ``"TOPSIS (Kuo)"``, ``"distance to perfect"``, ``"SyI"`` and ``"VIKOR"``,
        and ``"SPOTIS"`` when every metric has bounds. In every column 1 is best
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

    # ------------------------------------------------------------------ printed report

    def _report(self):
        """The content of the printout as plain data, shared by ``repr`` and the Jupyter display.

        Returns a dict with ``title``, ``metrics``, ``header`` (table header), ``rows`` (one list of
        strings per candidate), ``verdict``, ``dominance``, ``checks`` ([(mark, text)], empty without
        ``stability=True`` and resampling) and ``notes``.
        """
        n_c, n_m = len(self.order), len(self.weights)
        parts = [_METHOD_LABELS[self.method]]
        if self.normalization:
            parts.append(f"{self.normalization} normalization")
        parts.append("higher is better" if self.higher_is_better else "lower is better")
        title = (f"Ranking of {n_c} candidate{'' if n_c == 1 else 's'} on {n_m} metric{'' if n_m == 1 else 's'} "
                 f"({', '.join(parts)})")
        signed = self.method in ("promethee", "topsis_kuo")
        scores = _format_scores([self.scores[c] for c in self.order], signed)
        rows = [[str(self.ranks[c]), str(c), s] for c, s in zip(self.order, scores)]
        st = self.stability
        base = [c for c in self.order if self.ranks[c] == 1]
        checks = []
        if st is not None:
            checks.extend(self._stability_checks(st, base))
        if self.resampling is not None:
            checks.append(self._resampling_check(base))
        order = {"methods": 0, "resampled": 1, "metric": 2, "candidate": 3, "weights": 4}
        checks.sort(key=lambda item: order[item[0]])
        weights_line = None
        if self.weights_source == _CRITIC:
            shown = ", ".join(f"{mn} {_weight_text(v)}" for mn, v in self.weights.items())
            weights_line = f"CRITIC weights: {shown}"
        return {"title": title, "metrics": ", ".join(self.weights), "header": ["#", "candidate", "score"],
                "rows": rows, "verdict": self._verdict(st, base), "dominance": self._dominance_text(),
                "checks": [(mark, text) for _, mark, text in checks], "notes": list(self.notes),
                "weights_line": weights_line}

    def _dominance_text(self):
        dom = self.dominance
        wt = "weighted metric" if any(v == 0 for v in self.weights.values()) else "metric"
        if dom["dominator"] is not None:
            return (f"{_q(dom['dominator'])} dominates every other candidate (at least as good on every "
                    f"{wt}, better on at least one against each)")
        parts = [f"{_q(c)} is dominated by {_list([_q(x) for x in by])} (no better on any {wt}, "
                 f"worse on at least one)" for c, by in dom["dominated_by"].items() if by]
        if len(parts) > 5:
            return "; ".join(parts[:5]) + f"; and {len(parts) - 5} more"
        return "; ".join(parts) if parts else "No candidate is dominated by another"

    def __repr__(self) -> str:
        r = self._report()
        width = [max(len(r["header"][k]), *(len(row[k]) for row in r["rows"])) for k in range(3)]
        lines = [r["title"], f"Metrics: {r['metrics']}"]
        if r["weights_line"]:
            lines.append(r["weights_line"])
        lines.append("")
        lines.append(f"  {r['header'][0]:>{width[0]}}  {r['header'][1]:<{width[1]}}  {r['header'][2]:>{width[2]}}".rstrip())
        for row in r["rows"]:
            lines.append(f"  {row[0]:>{width[0]}}  {row[1]:<{width[1]}}  {row[2]:>{width[2]}}".rstrip())
        lines += ["", f"Verdict: {r['verdict']}", ""]
        if r["checks"]:
            lines.append("How robust is this?")
            lines.extend(f"  {mark} {text}" for mark, text in r["checks"])
            lines.append(f"  · {r['dominance']}")
        else:
            lines.append(f"Dominance: {r['dominance']}")
        if r["notes"]:
            lines.append("")
            lines.extend(_wrap_notes(r["notes"]))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """The same content as ``repr``, as HTML for Jupyter."""
        from html import escape as e
        r = self._report()
        wline = "" if r["weights_line"] is None else f"<br>{e(r['weights_line'])}"
        sides = (_NUMBER_CELL, _TEXT_CELL, _NUMBER_CELL)  # rank, candidate, score
        out = [f"<div class='rank-result'><p><b>{e(r['title'])}</b><br>Metrics: {e(r['metrics'])}{wline}</p>",
               "<table><thead><tr>" + "".join(f"<th style='{s}'>{e(h)}</th>" for s, h in zip(sides, r["header"]))
               + "</tr></thead><tbody>"]
        for row in r["rows"]:
            out.append("<tr>" + "".join(f"<td style='{s}'>{e(v)}</td>" for s, v in zip(sides, row)) + "</tr>")
        out.append("</tbody></table>")
        out.append(f"<p><b>Verdict:</b> {e(r['verdict'])}</p>")
        if r["checks"]:
            out.append("<p><b>How robust is this?</b></p><ul style='list-style:none'>")
            out.extend(f"<li>{e(mark)} {e(text)}</li>" for mark, text in r["checks"])
            out.append(f"<li>· {e(r['dominance'])}</li></ul>")
        else:
            out.append(f"<p><b>Dominance:</b> {e(r['dominance'])}</p>")
        if r["notes"]:
            out.append(f"<p><b>Notes ({len(r['notes'])}):</b></p><ol>"
                       + "".join(f"<li>{e(n)}</li>" for n in r["notes"]) + "</ol>"
                       if len(r["notes"]) > 1 else f"<p><b>Notes (1):</b> {e(r['notes'][0])}</p>")
        out.append("</div>")
        return "".join(out)

    def _stability_checks(self, st, base):
        """[(key, mark, text)] for the checks of ``stability=True``. Marks: check agrees with the leader,
        mixed, or information only."""
        rows = []
        bset = set(base)
        w = st["weights"]
        if w["mode"] == "dirichlet":
            shares = w["p_rank1"]
            ranked = sorted((c for c in self.order if shares[c] > 0), key=lambda c: -shares[c])
            items = [f"{_q(c)} first in {_pct(shares[c])}" if i == 0 else f"{_q(c)} {_pct(shares[c])}"
                     for i, c in enumerate(ranked[:5])]
            text = ", ".join(items) if items else "no candidate was first"
            hidden = ranked[5:]
            if hidden:
                text += f" and {len(hidden)} more (up to {_pct(max(shares[c] for c in hidden))})"
            extra = "; ties count for each tied candidate" if sum(shares.values()) > 1 + 1e-9 else ""
            text = f"Random metric weights: {text}  ({w['n_draws']} draws{extra})"
            mark = "✓" if base and all(shares[c] >= 0.9 for c in base) else "~"
        elif w["mode"] == "sweep":
            parts = []
            for c in self.order:
                spans = [f"{int(math.floor(100 * lo + 0.5))}-{int(math.floor(100 * hi + 0.5))}%"
                         for lo, hi in w["rank1_intervals"][c]]
                if spans:
                    when = (f"wins when {w['sweep_metric']} gets" if not parts else "when it gets")
                    parts.append(f"{_q(c)} {when} {' or '.join(spans)}"
                                 + (" of the weight" if not parts else ""))
            text = "Metric weights: " + "; ".join(parts)
            full = bool(base) and len(base) == 1 and len(w["rank1_intervals"][base[0]]) == 1 and (
                w["rank1_intervals"][base[0]][0][0] <= 1e-6 and w["rank1_intervals"][base[0]][0][1] >= 1 - 1e-6)
            mark = "✓" if full else "~"
        else:
            text, mark = "Metric weights: only one metric, nothing to vary", "·"
        rows.append(("weights", mark, text))

        agree = st["method_agreement"]["first_by_method"]
        groups = {}
        for m, first in agree.items():
            groups.setdefault(tuple(first), []).append(_METHOD_LABELS[m])
        if len(groups) == 1 and set(next(iter(groups))) == bset:
            who = _list([_q(c) for c in next(iter(groups))]) if bset else "no one"
            rows.append(("methods", "✓", f"All {len(agree)} ranking methods pick {who}"))
        else:
            texts = []
            for first, ms in groups.items():
                who = _list([_q(c) for c in first]) if first else "no one"
                texts.append(f"{_list(ms, limit=len(ms))} {'picks' if len(ms) == 1 else 'pick'} {who}"
                             if not (len(ms) == len(agree) and len(ms) > 1)
                             else f"All {len(agree)} ranking methods pick {who}")
            ok = len(groups) == 1 and set(next(iter(groups))) == bset
            rows.append(("methods", "✓" if ok else "~", "; ".join(texts)))

        loo = st["leave_one_metric_out_first"]
        if loo is not None:
            skipped = [m for m, v in loo.items() if v is None]
            lead = _list([_q(c) for c in base]) if base else "no one"
            if len(skipped) == len(loo):
                text, mark = "could not be checked (too few non-constant metrics)", "·"
            else:
                moved = {}
                for metric, first in loo.items():
                    if first is not None and set(first) != bset:
                        moved.setdefault(tuple(first), []).append(metric)
                if moved:
                    text = "; ".join(
                        f"leaving out {_list(ms, word='or')}{'' if len(ms) == 1 else ' (each on its own)'} makes "
                        + (f"{_list([_q(c) for c in fs])} tie" if len(fs) > 1 else f"{_q(fs[0])} win")
                        for fs, ms in moved.items())
                    mark = "~"
                else:
                    text, mark = f"{lead} still first", "✓"
                if skipped:
                    text += f"; not checked for {_list(skipped)} (too few non-constant metrics)"
            rows.append(("metric", mark, f"Dropping any one metric: {text}"))
        loc = st["leave_one_candidate_out"]
        if loc is not None:
            rev = [_q(c) for c, v in loc.items() if v is not None and v["reversal"]]
            if rev:
                text = (f"leaving out {_list(rev, word='or')}{'' if len(rev) == 1 else ' (each on its own)'} "
                        f"swaps the order of at least two others")
            else:
                text = "order of the others unchanged"
            rows.append(("candidate", "~" if rev else "✓", f"Dropping any one candidate: {text}"))
        return rows

    def _resampling_check(self, base):
        rs = self.resampling
        if rs["mode"] == "points":
            how = "individual points"
        elif rs["mode"] == "blocks":
            how = f"blocks of {rs['block_length']} points"
        else:
            how = f"{rs['n_groups']} groups"
            if rs.get("n_blocks") is not None:  # whole blocks of groups were drawn, not single groups
                how = f"{rs['n_blocks']} blocks of {how}"
        if rs["n_ranked"] == 0:
            return ("resampled", "·", f"Resampled data: no resample could be ranked ({rs['n_resamples']} resamples, {how})")
        shares = rs["p_rank1"]
        ranked = sorted((c for c in self.order if shares[c] > 0), key=lambda c: -shares[c])
        items = [f"{_q(c)} first in {_pct(shares[c])} of {rs['n_ranked']} resamples" if i == 0
                 else f"{_q(c)} {_pct(shares[c])}" for i, c in enumerate(ranked[:5])]
        text = ", ".join(items) if items else f"no candidate was first in any of {rs['n_ranked']} resamples"
        hidden = ranked[5:]
        if hidden:
            text += f" and {len(hidden)} more (up to {_pct(max(shares[c] for c in hidden))})"
        extras = [how]
        if sum(shares.values()) > 1 + 1e-9:
            extras.append("ties count for each tied candidate")
        if rs["n_not_ranked"]:
            extras.append(f"{rs['n_not_ranked']} resamples could not be ranked and are left out")
        mark = "✓" if base and all(shares[c] >= 0.9 for c in base) else "~"
        return ("resampled", mark, f"Resampled data: {text}  ({'; '.join(extras)})")

    def _verdict(self, st, base):
        dom = self.dominance["dominator"]
        if dom is not None:
            if list(base) == [dom]:
                text = f"{_q(dom)} is the clear winner (it dominates every other candidate)"
                rs = self.resampling
                if rs is not None and rs["n_ranked"] > 0 and rs["p_rank1"][dom] < 0.9:
                    text += (f", but it is first in only {_pct(rs['p_rank1'][dom])} of {rs['n_ranked']} "
                             f"resamples of the data")
                    others = [f"{_q(c)} is first in {_pct(rs['p_rank1'][c])}" for c in self.order
                              if c != dom and rs["p_rank1"][c] >= _CHALLENGER_SHARE]
                    if others:
                        text += "; " + "; ".join(others)
                return text
            tied = [_q(c) for c in base if c != dom]
            return (f"{_q(dom)} dominates every other candidate, but this method ties it with "
                    f"{_list(tied)}; a finite p or another method separates them")
        rs = self.resampling if self.resampling is not None and self.resampling["n_ranked"] > 0 else None
        if st is None:  # the resampling check alone never gives a verdict
            return "not checked (pass stability=True to see how firm this ranking is)"
        # why[c]: the checks in which candidate c is first although it is not the leader. A candidate is
        # named only when it is first under some method, when one metric is left out, or in at least
        # _CHALLENGER_SHARE of the random weightings or of the resamples (a reporting convention).
        why = {}
        only_weights = True  # every reason to doubt the leader is in the weights
        consistent = len(base) == 1

        def add(c, text, weights=False):
            nonlocal only_weights
            if c not in base:
                why.setdefault(c, []).append(text)
                only_weights = only_weights and weights

        if st is not None:
            by_method = st["method_agreement"]["first_by_method"]
            for meth, first in by_method.items():
                consistent = consistent and set(first) == set(base)
            for c in {c for first in by_method.values() for c in first if c not in base}:
                names = [_METHOD_LABELS[m] for m, first in by_method.items() if c in first]
                add(c, f"under {_list(names, limit=len(names))}")
            loo = st["leave_one_metric_out_first"]
            if loo is not None:
                for first in loo.values():
                    if first is not None:
                        consistent = consistent and set(first) == set(base)
                for c in {c for first in loo.values() if first is not None for c in first if c not in base}:
                    out = [m for m, first in loo.items() if first is not None and c in first]
                    add(c, f"when {_list(out, limit=len(out), word='or')} is left out")
            w = st["weights"]
            if w["mode"] == "dirichlet":
                consistent = consistent and all(w["p_rank1"][c] >= 0.9 for c in base)
                for c, share in w["p_rank1"].items():
                    if share >= _CHALLENGER_SHARE:
                        add(c, f"in {_pct(share)} of the random weightings", weights=True)
            elif w["mode"] == "sweep":
                for c, spans in w["rank1_intervals"].items():
                    if sum(hi - lo for lo, hi in spans) >= _CHALLENGER_SHARE:
                        add(c, f"over part of the weight range on {w['sweep_metric']}", weights=True)
                if base:
                    spans = w["rank1_intervals"][base[0]]
                    consistent = consistent and len(spans) == 1 and spans[0][0] <= 1e-6 and spans[0][1] >= 1 - 1e-6
        if rs is not None:
            consistent = consistent and all(rs["p_rank1"][c] >= 0.9 for c in base)
            for c, share in rs["p_rank1"].items():
                if share >= _CHALLENGER_SHARE:
                    add(c, f"in {_pct(share)} of the resamples")
        if consistent and len(base) == 1:
            loc = st.get("leave_one_candidate_out") if st is not None else None
            rev = [_q(c) for c, v in (loc or {}).items() if v is not None and v["reversal"]]
            if rev:  # a swap among the others does not dethrone the leader, but not every check is clean
                return (f"{_q(base[0])} is best; leaving out {_list(rev, word='or')}"
                        f"{'' if len(rev) == 1 else ' (each on its own)'} swaps the order of at least two others")
            return f"{_q(base[0])} is best, and every check below agrees"
        if len(base) > 1:
            names = [c for c in self.order if c in base or c in why]
            return f"no clear winner between {_list([_q(c) for c in names])}"
        leader = _q(base[0])
        if not why:
            # Nobody else is named, so the leader fails the 90% rule in a check that is spread over several others.
            shares = []
            if st is not None and st["weights"]["mode"] == "dirichlet":
                shares.append((st["weights"]["p_rank1"][base[0]], "random weightings"))
            if rs is not None:
                shares.append((rs["p_rank1"][base[0]], "resamples"))
            low = min(shares) if shares else None
            if low and low[1] == "random weightings":
                return (f"{leader} is best, unless some metrics matter much more than others (it is first in "
                        f"only {_pct(low[0])} of the random weightings)")
            return (f"{leader} is best, but is first in only {_pct(low[0])} of the {low[1]}" if low
                    else f"{leader} is best, but not firmly")
        parts = [f"{_q(c)} is first {' and '.join(why[c])}" for c in self.order if c in why]
        if only_weights:
            return (f"{leader} is best, unless some metrics matter much more than others "
                    f"({'; '.join(parts)})")
        return f"{leader} is best, but not firmly: " + "; ".join(parts)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _finite_float(x):
    """x as a float when it is a real number with a finite float value, else None."""
    value = _to_float(x) if is_real_number(x) else None
    return value if value is not None and math.isfinite(value) else None


def _check_v(v):
    """The VIKOR weight of the group-utility term: a real number from 0 to 1."""
    number = _to_float(v) if is_real_number(v) else None
    if number is None or math.isnan(number) or not 0.0 <= number <= 1.0:
        raise ValueError("v must be a number from 0 to 1.")
    return number


def _check_thresholds(thresholds, metrics):
    """{metric: (q, p)} with 0 <= q <= p, as plain floats."""
    if thresholds is None:
        return {}
    if not isinstance(thresholds, dict):
        raise ValueError("promethee_thresholds must be None or a dict {metric: (q, p)}.")
    out = {}
    for key, value in thresholds.items():
        if key not in metrics:
            raise ValueError(f"promethee_thresholds has a key {key!r} that is not in metrics.")
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(f"The thresholds of {key!r} must be a pair (q, p), got {value!r}.")
        q, pp = (_finite_float(x) for x in value)
        if q is None or pp is None or q < 0 or pp < 0:
            raise ValueError(f"q and p of {key!r} must be finite numbers of 0 or more, got {value!r}.")
        if q > pp:
            raise ValueError(f"q must not exceed p for {key!r}, got q={value[0]!r} and p={value[1]!r}.")
        out[key] = (q, pp)
    return out


def _check_w_plus(w_plus):
    """The weight of the separation from the negative ideal in the Kuo (2017) index: from 0 to 1."""
    number = _to_float(w_plus) if is_real_number(w_plus) else None
    if number is None or math.isnan(number) or not 0.0 <= number <= 1.0:
        raise ValueError("w_plus must be a number from 0 to 1.")
    return number


def _check_spotis_bounds(bounds, metrics):
    """{metric: (min, max)} with finite numbers and min < max, as plain floats."""
    if bounds is None:
        return {}
    if not isinstance(bounds, dict):
        raise ValueError("spotis_bounds must be None or a dict {metric: (min, max)}.")
    out = {}
    for key, value in bounds.items():
        if key not in metrics:
            raise ValueError(f"spotis_bounds has a key {key!r} that is not in metrics.")
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(f"The bounds of {key!r} must be a pair (min, max), got {value!r}.")
        lo, hi = (_finite_float(x) for x in value)
        if lo is None or hi is None:
            raise ValueError(f"The bounds of {key!r} must be finite numbers, got {value!r}.")
        if not lo < hi:
            raise ValueError(f"The lower bound of {key!r} must be below the upper bound, got {value!r}.")
        if not math.isfinite(hi - lo):
            raise ValueError(f"The bounds of {key!r} are too far apart to scale by, got {value!r}.")
        out[key] = (lo, hi)
    return out


def _spotis_bounds_for(specs, user):
    """Bounds in the metric's own units for each spec, and the names that have none.

    Returns ({name: (lo, hi)}, [names without bounds], [names whose bounds came from the registry ranges]).
    The perfect value must lie inside the bounds, and a ratio metric needs a positive lower bound
    (it is scored on the log scale).
    """
    bounds, missing, automatic = {}, [], []
    for sp in specs:
        if sp.name in user:
            bounds[sp.name] = user[sp.name]
        elif sp.index is None and sp.name == sp.base and sp.base in _FIXED_RANGES:
            bounds[sp.name] = _FIXED_RANGES[sp.base]
            automatic.append(sp.name)
        else:
            missing.append(sp.name)
            continue
        lo, hi = bounds[sp.name]
        if sp.ratio and lo <= 0:
            raise ValueError(f"{sp.name} is a ratio, so its lower bound must be above 0, got {lo!r}.")
        if not lo <= sp.ideal <= hi:
            raise ValueError(f"The perfect value of {sp.name} is {sp.ideal:g}, outside its bounds ({lo:g}, {hi:g}).")
    return bounds, missing, automatic


def _spotis_distances(raw, specs, bounds, names, raise_outside=True):
    """SPOTIS distances d_ij = |S_ij - S*_j| / (S_max - S_min) (Dezert et al. 2020, Eqs. 2 and 3).

    The perfect value is S*. Ratio metrics are taken on the log scale (value, ideal 1 and bounds all
    through ln). A value outside its bounds raises ValueError, or becomes NaN with raise_outside=False.
    A value that exceeds a bound by no more than 4 machine epsilons times the larger absolute bound
    (about 8.9e-16 times it, pure rounding) is accepted and is not moved. ``specs`` and ``bounds``
    must cover every column of ``raw``.
    """
    out = np.full(raw.shape, np.nan)
    for j, sp in enumerate(specs):
        lo, hi = bounds[sp.name]
        ideal = sp.ideal
        col = raw[:, j]
        if sp.ratio:
            with np.errstate(invalid="ignore", divide="ignore"):
                col = np.log(col)
            lo, hi, ideal = math.log(lo), math.log(hi), 0.0
        width = hi - lo
        tol = _SPOTIS_BOUND_EPS * max(abs(lo), abs(hi))
        for i in range(raw.shape[0]):
            v = col[i]
            if not np.isfinite(v):
                continue
            if v < lo - tol or v > hi + tol:
                if raise_outside:
                    lo_s, hi_s = bounds[sp.name]
                    raise ValueError(f"{sp.name} = {raw[i, j]:g} for candidate {names[i]!r} exceeds the bound "
                                     f"({lo_s:g}, {hi_s:g}); widen the bound.")
                continue
            out[i, j] = abs(v - ideal) / width
    return out


class _Opts:
    """Method options: VIKOR v, Kuo w_plus, and PROMETHEE (q, p) per metric (aligned with the columns of D)."""

    __slots__ = ("v", "w_plus", "q", "p", "sp")

    def __init__(self, v, w_plus, q, p, sp=None):
        self.v, self.w_plus, self.q, self.p, self.sp = v, w_plus, q, p, sp

    @classmethod
    def build(cls, metric_names, v, w_plus, thresholds, sp=None):
        q = np.array([thresholds.get(n, (0.0, 0.0))[0] for n in metric_names], dtype=float)
        p = np.array([thresholds.get(n, (0.0, 0.0))[1] for n in metric_names], dtype=float)
        return cls(float(v), float(w_plus), q, p, sp)

    def cut(self, cols):
        return _Opts(self.v, self.w_plus, self.q[cols], self.p[cols], None if self.sp is None else self.sp[:, cols])

    def cut_rows(self, rows):
        """The same options for a subset of the candidates (SPOTIS distances are one row per candidate)."""
        return _Opts(self.v, self.w_plus, self.q, self.p, None if self.sp is None else self.sp[rows])

    def with_sp(self, sp):
        return _Opts(self.v, self.w_plus, self.q, self.p, sp)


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
        base, index = split_component(name)
        return _Spec(name, base, index, float(ideals[name]), False)
    removed = split_component(name)[0]
    if removed in _REMOVED_METRICS:
        raise ValueError(_REMOVED_METRICS[removed])
    base, index = split_component(name)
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
    if isinstance(weights, str):
        if weights == _CRITIC:
            # Placeholder: rank_table replaces it with the CRITIC weights of the distances it computes.
            return np.full(k, 1.0 / k)
        raise ValueError(f"weights must be None, a dict {{metric: weight}} or 'critic', got {weights!r}.")
    if not isinstance(weights, dict):
        raise ValueError("weights must be None, a dict {metric: weight} or 'critic'.")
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


def _close(a: float, b: float) -> bool:
    """``np.isclose(a, b, rtol=_TIE_REL, atol=0)`` for two Python floats, without the array machinery."""
    if math.isfinite(a) and math.isfinite(b):
        return abs(a - b) <= _TIE_REL * abs(b)
    return a == b


def _rank_min(score: np.ndarray, higher: bool) -> np.ndarray:
    """Rank 1 = best; ties share the lower rank."""
    good = np.asarray(score if higher else -score, dtype=float)
    order = np.argsort(-good, kind="stable")
    values = good.tolist()
    ranks = np.empty(len(values), dtype=int)
    prev = None
    for pos, i in enumerate(order.tolist()):
        if pos and _close(values[i], values[prev]):
            ranks[i] = ranks[prev]
        else:
            ranks[i] = pos + 1
        prev = i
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


_CRITIC = "critic"
_CRITIC_EPS = 1e-12  # 1 - r below this counts as r = 1, so identical or linearly related metrics give exactly 0
_CRITIC_TOO_FEW = ("weights='critic' needs at least 3 candidates. With 2 candidates every correlation between two "
                   "metrics is +1 or -1, so the CRITIC weights carry no information.")


def _is_critic(weights) -> bool:
    return isinstance(weights, str) and weights == _CRITIC


def _critic_weights(D: np.ndarray):
    """CRITIC weights (Diakoulaki, Mavrotas and Papayannakis 1995) of the metrics (columns) of D.

    D holds distances from the perfect value (candidates x metrics, lower is better). Each column is
    min-max scaled (Eq. 2 in the cost orientation). Flipping every column leaves every correlation
    unchanged, so the scaling orientation does not change the weights. The standard deviation uses the
    divisor n, which cancels in the weights. C_j = sigma_j * sum_k (1 - r_jk) and w_j = C_j / sum C
    (Eqs. 4 to 6), with Pearson r over the candidates.

    A constant column gets weight 0 and is left out of the correlation sums of the others. Returns
    (weights over all columns, status). status is "ok"; "fallback" when every sum C is 0 (the varying
    metrics are all perfectly correlated, or there is one), so the varying metrics share equal weights; or
    "all_constant" when no metric varies, so every column gets an equal weight. The caller checks that
    there are at least 3 candidates.
    """
    k = D.shape[1]
    varying = np.where(~_constant_columns(D))[0]
    if varying.size == 0:
        return np.full(k, 1.0 / k), "all_constant"
    Y = _normalize(D[:, varying], "minmax")
    Z = Y - Y.mean(axis=0)
    norms = np.sqrt((Z ** 2).sum(axis=0))
    R = np.clip((Z.T @ Z) / np.outer(norms, norms), -1.0, 1.0)
    gap = 1.0 - R
    gap[gap < _CRITIC_EPS] = 0.0
    np.fill_diagonal(gap, 0.0)
    C = Y.std(axis=0) * gap.sum(axis=1)
    status = "ok"
    if C.sum() > 0:
        w = C / C.sum()
    else:
        w = np.full(varying.size, 1.0 / varying.size)
        status = "fallback"
    out = np.zeros(k)
    out[varying] = w
    return out, status


_REL_ZERO = 1e-14  # a spread below this fraction of the largest value is rounding noise, not a difference


def _unit_range(x: np.ndarray) -> np.ndarray:
    """(x - min)/(max - min); all 0 when x has no spread (nobody is set apart on it).

    The spread counts as zero only when it is rounding noise relative to the size of the values
    (1e-14 of the largest absolute value), so small but real differences are kept.
    """
    span = x.max() - x.min()
    if span <= _REL_ZERO * max(float(np.abs(x).max()), 1e-300):
        return np.zeros_like(x, dtype=float)
    return (x - x.min()) / span


def _snap_scores(x: np.ndarray) -> np.ndarray:
    """Make scores that differ only by rounding noise exactly equal, so mathematical ties stay ties.

    The tolerance is absolute, 1e-12 of the larger of 1 and the largest score, which suits sums of
    weighted terms that can be 0 (a net flow) as well as positive ones (a weighted mean rank).
    """
    tol = 1e-12 * max(1.0, float(np.abs(x).max()))
    order = np.argsort(x, kind="stable")
    out = np.asarray(x, dtype=float).copy()
    anchor = None
    for i in order:
        if anchor is not None and out[i] - anchor <= tol:
            out[i] = anchor
        else:
            anchor = out[i]
    return out


_SPOTIS_BOUND_EPS = 4 * float(np.finfo(float).eps)  # tolerance of the bound check, times the larger |bound|
_SPOTIS_BIN = 1e-12  # SPOTIS scores are compared in bins of this absolute width: a tie depends on a score alone


def _spotis_key(x: np.ndarray) -> np.ndarray:
    """SPOTIS scores rounded to bins of 1e-12, for ranking. Each candidate's bin depends only on its own score,
    so adding or removing another candidate never changes whether two candidates tie or which is first."""
    return np.rint(np.asarray(x, dtype=float) / _SPOTIS_BIN) * _SPOTIS_BIN


def _kuo_index(d_plus: np.ndarray, d_minus: np.ndarray, w_plus: float) -> np.ndarray:
    """Ranking index of Kuo (2017), Eq. 4: w+ D-_i / sum(D-) - w- D+_i / sum(D+), with w- = 1 - w+."""
    return w_plus * _share(d_minus) - (1.0 - w_plus) * _share(d_plus)


def _vikor_parts(scaled: np.ndarray, w: np.ndarray, v: float):
    """S, R and Q of Opricovic and Tzeng (2004), Eqs. 1-3, on min-max scaled distances."""
    S = scaled @ w
    R = (scaled * w).max(axis=1)
    return S, R, v * _unit_range(S) + (1.0 - v) * _unit_range(R)


_PROMETHEE_CHUNK = 1 << 17  # elements of one candidate-block x candidate array in the threshold path


def _promethee_metric_flows(D: np.ndarray, opts):
    """(plus, minus), each candidates x metrics: the sums over the other candidates of P[a, b, j] and P[b, a, j].

    P[a, b, j] is the preference of candidate a over candidate b on metric j (Brans and Vincke 1985).
    x = how much smaller a's distance is than b's. P = 0 for x <= q, 1 for x >= p, and linear in
    between (Eq. 3.9 with s = q and s + r = p). With q = p = 0 it is the usual criterion (Eq. 3.5):
    1 if a is strictly better, else 0. Distances that differ only by rounding noise count as equal.
    The usual criterion counts the strictly worse and strictly better candidates from the sorted
    distances; other thresholds are evaluated in blocks of candidates, so no candidates x candidates
    x metrics array is held.
    """
    m, k = D.shape
    q = np.zeros(k) if opts is None else opts.q
    width = np.zeros(k) if opts is None else opts.p - opts.q
    plus, minus = np.zeros((m, k)), np.zeros((m, k))
    step = max(1, _PROMETHEE_CHUNK // max(m, 1))
    for j in range(k):
        s = _snap(D[:, j])
        if width[j] <= 0 and q[j] == 0:
            ordered = np.sort(s)
            plus[:, j] = m - np.searchsorted(ordered, s, side="right")
            minus[:, j] = np.searchsorted(ordered, s, side="left")
            continue
        for lo in range(0, m, step):
            x = s[None, :] - s[lo:lo + step, None]  # x[a, b] = S[b] - S[a]
            if width[j] > 0:
                pref = np.clip((x - q[j]) / width[j], 0.0, 1.0)
            else:
                pref = (x > q[j]).astype(float)
            plus[lo:lo + step, j] = pref.sum(axis=1)
            minus[:, j] += pref.sum(axis=0)
    return plus, minus


def _promethee_flows(P: np.ndarray, w: np.ndarray):
    """(phi_plus, phi_minus, net flow) from preferences P[a, b, j] and weights (Eqs. 4.1, 5.1, 5.2, 5.6).

    pi(a, b) is the weighted sum of P over the metrics (Eq. 4.1 with weights), phi_plus(a) the sum of
    pi(a, x) over the other candidates, phi_minus(a) the sum of pi(x, a). The diagonal is 0.
    """
    pi = P @ w
    plus, minus = pi.sum(axis=1), pi.sum(axis=0)
    return plus, minus, plus - minus


def _topsis_separations(N: np.ndarray, w: np.ndarray):
    """Separations of the candidates from the best (D+) and the worst (D-) weighted value of each metric."""
    V = N * w
    ideal, anti = V.min(axis=0), V.max(axis=0)
    return (np.sqrt(((V - ideal) ** 2).sum(axis=1)),
            np.sqrt(((V - anti) ** 2).sum(axis=1)))


def _share(x: np.ndarray) -> np.ndarray:
    """x / sum(x); all 0 when the sum is 0 (every candidate has the same separation, namely 0)."""
    total = x.sum()
    return x / total if total > 0 else np.zeros_like(x, dtype=float)


def _scorer(D: np.ndarray, method: str, normalization: str, p: float, opts=None):
    """Return (function weights -> scores, higher_is_better) for non-constant D."""
    if method == "spotis":
        # d_i = sum_j w_j d_ij (Dezert et al. 2020, Eq. 4); each candidate's score ignores the others.
        sp = opts.sp
        return (lambda w: _spotis_key(sp @ w)), False
    if method == "vikor":
        scaled = _normalize(D, "minmax")
        v = 0.5 if opts is None else opts.v
        return (lambda w: _snap_scores(_vikor_parts(scaled, w, v)[2])), False
    if method == "promethee":
        plus, minus = _promethee_metric_flows(D, opts)
        net = plus - minus
        return (lambda w: _snap_scores(net @ w)), True
    if method == "mean_rank":
        R = _avg_ranks(D)
        return (lambda w: _snap_scores(R @ w)), False
    if method == "syi":
        scaled = _normalize(D, "minmax")  # 0 for the best candidate on a metric, 1 for the worst
        return (lambda w: scaled @ w), False
    N = _normalize(D, normalization)
    if method == "topsis_kuo":
        w_plus = 0.5 if opts is None else opts.w_plus

        def kuo(w):
            d_plus, d_minus = _topsis_separations(N, w)
            return _kuo_index(d_plus, d_minus, w_plus)

        return kuo, True
    if method == "distance_to_perfect":
        if np.isinf(p):
            return (lambda w: (N * w).max(axis=1)), False
        return (lambda w: (N ** p @ w) ** (1.0 / p)), False

    def topsis(w):
        d_plus, d_minus = _topsis_separations(N, w)
        total = d_plus + d_minus
        return np.where(total > 0, d_minus / np.where(total > 0, total, 1.0), 0.5)

    return topsis, True


def _evaluate(D, w, method, normalization, p, opts=None):
    """Score a distance matrix; constant columns are ignored. Returns (scores, higher)."""
    keep = ~_constant_columns(D)
    if not keep.any():
        return None, method in _HIGHER_IS_BETTER
    D, w = D[:, keep], w[keep]
    if w.sum() > 0:
        w = w / w.sum()
    scorer, higher = _scorer(D, method, normalization, p, None if opts is None else opts.cut(keep))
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


def _stability(D, w, names, metric_names, method, normalization, p, n_draws, rng, scores, higher, opts=None,
               critic=False):
    """The checks of stability=True. With critic, each leave-out case recomputes the CRITIC weights on its own
    table; the weight draws replace the weights, as before."""
    m, k = D.shape
    out: Dict[str, Any] = {}
    scorer, _ = _scorer(D, method, normalization, p, opts)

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
    compared = _methods_for(method, opts is not None and opts.sp is not None)
    for meth in compared:
        s, h = _evaluate(D, w, meth, normalization, p, opts)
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
        "note": ("The seven methods are related (all use distances from perfect), so agreement is "
                 "weaker evidence than agreement of independent methods. PROMETHEE II with the "
                 "usual criterion (no thresholds) gives the mean-rank order, so those two always agree "
                 "then. Spearman is the rank correlation of the candidate orders."),
    }

    # 3. leave one metric out
    if k >= 3:
        loo, loo_first = {}, {}
        for j, mname in enumerate(metric_names):
            keep = [i for i in range(k) if i != j]
            w_keep = _critic_weights(D[:, keep])[0] if critic else w[keep]
            s, h = _evaluate(D[:, keep], w_keep, method, normalization, p, None if opts is None else opts.cut(keep))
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
    # With CRITIC, leaving one candidate out leaves 2 when there are 3, too few for the weights: no check.
    if m >= (4 if critic else 3):
        # Pairs (a < b) that the full ranking separates; only these can be reversed.
        pa, pb = np.triu_indices(m, 1)
        separated = ~np.isclose(base_good[pa], base_good[pb], rtol=_TIE_REL, atol=0)
        pa, pb = pa[separated], pb[separated]
        old_diff = base_good[pa] - base_good[pb]
        block = max(1, _REVERSAL_BLOCK)
        loc = {}
        for i, cname in enumerate(names):
            keep = [r for r in range(m) if r != i]
            w_keep = _critic_weights(D[keep])[0] if critic else w
            s, h = _evaluate(D[keep], w_keep, method, normalization, p, None if opts is None else opts.cut_rows(keep))
            if s is None:
                loc[cname] = None
                continue
            g = s if h else -s
            full = np.full(m, np.nan)  # the dropped candidate is NaN: no pair with it can count
            full[keep] = g
            reversal = False
            for lo in range(0, pa.size, block):
                ga, gb = full[pa[lo:lo + block]], full[pb[lo:lo + block]]
                new = ga - gb
                flipped = (old_diff[lo:lo + block] * new < 0) & ~np.isclose(ga, gb, rtol=_TIE_REL, atol=0)
                if flipped.any():
                    reversal = True
                    break
            loc[cname] = {"order": tuple(names[keep[r]] for r in np.argsort(-g, kind="stable")),
                          "reversal": reversal}
        out["leave_one_candidate_out"] = loc
    else:
        out["leave_one_candidate_out"] = None
    return out


# ---------------------------------------------------------------------------
# Data resampling (bootstrap) check
# ---------------------------------------------------------------------------

_RESAMPLE_DEFAULT = 1000


def _check_n_resamples(n_resamples, stability):
    """Return (count, explicit). None means 1000 with stability=True and 0 without."""
    if n_resamples is None:
        return (_RESAMPLE_DEFAULT if stability else 0), False
    try:
        number = _to_float(n_resamples) if is_real_number(n_resamples) else None
        ok = (number is not None and np.isfinite(number) and int(n_resamples) == n_resamples
              and n_resamples >= 0)
    except (TypeError, ValueError, OverflowError, ArithmeticError):
        ok = False
    if not ok:
        raise ValueError("n_resamples must be None or an integer of 0 or more (0 switches the check off).")
    return int(n_resamples), True


class _PointwiseTable:
    """Metric values for resampled pairs without building an ``ErrorMetrics`` per candidate and draw.

    Covers MB, MAE, MSE and RMSE, which are means of pointwise values: the pointwise differences,
    absolute differences and squares are computed once, and a draw only gathers the drawn pairs and
    takes the same mean as the metric does (the same ``bn.nanmean`` and ``_mean`` calls on the same
    values in the same order, so the numbers are identical). ``values`` returns None when the generic
    path must decide: a value that is zero (possibly a perfect fit) or not finite, fewer than 2 pairs, or a draw
    whose largest value is tiny (``_is_tiny_scale``).
    """

    BASES = frozenset({"MB", "MAE", "MSE", "RMSE"})

    def __init__(self, obs, preds, names, specs):
        self.specs = specs
        need = {s.base for s in specs}
        self.diff, self.abs_diff, self.sq_diff, self.size = {}, {}, {}, {}
        for c in names:
            with np.errstate(over="ignore"):
                diff = preds[c] - obs
            if "MB" in need:
                self.diff[c] = diff
            if "MAE" in need:
                self.abs_diff[c] = np.abs(diff)
            if need & {"MSE", "RMSE"}:
                self.sq_diff[c] = diff ** 2
            # The largest |value| of each pair, to find a draw whose largest value is tiny. A pair with a NaN or infinite
            # value is dropped by ErrorMetrics, so it counts as 0. A candidate with no pair of tiny size needs no test.
            with np.errstate(invalid="ignore"):
                size = np.where(np.isfinite(preds[c]) & np.isfinite(obs), np.maximum(np.abs(preds[c]), np.abs(obs)), 0.0)
            if _is_tiny_scale(size).any():
                self.size[c] = size

    @classmethod
    def plan(cls, obs, preds, names, specs, kept_params, per_point, point_weights=None):
        """The table for these metrics, or None when any metric is not covered or fails the self-check.

        With point weights the metrics are weighted means, which the table does not compute, so it is None.
        """
        if point_weights is not None or per_point or any(s.base not in cls.BASES or s.index is not None or s.name != s.base for s in specs):
            return None
        if kept_params and any(kept_params.get(s.base) for s in specs):
            return None
        table = cls(obs, preds, names, specs)
        bases = [s.base for s in specs]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MetricWarning)
            # The shortcut must equal the metrics themselves, forwards and in reverse order.
            for idx in (np.arange(obs.size), np.arange(obs.size)[::-1]):
                o = obs[idx]
                for c in names:
                    fast = table.values(c, idx, o)
                    if fast is None:
                        continue
                    slow = ErrorMetrics(preds[c][idx], o).get_metrics(bases)
                    if any(fast[b] != slow[b] for b in bases):
                        return None
        return table

    @staticmethod
    def _needs_exact_sum(d, mean):
        """True when ``mean_bias`` takes the exactly rounded sum of the drawn differences ``d`` (``_mb_needs_exact_sum``).

        A NaN in ``d`` is not counted in n, as ``ErrorMetrics`` drops that pair.
        """
        with np.errstate(all="ignore"):
            n = d.size - int(np.count_nonzero(np.isnan(d)))
            return bool(_mb_needs_exact_sum(mean, np.nanmax(np.abs(d)), n, lambda: _mean(np.abs(d))))

    def values(self, c, idx, o):
        if idx.size < 2:
            return None
        if c in self.size and _is_tiny_scale(self.size[c][idx].max()):
            return None  # the largest value of the draw is tiny: ErrorMetrics scores it on scaled data
        out = {}
        mse = None
        for s in self.specs:
            base = s.base
            if base == "MB":
                d = self.diff[c][idx]
                v = _mean(d)
                if self._needs_exact_sum(d, v):
                    return None
            elif base == "MAE":
                v = bn.nanmean(self.abs_diff[c][idx])
            else:
                if mse is None:
                    mse = bn.nanmean(self.sq_diff[c][idx])
                v = mse if base == "MSE" else np.sqrt(mse)
            v = float(v)
            if v == 0.0 or not math.isfinite(v):
                return None
            out[base] = v
        return out


def _resample_check(obs, preds, names, specs, params, method, normalization, p, w, nan_policy,
                    n_resamples, sampler, rng, opts=None, spotis_bounds=None, critic=False, point_weights=None,
                    group_table=None):
    """Recompute every metric on resampled pairs, rank each draw, and return the rank matrix and counts.
    With critic, the CRITIC weights are recomputed on each draw's distances and a draw needs 3 candidates.
    point_weights (None, or one weight per pair of obs) is cut with each draw's indices, so a drawn pair keeps
    its weight. A draw with no positive weight cannot be scored and counts as unusable.
    With ``group_table`` (a function of the drawn group numbers that returns {candidate: {metric: value}}) a draw
    is a set of whole groups: the table comes from the scores of the groups, and obs, preds and params are not used."""
    bases = list(dict.fromkeys(s.base for s in specs))
    kept_params = None
    per_point = []
    if params and group_table is None:
        kept_params = {b: v for b, v in params.items() if b in bases} or None
        for base in bases:
            entry = (kept_params or {}).get(base)
            if isinstance(entry, dict):
                for key in _spec(base).per_point:
                    value = entry.get(key)
                    if value is not None and np.ndim(value) > 0:
                        per_point.append((base, key, np.asarray(value)))
    m = len(names)
    fast = None if group_table is not None else _PointwiseTable.plan(obs, preds, names, specs, kept_params, per_point,
                                                                      point_weights)
    ranks = np.zeros((n_resamples, m), dtype=int)  # 0: not ranked in that draw
    dropped = np.zeros(m, dtype=int)
    n_with_nan = 0
    n_unusable = 0
    n_no_metric = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MetricWarning)
        for b in range(n_resamples):
            idx = sampler(rng)
            if group_table is not None:
                table = group_table(idx)
            else:
                draw_params = kept_params
                if per_point:
                    draw_params = {base: dict(entry) if isinstance(entry, dict) else entry
                                   for base, entry in kept_params.items()}
                    for base, key, value in per_point:
                        draw_params[base][key] = value[idx]
                o = obs[idx]
                draw_weights = None if point_weights is None else point_weights[idx]
                table = {}
                for c in names:
                    row = None if fast is None else fast.values(c, idx, o)
                    if row is None:
                        try:
                            em = ErrorMetrics(preds[c][idx], o, point_weights=draw_weights)
                        except _ArgumentError:  # invalid for this draw only: every drawn weight is 0
                            table = None
                            break
                        row = em.get_metrics(bases, params=draw_params)
                    table[c] = row
            if table is None:
                n_unusable += 1
                continue
            raw_draw, D, reason = _distances(table, names, specs)
            bad = np.isnan(D)
            sp_draw = None
            if spotis_bounds is not None:
                sp_draw = _spotis_distances(raw_draw, specs, spotis_bounds, names, raise_outside=False)
                outside = np.isnan(sp_draw) & ~bad
                for i, j in np.argwhere(outside):
                    reason[(int(i), int(j))] = "outside the SPOTIS bounds"
                bad = bad | np.isnan(sp_draw)
            rows = np.ones(m, dtype=bool)
            cols = np.ones(len(specs), dtype=bool)
            if bad.any():
                n_with_nan += 1
                if nan_policy == "raise":
                    i, j = map(int, np.argwhere(bad)[0])
                    raise ValueError(
                        f"Resample {b + 1}: candidate {names[i]!r} has an unusable value for "
                        f"{specs[j].name!r} ({reason.get((i, j), 'NaN')}). Use nan_policy='drop_candidate' "
                        f"or 'drop_metric' to continue.")
                if nan_policy == "drop_candidate":
                    rows = ~bad.any(axis=1)
                    dropped += ~rows
                else:
                    cols = ~bad.any(axis=0)
            if rows.sum() < (3 if critic else 2):
                n_unusable += 1
                continue
            if not cols.any():  # every metric was undefined and dropped: nothing was measured, so no ranking
                n_unusable += 1
                n_no_metric += 1
                continue
            Dd = D[rows][:, cols]
            wd = _critic_weights(Dd)[0] if critic else w[cols]
            if wd[~_constant_columns(Dd)].sum() <= 0:  # no metric with weight separates them: a tie
                ranks[b, rows] = 1
                continue
            o_draw = None if opts is None else opts.cut(cols)
            if sp_draw is not None:
                o_draw = o_draw.with_sp(sp_draw[rows][:, cols])
            s, higher = _evaluate(Dd, wd, method, normalization, p, o_draw)
            ranks[b, rows] = 1 if s is None else _rank_min(s, higher)  # no varying metric: all tied
    return ranks, dropped, n_with_nan, n_unusable, n_no_metric


def _resampling_summary(ranks, names, dropped, n_with_nan, n_unusable, n_no_metric, mode, n_points, block_length,
                        n_groups, critic=False):
    used = ranks[(ranks > 0).any(axis=1)]
    n_used = used.shape[0]
    p_rank1, median, spread = {}, {}, {}
    for i, c in enumerate(names):
        col = ranks[:, i]
        p_rank1[c] = float((used[:, i] == 1).mean()) if n_used else 0.0
        seen = col[col > 0]
        median[c] = float(np.median(seen)) if seen.size else None
        spread[c] = _percentile_ranks(seen) if seen.size else None
    grid = ranks.copy()
    grid.setflags(write=False)
    return {
        "n_resamples": int(ranks.shape[0]), "n_ranked": int(n_used), "n_not_ranked": int(n_unusable),
        "n_every_metric_undefined": int(n_no_metric),
        "n_with_undefined": int(n_with_nan),
        "mode": mode, "n_points": int(n_points), "block_length": block_length, "n_groups": n_groups,
        "candidates": tuple(names),
        "p_rank1": p_rank1, "median_rank": median, "rank_5_95": spread,
        "n_dropped": {c: int(dropped[i]) for i, c in enumerate(names)},
        "ranks": grid,
        "note": ("Each resample draws pairs of observation and predictions with replacement (mode 'points'), "
                 "contiguous blocks of pairs ('blocks') or whole labelled groups ('groups'), and ranks the "
                 "candidates again on the same resampled pairs with the same method, weights and nan_policy. "
                 + ("With weights='critic' the CRITIC weights are recomputed on each resample. " if critic else "") +
                 "p_rank1 is the share of ranked resamples in which a candidate is first; a tie counts for "
                 "each tied candidate, so the shares can add to more than 1. ranks holds the rank of each "
                 "candidate in each resample (0: the candidate was not ranked in that resample). Median and "
                 "5th to 95th percentile ranks use the resamples in which the candidate was ranked."),
    }


# ---------------------------------------------------------------------------
# Scores per group (rank with groups=)
# ---------------------------------------------------------------------------

_REFUSED_SUMMARIES = MappingProxyType({
    "min": 'min and max do not pick the worst group for a signed metric (MB), a ratio (GMB) or a metric whose '
           'perfect value lies inside its range. Use "worst", which takes the group farthest from the perfect '
           'value, or "best".',
    "max": 'min and max do not pick the worst group for a signed metric (MB), a ratio (GMB) or a metric whose '
           'perfect value lies inside its range. Use "worst", which takes the group farthest from the perfect '
           'value, or "best".',
    "std": 'std and the quantile ranges measure the spread of the scores, not their level, so a candidate that is '
           'equally bad in every group would get a spread of 0 and rank as perfect.',
    "quantile_range": 'std and the quantile ranges measure the spread of the scores, not their level, so a '
                      'candidate that is equally bad in every group would get a spread of 0 and rank as perfect.',
})
_RANK_SUMMARIES = ('"mean", "median", ("quantile", q), "worst", "best", ("trimmed_mean", share), '
                   '("share_within", tol), "rms", or a function f(values, weights) that returns one number')


def _check_group_summary(summary):
    """The checked ``_Plan`` of a summary for ``rank``. Raises ValueError for a bad spec and for a spread or min/max summary."""
    plan = _parse_summary(summary)
    if plan.kind in _REFUSED_SUMMARIES:
        raise ValueError(f"summary {plan.text} cannot be used in rank: {_REFUSED_SUMMARIES[plan.kind]} "
                         f"Allowed in rank: {_RANK_SUMMARIES}.")
    return plan


def _group_specs(plan, metrics, ideals, params):
    """(specs, ideals of the table that rank_table gets) for the metrics, after the rules for the ideal of the summarised score.

    The ideal of the summarised score is the metric's own for the mean, the median, a quantile, "worst", "best"
    and the trimmed mean, 1 for "share_within" (a share, larger is better, not a ratio), the metric's own for "rms"
    when that is 0, and otherwise the one the user gives in ``ideals``. A given ideal is the ideal of the summary and
    switches the ratio handling of that metric off. Raises ValueError where an ideal is missing or not allowed.
    """
    kind = plan.kind
    if kind == "share_within":
        if ideals:
            raise ValueError(f'ideals cannot be used with summary {plan.text}: the ranked value is a share of groups, '
                             f'and its perfect value is 1. The perfect value of each metric comes from the metric.')
        registry = MetricRegistry.get_all_metrics()
        for m in metrics:
            base = split_component(m)[0]
            if base in registry and _spec(base).ideal is None:
                raise ValueError(f"summary {plan.text} needs a perfect value, and {m} has none. "
                                 f"Use another summary, or leave {m} out of metrics.")
        specs = [_resolve_metric(m, {}, params) for m in metrics]
        _check_plan(plan, {s.name: (s.base, _component_at(s)) for s in specs}, {s.name: None for s in specs})
        return specs, {s.name: _summary_perfect(kind, None) for s in specs}
    specs = [_resolve_metric(m, ideals, params) for m in metrics]
    if kind == "callable":
        missing = [s.name for s in specs if s.name not in ideals and _summary_perfect(kind, s.ideal) is None]
        if missing:
            raise ValueError(f"A summary function has no known perfect value. Pass ideals={{metric: perfect value}} "
                             f"for {_list(missing)}.")
    elif kind == "rms":
        missing = [s.name for s in specs if s.name not in ideals and _summary_perfect(kind, s.ideal) is None]
        if missing:
            raise ValueError(f'summary "rms" keeps the perfect value of a metric only when it is 0, and the perfect '
                             f'value of {_list(missing)} is not. Pass ideals={{metric: perfect value of the '
                             f'root mean square}} for {"it" if len(missing) == 1 else "them"}.')
    return specs, ideals


def _component_at(spec):
    """The component of a metric that is ranked: its index, 0 for the overall score of a tuple metric, None for a number."""
    if spec.index is not None:
        return spec.index
    return 0 if isinstance(_spec(spec.base).ideal, tuple) else None


def _geometric(plan, v, weights):
    """A mean or trimmed mean of scores of a ratio metric on the log scale, brought back by exp. Scores of 0 or below are left out."""
    with np.errstate(all="ignore"):
        positive = v > 0
        logs = np.where(positive, np.log(np.where(positive, v, 1.0)), np.nan)
        kept = v[positive]
        if kept.size and kept.min() == kept.max():
            return float(kept[0])  # one common score stays itself, with no round trip through log
        x = _summarise_column(plan, logs, weights, None, False)
        return float(np.exp(x))


class _GroupRun:
    """Per-group scores of every candidate and their summary across the groups of ``rank``.

    ``table`` is {candidate: {metric name: summary}}, the input of ``rank_table``. ``value`` gives the summary of the
    groups drawn by a resample. Scores of single groups are computed once.
    """

    def __init__(self, plan, specs, columns, group_weights, kept_pairs, layout):
        self.plan, self.specs, self.columns, self.weights = plan, specs, columns, group_weights
        self.k, self.kept_pairs, self.layout = int(group_weights.size), kept_pairs, layout
        self.rules = {}
        for s in specs:
            facts = _spec(s.base)
            at = _component_at(s)
            if plan.kind == "share_within":
                self.rules[s.name] = (_ideal_at(s.base, at), facts.is_ratio(at), False)
            elif plan.kind in ("worst", "best"):
                self.rules[s.name] = (s.ideal, s.ratio, False)
            else:
                self.rules[s.name] = (None, False, plan.kind in ("mean", "trimmed_mean") and s.ratio)
        self.geometric = [s.name for s in specs if self.rules[s.name][2]]
        self.table = {c: {s.name: self.value(c, s.name) for s in specs} for c in columns}

    def value(self, candidate, name, idx=None):
        """The summary of the scores of one candidate on one metric over all groups, or over the groups drawn as ``idx``."""
        v, w = self.columns[candidate][name], self.weights
        if idx is not None:
            v, w = v[idx], w[idx]
        best, ratio, geometric = self.rules[name]
        if geometric:
            return _geometric(self.plan, v, w)
        return _summarise_column(self.plan, v, w, best, ratio)

    def draw(self, idx, names, specs):
        """{candidate: {metric: value}} for the groups drawn as ``idx``, for the candidates ``names`` and the metrics ``specs``."""
        return {c: {s.name: self.value(c, s.name, idx) for s in specs} for c in names}

    def warnings(self):
        """The texts about groups left out of a summary: scores that are NaN, and scores of a ratio metric that are 0 or below."""
        texts = []
        for s in self.specs:
            nan = {c: int(np.isnan(cols[s.name]).sum()) for c, cols in self.columns.items()}
            nan = {c: n for c, n in nan.items() if n}
            if nan:
                shown = ", ".join(f"{n} of {self.k} for candidate {c!r}" for c, n in nan.items())
                text = f"{s.name}: groups with a NaN score are left out of the summary ({shown})."
                if any(n == self.k for n in nan.values()):
                    text += " A candidate with a NaN score in every group has a NaN summary."
                texts.append(text)
            if s.name in self.geometric:
                low = {c: int((cols[s.name] <= 0).sum()) for c, cols in self.columns.items()}
                low = {c: n for c, n in low.items() if n}
                if low:
                    shown = ", ".join(f"{n} of {self.k} for candidate {c!r}" for c, n in low.items())
                    texts.append(f"{s.name} is a ratio, so its mean across groups is the geometric mean, which needs "
                                 f"scores above 0. Groups with a score of 0 or below are left out ({shown}).")
        return texts


def _score_by_group(plan, specs, params, preds, obs, shape, mask, raw_weights, weighted, layout, stacklevel):
    """The ``_GroupRun`` of ``rank``: every candidate scored in every group on the kept pairs.

    ``layout`` is ``_group_layout`` of the groups. ``mask`` marks the pairs kept for every candidate and
    ``raw_weights`` (None without weights) holds the point weights of all pairs. A group left with no kept pair
    is dropped, with one MetricWarning.
    """
    uniq, order, starts, ends = layout
    names = [s.name for s in specs]
    _, parsed, bases = _parse_metric_names(names, weighted)  # unknown names, and a metric with no weighted form
    infos = {name: parsed[name] for name in names}
    params = _check_metric_params(params, bases)
    keep_sorted = mask if order is None else mask[order]
    kept_count = np.add.reduceat(keep_sorted.astype(np.int64), starts)
    present = np.flatnonzero(kept_count > 0)
    n_empty = int(starts.size - present.size)
    sizes = kept_count[present]
    sel = np.flatnonzero(mask) if order is None else order[keep_sorted]  # the kept pairs, group after group
    first = np.cumsum(sizes) - sizes
    obs_k = obs[sel]
    raw_k = raw_weights[sel] if weighted else None
    if weighted:  # as grouped_metrics: the weights of all pairs in group order, 0 where a pair is dropped
        everywhere = np.where(mask, raw_weights, 0.0)
        group_weights = _group_weights(everywhere if order is None else everywhere[order], starts, present, kept_count)
    else:
        group_weights = np.ones(sizes.size)
    per_point = _per_point_params(params, bases, shape, obs.size, sel)
    if per_point:  # a climatology that is NaN where the pair is kept raises here, before any group is scored
        whole = ErrorMetrics(np.where(mask, next(iter(preds.values())), np.nan).reshape(shape),
                             np.where(mask, obs, np.nan).reshape(shape))
        _check_per_point_values(whole, params, bases)
    if n_empty:
        text = (f"{n_empty} of {starts.size} groups have no pair left after the pairs with a non-finite value or a "
                f"weight of 0 were removed for every candidate, and are left out.")
        warnings.warn(text, MetricWarning, stacklevel=stacklevel)
    all_kept = np.ones(sel.size, dtype=bool)
    columns, cache = {}, {}
    for c, arr in preds.items():
        scored = _score_groups(arr[sel], obs_k, raw_k, all_kept, first, first + sizes, sizes, params, per_point, infos,
                               stacklevel + 1, who=f"Candidate {c!r}: ", plan_cache=cache)
        columns[c] = {name: (v if v.ndim == 1 else v[:, 0]) for name, v in scored.items()}  # a tuple metric: its overall score
    run = _GroupRun(plan, specs, columns, group_weights, int(sel.size), (uniq, order, starts, present))
    run.n_empty, run.n_all = n_empty, int(starts.size)
    return run


def _group_notes(plan, run, weighted):
    """The notes of a ranking by groups. Groups or scores that are left out also give a MetricWarning."""
    notes = []
    if run.n_empty:
        notes.append(f"{run.n_empty} of {run.n_all} groups had no pair left after the pairs with a non-finite value "
                     f"or a weight of 0 were removed for every candidate, and were left out.")
    notes.append(f"Every metric was scored separately in each of {run.k} groups ({run.kept_pairs} pairs) and the scores "
                 f"were combined across the groups with the summary {plan.text} before ranking.")
    if weighted:
        notes.append("Across the groups, each group weighs the mean point weight of its pairs.")
    if run.geometric:
        what = "geometric mean" if plan.kind == "mean" else "trimmed geometric mean"
        notes.append(f"Ratio metrics {', '.join(run.geometric)}: the {plan.kind.replace('_', ' ')} across groups is the "
                     f"{what} (the {plan.kind.replace('_', ' ')} of ln of the group scores, brought back by exp), because a "
                     f"ratio of 2 and a ratio of 0.5 are equally far from perfect. A perfect value given in ideals "
                     f"switches this off for that metric.")
    if plan.kind == "share_within":
        notes.append(f"With {plan.text} the ranked value of each metric is the weighted share of groups within the "
                     f"tolerance of the perfect value of the metric. Its own perfect value is 1.")
    for text in run.warnings():
        warnings.warn(text, MetricWarning, stacklevel=3)
        notes.append(text)
    return notes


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


def _distances(scores, names, specs):
    """Read each candidate's metric values from ``scores`` and turn them into distances from the perfect value.

    Returns (raw, D, reason): m x k arrays (NaN where a value is unusable) and {(i, j): why}.
    """
    m, k = len(names), len(specs)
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
    return raw, D, reason


def _method_details(method, D, w, names, metric_names, opts, thresholds, constant_share, notes,
                    sp_bounds=None, sp_auto=(), specs=(), sp_all=None):
    """The extra numbers of VIKOR (S, R, Q and the acceptance conditions) or PROMETHEE II (flows)."""
    if method == "promethee":
        plus_j, minus_j = _promethee_metric_flows(D, opts)
        plus, minus = plus_j @ w, minus_j @ w
        net = plus - minus
        share = 1.0 - constant_share  # a constant metric adds 0 to every flow but keeps its weight
        plus, minus, net = plus * share, minus * share, net * share
        return {"phi_plus": {c: float(plus[i]) for i, c in enumerate(names)},
                "phi_minus": {c: float(minus[i]) for i, c in enumerate(names)},
                "net_flow": {c: float(net[i]) for i, c in enumerate(names)},
                "thresholds": {k: tuple(v) for k, v in thresholds.items() if k in metric_names}}
    if method == "spotis":
        bounds = {sp_.name: tuple(sp_bounds[sp_.name]) for sp_ in specs}
        return {"bounds": bounds, "bounds_from_registry": tuple(n for n in bounds if n in sp_auto),
                "distances": {c: {sp_.name: float(sp_all[i, j]) for j, sp_ in enumerate(specs)}
                              for i, c in enumerate(names)}}
    if method != "vikor":
        return None
    S, R, Q = _vikor_parts(_normalize(D, "minmax"), w, opts.v)
    S, R = S * (1.0 - constant_share), R * (1.0 - constant_share)  # S equals SyI, constant metrics included
    m = len(names)
    dq = 1.0 / (m - 1)
    by_q = np.argsort(Q, kind="stable")
    first, second = by_q[0], by_q[1]
    tol = _REL_ZERO * 10  # a few units of rounding noise on values of size 1 (Q lies in [0, 1])
    advantage = bool(Q[second] - Q[first] >= dq - tol)
    stable = bool(S[first] <= S.min() + tol * max(1.0, abs(S.min())) or R[first] <= R.min() + tol * max(1.0, abs(R.min())))
    if not advantage:
        members = [i for i in by_q if Q[i] - Q[first] < dq - tol]
    elif not stable:
        members = [first, second]
    else:
        members = [first]
    compromise = tuple(names[i] for i in members)
    text = (f"VIKOR acceptance conditions (Opricovic and Tzeng 2004, p. 448): acceptable advantage "
            f"{'met' if advantage else 'not met'} (Q of the second candidate minus Q of the first is "
            f"{Q[second] - Q[first]:.4g}, the limit is 1/(J-1) = {dq:.4g}); acceptable stability "
            f"{'met' if stable else 'not met'} (the first by Q is "
            f"{'also' if stable else 'not'} first by S or R).")
    if len(compromise) > 1:
        text += f" The compromise set is {', '.join(map(repr, compromise))}. The order is unchanged."
    notes.append(text)
    return {"S": {c: float(S[i]) for i, c in enumerate(names)}, "R": {c: float(R[i]) for i, c in enumerate(names)},
            "Q": {c: float(Q[i]) for i, c in enumerate(names)}, "v": float(opts.v), "dq": float(dq),
            "acceptable_advantage": advantage, "acceptable_stability": stable, "compromise_set": compromise}


def _all_tied_spotis(names, specs, raw, D, w_all, sp_all, sp_bounds, sp_auto, notes):
    """Result of method="spotis" when no metric separates the candidates by more than rounding noise in D.
    Ranks still come from the SPOTIS scores in bins of 1e-12, so a tie depends on a candidate's own score only."""
    scores = sp_all @ w_all
    keys = _spotis_key(scores)
    ranks_arr = _rank_min(keys, False)
    notes = list(notes) + ["No metric separates the candidates by more than rounding noise, so every candidate has "
                           "the same SPOTIS score up to the 1e-12 tie bin. Stability checks were not run."]
    metric_names = [sp_.name for sp_ in specs]
    table = lambda M: {c: {mn: float(M[i, j]) for j, mn in enumerate(metric_names)}  # noqa: E731
                       for i, c in enumerate(names)}
    ranks_ = {c: int(ranks_arr[i]) for i, c in enumerate(names)}
    return RankResult(
        order=tuple(names[i] for i in np.argsort(keys, kind="stable")),
        scores=_freeze({c: float(scores[i]) for i, c in enumerate(names)}),
        ranks=_freeze(ranks_),
        higher_is_better=False, method="spotis", normalization=None,
        weights=_freeze({mn: float(w_all[j]) for j, mn in enumerate(metric_names)}),
        raw=_freeze(table(raw)), distances=_freeze(table(D)),
        dominance=_freeze({"non_dominated": tuple(names), "dominator": None,
                           "dominated_by": {c: () for c in names}}),
        stability=None, notes=tuple(notes), p=None,
        method_ranks=_freeze({meth: (dict(ranks_) if meth == "spotis" else {c: 1 for c in names})
                              for meth in _methods_for("spotis", True)}),
        method_details=_freeze({"bounds": {sp_.name: tuple(sp_bounds[sp_.name]) for sp_ in specs},
                                "bounds_from_registry": tuple(sp_.name for sp_ in specs if sp_.name in sp_auto),
                                "distances": table(sp_all)}),
    )


def rank_table(scores, metrics=None, method="promethee", normalization="vector", weights=None,
               ideals=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None,
               p=2.0, v=0.5, w_plus=0.5, promethee_thresholds=None, spotis_bounds=None) -> RankResult:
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
        method: ``"promethee"`` (default), ``"mean_rank"``, ``"topsis"``, ``"topsis_kuo"``,
            ``"distance_to_perfect"``, ``"syi"``, ``"vikor"`` or ``"spotis"``.
        normalization: ``"vector"`` (default), ``"max"`` or ``"minmax"``, used by
            TOPSIS, the Kuo TOPSIS and distance to perfect. Mean rank, SyI, VIKOR and
            PROMETHEE II do not use it.
        weights: None for equal weights, ``{metric: weight >= 0}`` for every
            metric (scaled to sum to 1), or ``"critic"`` for CRITIC objective weights
            (Diakoulaki et al. 1995) computed from the data. CRITIC gives more weight to metrics
            that vary a lot and are not explained by the others. It needs at least 3 candidates
            after ``nan_policy``, and is recomputed in each leave-out check and resample.
            ``result.weights`` holds the weights used, and ``result.weights_source`` is ``"critic"``.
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
        v: weight of the group-utility term S in ``"vikor"`` (0 to 1, default 0.5, the value
            Opricovic and Tzeng 2004 use). 1 - v weights the individual-regret term R.
        w_plus: weight of the separation from the negative ideal in ``"topsis_kuo"``
            (0 to 1, default 0.5; Kuo 2017 derives the index for 0 < w+ < 1 and evaluates the endpoints 0
            and 1 in Section 5). The separation from the ideal gets 1 - w_plus.
            0.5 is a convention, not a value fitted to data.
        promethee_thresholds: None for the usual criterion on every metric, or
            {metric: (q, p)} with 0 <= q <= p, in the units of that metric's distance from the
            perfect value (|value - ideal|, or |ln value| for ratios). A difference up to q counts as
            no preference, one of p or more as full preference, and in between the preference grows
            linearly (Brans and Vincke 1985, Eq. 3.9 with s = q and s + r = p). Metrics not listed
            keep the usual criterion.
        spotis_bounds: {metric: (min, max)}, the absolute bounds of each metric in its own units:
            every value the metric can take lies inside them (Dezert et al. 2020, Section II). They
            are not acceptability limits. ``"spotis"`` scores a candidate by sum_j w_j |value_j - perfect_j|
            / (max_j - min_j), so a score never depends on the other candidates, and adding or removing
            a candidate cannot change the order of the others (rank reversal free). Metrics with one
            fixed documented range (for example KendallTau and BM in [-1, 1]) take it automatically; a
            listed bound overrides it. The perfect value must lie inside the bounds. A ratio metric is
            taken on the log scale, so its bounds must be above 0. A value outside its bounds raises
            ValueError. With ``method="spotis"`` every metric needs bounds, and a metric without them
            raises ValueError. With another method, SPOTIS joins ``method_ranks`` and the rank grid
            only when every metric has bounds; otherwise a note says so.

    Returns:
        RankResult.

    Raises:
        ValueError: any bad argument, fewer than 2 candidates or no metric left.
    """
    p = _check_options(method, normalization, nan_policy, stability, n_draws, p)
    v = _check_v(v)
    w_plus = _check_w_plus(w_plus)
    if not isinstance(scores, dict) or not all(isinstance(v, dict) for v in scores.values()):
        raise ValueError("scores must be a dict of {candidate: {metric: value}}.")
    if len(scores) < 2:
        raise ValueError("Ranking needs at least 2 candidates.")
    use_critic = _is_critic(weights)
    if use_critic and len(scores) < 3:
        raise ValueError(_CRITIC_TOO_FEW)
    names = list(scores)
    if metrics is None:
        metrics = list(scores[names[0]])
    metrics = _check_metric_list(metrics)
    ideals = _check_ideals(ideals, metrics)
    thresholds = _check_thresholds(promethee_thresholds, metrics)
    user_bounds = _check_spotis_bounds(spotis_bounds, metrics)
    w_full = _check_weights(weights, metrics)
    specs = [_resolve_metric(m, ideals) for m in metrics]

    notes = []
    m, k = len(names), len(metrics)
    raw, D, reason = _distances(scores, names, specs)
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

    # CRITIC weights of the distances that survived the NaN step (before constant metrics are set aside, so
    # a constant metric gets weight 0 here). An all-constant table keeps the equal placeholder, which is what
    # the other all-constant cases use.
    critic_used = False
    if use_critic:
        if m < 3:
            raise ValueError(_CRITIC_TOO_FEW)
        w_critic, critic_status = _critic_weights(D)
        if critic_status == "all_constant":
            notes.append("CRITIC weights are undefined because every metric gives all candidates the same distance "
                         "from perfect, so equal weights are used.")
        else:
            critic_used = True
            w_full = w_critic
            if critic_status == "fallback":
                notes.append("CRITIC weights are undefined because the metrics that vary are perfectly correlated "
                             "with each other (or there is only one), so the metrics that vary have equal weights.")

    # SPOTIS scores every criterion that survived the NaN step, including constant ones (Eq. 4 sums over
    # all criteria with their weights), and checks the bounds of every criterion. Its bounds and scores
    # are therefore computed before constant metrics are set aside for the other methods.
    w_all = w_full / w_full.sum()
    sp_bounds, sp_missing, sp_auto = _spotis_bounds_for(specs, user_bounds)
    if method == "spotis" and sp_missing:
        raise ValueError(f"method='spotis' needs absolute bounds for every metric. Pass "
                         f"spotis_bounds={{...: (min, max)}} for {_list(sp_missing)}.")
    have = [j for j, sp_ in enumerate(specs) if sp_.name in sp_bounds]
    sp_part = _spotis_distances(raw[:, have], [specs[j] for j in have], sp_bounds, names) if have else None
    sp_all = sp_part if not sp_missing else None
    if sp_missing and user_bounds and method != "spotis":
        notes_spotis = (f"SPOTIS is not in method_ranks or the rank grid because {_list(sp_missing)} "
                        f"{'has' if len(sp_missing) == 1 else 'have'} no bounds. Pass spotis_bounds="
                        f"{{metric: (min, max)}} for them to include it.")
    else:
        notes_spotis = None

    specs_all = list(specs)  # every criterion, for the SPOTIS details

    # Constant columns carry no information
    const = _constant_columns(D)
    for j in np.where(const)[0]:
        notes.append(f"Metric {specs[j].name!r} was dropped: every candidate has the same distance from perfect.")
    cols = np.where(~const)[0]
    # SyI and PROMETHEE II give a metric with equal distances for all candidates a contribution of 0
    # for every candidate, so it keeps its weight in the absolute scores.
    constant_share = float(w_full[const].sum() / w_full.sum()) if w_full.sum() > 0 else 0.0
    if len(cols) == 0:
        if method != "spotis":
            raise ValueError("No metric is left: every metric gives all candidates the same distance from perfect.")
        return _all_tied_spotis(names, specs, raw, D, w_all, sp_all, sp_bounds, sp_auto, notes)
    specs = [specs[j] for j in cols]
    w_full = w_full[cols]
    raw, D = raw[:, cols], D[:, cols]
    if w_full.sum() <= 0:
        raise ValueError("The weights of the metrics that remain are all zero.")
    w = w_full / w_full.sum()
    metric_names = [s.name for s in specs]

    sp = None if sp_all is None else sp_all[:, cols]
    opts = _Opts.build(metric_names, v, w_plus, thresholds, sp)
    if method == "spotis":
        scores_arr, higher = sp_all @ w_all, False
    else:
        scores_arr, higher = _evaluate(D, w, method, normalization, p, opts)
    if method in ("syi", "promethee"):
        scores_arr = scores_arr * (1.0 - constant_share)
    basis = _spotis_key(scores_arr) if method == "spotis" else scores_arr
    ranks = _rank_min(basis, higher)
    good = basis if higher else -basis
    order = tuple(names[i] for i in np.argsort(-good, kind="stable"))

    positive = w > 0
    dom = _dominance(D[:, positive], names)
    if dom["dominator"] is not None and positive.sum() >= 2:
        notes.append(f"{dom['dominator']!r} is at least as good as every other candidate on every metric with "
                     f"positive weight and better on one. With positive weights it is first by mean rank, "
                     f"TOPSIS and distance to perfect with finite p; with p=inf it is never below the candidates it "
                     f"dominates but can tie with them. The same holds for SyI, SPOTIS, for VIKOR with v above 0, and "
                     f"for PROMETHEE II without thresholds. With PROMETHEE II thresholds it is never below the "
                     f"candidates it dominates but can tie with them.")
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
    elif method in ("topsis", "topsis_kuo", "distance_to_perfect"):
        notes.append("TOPSIS, the Kuo TOPSIS and distance to perfect scale each metric by the candidate pool, so "
                     "adding or removing a candidate (especially a very bad one) can change the order of the others.")
    elif method == "spotis":
        notes.append("SPOTIS scores each candidate by its distance from the perfect value, scaled by the bounds of "
                     "each metric, so a score does not depend on the other candidates and adding or removing a "
                     "candidate cannot change the order of the others. The order does depend on the bounds. "
                     "Normalization is not used.")
    elif method == "vikor":
        notes.append("VIKOR scales each metric between the best and the worst candidate, so adding or removing a "
                     "candidate (especially a very bad one) can change the order of the others. Normalization is "
                     "not used. A metric with the same distance for every candidate is left out.")
    elif method == "promethee":
        if thresholds:
            notes.append("PROMETHEE II compares candidates in pairs on the distance from perfect, so the thresholds "
                         "are in the units of each metric's distance. Normalization is not used.")

    method_ranks = {}
    if notes_spotis:
        notes.append(notes_spotis)
    for meth in _methods_for(method, sp is not None):
        if meth == method:
            method_ranks[meth] = {c: int(ranks[i]) for i, c in enumerate(names)}
        elif meth == "spotis":
            method_ranks[meth] = {c: int(r) for c, r in zip(names, _rank_min(_spotis_key(sp_all @ w_all), False))}
        else:
            s_m, h_m = _evaluate(D, w, meth, normalization, p, opts)
            method_ranks[meth] = {c: int(r) for c, r in zip(names, _rank_min(s_m, h_m))}

    stab = None
    if stability:
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        stab = _stability(D, w, names, metric_names, method, normalization, p, n_draws, rng,
                          scores_arr, higher, opts, critic=critic_used)
        if critic_used and m == 3:
            notes.append("Dropping any one candidate is not checked with weights='critic': each case would leave 2 "
                         "candidates, too few for CRITIC weights.")
    details = _method_details(method, D, w, names, metric_names, opts, thresholds, constant_share, notes,
                              sp_bounds, sp_auto, specs_all, sp_all)

    table = lambda M: {c: {mn: float(M[i, j]) for j, mn in enumerate(metric_names)}  # noqa: E731
                       for i, c in enumerate(names)}
    return RankResult(
        order=order,
        scores=_freeze({c: float(scores_arr[i]) for i, c in enumerate(names)}),
        ranks=_freeze({c: int(ranks[i]) for i, c in enumerate(names)}),
        higher_is_better=bool(higher),
        method=method,
        normalization=None if method in ("mean_rank", "syi", "vikor", "promethee", "spotis") else normalization,
        weights=_freeze({mn: float(w[j]) for j, mn in enumerate(metric_names)}),
        raw=_freeze(table(raw)),
        distances=_freeze(table(D)),
        dominance=_freeze(dom),
        stability=None if stab is None else _freeze(stab),
        notes=tuple(notes),
        p=float(p) if method == "distance_to_perfect" else None,
        method_ranks=_freeze(method_ranks),
        method_details=None if details is None else _freeze(details),
        weights_source=_CRITIC if critic_used else None,
    )


def rank(candidates, observations, metrics, method="promethee", normalization="vector", weights=None,
         params=None, nan_policy="drop_candidate", stability=False, n_draws=1000, seed=None,
         p=2.0, ideals=None, n_resamples=None, blocks=None, v=0.5, w_plus=0.5,
         promethee_thresholds=None, spotis_bounds=None, point_weights=None, groups=None,
         summary=_UNSET) -> RankResult:
    """Score every candidate with library metrics and rank them.

    Args:
        candidates: {name: predictions}, each with the same shape as the observations (a shape of
            ``(n,)`` against ``(n, 1)`` raises, as in ``ErrorMetrics``). If the observations and a
            candidate are both pandas objects, their indexes must be equal, and two xarray
            DataArrays need equal dims and coordinates; otherwise ``ValueError`` asks you to align
            them first, and nothing is aligned silently. If only one of the two has an index, the
            values pair by position.
        observations: array-like of observed values.
        metrics: required list of metric names, for example ``["MAE", "KendallTau"]``
            (``list(CORE_SET)`` is a reasonable start). Tuple metrics take a component such
            as ``"KGE[2]"``; a bare ``"KGEdp"`` ranks by its first component, the
            overall score. See ``rank_table``.
        method, normalization, weights, nan_policy, stability, n_draws, seed, p, v, w_plus,
        promethee_thresholds, spotis_bounds:
            as in ``rank_table``.
        ideals: {metric: perfect value} as in ``rank_table``, to rank metrics
            without a perfect value or to override one. ``MEAN`` and ``MEDIAN``
            return tuples, so name them with an index (``"MEAN[0]"``) and key
            ``ideals`` the same way.
        params: {abbreviation: {keyword: value}} passed to ``get_metrics``,
            for example ``{"QuantileDecomposition": {"n_bins": 6}}``.
        n_resamples: number of resamples for the data-resampling (bootstrap) check, which asks
            whether the winner would change with slightly different data. None (default) means
            1000 with ``stability=True`` and 0 (off) without. 0 switches it off. An integer of
            1 or more runs it with or without ``stability``, and needs at least 10 finite pairs.
            Each resample recomputes every metric on the resampled pairs, the same pairs for
            the observations and every candidate, and ranks again with the chosen method.
            The result is ``RankResult.resampling``. Efron (1979).
        blocks: how to resample the pairs. None resamples single pairs with replacement, for
            independent samples. An integer L resamples contiguous blocks of L pairs (moving-block
            bootstrap, Kunsch 1989), for ordered data such as a time series or a profile, where
            neighbouring points are correlated; it needs at least 2 blocks (L < number of pairs).
            An array of one label per observation (the shape of the observations, or 1-D) resamples whole labelled groups (a profile,
            a station, a map tile) with replacement, and keeps each group's order. The
            blocks are taken over the pairs that remain after non-finite pairs are removed.
            A pandas Series of labels must have the index of the observations, as ``point_weights`` must;
            otherwise ValueError.
        point_weights: None (default) or one non-negative weight per pair, for example the area of a
            grid cell. The candidates share them, so every candidate is scored with the same weights,
            and a resample keeps the weight of each pair it draws. The shape, the label check and the
            rules are those of ``ErrorMetrics(..., point_weights=...)``, with the label check against
            the observations as for a candidate. A pair with weight 0 is removed for every candidate,
            like a pair with a NaN. At a pair where the observation or a candidate is not finite, the
            weight is ignored, whatever its value. A metric without a weighted form raises ``ValueError`` when weights
            are set (weights that are all equal count as no weights). Do not confuse it with ``weights``,
            which weights the metrics.
        groups: None (default) scores every metric once on all pairs. ``"rows"`` (2-D input: every row is one group) or
            one label per observation (the shape of the observations, or 1-D) scores every metric
            separately in each group, summarises the scores across the groups with ``summary``, and ranks the
            candidates on the summarised scores. The labels follow the rules of ``blocks`` labels (no NaN, NaT
            or None, one comparable type), as in ``grouped_metrics``. A pandas Series of labels
            must have the index of the observations, as ``point_weights`` must. With groups, ``blocks`` can only be None
            or labels that keep every group inside one block (an integer raises ValueError, and so do labels that
            put one group into two blocks, before any scoring and also when no resampling runs), and a resample draws
            whole groups (or whole blocks of groups): the scores of the groups are computed once for each candidate
            and only the summary is computed again in each resample, with the same draws for every candidate.
            Pairs are removed first as without groups (a pair that is not finite for the observation or any
            candidate, or has weight 0, goes for every candidate); a group left with no pair is dropped, with one
            MetricWarning. With ``point_weights`` the weight of a group is the mean point weight of its pairs, and
            within a group the metrics use the point weights as usual. Per-point arguments in ``params`` (the
            climatology of INE) are cut into the groups with the data. A group score that is NaN is left out of the
            summary of that metric, with a MetricWarning that counts them.
        summary: only with ``groups`` (default ``"mean"``; giving it without ``groups`` raises ValueError). How the scores of
            the groups are combined: ``"mean"`` (weighted), ``"median"`` (the lower middle score), ``("quantile", q)``,
            ``"worst"`` and ``"best"`` (the score of the group farthest from, or nearest to, the perfect value),
            ``("trimmed_mean", share)``, ``("share_within", tol)`` (the weighted share of groups whose score is
            within ``tol`` of the perfect value, for a ratio metric within a factor ``tol``), ``"rms"`` (root mean
            square of the scores) or a function ``f(values, weights)`` that returns one number (the weights sum to 1).
            The details are those of ``grouped_metrics``. ``"min"``, ``"max"``, ``"std"`` and ``"iqr"`` (the quantile
            ranges) raise ValueError: min and max do not pick the worst group for a signed metric or a ratio, and a
            candidate that is equally bad in every group has a spread of 0 and would rank as perfect.
            The perfect value of the summarised score is the metric's own for ``"mean"``, ``"median"``,
            ``"quantile"``, ``"worst"``, ``"best"`` and ``"trimmed_mean"``; 1 for ``"share_within"`` (larger is
            better, not a ratio; ``ideals`` is then not allowed); the metric's own for ``"rms"`` only when it is 0,
            otherwise ValueError asks for ``ideals`` for that metric; and a function always needs ``ideals`` for
            every metric. A perfect value that you give in ``ideals`` is the perfect value of the summarised score
            and switches the ratio handling of that metric off (the score is then ranked by |value - ideal|, and its mean
            across groups is the arithmetic mean). For a ratio metric (GMB, MBF) the ``"mean"`` and the
            ``"trimmed_mean"`` are taken on the log scale, as the geometric mean (the mean of ln of the group
            scores, with the group weights, brought back by exp), and a note says so. A group with a score of 0 or
            below is left out of that mean, with a MetricWarning that counts them. ``grouped_metrics`` takes the
            arithmetic mean of the same scores, so for a ratio metric with ``"mean"`` or ``"trimmed_mean"`` the
            value that ``rank`` ranks differs from the ``grouped_metrics`` summary; the other summaries agree.
            With ``stability=True`` the checks of metrics and candidates work on the summarised scores.
            SPOTIS: with ``"share_within"`` every metric gets the bounds (0, 1) of a share unless ``spotis_bounds``
            gives others. With a function as summary the registry range of a metric (R, KendallTau, ...) is still
            used, so give ``spotis_bounds`` for such a metric if the function can return a value outside it.

    Pairs where the observation or any candidate is not finite are removed for
    every candidate, so all candidates are scored on the same pairs.

    Returns:
        RankResult.
    """
    p = _check_options(method, normalization, nan_policy, stability, n_draws, p)
    if groups is None and summary is not _UNSET:
        raise ValueError("summary needs groups, for example groups='rows'. Without groups every metric is scored "
                         "once on all pairs, and there is nothing to summarise.")
    plan = None if groups is None else _check_group_summary("mean" if summary is _UNSET else summary)
    n_res, n_res_explicit = _check_n_resamples(n_resamples, stability)
    v = _check_v(v)
    w_plus = _check_w_plus(w_plus)
    if not isinstance(candidates, dict):
        raise ValueError("candidates must be a dict of {name: predictions}, as in rank(candidates, observations, metrics).")
    if len(candidates) < 2:
        raise ValueError("Ranking needs at least 2 candidates.")
    metrics = _check_metric_list(metrics)
    if params is not None and not isinstance(params, dict):
        raise ValueError("params must be None or a dict of {abbreviation: dict}.")
    _check_weights(weights, metrics)
    ideals = _check_ideals(ideals, metrics)
    thresholds = _check_thresholds(promethee_thresholds, metrics)
    user_bounds = _check_spotis_bounds(spotis_bounds, metrics)
    if groups is None:
        specs, table_ideals = [_resolve_metric(m, ideals, params or {}) for m in metrics], ideals
    else:
        specs, table_ideals = _group_specs(plan, metrics, ideals, params or {})
    bases = list(dict.fromkeys(s.base for s in specs))

    obs_full = as_float(observations)
    obs = obs_full.ravel()
    preds = {}
    for name, series in candidates.items():
        arr = as_float(series)
        who = f"candidate {name!r}"
        check_same_shape(obs_full.shape, arr.shape, who)
        check_labels_aligned(observations, series, who)
        preds[name] = arr.ravel()
    check_labels_aligned(observations, blocks, "blocks", name="blocks", labels=True)
    kind, spec = _check_blocks_type(blocks, obs.size, obs_full.shape)
    layout = None
    if groups is not None:
        if kind == "blocks":
            raise ValueError(f"blocks={spec} is a block length for single pairs. With groups, leave blocks out to draw "
                             f"whole groups, or pass one block label per observation with every group inside one "
                             f"block (for example the day that holds several profiles).")
        layout = _group_layout(groups, obs.size, obs_full.shape, observations)
    finite = finite_mask(obs, *preds.values())
    mask = finite
    pair_weights = None  # the normalised weights of the kept pairs, or None (no weights, or all equal)
    n_zero_weight = 0
    if point_weights is not None:
        pair_values = as_point_weights(point_weights, observations, obs_full.shape)
        mask = weight_keep_mask(pair_values, finite)
        n_zero_weight = int(finite.sum() - mask.sum())
        pair_weights = normalised_weights(pair_values[mask])
    if not finite.any():
        raise ValueError("No pair is finite for the observations and every candidate.")
    if layout is not None and kind == "groups":  # refuse block labels that split a group before any scoring, whether or not resampling runs
        uniq_, order_, starts_, _ = layout
        kept_ = mask if order_ is None else mask[order_]
        present_ = np.flatnonzero(np.add.reduceat(kept_.astype(np.int64), starts_) > 0)
        _block_of_group(spec, uniq_, starts_, order_, mask, present_)
    extra = []
    if not finite.all():
        extra.append(f"{int((~finite).sum())} of {obs.size} pairs were removed because the observation or a "
                     f"candidate was not finite, so every candidate is scored on the same pairs.")
    if n_zero_weight:
        extra.append(f"{n_zero_weight} of {obs.size} pairs had zero weight and "
                     f"{'was' if n_zero_weight == 1 else 'were'} removed for every candidate.")
    run = None
    group_notes = []
    if groups is None:
        params = _align_per_point(params, mask, bases, obs_full.shape)
        with _requested_components(_component_requests((s.base, s.index) for s in specs)):
            table = {name: ErrorMetrics(arr[mask], obs[mask], point_weights=pair_weights).get_metrics(bases, params=params)
                     for name, arr in preds.items()}
    else:
        run = _score_by_group(plan, specs, params, preds, obs, obs_full.shape, mask,
                              None if point_weights is None else pair_values, pair_weights is not None, layout, 3)
        table = run.table
        group_notes = _group_notes(plan, run, pair_weights is not None)
        if plan.kind == "share_within":  # the ranked value is a share, so the registry range of the metric does not apply
            user_bounds = {**{s.name: (0.0, 1.0) for s in specs}, **user_bounds}
    result = rank_table(table, metrics=metrics, method=method, normalization=normalization,
                        weights=weights, ideals=table_ideals, nan_policy=nan_policy,
                        stability=stability, n_draws=n_draws, seed=seed, p=p, v=v, w_plus=w_plus,
                        promethee_thresholds=thresholds, spotis_bounds=user_bounds)
    notes = list(extra)
    notes.extend(group_notes)
    notes.extend(result.notes)
    resampling = None
    if n_res > 0:
        n_kept = int(mask.sum())
        if run is None:
            text = (f"Resampling needs at least {_MIN_RESAMPLE_N} finite pairs and there are {n_kept}.")
        else:
            text = (f"Resampling needs at least {_MIN_RESAMPLE_N} groups and there are {run.k}.")
        if (n_kept if run is None else run.k) < _MIN_RESAMPLE_N:
            if n_res_explicit:
                raise ValueError(text)
            notes.append(text + " The data-resampling check was skipped.")
        else:
            names = list(result.raw)
            cands = kept_obs = group_table = None
            if run is None:
                cands = {c: preds[c][mask] for c in names}
                kept_obs = obs[mask]
            labels = None
            n_groups = None
            n_blocks_drawn = None
            if run is not None:
                uniq, order, starts, present = run.layout
                draws = {"block_labels": spec if kind == "groups" else None, "notes": [], "resampling": "",
                         "kind": "points", "block_codes": None}
                _set_up_draws(draws, uniq, starts, order, mask, present, 0, False)
                if draws["block_codes"] is not None:
                    n_blocks_drawn = int(np.unique(draws["block_codes"]).size)
                    if n_blocks_drawn < _FEW_BLOCKS:
                        notes.append(f"Only {n_blocks_drawn} blocks of groups: each resample is close to the original "
                                     f"data, so the shares are optimistic.")
                sampler = _make_sampler(draws["kind"], run.k, draws["block_codes"])
            elif kind == "blocks":
                n_blocks = -(-n_kept // spec)
                if n_blocks < 2:
                    raise ValueError(f"blocks={spec} leaves {n_blocks} block for {n_kept} pairs. Use a block "
                                     f"length below {n_kept} so that there are at least 2 blocks.")
                if n_blocks < _FEW_BLOCKS:
                    notes.append(f"Only {n_blocks} blocks of {spec} points: each resample is close to the "
                                 f"original series, so the shares are optimistic.")
                if not mask.all():
                    what = ("non-finite pairs" if not n_zero_weight else "zero-weight pairs" if finite.all()
                            else "non-finite and zero-weight pairs")
                    notes.append(f"Blocks are contiguous in the pairs that remain after removing {what}, "
                                 f"so a block can span a removed gap.")
            elif kind == "groups":
                labels = cut_by_mask(spec, mask)
                n_groups = _group_codes(labels)[1]
                if n_groups < 2:
                    raise ValueError("blocks has fewer than 2 distinct labels among the finite pairs, so "
                                     "there is nothing to resample.")
                if n_groups < _FEW_BLOCKS:
                    notes.append(f"Only {n_groups} blocks, one for each label: each resample is close to the original "
                                 f"data, so the shares are optimistic.")
            if run is None:
                sampler = _make_sampler(kind, n_kept, spec if kind != "groups" else labels)
            res_specs = [_resolve_metric(mn, table_ideals, params or {}) for mn in result.weights]
            if run is not None:
                group_table = lambda idx: run.draw(idx, names, res_specs)  # noqa: E731
            ordered = []
            for sp in (res_specs if run is None else ()):  # the scores of a group use its own order of pairs
                try:
                    if MetricRegistry.taxonomy(sp.base)["properties"]["requires_time_order"]:
                        ordered.append(sp.name)
                except (KeyError, ValueError):
                    continue
            if ordered:
                if kind == "points":
                    text = (f"Resampling single pairs breaks the time order that {_list(ordered)} use, so "
                            f"their values in the resamples are not comparable with the original. Pass "
                            f"blocks=<length> or group labels to keep neighbouring points together.")
                    warnings.warn(text, MetricWarning, stacklevel=2)
                else:
                    text = (f"{_list(ordered)} use the time order. Each resample keeps the order inside a "
                            f"block or group, but the joins between blocks are not real neighbours.")
                notes.append(text)
            w_final = np.array(list(result.weights.values()))
            # The main path decides: CRITIC is recomputed in the resamples only when it gave the weights.
            critic_used = result.weights_source == _CRITIC
            ranks, dropped, n_nan, n_unusable, n_no_metric = _resample_check(
                kept_obs, cands, names, res_specs, params, method, normalization, p, w_final,
                nan_policy, n_res, sampler, _resampling_rng(seed),
                _Opts.build(list(result.weights), v, w_plus, thresholds),
                result.method_details["bounds"] if method == "spotis" else None,
                critic=critic_used, point_weights=pair_weights, group_table=group_table)
            if run is None:
                rs_summary = _resampling_summary(
                    ranks, names, dropped, n_nan, n_unusable, n_no_metric, kind, n_kept,
                    spec if kind == "blocks" else None, n_groups, critic=critic_used)
            else:
                rs_summary = _resampling_summary(
                    ranks, names, dropped, n_nan, n_unusable, n_no_metric, "groups", n_kept, None, run.k,
                    critic=critic_used)
                rs_summary["summary"] = _summary_spec(plan)
                rs_summary["n_blocks"] = n_blocks_drawn
                rs_summary["note"] += (" With groups, the scores of the groups are computed once for each candidate. A resample "
                                       "draws whole groups (or whole blocks of groups) with replacement, the same draws for "
                                       "every candidate, and computes only the summary across the drawn groups again.")
            if n_nan:
                notes.append(f"In {n_nan} of {n_res} resamples a metric was undefined for some candidate "
                             f"(nan_policy={nan_policy!r} was applied in those resamples).")
            if n_unusable:
                why = ("fewer than 3 candidates were left, which CRITIC weights need, or every metric was undefined"
                       if critic_used else "fewer than 2 candidates were left, or every metric was undefined")
                notes.append(f"{n_unusable} of {n_res} resamples could not be ranked and are left out of the "
                             f"shares ({why}).")
            resampling = _freeze(rs_summary)
    return replace(result, notes=tuple(notes), resampling=resampling)

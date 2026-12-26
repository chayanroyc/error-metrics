"""The result of ``ErrorMetrics.get_metrics``: a dict that prints as a table."""

import re
from types import MappingProxyType
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from ._helpers import split_component
from ._registry import MetricRegistry, _component_label, _ideal_at, _perfect_cell, _spec
from ._text import _NUMBER_CELL, _TEXT_CELL, _number

_WIDTH = 100  # target width of the printout, in characters
_MIN_MEANING = 12
_MAX_DECIMALS = 15  # more decimals than a float holds would only widen the value column
_NAN_NOTE = "nan means the metric is undefined for this data. A MetricWarning gives the reason."

_Row = Tuple[str, bool, Optional[str], str, str, str]  # (name, indented, value text, interval text, perfect text, meaning)


def _shorten(text: str, width: int) -> str:
    """The text cut to ``width`` characters. A trailing "(...)" goes first, then whole words, then an ellipsis."""
    if len(text) <= width:
        return text
    text = re.sub(r"\s*\([^()]*\)\s*$", "", text) or text
    if len(text) <= width:
        return text
    cut = text[:width - 1].rstrip()
    space = cut.rfind(" ")
    if space >= width // 2:
        cut = cut[:space].rstrip(" ,;:")
    return cut + "…"


def _interval_cell(result, key: str, decimals: int) -> str:
    """``[low, high]`` for a key that has an interval, else an empty text."""
    interval = result.intervals.get(key) if result.intervals else None
    if interval is None:
        return ""
    return f"[{_number(interval.low, decimals)}, {_number(interval.high, decimals)}]"


def _settings_text(result) -> str:
    """One line that says how the intervals were made."""
    s = result.interval_settings
    if s["resampling"] == "none":
        return f"Intervals: none. {s['reason']}"
    return (f"Intervals: {s['level'] * 100:g}% {s['method']}, {s['n_boot']} resamples of {s['resampling']}. "
            f"Bootstrap intervals show sampling spread only, not model or data error.")


def _rows(result) -> List[_Row]:
    """One row per metric, plus one indented row per component of a tuple metric."""
    registry = MetricRegistry._metrics
    decimals = 2 if result._round_factor is None else min(int(result._round_factor), _MAX_DECIMALS)
    rows: List[_Row] = []
    for key, value in result.items():
        text = str(key)
        base, index = (text, None) if text in registry else split_component(text)
        info = registry.get(base)
        meaning = " ".join(((info.description or info.name) if info is not None else "").split())
        if isinstance(value, (tuple, list)) and index is None:
            facts = _spec(base)
            first = info is not None and facts.overall_first is True and len(value) > 0
            if first:
                rows.append((text, False, _number(value[0], decimals), _interval_cell(result, f"{text}[0]", decimals),
                             result._perfect_cell_at(base, 0), meaning))
            else:
                rows.append((text, False, None, "", "", meaning))
            for i, item in enumerate(value):
                if first and i == 0:
                    continue
                name, what = _component_label(base, i)
                rows.append((name, True, _number(item, decimals), _interval_cell(result, f"{text}[{i}]", decimals),
                             result._perfect_cell_at(base, i), " ".join(what.split())))
        elif info is not None and index is not None:
            name, what = _component_label(base, index)
            rows.append((text, False, _number(value, decimals), _interval_cell(result, text, decimals),
                         result._perfect_cell_at(base, index), what))
        else:
            rows.append((text, False, _number(value, decimals), _interval_cell(result, text, decimals),
                         result._perfect_cell_at(base, None) if info is not None else "none", meaning))
    return rows


def _plain(value):
    """A number as a Python int or float, so that a CSV writer prints every digit. Other values pass unchanged."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _flat_items(result):
    """(name, base, index, in_tuple, value) for every number in the result. A tuple metric gives one item per
    component, named like its interval key ("KGE[1]"), with in_tuple True. A requested component ("KGE[1]")
    gives one item with in_tuple False."""
    registry = MetricRegistry._metrics
    for key, value in result.items():
        text = str(key)
        if isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                yield f"{text}[{i}]", text, i, True, item
        else:
            base, index = (text, None) if text in registry else split_component(text)
            yield text, base, index, False, value


def _meaning_of(base: str, index: Optional[int], in_tuple: bool) -> str:
    """The meaning text of a metric, or of one of its components, as the printout (``_rows``) gives it.

    Inside a whole tuple, the first component of a metric whose first component is an overall score shows the
    metric's own text; a requested component ("KGE[0]") shows the text of the component.
    """
    info = MetricRegistry._metrics.get(base)
    if info is None:
        return ""
    whole = " ".join((info.description or info.name).split())
    if index is None or (in_tuple and index == 0 and _spec(base).overall_first is True):
        return whole
    return " ".join(_component_label(base, index)[1].split())


def _write_csv(path, rows) -> None:
    """Write rows to a UTF-8 CSV file with Python's csv module."""
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def _has_nan(result) -> bool:
    def undefined(v):
        if isinstance(v, (tuple, list)):
            return any(undefined(x) for x in v)
        return isinstance(v, (float, np.floating)) and bool(np.isnan(v))
    return any(undefined(v) for v in result.values())


def _rebuild_result(cls, items, state):
    """A copied or unpickled result. The items go in first, before the intervals that would refuse them."""
    result = cls.__new__(cls)
    dict.update(result, items)
    result.__dict__.update(state)
    return result


class MetricResult(dict):
    """The dict that ``get_metrics`` and ``all_metrics`` return, with a table for ``repr``.

    It is a ``dict``: ``result["MAE"]``, iteration, ``len``, ``==``, ``json.dumps(dict(result))``,
    ``copy`` and ``pickle`` work as for a plain dict, and the values are the floats and tuples that
    ``get_metrics`` computed, rounded as ``round_factor`` asked. Only ``repr``, ``str`` (so
    ``print``) and the Jupyter display change.

    The printout has one row per key with the columns ``metric``, ``value``, ``perfect`` (the best
    value, ``none`` when the metric has no fixed ideal) and ``meaning``. A tuple metric shows its
    score on its own row when the first component is an overall score, then one indented row per
    component. The rows show floats with ``round_factor`` decimals, or 2 decimals when it was None.
    A very large or very small value uses 4 significant digits. The dict holds the full values.

    When ``get_metrics`` was called with ``ci``, the attributes ``intervals``, ``interval_settings``
    and ``interval_notes`` are set. ``intervals`` maps each key (``"RMSE"``, or ``"KGE[2]"`` for a
    component of a tuple metric) to an ``Interval`` with ``low``, ``high`` and ``n_undefined``, the
    number of resamples in which the value was undefined. The printout then has an ``interval``
    column and a footer. The dict values do not change. Setting a value that has an interval raises ``TypeError``,
    because the interval would no longer belong to it. Work on ``dict(result)`` instead.

    ``as_rows()`` gives the table as a list of lists, and ``to_csv(path)`` writes it to a CSV file.
    """

    _round_factor: Optional[int] = None
    intervals: Mapping = MappingProxyType({})
    interval_settings: Mapping = MappingProxyType({})
    interval_notes: Tuple[str, ...] = ()

    def __init__(self, data=(), round_factor: Optional[int] = None, **items):
        super().__init__(data, **items)
        self._round_factor = round_factor

    def _check_change(self, key) -> None:
        if any(name == key or name.startswith(f"{key}[") for name in self.intervals):
            raise TypeError(f"{key!r} has an interval, which would no longer belong to a new value. To change units, convert "
                            f"the data and compute the metrics again, or change a plain copy: dict(result).")

    def __setitem__(self, key, value) -> None:
        self._check_change(key)
        super().__setitem__(key, value)

    def update(self, *args, **kwargs) -> None:
        items = dict(*args, **kwargs)
        for key in items:
            self._check_change(key)
        super().update(items)

    def __ior__(self, other):
        self.update(other)
        return self

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __reduce_ex__(self, protocol):
        return _rebuild_result, (type(self), dict(self), dict(self.__dict__))

    def _perfect_cell_at(self, base: str, index: Optional[int]) -> str:
        """The text of the ``perfect`` column for a metric (``index`` None) or one component of it."""
        return _perfect_cell(_ideal_at(base, index))

    def _footer_lines(self) -> List[str]:
        """Lines printed under the table, before the note on NaN. None for a plain result."""
        return []

    def _table(self):
        rows = _rows(self)
        show = bool(self.interval_settings)
        name_w = max(len("metric"), *(len(r[0]) + (2 if r[1] else 0) for r in rows))
        value_w = max(len("value"), *(len(r[2] or "") for r in rows))
        interval_w = max(len("interval"), *(len(r[3]) for r in rows)) if show else 0
        perfect_w = max(len("perfect"), *(len(r[4]) for r in rows))
        meaning_w = max(_MIN_MEANING, _WIDTH - (name_w + value_w + perfect_w + 6 + (interval_w + 2 if show else 0)))
        return rows, name_w, value_w, interval_w, perfect_w, meaning_w

    def __repr__(self) -> str:
        if not self:
            return "{}"
        rows, name_w, value_w, interval_w, perfect_w, meaning_w = self._table()
        show = bool(self.interval_settings)
        head = f"{'metric':<{name_w}}  {'value':>{value_w}}  "
        if show:
            head += f"{'interval':<{interval_w}}  "
        lines = [head + f"{'perfect':<{perfect_w}}  meaning"]
        for name, indented, value, interval, perfect, meaning in rows:
            label = ("  " + name) if indented else name
            text = _shorten(meaning, meaning_w - (2 if indented else 0))
            line = f"{label:<{name_w}}  {value or '':>{value_w}}  "
            if show:
                line += f"{interval:<{interval_w}}  "
            lines.append((line + f"{perfect:<{perfect_w}}  {'  ' if indented else ''}{text}").rstrip())
        footer = self._footer_lines()
        if footer:
            lines += [""] + footer
        if _has_nan(self):
            lines += ["", _NAN_NOTE]
        if show:
            lines += ["", _settings_text(self)] + list(self.interval_notes)
        return "\n".join(lines)

    def as_rows(self) -> List[list]:
        """The table as a header row, then one row per value.

        The columns are ``metric``, ``value``, ``perfect`` and ``meaning``. With ``ci`` the columns ``low``,
        ``high`` and ``n_undefined`` of the interval follow ``value``; a key without an interval leaves them
        empty. A tuple metric gives one row per component, named like its interval key, for example
        ``KGE[1]``. The values are the numbers of the dict, as Python floats and ints, so a CSV file keeps
        every digit and NaN is written as ``nan``.
        """
        show = bool(self.interval_settings)
        registry = MetricRegistry._metrics
        rows = [["metric", "value"] + (["low", "high", "n_undefined"] if show else []) + ["perfect", "meaning"]]
        for name, base, index, in_tuple, value in _flat_items(self):
            row = [name, _plain(value)]
            if show:
                interval = self.intervals.get(name)
                row += (["", "", ""] if interval is None
                        else [float(interval.low), float(interval.high), int(interval.n_undefined)])
            perfect = self._perfect_cell_at(base, index) if base in registry else "none"
            rows.append(row + [perfect, _meaning_of(base, index, in_tuple)])
        return rows

    def to_csv(self, path) -> None:
        """Write ``as_rows()`` to a CSV file (UTF-8) at ``path``, a string or a ``pathlib.Path``."""
        _write_csv(path, self.as_rows())

    def _repr_html_(self) -> str:
        """The same content as ``repr``, as an HTML table for Jupyter."""
        from html import escape as e
        if not self:
            return "<pre>{}</pre>"
        show = bool(self.interval_settings)
        interval_head = ("<th style='text-align:right'>interval</th>" if show else "")
        out = ["<div class='metric-result'><table><thead><tr><th style='text-align:left'>metric</th>"
               "<th style='text-align:right'>value</th>" + interval_head + "<th style='text-align:left'>perfect</th>"
               "<th style='text-align:left'>meaning</th></tr></thead><tbody>"]
        for name, indented, value, interval, perfect, meaning in _rows(self):
            text = _TEXT_CELL + (";padding-left:1.5em;opacity:0.75" if indented else "")
            interval_cell = f"<td style='{_NUMBER_CELL}'>{e(interval)}</td>" if show else ""
            out.append(f"<tr><td style='{text}'>{e(name)}</td><td style='{_NUMBER_CELL}'>{e(value or '')}</td>"
                       f"{interval_cell}<td style='{_TEXT_CELL}'>{e(perfect)}</td><td style='{text}'>{e(meaning)}</td></tr>")
        out.append("</tbody></table>")
        out.extend(f"<p>{e(line)}</p>" for line in self._footer_lines())
        if _has_nan(self):
            out.append(f"<p>{e(_NAN_NOTE)}</p>")
        if show:
            out.append(f"<p>{e(_settings_text(self))}</p>")
            out.extend(f"<p>{e(note)}</p>" for note in self.interval_notes)
        out.append("</div>")
        return "".join(out)


# Report the public class under its historical module path, as the other public classes do.
MetricResult.__module__ = "error_metrics.core"

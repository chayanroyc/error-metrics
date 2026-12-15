"""Is the leftover error of ``error_sources`` correlated between points that are close in some metadata item?

Every item of ``near`` (a time, a place, a temperature, an instrument) only supplies a distance between two
points: the absolute difference, the Euclidean or great-circle distance, or 0 and 1 for labels. For one item A,
the correlation r(A) is 1 minus half the mean squared difference between the leftover error ``e`` of a point and
the points nearest to it in A (tied points are averaged), divided by the mean of ``e ** 2``. Pairs of points that
are close in another item are left out, so that a temperature gets no credit for a persistence in time. The chance
of such a value comes from flipping the signs of ``e``, point by point and in whole blocks of the left-out items.

The method follows the Delta test (Liitiainen, Corona and Lendasse 2007, Eq. 13) and Geary's c (Geary 1954);
the sign flips of whole blocks follow Winkler et al. (2014). The combination used here (exclusion of close pairs,
the pair check and the detection rule) is this library's own.
"""

from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ._near import NearItem, repeats

_QUERIES = 2000          # query points: each is compared with all points
_NEIGHBOURS = 32         # at most this many tied nearest points are averaged
_CLOSE = 0.10            # close = among the closest 10% of random pairs
_PAIRS_FOR_CUT = 200_000
_FLIPS = 199
_ALPHA = 0.05
_BLOCK_COUNTS = (20, 12, 8)   # equal-count blocks, in order, for a number or time whose values rarely repeat
_CELLS = 5                    # cells per axis for coordinates whose values rarely repeat
_MIN_BLOCKS = 8
_MIN_POINTS = 50         # usable points an item needs
_MIN_QUERIES = 25        # query points with a neighbour an item needs
_PAIR_GAIN = 0.10        # a pair must beat the sum of its two single correlations, and the largest single one, by this much
_PILOT = 500
_TIE_RTOL = 1e-5         # nearest points within this fraction of the smallest distance are tied
_NO_ERROR = 1e-28        # mean square of the leftover error (data scaled to a largest value of 1) below which there is none
_QUERY_CHUNK = 100
_CHUNK_ELEMENTS = 1 << 20
_TIME, _PLACE = "time", "place"


class _View(NamedTuple):
    """The pairs of one correlation: points nearest in ``item``, without the pairs close in ``exclude``, or
    (``within`` given) among the points close in ``within``, never the same value of ``item``."""
    item: str
    exclude: Tuple[str, ...] = ()
    within: Optional[str] = None


class _Field:
    """One item on the points that are checked: its positions, its cut, and distances to a chunk of points."""

    def __init__(self, item: NearItem, rows: np.ndarray):
        self.name, self.kind, self.sphere = item.name, item.kind, item.sphere
        self.label = item.kind == "label"
        x = item.x[rows]
        if not (self.label or self.sphere):
            peak = float(np.max(np.abs(x)))
            x = x / peak if peak > 0 else x
            x = x - x.mean(axis=0)
            scale = float(np.sqrt(np.mean(x * x)))
            x = x / scale if scale > 0 else x
        self.x = x
        self.key = item.key[rows]
        self.codes = np.asarray(np.unique(self.key, axis=0, return_inverse=True)[1]).ravel()
        distinct = int(self.codes.max()) + 1
        self.constant = distinct == 1
        self.repeats = repeats(distinct, rows.size)
        self.cut = 0.0

    def distance(self, a, b) -> np.ndarray:
        """Distance between the points ``a`` and ``b`` (index arrays that broadcast), as float32."""
        if self.label:
            return (self.x[a, 0] != self.x[b, 0]).astype(np.float32)
        if self.x.shape[1] == 1:
            return np.abs(self.x[a, 0] - self.x[b, 0]).astype(np.float32)
        total = 0.0
        for c in range(self.x.shape[1]):
            diff = self.x[a, c] - self.x[b, c]
            total = total + diff * diff
        return np.sqrt(total).astype(np.float32)

    def set_cut(self, a, b):
        """Cut of 'close': the closest 10% of the pairs (a, b); only the same label for a label."""
        if not self.label:
            self.cut = float(np.quantile(self.distance(a, b), _CLOSE))

    def blocks(self) -> List[np.ndarray]:
        """Block codes for the sign flips, one array per block count to try (empty if the item cannot be used)."""
        codes, n = self.codes, self.codes.size
        if self.label or self.repeats:
            sets = [codes]
        elif self.x.shape[1] == 1:
            rank = np.argsort(np.argsort(self.key[:, 0], kind="stable"), kind="stable")
            sets = [rank * count // n for count in _BLOCK_COUNTS]
        else:
            ranks = [np.argsort(np.argsort(self.key[:, c], kind="stable"), kind="stable") * _CELLS // n for c in (0, 1)]
            sets = [np.unique(np.stack(ranks), axis=1, return_inverse=True)[1].ravel()]
        return [s for s in sets if s.max() + 1 >= _MIN_BLOCKS]


class _Pairs(NamedTuple):
    """The nearest points of the query points ``i``: indices ``j`` (K columns) and which of them count."""
    i: np.ndarray
    j: np.ndarray
    w: np.ndarray


class _Tally:
    """Correlation of the pairs of one view, and what the sign flips need to test it."""

    def __init__(self, e, v, pairs: _Pairs):
        has = pairs.w.any(axis=1)
        self.i, self.j, self.w = pairs.i[has], pairs.j[has], pairs.w[has]
        self.count = int(has.sum())
        if self.count == 0:
            self.r = self.stat = float("nan")
            return
        self.c = self.w.sum(axis=1)
        self.ej = e[self.j] * self.w
        mean_nb = self.ej.sum(axis=1) / self.c
        self.stat = float(np.mean(e[self.i] * mean_nb) / v)
        sq = e[self.i] ** 2 + (e[self.j] ** 2 * self.w).sum(axis=1) / self.c
        self.r = float(1.0 - np.mean(sq) / (2.0 * v) + self.stat)

    def flipped(self, e, v, block_of, signs) -> np.ndarray:
        """The statistic after each row of ``signs`` (flips, blocks) flips the signs of whole blocks of points."""
        out = np.empty(signs.shape[0])
        step = max(1, _CHUNK_ELEMENTS // max(self.j.size, 1))
        bi = self.i if block_of is None else block_of[self.i]
        bj = self.j if block_of is None else block_of[self.j]
        for a in range(0, signs.shape[0], step):
            s = signs[a:a + step]
            nb = (s[:, bj] * self.ej).sum(axis=2) / self.c
            out[a:a + step] = (s[:, bi] * e[self.i] * nb).mean(axis=1) / v
        return out


def _p_value(observed: float, flipped: np.ndarray) -> float:
    return float((1 + np.sum(flipped >= observed - 1e-12)) / (flipped.size + 1))


def _signs(rng, flips: int, blocks: int) -> np.ndarray:
    return (rng.integers(0, 2, size=(flips, blocks), dtype=np.int8) * 2 - 1).astype(np.int8)


class _Search:
    """The nearest-point search over all fields for one set of checked points."""

    def __init__(self, fields: Dict[str, _Field], rng):
        self.fields, self.rng = fields, rng
        self.n = next(iter(fields.values())).x.shape[0]
        if self.n <= 632:
            a, b = np.triu_indices(self.n, 1)
        else:
            a, b = rng.integers(0, self.n, (2, _PAIRS_FOR_CUT))
            a, b = a[a != b], b[a != b]
        for f in fields.values():
            f.set_cut(a, b)

    def _pick(self, dist, ok, key, limit):
        """Up to K of the nearest points of each row among ``ok`` (random among ties) and whether each one counts."""
        d = np.where(ok, dist, np.inf)
        smallest = d.min(axis=1)
        tied = d <= (smallest * (1 + _TIE_RTOL))[:, None]
        tied &= np.isfinite(d)
        if limit is not None:
            tied[smallest > limit] = False
        k = min(_NEIGHBOURS, self.n - 1)
        j = np.argpartition(np.where(tied, key, 2.0), k - 1, axis=1)[:, :k].copy()
        return j, np.take_along_axis(tied, j, axis=1)

    def nearest(self, views: List[_View], queries: np.ndarray) -> Dict[_View, _Pairs]:
        """The nearest points of every query point in every view, chunk by chunk (memory grows with n only)."""
        n = self.n
        parts = {v: ([], []) for v in views}
        size = max(1, min(_QUERY_CHUNK, _CHUNK_ELEMENTS // n))
        for s in range(0, queries.size, size):
            q = queries[s:s + size]
            key = self.rng.random((q.size, n), dtype=np.float32)
            allowed = np.ones((q.size, n), dtype=bool)
            allowed[np.arange(q.size), q] = False
            dist = {name: f.distance(q[:, None], np.arange(n)[None, :]) for name, f in self.fields.items()}
            same = {name: f.codes[q][:, None] == f.codes[None, :] for name, f in self.fields.items()}
            near = {name: dist[name] <= f.cut for name, f in self.fields.items()}
            close = {name: same[name] if (f.repeats or f.label) else near[name] for name, f in self.fields.items()}
            for v in views:
                ok = allowed.copy()
                for b in v.exclude:
                    ok &= ~near[b]
                if v.within is not None:
                    ok &= close[v.within]
                    if not self.fields[v.item].label:
                        ok &= ~same[v.item]
                limit = self.fields[v.item].cut if (v.exclude or self.fields[v.item].label) else None
                j, w = self._pick(dist[v.item], ok, key, limit)
                parts[v][0].append(j)
                parts[v][1].append(w)
        return {v: _Pairs(queries, np.concatenate(p[0]), np.concatenate(p[1])) for v, p in parts.items()}

    def _close_share(self, pairs: _Pairs, other: str) -> float:
        """Mean share of the nearest points that are also close in ``other``."""
        f = self.fields[other]
        d = f.distance(pairs.i[:, None], pairs.j)
        return float(np.mean(((d <= f.cut) * pairs.w).sum(axis=1) / np.maximum(pairs.w.sum(axis=1), 1)))

    def separate(self, names: List[str], pilot: np.ndarray):
        """For every item: the items it cannot be separated from, and the items to leave out."""
        raw = self.nearest([_View(a) for a in names], pilot)
        inseparable = {a: [b for b in names if b != a and self._close_share(raw[_View(a)], b) >= 0.5] for a in names}
        exclude = {a: [b for b in names if b != a and b not in inseparable[a]] for a in names}
        for a in names:
            while exclude[a]:
                trial = [_View(a, tuple(c for c in exclude[a] if c != b)) for b in exclude[a]]
                have = self.nearest([_View(a, tuple(exclude[a]))] + trial, pilot)
                if have[_View(a, tuple(exclude[a]))].w.any(axis=1).mean() >= 0.5:
                    break
                shares = [have[t].w.any(axis=1).mean() for t in trial]
                drop = exclude[a][int(np.argmax(shares))]
                inseparable[a].append(drop)
                exclude[a].remove(drop)
        return inseparable, exclude


def _phrase(f: _Field) -> str:
    if f.name == _TIME:
        return "correlated between points at the same time" if (f.label or f.repeats) else "autocorrelated in time"
    if f.name == _PLACE:
        return "correlated between points at the same place" if (f.label or f.repeats) else "correlated between neighbouring places"
    if f.label:
        return f"correlated between points with the same {f.name}"
    return f"correlated between points with similar {f.name}"


def _pair_phrase(a: _Field, b: _Field) -> str:
    if a.name == _TIME:
        first = "autocorrelated in time"
    elif a.name == _PLACE:
        first = "correlated between neighbouring places"
    elif a.label:
        first = f"correlated between points with the same {a.name}"
    else:
        first = f"correlated between points with similar {a.name}"
    if b.name == _PLACE:
        then = "at each place"
    elif b.name == _TIME:
        then = "at the same time" if (b.label or b.repeats) else "at similar times"
    elif b.label:
        then = f"within each {b.name}"
    else:
        then = f"at similar {b.name}"
    return f"{first} {then}"


def _entry(r, p, n, detected, inseparable, text):
    return {"r": r, "p": p, "n": n, "detected": detected, "inseparable_from": tuple(inseparable), "text": text}


def check_scatter(e: np.ndarray, items: Dict[str, NearItem], rows: np.ndarray, rng):
    """Correlation of the leftover error ``e`` between points that are close in each item.

    ``e`` is the final residual of the points in ``rows`` (indices into the items). Returns
    ``(correlations, pair, notes)``: ``correlations`` maps each usable item to a dict with ``r``, ``p``, ``n``,
    ``detected``, ``inseparable_from`` and ``text``; ``pair`` is None or one such dict with ``items`` in place of
    ``inseparable_from``; ``notes`` is a list of remarks. ``correlations`` is None if nothing could be checked.
    """
    notes: List[str] = []
    missing = np.zeros(rows.size, dtype=bool)
    for item in items.values():
        missing |= item.missing[rows]
    if missing.any():
        notes.append(f"{int(missing.sum())} of {rows.size} points have a missing value in near and were left out of the correlation check only.")
        rows, e = rows[~missing], e[~missing]
    if rows.size == 0:
        notes.append("The correlation of the leftover error was not checked because every point has a missing value in near.")
        return None, None, notes
    e = e - e.mean()
    v = float(np.mean(e * e))
    if not v > _NO_ERROR:
        notes.append("The correlation of the leftover error was not checked because the fitted curve passes through every point.")
        return None, None, notes
    fields = {}
    for name, item in items.items():
        f = _Field(item, rows)
        if f.constant:
            notes.append(f"{name} is constant and was skipped in the correlation check.")
        else:
            fields[name] = f
    if not fields:
        return None, None, notes
    names = list(fields)
    if rows.size < _MIN_POINTS:
        text = "too few points to tell"
        return {a: _entry(float("nan"), float("nan"), 0, False, (), text) for a in names}, None, notes

    n = rows.size
    search = _Search(fields, rng)
    queries = rng.permutation(n)[:_QUERIES]
    inseparable, exclude = search.separate(names, queries[:_PILOT])
    singles = {a: _View(a, tuple(exclude[a])) for a in names}
    pairs = [_View(a, (), b) for a in names for b in names if a != b]
    found = search.nearest(list(singles.values()) + pairs, queries)
    point_signs = _signs(rng, _FLIPS, n)

    correlations, detected_r = {}, {}
    for a in names:
        tally = _Tally(e, v, found[singles[a]])
        if tally.count < _MIN_QUERIES:
            correlations[a] = _entry(float("nan"), float("nan"), tally.count, False, (), "too few points to tell")
            continue
        p = _p_value(tally.stat, tally.flipped(e, v, None, point_signs))
        for b in exclude[a]:
            for blocks in fields[b].blocks():
                signs = _signs(rng, _FLIPS, int(blocks.max()) + 1)
                p = max(p, _p_value(tally.stat, tally.flipped(e, v, blocks, signs)))
        found_it = p <= _ALPHA and tally.r > 0
        order = [b for b in names if b in inseparable[a]]
        text = f"leftover error is {_phrase(fields[a])} (r = {tally.r:.2f})" if found_it else "no correlation detected"
        if order:
            text += f"; cannot be separated from {' and '.join(order)}"
        correlations[a] = _entry(tally.r, p, tally.count, found_it, order, text)
        if found_it:
            detected_r[a] = tally.r

    best_single = max(detected_r.values(), default=0.0)
    candidates, null = [], np.full(_FLIPS, -np.inf)
    for view in pairs:
        tally = _Tally(e, v, found[view])
        if tally.count < max(_MIN_QUERIES, queries.size / 2):
            continue
        beaten = max(detected_r.get(view.item, 0.0) + detected_r.get(view.within, 0.0), best_single)
        gain = tally.r - beaten
        candidates.append((gain, view, tally))
        null = np.maximum(null, tally.flipped(e, v, None, point_signs))
    pair = None
    if candidates:
        gain, view, tally = max(candidates, key=lambda c: c[0])
        p = _p_value(tally.stat, null)
        if gain >= _PAIR_GAIN and p <= _ALPHA and tally.r > 0:
            text = f"leftover error is {_pair_phrase(fields[view.item], fields[view.within])} (r = {tally.r:.2f})"
            pair = {"r": tally.r, "p": p, "n": tally.count, "items": (view.item, view.within), "text": text}
    if detected_r or pair:
        notes.append("These are correlations of the scatter; they can overlap and do not add up.")
    return correlations, pair, notes

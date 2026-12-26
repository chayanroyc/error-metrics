"""Optional plots. matplotlib is imported only when a plot function is called."""

import numpy as np

from ._text import _pct

__all__ = ["plot_error_sources", "plot_ranks"]


def plot_ranks(result, ax=None, cmap="Blues_r", annotate=True):
    """Draw the rank grid of a ranking as a heatmap.

    Rows are candidates (best first), columns are the metrics followed by the
    combining methods (PROMETHEE II, mean rank, TOPSIS, TOPSIS (Kuo), distance to perfect, SyI, VIKOR, and
    SPOTIS when every metric has bounds). Each
    cell holds a rank; 1 is best and is drawn darkest. A thin gap separates the
    metric columns from the method columns, and each block has a heading,
    "metrics" or "ranking methods". The idea follows Figure 8 of Gomez
    et al. (2024, Int. J. Climatol. 44:4907, doi 10.1002/joc.8619).

    Args:
        result: a ``RankResult`` or the ``RankGrid`` from ``result.rank_grid()``.
        ax: a matplotlib Axes to draw on, or None to create a figure.
        cmap: a matplotlib colormap name or object; rank 1 maps to its low end,
            so use a colormap that is dark at the low end (the default does).
        annotate: write the rank number in each cell.

    Returns:
        The matplotlib Axes. The function never calls ``plt.show()``.

    Raises:
        ImportError: matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("plot_ranks needs matplotlib: pip install matplotlib") from None

    grid = result.rank_grid() if hasattr(result, "rank_grid") else result
    ranks = np.asarray(grid.ranks, dtype=float)
    n_rows, n_cols = ranks.shape
    n_met = grid.n_metrics
    # Place columns at 0..n_met-1, then leave one extra unit of gap before the methods.
    xs = np.array([j if j < n_met else j + 0.35 for j in range(n_cols)])

    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots(figsize=(1.0 + 0.9 * n_cols, 1.2 + 0.5 * n_rows))
    cm_ = plt.get_cmap(cmap)
    vmax = max(float(ranks.max()), 2.0)
    norm = plt.Normalize(vmin=1.0, vmax=vmax)

    mesh = None
    for lo, hi in ((0, n_met), (n_met, n_cols)):
        if hi <= lo:
            continue
        x_edges = np.concatenate([xs[lo:hi] - 0.5, [xs[hi - 1] + 0.5]])
        mesh = ax.pcolormesh(x_edges, np.arange(n_rows + 1) - 0.5, ranks[:, lo:hi],
                             cmap=cm_, norm=norm, edgecolors="0.8", linewidth=1.0)
    if annotate:
        for i in range(n_rows):
            for j in range(n_cols):
                r, g, b, _ = cm_(norm(ranks[i, j]))
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                ax.text(xs[j], i, str(int(ranks[i, j])), ha="center", va="center",
                        color="black" if lum > 0.5 else "white", fontsize=10)
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(grid.columns, rotation=30, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(grid.candidates)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # At most about 10 integer ticks on the colourbar, always including rank 1.
    step = max(1, int(np.ceil(int(vmax) / 10)))
    cbar = ax.figure.colorbar(mesh, ax=ax, ticks=range(1, int(vmax) + 1, step), pad=0.02)
    cbar.set_label("rank (1 = best)")
    cbar.ax.invert_yaxis()  # 1 at the top
    _block_headings(ax, {"metrics": xs[:n_met], "ranking methods": xs[n_met:]})
    if own_figure:
        # Keep rotated column labels and long candidate names inside the figure.
        ax.figure.tight_layout()
    return ax


def _block_headings(ax, blocks):
    """Write each heading of ``{heading: x positions of its columns}`` centred above the column labels."""
    ax.figure.canvas.draw()  # the labels have a size only after a draw
    labels_top = max(label.get_window_extent().y1 for label in ax.get_xticklabels())
    height = (labels_top - ax.get_window_extent().y1) * 72.0 / ax.figure.dpi  # pixels to points
    top = ax.secondary_xaxis("top")
    top.set_xticks([(x[0] + x[-1]) / 2 for x in blocks.values()])
    top.set_xticklabels(list(blocks), fontweight="bold")
    top.tick_params(length=0, pad=height + 6)
    top.spines["top"].set_visible(False)


def _share_label(result, name):
    """The text at the end of a bar: the percentage of the printout, or why there is none."""
    if name == "timing":
        words = {"untested": "not tested", "edge": "unclear", "unclear": "unclear", "rejected": "not accepted"}
        if result._timing_outcome in words:
            return words[result._timing_outcome]
    share = result.shares[name]
    return "undefined" if np.isnan(share) else _pct(share)


def plot_error_sources(result, ax=None, color="slategray"):
    """Draw the components of an ``error_sources`` result as horizontal bars.

    The length of a bar is the share of the mean squared error (MSE) that the component
    holds. The bars are in the order of the printout, with timing at the top. The text at
    the end of a bar is the percentage of the printout, or one of these words:

    - "not tested": no time shift was tested, because ``max_lag`` was not given or 0, the
      observations are constant, or the predictions equal the observations.
    - "unclear": the best shift is at the edge of the search, or its bootstrap range
      includes 0. The split uses no shift, so a timing error stays in the other components.
    - "not accepted": a best shift was found, but it does not lower the MSE or lowers the mean-removed MSE by
      less than 5%. The split uses no shift. The notes of the result give the reason.
    - "undefined": the component cannot be computed, for example for constant observations.

    Args:
        result: the ``ErrorSourcesResult`` that ``error_sources`` returns.
        ax: a matplotlib Axes to draw on, or None to create a figure.
        color: a matplotlib color for the bars.

    Returns:
        The matplotlib Axes. The function never calls ``plt.show()``.

    Raises:
        ImportError: matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("plot_error_sources needs matplotlib: pip install matplotlib") from None

    names = list(result.shares)
    shares = np.nan_to_num([result.shares[name] for name in names], nan=0.0)
    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.barh(range(len(names)), shares, height=0.62, color=color)
    for i, name in enumerate(names):
        ax.annotate(_share_label(result, name), (shares[i], i), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15 * max(shares.max(), 0.1))  # room for the text after the longest bar
    ax.set_xticks([])
    ax.set_xlabel("share of the MSE")
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    if own_figure:
        ax.figure.tight_layout()
    return ax

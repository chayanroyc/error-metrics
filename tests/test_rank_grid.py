import builtins
import subprocess
import sys

import numpy as np
import pytest

from error_metrics import RankGrid, rank_table

# Hand example. Distances (lower is better):
#   MAE:  A 1, B 2, C 3  -> ranks A1 B2 C3
#   RMSE: A 4, B 2, C 3  -> ranks A3 B1 C2
TABLE = {
    "A": {"MAE": 1.0, "RMSE": 4.0},
    "B": {"MAE": 2.0, "RMSE": 2.0},
    "C": {"MAE": 3.0, "RMSE": 3.0},
}
LABELS = {"mean_rank": "mean rank", "topsis": "TOPSIS", "distance_to_perfect": "distance to perfect",
          "syi": "SyI"}


def col(grid, name):
    return dict(zip(grid.candidates, grid.ranks[:, grid.columns.index(name)].tolist()))


def test_grid_values_by_hand():
    # Mean ranks: A 2, B 1.5, C 2.5, so the row order is B, A, C.
    grid = rank_table(TABLE).rank_grid()
    assert isinstance(grid, RankGrid)
    assert grid.candidates == ("B", "A", "C")
    assert grid.columns == ("MAE", "RMSE", "PROMETHEE II", "mean rank", "TOPSIS", "TOPSIS (Kuo)", "distance to perfect",
                            "SyI", "VIKOR")
    assert grid.n_metrics == 2
    assert col(grid, "MAE") == {"A": 1, "B": 2, "C": 3}
    assert col(grid, "RMSE") == {"A": 3, "B": 1, "C": 2}
    assert col(grid, "mean rank") == {"B": 1, "A": 2, "C": 3}
    assert col(grid, "PROMETHEE II") == {"B": 1, "A": 2, "C": 3}
    assert grid.ranks.shape == (3, 9)
    assert grid.ranks.dtype.kind == "i"


def test_grid_is_read_only():
    grid = rank_table(TABLE).rank_grid()
    with pytest.raises(ValueError):
        grid.ranks[0, 0] = 9
    with pytest.raises(AttributeError):
        grid.columns = ()


def test_ties_share_lowest_rank():
    table = {"A": {"x": 1.0, "y": 2.0}, "B": {"x": 1.0, "y": 1.0}, "C": {"x": 3.0, "y": 3.0}}
    grid = rank_table(table, ideals={"x": 0.0, "y": 0.0}).rank_grid()
    assert col(grid, "x") == {"A": 1, "B": 1, "C": 3}
    assert col(grid, "y") == {"A": 2, "B": 1, "C": 3}


@pytest.mark.parametrize("method", ["mean_rank", "topsis", "distance_to_perfect"])
def test_main_method_column_equals_ranks(method):
    res = rank_table(TABLE, method=method)
    assert col(res.rank_grid(), LABELS[method]) == dict(res.ranks)


@pytest.mark.parametrize("main", ["mean_rank", "topsis", "distance_to_perfect"])
@pytest.mark.parametrize("normalization", ["vector", "minmax"])
def test_method_columns_match_rank_table(main, normalization):
    table = {"A": {"MAE": 1.0, "RMSE": 4.0, "R": 0.9}, "B": {"MAE": 2.0, "RMSE": 2.0, "R": 0.5},
             "C": {"MAE": 3.0, "RMSE": 3.5, "R": 0.7}, "D": {"MAE": 2.5, "RMSE": 1.0, "R": 0.2}}
    kw = dict(normalization=normalization, weights={"MAE": 2, "RMSE": 1, "R": 1}, p=3.0)
    grid = rank_table(table, method=main, **kw).rank_grid()
    for meth, label in LABELS.items():
        assert col(grid, label) == dict(rank_table(table, method=meth, **kw).ranks)


def test_method_ranks_stored_without_stability():
    res = rank_table(TABLE)
    assert res.stability is None
    assert set(res.method_ranks) == {"mean_rank", "topsis", "topsis_kuo", "distance_to_perfect", "syi", "vikor", "promethee"}


def test_zero_weight_metric_keeps_its_column_but_not_the_ranking():
    res = rank_table(TABLE, weights={"MAE": 1, "RMSE": 0})
    grid = res.rank_grid()
    assert col(grid, "RMSE") == {"A": 3, "B": 1, "C": 2}  # shown, ranked on its own
    assert res.order == ("A", "B", "C")                   # decided by MAE alone


def test_dropped_constant_metric_has_no_column():
    table = {"A": {"x": 1.0, "y": 5.0}, "B": {"x": 2.0, "y": 5.0}}
    res = rank_table(table, ideals={"x": 0.0, "y": 0.0})
    assert "y" not in res.rank_grid().columns


def test_as_rows_and_csv(tmp_path):
    grid = rank_table(TABLE).rank_grid()
    rows = grid.as_rows()
    assert rows[0] == ["candidate", *grid.columns]
    assert rows[1] == ["B", *grid.ranks[0].tolist()]
    path = tmp_path / "grid.csv"
    grid.to_csv(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "candidate," + ",".join(grid.columns)
    assert len(lines) == 4


def test_rank_result_repr_is_unchanged_by_the_grid():
    assert "distance to perfect" not in repr(rank_table(TABLE, stability=True, seed=0))


def test_import_does_not_load_matplotlib():
    code = "import sys, error_metrics; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plot_ranks_without_matplotlib(monkeypatch):
    from error_metrics import plot_ranks

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match="plot_ranks needs matplotlib: pip install matplotlib"):
        plot_ranks(rank_table(TABLE))


def test_plot_ranks_cells_and_labels():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from error_metrics import plot_ranks

    res = rank_table(TABLE)
    ax = plot_ranks(res)
    try:
        grid = res.rank_grid()
        assert isinstance(ax, matplotlib.axes.Axes)
        assert len(ax.texts) == grid.ranks.size == 27
        assert sorted(t.get_text() for t in ax.texts) == sorted(str(v) for v in grid.ranks.ravel())
        assert [t.get_text() for t in ax.get_yticklabels()] == list(grid.candidates)
        assert [t.get_text() for t in ax.get_xticklabels()] == list(grid.columns)
        assert len(ax.figure.axes) == 2  # heatmap and colourbar
        assert ax.figure.axes[1].get_ylabel() == "rank (1 = best)"
    finally:
        plt.close("all")


def test_plot_ranks_options_and_existing_axes():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from error_metrics import plot_ranks

    _, ax0 = plt.subplots()
    try:
        ax = plot_ranks(rank_table(TABLE).rank_grid(), ax=ax0, cmap="magma", annotate=False)
        assert ax is ax0
        assert len(ax.texts) == 0
    finally:
        plt.close("all")


@pytest.mark.parametrize("own_axes", [False, True])
def test_plot_ranks_has_a_heading_over_each_block_of_columns(own_axes):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from error_metrics import plot_ranks

    grid = rank_table(TABLE).rank_grid()
    ax = plot_ranks(grid, ax=plt.subplots(figsize=(9, 4))[1] if own_axes else None)
    try:
        ax.figure.canvas.draw()
        (headings,) = ax.child_axes
        left, right = [t for t in headings.get_xticklabels() if t.get_text()]
        assert (left.get_text(), right.get_text()) == ("metrics", "ranking methods")
        names = ax.get_xticklabels()
        columns = ax.transData.transform([(x, 0) for x in ax.get_xticks()])[:, 0]
        last_metric, first_method = columns[grid.n_metrics - 1], columns[grid.n_metrics]
        for text, lo, hi in ((left, columns[0], last_metric), (right, first_method, columns[-1])):
            box = text.get_window_extent()
            assert abs((box.x0 + box.x1) / 2 - (lo + hi) / 2) < 2  # centred over its block, in pixels
            assert box.y0 >= max(name.get_window_extent().y1 for name in names)  # above the column names
        assert not left.get_window_extent().overlaps(right.get_window_extent())
        if not own_axes:
            assert left.get_window_extent().y1 <= ax.figure.bbox.y1  # inside the figure
    finally:
        plt.close("all")


def test_grid_repr_columns_are_aligned_and_html_matches():
    grid = rank_table(TABLE).rank_grid()
    lines = repr(grid).splitlines()
    assert len({len(ln) for ln in lines}) == 1  # every row is as wide as the header
    html = grid._repr_html_()
    assert html.count("<tr>") == 1 + len(grid.candidates) and "PROMETHEE II" in html

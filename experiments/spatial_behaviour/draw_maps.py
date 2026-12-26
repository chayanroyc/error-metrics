"""Draw example maps of the experiment with their scores, for docs/spatial-behaviour.md.

Run from the repository root: python experiments/spatial_behaviour/draw_maps.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.patheffects import Normal, Stroke  # noqa: E402

from error_metrics import ErrorMetrics  # noqa: E402
from generate import karpasitis_pair  # noqa: E402

OUTPUT = Path(__file__).parents[2] / "docs" / "figures" / "spatial_behaviour_maps.png"
SEED = 0
CELLS = 10  # the maps have 10 x 10 cells
CMAP = "YlOrRd"
GREY = "#767676"  # readable on the light and the dark GitHub page
CASES = [  # title, rho (correlation), lambda (ratio of the standard deviations), delta (difference of the means)
    ("close match", 0.9, 1.0, 0.0),
    ("same pattern,\ntoo high", 0.9, 1.0, 3.0),
    ("same pattern,\ntoo flat", 0.9, 0.3, 0.0),
    ("different\npattern", -0.3, 1.0, 0.0),
]


def make_maps(seed=SEED):
    """The observation and one prediction per case, from the same random draws."""
    pairs = [karpasitis_pair(np.random.default_rng(seed), rho, lam, delta, skewed=False) for _, rho, lam, delta in CASES]
    observation = pairs[0][0]
    if not all(np.array_equal(observation, pair[0]) for pair in pairs):
        raise ValueError("the cases do not share one observation")
    return observation, [prediction for _, prediction in pairs]


def scores(prediction, observation):
    """SPAEF and WASPAEF of one map, without their components."""
    result = ErrorMetrics(prediction, observation).get_metrics(["SPAEF", "WASPAEF"])
    return {name: value[0] for name, value in result.items()}


def main():
    observation, predictions = make_maps()
    maps = [observation, *predictions]
    limits = dict(vmin=min(m.min() for m in maps), vmax=max(m.max() for m in maps))
    fig, axes = plt.subplots(1, len(maps), figsize=(11, 3.1), layout="constrained")
    for ax, title, values in zip(axes, ["observation", *(case[0] for case in CASES)], maps):
        image = ax.imshow(values.reshape(CELLS, CELLS), cmap=CMAP, **limits)
        ax.set_title(title, color=GREY, fontsize=11)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_color(GREY)
    axes[0].title.set_fontweight("bold")
    axes[0].add_patch(Rectangle(  # the observation has a thick outline; its white rim shows on a dark page
        (0, 0), 1, 1, transform=axes[0].transAxes, fill=False, edgecolor="black", linewidth=3, clip_on=False, zorder=5,
        path_effects=[Stroke(linewidth=6, foreground="white"), Normal()]))
    for ax, prediction in zip(axes[1:], predictions):
        text = "\n".join(f"{name} {value:.2f}" for name, value in scores(prediction, observation).items())
        ax.set_xlabel(text, color=GREY)
    bar = fig.colorbar(image, ax=axes, shrink=0.75)
    bar.set_label("value", color=GREY)
    bar.ax.tick_params(colors=GREY)
    bar.outline.set_edgecolor(GREY)
    fig.savefig(OUTPUT, transparent=True, dpi=130)


if __name__ == "__main__":
    main()

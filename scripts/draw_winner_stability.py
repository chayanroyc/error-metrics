"""Draw how often each winner of the CORE_SET test wins again, for docs/metric-robustness.md.

Run from the repository root: python scripts/draw_winner_stability.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parents[1]
SHARES = ROOT / "experiments" / "metric_robustness" / "results" / "sensitivity_seeds.json"
OUTPUT = ROOT / "docs" / "figures" / "winner_stability.png"
GREY = "#767676"  # readable on the light and the dark GitHub page
PARTS = [  # legend text, bar color, text color
    ("same winner", "#2a78d6", "white"),
    ("tie", "#c9ced6", "#24292f"),
    ("other winner", "#eb6834", "#24292f"),
]


def shares(result):
    """Share of the redraws in which the base winner wins, ties, or another family wins."""
    win = result["win_share"].get(result["base_winner"], 0.0)
    other = sum(result["win_share"].values()) - win
    parts = (win, result["tie_share"], other)
    if abs(sum(parts) - 1) > 1e-9:
        raise ValueError(f"the shares add up to {sum(parts)}, not 1")
    return parts


def main():
    data = json.loads(SHARES.read_text())
    questions = data["questions"]
    rows = [shares(result) for result in questions.values()]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    left = [0.0] * len(rows)
    for (label, color, ink), widths in zip(PARTS, zip(*rows)):
        percent = [100 * width for width in widths]
        bars = ax.barh(range(len(rows)), percent, left=left, height=0.7, color=color, label=label)
        ax.bar_label(bars, [f"{p:.3g}%" if p else "" for p in percent], label_type="center", color=ink, fontsize=9)
        left = [a + b for a, b in zip(left, percent)]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name.capitalize() for name in questions])
    ax.invert_yaxis()  # first question at the top
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"share of the {data['B']} redraws (%)", color=GREY)
    ax.tick_params(colors=GREY)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False, labelcolor=GREY)
    fig.savefig(OUTPUT, transparent=True, bbox_inches="tight", dpi=130)


if __name__ == "__main__":
    main()

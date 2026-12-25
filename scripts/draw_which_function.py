"""Draw the README chart that names the function for each question.

Run from the repository root: python scripts/draw_which_function.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUTPUT = Path(__file__).parents[1] / "docs" / "figures" / "which_function.png"
ROWS = [
    ("How good is my model?", "ErrorMetrics"),
    ("At which station or day is it worst?", "grouped_metrics"),
    ("Which of my models is best?", "rank"),
    ("Why is my model wrong?", "error_sources"),
]
LIGHT, DARK, INK = "#e8f0f8", "#1f5f99", "#16324f"
GREY = "#767676"  # readable on the light and the dark GitHub page


def draw_box(ax, x, y, width, text, face, color, **font):
    ax.add_patch(FancyBboxPatch((x, y), width, 7.4, boxstyle="round,pad=0,rounding_size=1.6", fc=face, ec=DARK, lw=1.2))
    ax.text(x + width / 2, y + 3.6, text, ha="center", va="center", color=color, fontsize=13, **font)


def main():
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    ax.set(xlim=(0, 100), ylim=(0, 44))
    ax.axis("off")
    ax.text(29, 41.5, "Your question", ha="center", color=GREY, fontsize=12)
    ax.text(83, 41.5, "Use", ha="center", color=GREY, fontsize=12)
    for i, (question, function) in enumerate(ROWS):
        y = 30.5 - 10 * i
        draw_box(ax, 1, y, 56, question, LIGHT, INK)
        draw_box(ax, 68, y, 30, function, DARK, "white", family="monospace", weight="bold")
        ax.annotate("", (67.2, y + 3.7), (57.8, y + 3.7), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    fig.savefig(OUTPUT, transparent=True, bbox_inches="tight", dpi=120)


if __name__ == "__main__":
    main()

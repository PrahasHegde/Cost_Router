"""The common look of all figures."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

FIGURES = Path("docs/figures")
BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#008a17", "#8a8a8a", "#191919"


def style(axis, title: str, x: str, y: str) -> None:
    axis.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    axis.set_xlabel(x)
    axis.set_ylabel(y)
    axis.grid(color="#e3e3e1", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def save(figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=160, facecolor="white")
    plt.close(figure)


def percent(axis, *names: str) -> None:
    for name in names:
        target = getattr(axis, f"{name}axis")
        target.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        low, high = target.get_view_interval()
        step = 0.05 if high - low < 0.4 else 0.1 if high - low < 0.7 else 0.2
        target.set_major_locator(matplotlib.ticker.MultipleLocator(step))

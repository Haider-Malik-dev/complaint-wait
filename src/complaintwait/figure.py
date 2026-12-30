"""What was stated for each common kind of complaint, next to what then happened."""

from __future__ import annotations

from pathlib import Path

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STATED, REAL = "#257de0", "#f47230"
MINUTE, HOUR = 1 / 1440, 1 / 24
TICKS = {
    15 * MINUTE: "15 min",
    HOUR: "1 hour",
    6 * HOUR: "6 hours",
    1: "1 day",
    5: "5 days",
    30: "1 month",
    365: "1 year",
}
SHORTEST, LONGEST = 5 * MINUTE, 500


def draw(kinds: list[dict], out: Path, most: int = 10) -> Path:
    """`kinds` as in reports/scores.json. The scale is logarithmic: minutes to more than a year."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = sorted(kinds[:most], key=lambda kind: kind["real_half"] or 0)
    figure, axes = plt.subplots(figsize=(6.2, 0.78 * len(shown) + 1.5), dpi=160)
    for row, kind in enumerate(shown):
        for shift, colour, marker, name in (
            (-0.02, STATED, "o", "stated"),
            (0.24, REAL, "D", "real"),
        ):
            half, nine = (
                LONGEST if days is None else min(max(days, SHORTEST), LONGEST)
                for days in (kind[f"{name}_half"], kind[f"{name}_nine_in_ten"])
            )
            at = row + shift
            axes.plot([half, nine], [at, at], color=colour, lw=2, solid_capstyle="round")
            axes.plot(half, at, marker, color=colour, ms=8, mec="white", mew=1.2)
            axes.plot(nine, at, marker, color="white", ms=7, mec=colour, mew=2)
        axes.text(
            SHORTEST,
            row - 0.3,
            f"{kind['type'][0].upper()}{kind['type'][1:]} ({kind['agency']})",
            color=INK,
            fontsize=12,
            va="center",
        )
    axes.set_xscale("log")
    axes.set_xlim(SHORTEST * 0.9, LONGEST * 1.25)
    axes.set_ylim(len(shown) - 0.45, -0.7)
    axes.set_xticks(list(TICKS), list(TICKS.values()), fontsize=10.5)
    axes.minorticks_off()
    axes.set_yticks([])
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    axes.spines[:].set_visible(False)
    handles = [
        plt.Line2D([], [], color=colour, marker=marker, ms=8, lw=2, label=label)
        for colour, marker, label in (
            (STATED, "o", "Stated on 1 January 2025"),
            (REAL, "D", "Real, January to June 2025"),
        )
    ]
    axes.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.03),
        ncols=2,
        frameon=False,
        labelcolor=INK,
        fontsize=10.5,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    axes.text(
        0.005,
        1.012,
        "Filled mark: half are closed. Open mark: nine in ten are closed.",
        transform=axes.transAxes,
        color=MUTED,
        fontsize=10.5,
        va="bottom",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return out

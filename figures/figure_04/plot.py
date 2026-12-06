"""Figure 4. Finite-fault peak ratios and station histories."""

from pathlib import Path
import shutil
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter


COLORS = ("#2d70b7", "#e36321")


def load_case(speed):
    with np.load(DATA / f"map_{speed:.2f}.npz") as f:
        data = dict(f)
    stations = json.loads((DATA / f"stations_{speed:.2f}.json").read_text())
    for station in stations:
        with np.load(DATA / station.pop("waveform_file")) as f:
            station.update(dict(f))
    data["stations"] = stations
    return data


def main():
    cases = [load_case(speed) for speed in (0.6, 0.9)]
    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig = plt.figure(figsize=(7.6, 6.9))
        grid = fig.add_gridspec(
            3,
            2,
            left=0.105,
            right=0.978,
            bottom=0.14,
            top=0.855,
            height_ratios=[1.5, 1, 1],
            hspace=0.60,
            wspace=0.17,
        )
        axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(2)] for r in range(3)])
        for col, (speed, data) in enumerate(zip([0.6, 0.9], cases)):
            ax = axes[0, col]
            color = ax.pcolormesh(
                data["x_over_L"],
                data["y_over_L"],
                np.log2(data["ratio"]),
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2),
                shading="auto",
                rasterized=True,
            )
            ax.contour(
                data["x_over_L"],
                data["y_over_L"],
                data["ratio"],
                levels=[1],
                colors=".15",
                linewidths=1.2,
            )
            if np.isfinite(data["steady_boundary"]):
                ax.axhline(data["steady_boundary"], color="black", ls="--", lw=1.3)
                ax.text(
                    0.98,
                    data["steady_boundary"] * 1.13,
                    r"$y^*/L=0.594$",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=10,
                )
            else:
                ax.text(
                    0.98,
                    0.96,
                    r"Steady: $\mathcal{R}_{\mathrm{pk}}<1$",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=10,
                    color="white",
                )
            ax.text(
                0.98,
                0.87 if speed == 0.9 else 0.96,
                r"Solid: $\mathcal{R}_{\mathrm{pk}}=1$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                color="white" if speed == 0.9 else ".15",
            )
            ax.set(xlim=(0, data["x_over_L"][-1]), ylim=(0.1, 20), yscale="log", xlabel=r"$x/L$")
            ax.set_xticks([0, 50, 100, 150, 200])
            ax.set_yticks([0.1, 1, 10])
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if col:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(r"$y/L$")
            ax.set_title(rf"$v/c_s={speed:g}$", pad=10)
            for row, station in enumerate(data["stations"], 1):
                name = station["name"]
                letter = "I" if row == 1 else "S"
                ax.plot(
                    station["x_over_L"],
                    station["y_over_L"],
                    marker=station["marker"],
                    mfc="white",
                    mec="black",
                    ms=6.5,
                    mew=1.1,
                    ls="none",
                    zorder=5,
                )
                ax.annotate(
                    letter,
                    (station["x_over_L"], station["y_over_L"]),
                    xytext=(6, 3),
                    textcoords="offset points",
                    fontsize=10,
                )
                hist = axes[row, col]
                hist.axhline(0, color=".3", lw=0.7)
                for component in range(2):
                    hist.plot(
                        station["theta"],
                        station["reference"][component],
                        color=COLORS[component],
                        ls="--",
                        lw=1.4,
                    )
                    hist.plot(
                        station["theta"], station["finite"][component], color=COLORS[component], lw=1.7
                    )
                    hist.plot(
                        station["peak_theta"][component],
                        station["signed_peaks"][component],
                        "o",
                        color=COLORS[component],
                        ms=4.5,
                        zorder=6,
                    )
                hist.set_xlim(-0.3, 1.25)
                hist.set_xticks([0, 0.5, 1])
                hist.text(
                    0.12,
                    1.035,
                    rf"{letter}: {name}, $y/L={station['y_over_L']:.2f}$",
                    transform=hist.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=10,
                )
                hist.text(
                    0.975,
                    0.76,
                    rf"$\mathcal{{R}}_{{\mathrm{{pk}}}}={station['finite_ratio']:.2f}$"
                    + "\n"
                    + rf"steady: ${station['steady_ratio']:.2f}$",
                    transform=hist.transAxes,
                    ha="right",
                    va="top",
                    fontsize=10,
                )
                if row == 1:
                    hist.set_ylim(-0.7, 4.6)
                else:
                    hist.set_ylim(-0.35, 1.2)
                if col == 0:
                    hist.set_ylabel(r"$T v_i/D$")
                else:
                    hist.tick_params(labelleft=False)
                if row == 2:
                    hist.set_xlabel(r"$\theta/T$")
                else:
                    hist.tick_params(labelbottom=False)
        cax = fig.add_axes([0.34, 0.955, 0.40, 0.019])
        cb = fig.colorbar(
            color, cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1, 2], extend="both"
        )
        cb.ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        cb.ax.tick_params(direction="out", top=False)
        cb.ax.text(
            -0.08,
            0.5,
            r"$\mathcal{R}_{\mathrm{pk}}$",
            transform=cb.ax.transAxes,
            ha="right",
            va="center",
            fontsize=plt.rcParams["axes.labelsize"],
        )
        handles = [
            Line2D([], [], color=COLORS[0], label=r"$v_x$ (FP)"),
            Line2D([], [], color=COLORS[1], label=r"$v_y$ (FN)"),
            Line2D([], [], color=".2", label="Finite fault"),
            Line2D([], [], color=".2", ls="--", label="Steady"),
        ]
        fig.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=(0.54, 0.015),
            ncol=4,
            handlelength=1.8,
            columnspacing=1.3,
        )
        for letter, ax in zip("abcdef", axes.flat):
            ax.text(0, 1.035, f"({letter})", transform=ax.transAxes, va="bottom", fontsize=plt.rcParams["axes.titlesize"])
        fig.savefig(HERE / "figure.pdf", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()

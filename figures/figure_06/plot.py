"""Figure 5. Three-dimensional fault and surface peak ratios."""

from pathlib import Path
import shutil
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def plot_fault(ax, fig, parameters):
    """Final prescribed slip, using the tapers stored with the simulations."""
    length, depth = parameters["fault_length"], parameters["fault_depth"]
    x = np.linspace(0, length, 641)
    z = np.linspace(0, depth, 121)

    def taper(distance, width):
        return np.sin(0.5 * np.pi * np.clip(distance / width, 0.0, 1.0)) ** 2

    wx = taper(x, parameters["taper_x"]) * taper(length - x, parameters["taper_x"])
    wz = taper(depth - z, parameters["taper_z"])
    final_slip = parameters["D"] * wz[:, None] * wx[None, :]
    mesh = ax.pcolormesh(
        x, z, final_slip, shading="gouraud", cmap="Blues", vmin=0, vmax=parameters["D"], rasterized=True
    )
    ax.add_patch(Rectangle((0, 0), length, depth, fill=False, ec=".25", lw=1.1))
    ax.plot([0, length], [0, 0], color=".15", lw=1.5)
    ax.text(1, -0.55, "Free surface", fontsize=10, va="bottom")
    arrow = dict(arrowstyle="<->", color=".2", lw=1.1, shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(length, -4.0), xytext=(0, -4.0), arrowprops=arrow)
    ax.text(
        length / 2, -4.45, rf"$L_f={length:g}\,\mathrm{{km}}$", ha="center", va="bottom", fontsize=10
    )
    ax.annotate("", xy=(length + 2.5, depth), xytext=(length + 2.5, 0), arrowprops=arrow)
    ax.text(
        length + 4,
        depth / 2,
        rf"$W={depth:g}\,\mathrm{{km}}$",
        rotation=90,
        ha="left",
        va="center",
        fontsize=10,
    )
    ax.annotate(
        "",
        xy=(length * 0.65, depth * 0.5),
        xytext=(length * 0.35, depth * 0.5),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.8),
    )
    ax.text(
        length * 0.5,
        depth * 0.5 - 1.3,
        "Rupture direction",
        color="white",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    ax.set(
        xlim=(-1, length + 9),
        ylim=(depth + 1, -7.0),
        xlabel=r"Along strike, $x$ (km)",
        ylabel=r"Depth, $z$ (km)",
        xticks=np.arange(0, length + 1, 20),
        yticks=[0, 5, 10, 15],
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.018, pad=0.015, shrink=0.85)
    cbar.set_label("Final slip (m)")
    cbar.set_ticks([0, 0.5 * parameters["D"], parameters["D"]])
    ax.text(0, 1.06, "(a)", transform=ax.transAxes, fontsize=plt.rcParams["axes.titlesize"], va="bottom")


def main():
    colors = ["#2d70b7", "#e36321", "#36875c"]
    data = json.loads((DATA / "surface.json").read_text())
    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig = plt.figure(figsize=(7.6, 5.55), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[0.78, 1], hspace=0.13)
        fault_ax = fig.add_subplot(grid[0, :])
        plot_fault(fault_ax, fig, data["source"])
        axs = [fig.add_subplot(grid[1, j]) for j in range(2)]
        for tau, suffix, color in zip([0.4, 0.8, 2.5], ["04", "08", "25"], colors):
            L = 1.3 * 2.1 * tau
            for medium, ls, marker in [("homogeneous", "-", "o"), ("layered", "--", "s")]:
                case = data["cases"][f"{medium}_{suffix}"]
                y = np.asarray(case["y_km"])
                r = np.asarray(case["peak_ratio"])
                q = (y >= 0.1) & (y <= 12.0)
                axs[0].plot(y[q], r[q], color=color, ls=ls, lw=2)
                axs[1].plot(y[q] / L, r[q], color=color, ls=ls, lw=2)
                for root in case["crossings"]:
                    if not y[q][0] <= root["y_km"] <= y[q][-1]:
                        continue
                    for ax, scale in [(axs[0], 1), (axs[1], L)]:
                        ax.plot(
                            root["y_km"] / scale,
                            1,
                            marker,
                            mfc="white",
                            mec=color,
                            ms=5.8,
                            mew=1.4,
                            zorder=6,
                        )
        axs[0].legend(
            handles=[
                Line2D([], [], color=color, lw=2, label=rf"$\tau_s={tau:g}\,\mathrm{{s}}$")
                for tau, color in zip([0.4, 0.8, 2.5], colors)
            ],
            loc="upper right",
        )
        for ax in axs:
            ax.set_xscale("log")
            ax.set_ylim(0.4, 3.2)
            ax.set_ylabel(r"$\mathcal{R}_{\mathrm{pk}}$")
            ax.axhline(1, color=".45", lw=1, zorder=0)
            ax.text(
                0.03,
                1.03,
                r"$\mathcal{R}_{\mathrm{pk}}=1$",
                transform=ax.get_yaxis_transform(),
                fontsize=10,
                va="bottom",
            )
        axs[0].set(xlabel=r"$y$ (km)", xlim=(0.1, 12))
        axs[1].set(xlabel=r"$y/L$", xlim=(0.01, 12))
        axs[0].text(
            0.98,
            0.68,
            r"$v=2.1\,\mathrm{km\,s^{-1}}$" + "\n" + r"$x=40\,\mathrm{km},\;z=0$",
            transform=axs[0].transAxes,
            ha="right",
            va="top",
            fontsize=10,
        )
        axs[1].legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color=".25",
                    lw=2,
                    ls="-",
                    label="Homogeneous",
                    marker="o",
                    mfc="white",
                    ms=5,
                ),
                Line2D(
                    [],
                    [],
                    color=".25",
                    lw=2,
                    ls="--",
                    label="Shallow layer",
                    marker="s",
                    mfc="white",
                    ms=5,
                ),
            ],
            loc="upper right",
            handlelength=2.6,
        )
        for letter, ax in zip("bc", axs):
            ax.text(0, 1.04, f"({letter})", transform=ax.transAxes, fontsize=plt.rcParams["axes.titlesize"], va="bottom")
        fig.savefig(HERE / "figure.pdf", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main()

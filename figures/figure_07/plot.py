"""Figure 7. Full-pulse swing and peak-ratio crossing."""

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


def main():
    d = np.load(DATA / "swing_map.npz")
    boundaries = json.loads((DATA / "yoffe_boundary.json").read_text())
    L_OVER_vT = boundaries["L_over_vT"]
    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig = plt.figure(figsize=(7.6 * 0.76, 5.0))
        ax = fig.add_axes([0.155, 0.135, 0.81, 0.66])
        colour = ax.pcolormesh(
            d["speed_over_cs"],
            d["y_over_L"],
            np.log2(d["swing_ratio_fp_over_fn"]),
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2),
            shading="auto",
            rasterized=True,
        )
        ax.contour(
            d["speed_over_cs"],
            d["y_over_L"],
            d["swing_ratio_fp_over_fn"],
            levels=[1],
            colors="0.15",
            linewidths=1.6,
        )
        for branch in boundaries["branches"]:
            ax.plot(
                branch["speed_over_cs"],
                np.asarray(branch["y_over_L"]) / L_OVER_vT,
                color="0.15",
                ls="--",
                lw=1.8,
            )
        ax.set(
            xlim=(0.1, 1),
            ylim=(0.01, d["y_over_L"][-1]),
            yscale="log",
            xlabel=r"$v/c_s$",
            ylabel=r"$y/L$",
        )
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1])
        ax.set_yticks([0.01, 0.1, 1, 10])
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.text(
            0.035,
            0.97,
            r"$T=15\,\mathrm{s},\quad\tau_s=0.4\,\mathrm{s}$",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox=dict(fc="white", alpha=0.95, ec="none", pad=3),
        )
        legend = [
            Line2D([], [], color="0.15", lw=1.6, label=r"$\mathcal{R}_{\mathrm{sw}}=1$"),
            Line2D([], [], color="0.15", lw=1.8, ls="--", label=r"$\mathcal{R}_{\mathrm{pk}}=1$"),
        ]
        ax.legend(
            handles=legend,
            loc="lower left",
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="none",
        )
        cax = fig.add_axes([0.21, 0.89, 0.69, 0.032])
        cb = fig.colorbar(
            colour, cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1, 2], extend="both"
        )
        cb.ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        cb.set_label(r"$\mathcal{R}_{\mathrm{sw}}$", labelpad=6)
        cb.ax.xaxis.set_label_position("top")
        cb.ax.tick_params(direction="out", top=False, bottom=True)
        fig.savefig(HERE / "figure.pdf", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main()

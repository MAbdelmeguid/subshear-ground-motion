"""Figure 1. Steady Yoffe velocity fields and station profiles."""

from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
from matplotlib.colors import Normalize


COMPONENT_COLORS = ("#2d70b7", "#e36321")


def main():
    with np.load(DATA / "velocity.npz") as data:
        x, y, profile_x = data["x_over_vT"], data["y_over_vT"], data["profile_x_over_vT"]
        vT_OVER_L = float(data["vT_over_L"])
        cases = []
        for i, speed in enumerate(data["speed_over_cs"]):
            profiles = [
                {"distance": distance, "label": f"{distance:g}", "values": values}
                for distance, values in zip(data["sections_over_L"], data["profiles"][i])
            ]
            cases.append({"speed": speed, "fields": data["fields"][i], "profiles": profiles})

    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig = plt.figure(figsize=(7.6, 5.15))
        grid = fig.add_gridspec(
            2, 4, left=0.1, right=0.988, bottom=0.14, top=0.8, wspace=0.48, hspace=0.48
        )
        maps = [fig.add_subplot(grid[0, j]) for j in range(4)]
        profiles = [fig.add_subplot(grid[1, j]) for j in range(4)]
        norm = Normalize(-1, 1)
        for case_index, case in enumerate(cases):
            for component in range(2):
                col = 2 * case_index + component
                ax = maps[col]
                color = ax.pcolormesh(
                    x * vT_OVER_L,
                    y * vT_OVER_L,
                    case["fields"][component],
                    cmap="RdBu_r",
                    norm=norm,
                    shading="auto",
                    rasterized=True,
                )
                ax.plot([-vT_OVER_L, 0], [0, 0], color="black", lw=2.1, solid_capstyle="butt")
                ax.set(
                    xlim=(-1.9 * vT_OVER_L, 0.9 * vT_OVER_L), ylim=(-0.8 * vT_OVER_L, 0.8 * vT_OVER_L)
                )
                ax.set_xticks([-25, 0, 25])
                ax.set_yticks([-20, -10, 0, 10, 20])
                ax.tick_params(labelbottom=False, labelleft=(col == 0))
                ax.set_axisbelow(False)
                ax.text(
                    0.04,
                    0.04,
                    [r"$v_x$ (FP)", r"$v_y$ (FN)"][component],
                    transform=ax.transAxes,
                    va="bottom",
                    fontsize=10,
                )
                for row in case["profiles"]:
                    ax.axhline(row["distance"], color=".25", ls=":", lw=0.8)
                    ax.text(
                        0.975,
                        row["distance"] + 0.02 * vT_OVER_L,
                        rf"$y/L={row['label']}$",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="bottom",
                        fontsize=9,
                    )

                ax = profiles[col]
                row = case["profiles"][component]
                ax.axhline(0, color="black", lw=0.7)
                for i, values in enumerate(row["values"]):
                    ax.plot(
                        profile_x * vT_OVER_L,
                        values,
                        color=COMPONENT_COLORS[i],
                        lw=2,
                        label=[r"$v_x$ (FP)", r"$v_y$ (FN)"][i],
                    )
                ax.set_xlim(-1.9 * vT_OVER_L, 0.9 * vT_OVER_L)
                ax.set_xticks([-25, 0, 25])
                if component == 0:
                    ax.set_ylim(-0.7, 4.1)
                    ax.set_yticks([0, 1, 2, 3, 4])
                else:
                    ax.set_ylim(-0.5, 0.8)
                    ax.set_yticks([-0.4, 0, 0.4, 0.8])
                assert row["values"].min() > ax.get_ylim()[0]
                assert row["values"].max() < ax.get_ylim()[1]
                ax.text(
                    0.035, 0.95, rf"$y/L={row['label']}$", transform=ax.transAxes, va="top", fontsize=10
                )
            a, b = maps[2 * case_index].get_position(), maps[2 * case_index + 1].get_position()
            fig.text(
                (a.x0 + b.x1) / 2,
                0.855,
                rf"$v/c_s={case['speed']:g}$",
                ha="center",
                va="bottom",
                fontsize=12,
            )

        maps[0].set_ylabel(r"$y/L$", labelpad=8)
        profiles[0].set_ylabel(r"$T v_i/D$", labelpad=8)
        for letter, ax in zip("abcdefgh", maps + profiles):
            ax.text(0, 1.025, f"({letter})", transform=ax.transAxes, va="bottom", fontsize=plt.rcParams["axes.titlesize"])
        cax = fig.add_axes([0.33, 0.945, 0.40, 0.024])
        cb = fig.colorbar(
            color, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1], extend="both"
        )
        cb.ax.tick_params(direction="out", top=False)
        cb.ax.text(
            -0.08, 0.5, r"$T v_i/D$", transform=cb.ax.transAxes, ha="right", va="center", fontsize=plt.rcParams["axes.labelsize"]
        )
        handles, labels = profiles[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="center",
            bbox_to_anchor=(0.53, 0.485),
            ncol=2,
            handlelength=2.2,
            columnspacing=2,
        )
        fig.text(0.53, 0.035, r"$\xi/L$", ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"])
        fig.savefig(HERE / "figure.pdf", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()

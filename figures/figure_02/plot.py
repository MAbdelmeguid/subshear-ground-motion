"""Figure 2. Peak ratios and pulse-family boundaries."""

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
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, NullFormatter


LABELS = {
    "yoffe": "Regularized Yoffe",
    "triangle": "Triangular",
    "kostrov": "Smoothed Kostrov",
    "boxcar": "Boxcar",
}
COLORS = {"yoffe": "#2d70b7", "triangle": "#e36321", "kostrov": "#36875c", "boxcar": "#8a5da8"}


def main():
    data = np.load(DATA / "peak_map.npz")
    pulses = np.load(DATA / "pulse_shapes.npz")
    bounds = json.loads((DATA / "boundaries.json").read_text())
    TAU_S_SECONDS = float(data["tau_s_seconds"][0])
    TAU_S_OVER_T = bounds["parameters"]["tau_s_over_T"]
    ACCELERATION_FACTOR = 1.3
    distances = data["y_over_v_tau_s"] / ACCELERATION_FACTOR
    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig = plt.figure(figsize=(7.6, 4.55))
        axes = []
        for i, left in enumerate([0.105, 0.595]):
            axes.append(fig.add_axes([left, 0.15, 0.375, 0.625], sharey=axes[0] if axes else None))
        for i, ax in enumerate(axes):
            ax.set(xlim=(0.1, 1), ylim=(1e-2, distances[-1]), yscale="log", xlabel=r"$v/c_s$")
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1])
            ax.set_yticks([0.01, 0.1, 1, 10])
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelleft=True)
            ax.text(
                0, 1.03, f"({chr(97 + i)})", transform=ax.transAxes, ha="left", va="bottom", fontsize=plt.rcParams["axes.titlesize"]
            )
        axes[0].set_ylabel(r"$y/L$")
        for i, ax in enumerate(axes[:1]):
            ratios = data["peak_ratio_fp_over_fn"][i]
            color = ax.pcolormesh(
                data["speed_over_cs"],
                distances,
                np.log2(np.maximum(ratios, np.finfo(float).tiny)),
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2),
                shading="auto",
                rasterized=True,
            )
            boundary = ax.contour(data["speed_over_cs"], distances, ratios, levels=[1], colors="0.2", linewidths=1)
            ax.clabel(boundary, fmt={1: "Yoffe pulse"}, manual=[(0.65, 0.6)],
                      fontsize=9, inline_spacing=4)
            crack_speed = bounds["crack_crossover_v_over_cs"]
            ax.axvline(crack_speed, color="#164d45", lw=1.7, linestyle=(0, (5, 3)))
            ax.annotate("Steady crack", xy=(crack_speed, 0.50), xycoords=ax.get_xaxis_transform(),
                        xytext=(4, 0), textcoords="offset points", rotation=90,
                        ha="left", va="center", fontsize=10, color="#123a36")
            ax.text(
                0.18,
                1.03,
                rf"$L/v={ACCELERATION_FACTOR * TAU_S_SECONDS:g}\,\mathrm{{s}}$",
                transform=ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=10,
            )
            inset = ax.inset_axes([0.635, 0.735, 0.32, 0.22])
            duration = float(data["durations_seconds"][i])
            theta = pulses["time_s"]
            inset.plot(theta, pulses["slip_rate_T_over_D"], color=COLORS["yoffe"], lw=1.6)
            pulse_top = float(np.ceil(np.max(pulses["slip_rate_T_over_D"])))
            inset.set(xlim=(0, duration), ylim=(0, pulse_top))
            inset.set_xticks(
                [0, duration / 2, duration], labels=["0", f"{duration / 2:.2g}", f"{duration:.3g}"]
            )
            inset.set_yticks([0, pulse_top / 2, pulse_top])
            inset.set_xlabel(r"$\theta$ (s)", fontsize=7.5, labelpad=1)
            inset.set_ylabel(r"$T\Delta v_x/D$", fontsize=7.5, labelpad=1)
            inset.tick_params(labelsize=6.8, length=3, pad=2)
            pulse_inset = inset
        cax = fig.add_axes([0.13, 0.905, 0.345, 0.028])
        cb = fig.colorbar(
            color, cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1, 2], extend="both"
        )
        cb.ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        cb.set_label(r"$\mathcal{R}_{\mathrm{pk}}$", labelpad=6)
        cb.ax.xaxis.set_label_position("top")
        cb.ax.tick_params(direction="out", top=False, bottom=True)

        ax = axes[1]
        inset = ax.inset_axes([0.143, 0.46, 0.22, 0.17])
        q = pulses["time_over_T"]
        for name in COLORS:
            for branch in bounds["curves"][name]:
                # Convert y/(vT) to y/(1.3*v*tau_s) using one reference for every family.
                ax.plot(
                    branch["speed_over_cs"],
                    np.array(branch["y_over_L"]) / (ACCELERATION_FACTOR * TAU_S_OVER_T),
                    color=COLORS[name],
                    lw=2,
                )
            inset.plot(q, pulses[name], color=COLORS[name], lw=1.6, label=LABELS[name])
        ax.text(
            0.55,
            0.04,
            r"$\mathcal{R}_{\mathrm{pk}}=1$",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
        )
        inset.set(xlim=(-0.025, 1.025), ylim=(0, pulse_top))
        inset.set_xticks([0, 0.5, 1])
        inset.set_yticks([0, pulse_top / 2, pulse_top])
        inset.set_xlabel(r"$\theta/T$", fontsize=7.5, labelpad=1)
        inset.set_ylabel(r"$T\Delta v_x/D$", fontsize=7.5, labelpad=1)
        inset.tick_params(labelsize=6.8, length=3, pad=2)
        # Size the white backgrounds to include both axes, ticks, and labels.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for parent, child in zip(axes, (pulse_inset, inset)):
            bounds = child.get_tightbbox(renderer).padded(4 * fig.dpi / 72)
            box = bounds.transformed(parent.transAxes.inverted())
            parent.add_patch(Rectangle((box.x0, box.y0), box.width, box.height,
                                       transform=parent.transAxes, facecolor="white",
                                       edgecolor="none", zorder=4))
        handles, labels = inset.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.09),
            ncol=2,
            handlelength=1.35,
            handletextpad=0.4,
            columnspacing=0.8,
            frameon=False,
        )
        fig.savefig(HERE / "figure.pdf", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()

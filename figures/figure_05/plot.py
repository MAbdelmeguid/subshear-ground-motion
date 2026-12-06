"""Figure 6. Dynamic rupture speed and the local process-zone comparison."""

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
from matplotlib.ticker import NullFormatter


COLORS = ["#2d70b7", "#279e84", "#9b59a0"]
# Saved lengths are already in ell_0 = mu*Dc0/(tau_p-tau_r) units.
POISSON_RATIO = 0.25
R0_OVER_ELL0 = 9 * np.pi / (32 * (1 - POISSON_RATIO))


def main():
    data = json.loads((DATA / "profiles.json").read_text())
    cases, uniform = data["scaled"], data["uniform"]
    station = cases[0]["measured"]["x_over_ell0"]
    assert all(case["measured"]["x_over_ell0"] == station for case in cases)
    speeds = [case["mean_speed_over_cs"] for case in cases]
    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig = plt.figure(figsize=(7.6, 4.15))
        gs = fig.add_gridspec(1, 2, left=0.09, right=0.978, bottom=0.24, top=0.92, wspace=0.39)
        axes = [fig.add_subplot(gs[0, j]) for j in range(2)]
        for ax, letter in zip(axes, "ab"):
            ax.text(0, 1.025, f"({letter})", transform=ax.transAxes, va="bottom", fontsize=plt.rcParams["axes.titlesize"])

        ax = axes[0]
        x, v = np.asarray(uniform["x_over_ell0"]), np.asarray(uniform["speed_over_cs"])
        q = (x >= 6) & (x <= 30)
        ax.plot(x[q] / R0_OVER_ELL0, v[q], color=".15", lw=2, label=r"Constant $G_c$")
        for d, speed, color in zip(cases, speeds, COLORS):
            x = np.asarray(d["x_over_ell0"])
            v = np.asarray(d["speed_over_cs"])
            q = (x >= 6) & (x <= 65)
            x0_over_R0 = float(d["x0"]) / R0_OVER_ELL0
            ax.plot(x[q] / R0_OVER_ELL0, v[q], color=color, label=rf"$x_0/R_0={x0_over_R0:.2f}$")
            ax.text(
                69 / R0_OVER_ELL0,
                speed + 0.012,
                rf"${speed:.2f}$",
                color=color,
                ha="right",
                va="bottom",
                fontsize=10,
            )
        cr = np.sqrt(2 - 2 / np.sqrt(3))
        ax.axhline(cr, color=".4", ls="--", lw=1)
        ax.text(68 / R0_OVER_ELL0, cr + 0.012, r"$c_R/c_s$", ha="right", va="bottom", fontsize=10)
        ax.set(
            xlim=(0, 70 / R0_OVER_ELL0),
            ylim=(0.35, 0.99),
            xlabel=r"$x_{\mathrm{tip}}/R_0$",
            ylabel=r"$v/c_s$",
        )
        ax.legend(loc="lower right", ncol=2, columnspacing=0.9, handlelength=1.8)
        ax.text(
            0.97, 0.22, r"$G_c/G_{c0}=\max(1,|x|/x_0)$", transform=ax.transAxes, ha="right", fontsize=10
        )

        ax = axes[1]
        handles = []
        for d, speed, color in zip(cases, speeds, COLORS):
            reference = d["steady"]
            reconstruction = d["measured"]
            assert abs(speed - reference["speed"]) < 1e-10
            assert abs(speed - reconstruction["speed"]) < 1e-10
            R = d["R_over_ell0"]
            assert np.isfinite(R) and R > 0
            assert abs(R - reconstruction["R_over_ell0"]) < 1e-10
            # Retain the original physical sampling limits; both the
            # reference and FD data now appear directly in local y/R.
            steady_y_over_R = np.asarray(reference["y_over_R"])
            steady_y = steady_y_over_R * R
            keep = (steady_y >= 0.25) & (steady_y <= 0.1 * station)
            ax.plot(steady_y_over_R[keep], np.asarray(reference["ratio"])[keep], color=color, lw=2)
            ax.plot(reconstruction["y_over_R"], reconstruction["ratio"], color=color, lw=2, ls="--")
            y = np.asarray(d["receiver_y_over_ell0"])
            ratio = np.asarray(d["receiver_peak_ratio"])
            q = y <= 0.1 * station
            y, ratio = y[q], ratio[q]
            pick = np.unique(np.rint(np.linspace(0, len(y) - 1, 9)).astype(int))
            ax.plot(
                y[pick] / R,
                ratio[pick],
                color=color,
                ls="none",
                marker="o",
                mfc="none",
                mew=1.1,
                ms=5.5,
            )
            handles.append(Line2D([], [], color=color, label=rf"$v/c_s\simeq{speed:.2f}$"))
        ax.axhline(1, color=".4", lw=1)
        ax.set(
            xscale="log",
            xlim=(0.028, 2.3),
            ylim=(0.45, 2.1),
            xlabel=r"$y/R(x)$",
            ylabel=r"$\mathcal{R}_{\mathrm{pk}}$",
        )
        ax.set_xticks([0.03, 0.1, 0.3, 1, 2], labels=[r"$0.03$", r"$0.1$", r"$0.3$", r"$1$", r"$2$"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(
            handles=handles,
            title=rf"$x/R_0={station / R0_OVER_ELL0:.1f}$",
            loc="upper right",
            ncol=1,
            handlelength=1.6,
            handletextpad=0.6,
        )
        fig.legend(
            handles=[
                Line2D([], [], color=".2", lw=2, label="Distance-weakening pulse"),
                Line2D([], [], color=".2", lw=2, ls="--", label="Measured profile (steady)"),
                Line2D(
                    [],
                    [],
                    color=".2",
                    ls="none",
                    marker="o",
                    mfc="none",
                    mew=1.1,
                    ms=5.5,
                    label="Dynamic rupture",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.54, 0.005),
            ncol=3,
            frameon=False,
            handlelength=2.5,
            columnspacing=2.2,
        )

        fig.savefig(HERE / "figure.pdf", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main()

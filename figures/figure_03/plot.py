"""Figure 3. Acceleration length and pulse duration."""

from pathlib import Path
import shutil
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
from matplotlib.ticker import NullFormatter


COLORS = ["#2d70b7", "#e36321", "#36875c"]
RAW_LIMITS_KM = (0.01, 100.0)
SCALED_LIMITS = (0.01, 30.0)


def main():
    saved = json.loads((DATA / "profiles.json").read_text())
    sweep = np.load(DATA / "duration_sweep.npz")
    vT_km = saved["parameters"]["vT_km"]
    with plt.style.context(HERE / "manuscript.mplstyle"):
        if not (shutil.which("latex") and shutil.which("dvipng")):
            plt.rcParams["text.usetex"] = False
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.55), layout="constrained")
        pulse, dimensional, scaled, duration = axes.flat
        for row, color in zip(saved["cases"], COLORS):
            label = rf"$\tau_s={row['tau_s_seconds']:g}\,\mathrm{{s}}$"
            pulse.plot(
                -np.array(row["theta_over_T"]) / row["L_over_vT"],
                row["slip_rate_T_over_D"],
                color=color,
                label=label,
            )
            for ax, abscissa, crossing in [
                (dimensional, np.array(row["y_over_vT"]) * vT_km, row["y_star_over_vT"] * vT_km),
                (scaled, row["y_over_L"], row["y_star_over_L"]),
            ]:
                ax.semilogx(abscissa, row["peak_ratio"], color=color)
                ax.plot(crossing, 1, "o", mfc="white", mec=color, ms=5)
        pulse.set(xlabel=r"$\xi/L$", ylabel=r"$T\Delta v_x/D$", xlim=(-30, 0), xticks=[-30, -20, -10, 0])
        pulse.set_ylim(bottom=0)
        pulse.legend(loc="upper left")
        dimensional.set(xlabel=r"$y$ (km)", xlim=RAW_LIMITS_KM)
        scaled.set(xlabel=r"$y/L$", xlim=SCALED_LIMITS)
        for ax in (dimensional, scaled):
            ax.set(ylabel=r"$\mathcal{R}_{\mathrm{pk}}$", ylim=(0.45, 3.0))
            ax.axhline(1, color=".35", lw=1, ls="--", zorder=0)
            ax.axhline(sweep["singular_crack_ratio"], color=".40", lw=1.3, ls=":", zorder=0,
                       label="Singular steady crack")
            ax.legend(loc="upper right", handlelength=2.4)
        durations = sweep["duration_s"]
        crossings = sweep["crossing_over_L"]
        duration.semilogx(durations, crossings, color=COLORS[0], lw=2)
        duration.set(xlabel=r"$T$ (s)", ylabel=r"$y^*/L$", ylim=(0.3, 0.8))
        duration.set_xticks([1.5, 3, 6, 10, 15], labels=["1.5", "3", "6", "10", "15"])
        duration.xaxis.set_minor_formatter(NullFormatter())
        duration.text(0.05, 0.94, r"$\tau_s=0.4\,\mathrm{s}$", va="top", transform=duration.transAxes, fontsize=10)
        for letter, ax in zip("abcd", axes.flat):
            ax.set_title(f"({letter})", loc="left")
        fig.savefig(HERE / "figure.pdf", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()

"""Figure 8. NAR records and modeled component ratios."""

from pathlib import Path
import shutil
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


picks = json.loads((DATA / "arrival_picks.json").read_text())
PUBLISHED_PULSE_S = picks["window_s"]
PUBLISHED_ARRIVAL_RATIO = picks["published_arrival_ratio"]
ARRIVAL_GUIDES = picks["guides"]
ARROW_TIME_S = picks["arrow_time_s"]
STYLES = [("#668453", ":"), ("#2d5a85", "-"), ("#9b5038", "--")]


def add_swing_example(ax, speed, example):
    extrema = example["extrema"]
    ax.plot(speed, extrema["swing_ratio"], "D", ms=5, mfc="white", mec=".15", zorder=5)
    spans = np.subtract(extrema["maxima"], extrema["minima"])
    ax.annotate(
        f"${spans[0]:.3f}/{spans[1]:.3f}={extrema['swing_ratio']:.2f}$",
        xy=(speed, extrema["swing_ratio"]),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )

    inset = ax.inset_axes([0.15, 0.665, 0.80, 0.30])
    inset.set_facecolor("white")
    time = example["time_over_T"]
    traces = example["traces_T_over_D"]
    inset.axhline(0, color=".70", lw=0.6)
    for i, (name, color, x) in enumerate([("FP", "#235f91", 1.55), ("FN", "#b45323", 2.73)]):
        low, high = extrema["minima"][i], extrema["maxima"][i]
        inset.plot(time, traces[i], color=color, lw=1.05)
        for times, level in [(extrema["t_min_over_T"], low), (extrema["t_max_over_T"], high)]:
            if times[i] is not None:
                inset.plot(times[i], level, "o", color=color, ms=2.1)
            inset.hlines(level, x - 0.10, x + 0.10, color=color, lw=0.7)
        inset.annotate(
            "",
            xy=(x, high),
            xytext=(x, low),
            arrowprops=dict(
                arrowstyle="<->", color=color, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0
            ),
        )
        inset.text(
            x + 0.10,
            low + 0.68 * (high - low),
            f"{name}\n{high - low:.3f}",
            color=color,
            fontsize=6.8,
            ha="left",
            va="center",
            linespacing=0.95,
        )
    inset.set(xlim=(time[0], time[-1]), ylim=(-0.40, 0.73), xticks=[0, 1, 2, 3], yticks=[-0.3, 0, 0.6])
    inset.set_xlabel(r"$t/T$", fontsize=7.5, labelpad=-1)
    inset.set_ylabel(r"$T v_i/D$", fontsize=7.5, labelpad=0)
    inset.tick_params(labelsize=6.8, length=2, pad=1, top=False, right=False)


def main():
    plt.style.use(HERE / "manuscript.mplstyle")
    if not (shutil.which("latex") and shutil.which("dvipng")):
        plt.rcParams["text.usetex"] = False
    fig = plt.figure(figsize=(7.6, 6.15))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.10,
        right=0.98,
        bottom=0.095,
        top=0.93,
        hspace=0.49,
        wspace=0.30,
        height_ratios=(1, 1.42),
    )
    wave = fig.add_subplot(grid[0, 0])
    arrival = fig.add_subplot(grid[0, 1], sharey=wave)
    peak = fig.add_subplot(grid[1, 0])
    swing = fig.add_subplot(grid[1, 1])
    for ax in (wave, arrival):
        ax.axvspan(*PUBLISHED_PULSE_S, color=".93", zorder=0)
        ax.axhline(0, color=".70", lw=0.65)
    abs_peaks = []
    for component, color in [("FP", "#235f91"), ("FN", "#b45323")]:
        data = DATA / f"NAR_{component}_published.csv"
        t, velocity = np.loadtxt(data, delimiter=",", skiprows=1, unpack=True)
        abs_peaks.append(np.max(np.abs(velocity)))
        for ax in (wave, arrival):
            ax.plot(t, velocity, color=color, lw=1.1, label=component)
        guides = ARRIVAL_GUIDES[component]
        for left, right, level in guides:
            arrival.hlines(level, left, right, color=color, ls="--", lw=0.95)
        x = ARROW_TIME_S[component]
        arrival.annotate(
            "",
            xy=(x, guides[1][2]),
            xytext=(x, guides[0][2]),
            arrowprops=dict(
                arrowstyle="<->", color=color, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=10
            ),
        )
    observed_peak = abs_peaks[0] / abs_peaks[1]
    wave.set(
        xlim=(-2, 15),
        ylim=(-1.05, 1.18),
        yticks=[-1, -0.5, 0, 0.5, 1],
        xlabel="Time (s)",
        ylabel=r"Velocity (m/s)",
    )
    wave.set_xticks([0, 4, 8, 12])
    wave.legend(loc="upper left", handlelength=1.5)
    wave.set_title("(a)", loc="left", pad=5)
    arrival.set(xlim=(6.25, 8.55), xticks=[6.5, 7, 7.5, 8, 8.5], xlabel="Time (s)")
    arrival.set_title("(b)", loc="left", pad=5)
    arrival.text(
        0.97,
        0.055,
        rf"$|\Delta v_{{\rm FP}}|/|\Delta v_{{\rm FN}}|\simeq{PUBLISHED_ARRIVAL_RATIO}$",
        ha="right",
        va="bottom",
        transform=arrival.transAxes,
        fontsize=10,
    )
    peak.set_title("(c)", loc="left", pad=5)
    swing.set_title("(d)", loc="left", pad=5)
    for ax, level in [(peak, observed_peak), (swing, PUBLISHED_ARRIVAL_RATIO)]:
        ax.axhline(level, lw=1.1, color=".17", ls=(0, (4, 1.5, 1, 1.5)))
        ax.text(
            0.97,
            level + 0.035,
            "NAR",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=10,
        )
        ax.set(
            xlim=(0.20, 0.915),
            ylim=(0.1, 1.49),
            xticks=[0.2, 0.4, 0.6, 0.8],
            yticks=[0.25, 0.5, 0.75, 1, 1.25],
            xlabel=r"$v/c_s$",
        )
    peak.set_ylabel(r"$\mathcal{R}_{\mathrm{pk}}$")
    swing.set_ylabel(r"$\mathcal{R}_{\mathrm{sw}}$")
    swing.set_ylim(0.1, 2.32)
    models = json.loads((DATA / "models.json").read_text())
    example = json.loads((DATA / "swing_example.json").read_text())
    for row, (color, style) in zip(models["models"], STYLES):
        t_acc = row["T_acc_s"]
        label = rf"$T_{{\rm acc}}={t_acc:.2f}$ s"
        for ax, key in [(peak, "peak_ratio"), (swing, "swing_ratio")]:
            ax.plot(models["v_over_cs"], row[key], color=color, ls=style, lw=1.8, label=label)
        if t_acc == 0.80:
            add_swing_example(swing, example["speed_over_cs"], example)
    peak.legend(loc="lower left", handlelength=2.1, labelspacing=0.3)
    fig.savefig(HERE / "figure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
